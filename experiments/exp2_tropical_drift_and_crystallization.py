"""
Exp-2: Soft-Tropical Drift Counterexamples, 2-SAT Completeness, and Drift-Free Crystallization (T2)
Pure CPU NumPy implementation with exact analytical backpropagation (no external solvers in learning).

Parts:
  Part A: Quantitative counterexamples of soft dynamic programming multiplicity drift:
    A1. Unclamped repeated soft squaring exponential drift (-tau*(2^t - 1)*ln(n)) and
        failure of geometric temperature annealing (2^{L-1} amplification of step-0 bias).
    A2. Unclamped no-selfloop soft Floyd-Warshall exponential explosion (-Theta(2^n * tau * ln 2))
        on 0-weight equivalence cliques vs. linear soft Bellman-Ford (-O(n * tau * ln n))
        vs. exact zero drift on unique-path DAG chains.
    A3. Suboptimal parallel path gradient hijacking under positive tau.
  Part B: 2-SAT Completeness verification against brute-force oracle (500 random instances + explicit UNSAT):
    Compares HSTOL {-1,+1} octagon relaxation (origin (0,0) false-negative bug) vs.
    STMA skew-tropical bidirectional-cycle criterion (100% exactness).
  Part C: Fair endpoint-only learning (zero intermediate labels) & tau->0 symbolic crystallization:
    Hidden multi-hop 2-SAT implication graph over n=8 variables (16 dual literals).
    Trains only on 55% endpoint reachability pairs (holding out unseen multi-hop transitive pairs).
    Compares:
      1. MLP baseline
      2. STMA Clamped No-Selfloop Soft-FW
      3. STMA Linear Soft Bellman-Ford (right-multiply by W)
      4. STMA Straight-Through Softmin (exact min-plus forward + Softmin Markov Jacobian backward)

Outputs structured JSON to experiments/exp2_results.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


# =============================================================================
# Part A: Soft-Tropical Drift Counterexamples
# =============================================================================

def soft_trop_mul(A: np.ndarray, B: np.ndarray, tau: float) -> np.ndarray:
    S = A[:, :, None] + B[None, :, :]
    m = np.min(S, axis=1)
    if tau <= 0.0:
        return m
    return m - tau * np.log(np.sum(np.exp(-(S - m[:, None, :]) / tau), axis=1))


def soft_min_pair(a: np.ndarray, b: np.ndarray, tau: float) -> np.ndarray:
    m = np.minimum(a, b)
    return m - tau * np.log(np.exp(-(a - m) / tau) + np.exp(-(b - m) / tau))


def soft_fw_no_selfloop(D_init: np.ndarray, tau: float, clamp_zero: bool = False) -> np.ndarray:
    n = D_init.shape[0]
    D = D_init.copy().astype(np.float64)
    np.fill_diagonal(D, 0.0)
    for k in range(n):
        cand = D[:, k : k + 1] + D[k : k + 1, :]
        upd = soft_min_pair(D, cand, tau)
        if clamp_zero:
            upd = np.maximum(0.0, upd)
        mask = np.ones((n, n), dtype=bool)
        mask[k, :] = False
        mask[:, k] = False
        np.fill_diagonal(mask, False)
        D[mask] = upd[mask]
    return D


def run_part_a() -> dict:
    # A1: Repeated soft squaring on 0-weight clique (n=8) + geometric annealing failure
    n = 8
    D_clique = np.zeros((n, n), dtype=np.float64)
    squaring_fixed = {}
    for tau in [0.5, 0.2, 0.05]:
        X = D_clique.copy()
        trace = []
        for t in range(1, 5):
            X = soft_trop_mul(X, X, tau)
            theory = -tau * (2**t - 1) * np.log(n)
            trace.append({"step": t, "min_diag": float(np.min(np.diag(X))), "theory": float(theory)})
        squaring_fixed[f"tau_{tau:.2f}"] = trace

    # Geometric annealing: tau_0 = 0.2, tau_t = tau_0 / 2^t vs extreme tau_1..3 = 0
    X_geom = D_clique.copy()
    geom_trace = []
    tau0 = 0.2
    for t in range(4):
        tau_t = tau0 / (2**t)
        X_geom = soft_trop_mul(X_geom, X_geom, tau_t)
        geom_trace.append({"step": t + 1, "tau_t": tau_t, "min_diag": float(np.min(np.diag(X_geom)))})

    X_ext = soft_trop_mul(D_clique, D_clique, tau0)
    ext_trace = [{"step": 1, "tau_t": tau0, "min_diag": float(np.min(np.diag(X_ext)))}]
    for t in range(1, 4):
        X_ext = soft_trop_mul(X_ext, X_ext, 0.0)
        ext_trace.append({"step": t + 1, "tau_t": 0.0, "min_diag": float(np.min(np.diag(X_ext)))})

    # A2: Unclamped No-Selfloop Soft-FW vs Linear Soft Bellman-Ford on 0-clique vs DAG chain
    fw_vs_bf = []
    tau_test = 0.1
    for sz in [4, 6, 8, 10]:
        C0 = np.zeros((sz, sz), dtype=np.float64)
        D_fw = soft_fw_no_selfloop(C0, tau=tau_test, clamp_zero=False)
        # Linear right-multiply Bellman-Ford for sz-1 steps
        D_bf = C0.copy()
        for _ in range(sz - 1):
            D_bf = soft_trop_mul(D_bf, C0, tau=tau_test)
        # Clamped FW
        D_fw_c = soft_fw_no_selfloop(C0, tau=tau_test, clamp_zero=True)
        # DAG unique shortest path chain
        D_dag = np.full((sz, sz), 20.0)
        np.fill_diagonal(D_dag, 0.0)
        for i in range(sz - 1):
            D_dag[i, i + 1] = 0.1
        D_dag_fw = soft_fw_no_selfloop(D_dag, tau=tau_test, clamp_zero=False)
        dag_err = float(abs(D_dag_fw[0, sz - 1] - 0.1 * (sz - 1)))
        fw_vs_bf.append({
            "n": sz,
            "tau": tau_test,
            "unclamped_fw_min": float(np.min(D_fw)),
            "linear_bf_min": float(np.min(D_bf)),
            "clamped_fw_min": float(np.min(D_fw_c)),
            "dag_chain_err": dag_err,
        })

    # A3: Suboptimal parallel paths hijacking gradient
    hijack = []
    for m_sub in [2, 6, 20]:
        for tau in [0.5, 0.2, 0.1, 0.05]:
            w_true = np.exp(-0.8 / tau)
            w_sub = m_sub * np.exp(-1.0 / tau)
            sub_grad_share = float(w_sub / (w_true + w_sub))
            eff_sub_cost = float(1.0 - tau * np.log(m_sub))
            hijack.append({
                "m_suboptimal": m_sub,
                "tau": tau,
                "true_cost": 0.8,
                "sub_each_cost": 1.0,
                "eff_sub_cost": eff_sub_cost,
                "suboptimal_grad_share": sub_grad_share,
            })

    return {
        "squaring_fixed_clique_n8": squaring_fixed,
        "squaring_geometric_annealing": geom_trace,
        "squaring_step0_only_amplification": ext_trace,
        "fw_vs_bf_clique_scaling": fw_vs_bf,
        "suboptimal_path_hijack": hijack,
    }


# =============================================================================
# Part B: 2-SAT Completeness Verification (Oracle vs STMA vs HSTOL)
# =============================================================================

def brute_force_2sat(n_vars: int, clauses: list[tuple[int, bool, int, bool]]) -> bool:
    """Exact brute-force oracle for 2-SAT over {0,1}^n_vars.
    Clause (i, si, j, sj): (x_i == si) OR (x_j == sj).
    """
    for mask in range(1 << n_vars):
        ok = True
        for i, si, j, sj in clauses:
            vi = bool((mask >> i) & 1)
            vj = bool((mask >> j) & 1)
            if not ((vi == si) or (vj == sj)):
                ok = False
                break
        if ok:
            return True
    return False


def stma_2sat_check(n_vars: int, clauses: list[tuple[int, bool, int, bool]]) -> bool:
    """STMA skew-tropical bidirectional-cycle completeness check (tau=0).
    Literal index: 2*i -> i+ (x_i=True), 2*i+1 -> i- (x_i=False).
    Clause (lit_a OR lit_b) <=> (~lit_a -> lit_b) AND (~lit_b -> lit_a).
    """
    N = 2 * n_vars
    M = 1e6
    D = np.full((N, N), M, dtype=np.float64)
    np.fill_diagonal(D, 0.0)
    for i, si, j, sj in clauses:
        la = 2 * i + (0 if si else 1)
        lb = 2 * j + (0 if sj else 1)
        D[lb, la ^ 1] = 0.0
        D[la, lb ^ 1] = 0.0
    # Exact min-plus Floyd-Warshall
    for k in range(N):
        D = np.minimum(D, D[:, k : k + 1] + D[k : k + 1, :])
    # Contradiction iff exists i: D[i-, i+] + D[i+, i-] == 0 (< M)
    for i in range(n_vars):
        if D[2 * i + 1, 2 * i] + D[2 * i, 2 * i + 1] < 0.5:
            return False
    return True


def hstol_octagon_2sat_check(n_vars: int, clauses: list[tuple[int, bool, int, bool]]) -> bool:
    """HSTOL {-1,+1} octagon relaxation check (demonstrating the origin (0,0) false-negative bug)."""
    N = 2 * n_vars
    INF = 1e6
    C = np.full((N, N), INF, dtype=np.float64)
    np.fill_diagonal(C, 0.0)
    # x_i in [-1, 1] => (+x_i)-(-x_i)<=2, (-x_i)-(+x_i)<=2
    for i in range(n_vars):
        C[2 * i, 2 * i + 1] = 2.0
        C[2 * i + 1, 2 * i] = 2.0
    for i, si, j, sj in clauses:
        # Literal (+x_i if si else -x_i) >= -something; clause (l_a OR l_b) in {-1,+1} is l_a + l_b >= 0
        # i.e. (-l_a) - l_b <= 0
        la = 2 * i + (0 if si else 1)
        lb = 2 * j + (0 if sj else 1)
        C[la ^ 1, lb] = min(C[la ^ 1, lb], 0.0)
        C[lb ^ 1, la] = min(C[lb ^ 1, la], 0.0)
    for k in range(N):
        C = np.minimum(C, C[:, k : k + 1] + C[k : k + 1, :])
    # Strengthening + integer tightening 2*floor(C[a, a^1]/2)
    for a in range(N):
        if C[a, a] < -1e-9:
            return False
        C[a, a ^ 1] = 2.0 * np.floor(C[a, a ^ 1] / 2.0)
    for k in range(N):
        C = np.minimum(C, C[:, k : k + 1] + C[k : k + 1, :])
    return bool(np.min(np.diag(C)) >= -1e-9)


def run_part_b(n_instances: int = 500, n_vars: int = 6, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    stma_correct = 0
    hstol_correct = 0
    unsat_total = 0
    hstol_missed_unsat = 0
    stma_missed_unsat = 0

    # Explicit counterexample CE-3
    explicit_ce = [
        (0, True, 1, True),
        (0, True, 1, False),
        (0, False, 1, True),
        (0, False, 1, False),
    ]
    ce_oracle = brute_force_2sat(2, explicit_ce)
    ce_stma = stma_2sat_check(2, explicit_ce)
    ce_hstol = hstol_octagon_2sat_check(2, explicit_ce)

    for _ in range(n_instances):
        m_clauses = int(rng.integers(4, 18))
        clauses = []
        for _ in range(m_clauses):
            i, j = rng.choice(n_vars, size=2, replace=False)
            si = bool(rng.integers(0, 2))
            sj = bool(rng.integers(0, 2))
            clauses.append((int(i), si, int(j), sj))
        truth = brute_force_2sat(n_vars, clauses)
        p_stma = stma_2sat_check(n_vars, clauses)
        p_hstol = hstol_octagon_2sat_check(n_vars, clauses)
        if p_stma == truth:
            stma_correct += 1
        if p_hstol == truth:
            hstol_correct += 1
        if not truth:
            unsat_total += 1
            if p_hstol:
                hstol_missed_unsat += 1
            if p_stma:
                stma_missed_unsat += 1

    return {
        "n_instances": n_instances,
        "n_vars": n_vars,
        "unsat_instances": unsat_total,
        "stma_accuracy": stma_correct / n_instances,
        "stma_missed_unsat": stma_missed_unsat,
        "hstol_accuracy": hstol_correct / n_instances,
        "hstol_missed_unsat": hstol_missed_unsat,
        "explicit_ce3_oracle_sat": ce_oracle,
        "explicit_ce3_stma_sat": ce_stma,
        "explicit_ce3_hstol_sat": ce_hstol,
    }


# =============================================================================
# Part C: Endpoint-Only Multi-Hop 2-SAT Learning & tau -> 0 Crystallization
# =============================================================================

def make_hidden_stma_graph(n_vars: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a satisfiable hidden skew-tropical implication graph with multi-hop reachability.
    Returns (W_true_edges, D_true_closure, hop_dist) over N = 2*n_vars literals.
    """
    rng = np.random.default_rng(seed)
    N = 2 * n_vars
    M = 6.0
    # Assign a hidden satisfying truth assignment x* in {0,1}^n_vars so every edge respects x*
    # (never connect True literal to False literal under x* -> guaranteed satisfiable!)
    x_star = rng.integers(0, 2, size=n_vars)
    lit_val = np.zeros(N, dtype=np.int8)
    for i in range(n_vars):
        lit_val[2 * i] = x_star[i]
        lit_val[2 * i + 1] = 1 - x_star[i]

    # Build a random DAG-like backbone of ~1.4*n_vars contrapositive pairs respecting lit_val
    W = np.full((N, N), M, dtype=np.float64)
    np.fill_diagonal(W, 0.0)
    # Valid implication a -> b: cannot have lit_val[a]==1 and lit_val[b]==0
    candidates = []
    for a in range(N):
        for b in range(N):
            if a == b or a == (b ^ 1):
                continue
            if lit_val[a] == 1 and lit_val[b] == 0:
                continue
            # Also avoid trivial self-contrapositive duplicate by canonical ordering
            if (a, b) <= (b ^ 1, a ^ 1):
                candidates.append((a, b))
    rng.shuffle(candidates)
    n_edges = int(1.5 * n_vars)
    for a, b in candidates[:n_edges]:
        W[b, a] = 0.0
        W[a ^ 1, b ^ 1] = 0.0

    # Compute exact closure and shortest hop count
    D = W.copy()
    hop = np.where(W < 0.5, 1, 999)
    np.fill_diagonal(hop, 0)
    for k in range(N):
        D = np.minimum(D, D[:, k : k + 1] + D[k : k + 1, :])
        hop = np.minimum(hop, hop[:, k : k + 1] + hop[k : k + 1, :])
    return W, D, hop


def contrapositive_idx(N: int) -> np.ndarray:
    return np.array([i ^ 1 for i in range(N)], dtype=np.int64)


class STMALearner:
    """Learns raw skew-tropical edge weights W in [0, M]^{N x N} purely from endpoint reachability."""

    def __init__(self, N: int, mode: str, M: float = 6.0, steps: int = 6, tau: float = 0.35, seed: int = 0):
        assert mode in {"clamped_soft_fw", "linear_soft_bf", "st_softmin"}
        self.N = N
        self.mode = mode
        self.M = M
        self.steps = steps
        self.tau = tau
        self.j_idx = contrapositive_idx(N)
        rng = np.random.default_rng(seed)
        # Initialize logits so W starts near M * 0.7 (moderate skepticism)
        self.U = rng.normal(0.8, 0.25, size=(N, N))
        self.bias = np.array([2.0], dtype=np.float64)
        self.scale = np.array([2.0], dtype=np.float64)
        # Adam state
        self.m_U = np.zeros_like(self.U)
        self.v_U = np.zeros_like(self.U)
        self.m_b = np.zeros_like(self.bias)
        self.v_b = np.zeros_like(self.bias)
        self.m_s = np.zeros_like(self.scale)
        self.v_s = np.zeros_like(self.scale)
        self.t = 0

    def get_W(self) -> tuple[np.ndarray, np.ndarray]:
        # Enforce skew-tropical contrapositive symmetry: W[b, a] = W[a^1, b^1]
        U_sym = 0.5 * (self.U + self.U.T[self.j_idx][:, self.j_idx])
        sig = 1.0 / (1.0 + np.exp(-np.clip(U_sym, -20.0, 20.0)))
        W = self.M * sig
        np.fill_diagonal(W, 0.0)
        return W, sig

    def forward_closure(self, W: np.ndarray, tau: float):
        N = self.N
        if self.mode == "clamped_soft_fw":
            D = W.copy()
            cache = []
            for k in range(N):
                cand = D[:, k : k + 1] + D[k : k + 1, :]
                diff = np.clip((D - cand) / tau, -40.0, 40.0)
                p_cand = 1.0 / (1.0 + np.exp(-diff))
                m = np.minimum(D, cand)
                z = m - tau * np.log(np.exp(-(D - m) / tau) + np.exp(-(cand - m) / tau))
                pos_mask = z > 0.0
                upd = np.where(pos_mask, z, 0.0)
                act = np.ones((N, N), dtype=bool)
                act[k, :] = False
                act[:, k] = False
                np.fill_diagonal(act, False)
                cache.append((k, p_cand, pos_mask, act))
                D = np.where(act, upd, D)
            return D, cache

        elif self.mode == "linear_soft_bf":
            D = W.copy()
            Ps = []
            for _ in range(self.steps):
                S = D[:, :, None] + W[None, :, :]
                m = np.min(S, axis=1)
                ex = np.exp(-(S - m[:, None, :]) / tau)
                sm = np.sum(ex, axis=1)
                P = ex / sm[:, None, :]
                D = m - tau * np.log(sm)
                D = np.clip(D, 0.0, self.M)
                Ps.append(P)
            return D, Ps

        elif self.mode == "st_softmin":
            # Forward: exact min-plus (zero drift, exact associativity & idempotence)
            # Backward: Softmin(tau) row-stochastic Markov Jacobian
            D = W.copy()
            Ps = []
            for _ in range(self.steps):
                S = D[:, :, None] + W[None, :, :]
                m = np.min(S, axis=1)
                ex = np.exp(-(S - m[:, None, :]) / tau)
                P = ex / np.sum(ex, axis=1, keepdims=True)
                D = np.minimum(self.M, m)
                Ps.append(P)
            return D, Ps
        raise ValueError(self.mode)

    def backward_closure(self, dD_out: np.ndarray, cache) -> np.ndarray:
        N = self.N
        if self.mode == "clamped_soft_fw":
            dD = dD_out.copy()
            for k, p_cand, pos_mask, act in reversed(cache):
                eff = np.where(act & pos_mask, dD, 0.0)
                g_cand = eff * p_cand
                g_old = eff * (1.0 - p_cand)
                dD_new = np.where(act, g_old, dD)
                # Accumulate gradients into column k and row k
                dD_new[:, k] += np.sum(g_cand, axis=1)
                dD_new[k, :] += np.sum(g_cand, axis=0)
                dD = dD_new
            np.fill_diagonal(dD, 0.0)
            return dD

        elif self.mode in {"linear_soft_bf", "st_softmin"}:
            dD = dD_out.copy()
            dW = np.zeros((N, N), dtype=np.float64)
            for P in reversed(cache):
                # P has shape (i, k, j); dD has shape (i, j)
                dW += np.einsum("ij,ikj->kj", dD, P)
                dD = np.einsum("ij,ikj->ik", dD, P)
            dW += dD
            np.fill_diagonal(dW, 0.0)
            return dW
        raise ValueError(self.mode)

    def step_train(self, mask_train: np.ndarray, y_mat: np.ndarray, lr: float = 0.08, tau: float | None = None):
        tau_use = self.tau if tau is None else tau
        W, sig = self.get_W()
        D, cache = self.forward_closure(W, tau_use)
        # Reachable (y=1) means small D[b,a], unreachable (y=0) means large D[b,a]
        logits = self.scale[0] * (self.bias[0] - D)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        n_tr = float(np.sum(mask_train))
        dlogits = np.where(mask_train, (probs - y_mat) / n_tr, 0.0)
        dD = -self.scale[0] * dlogits
        db = np.array([np.sum(dlogits * self.scale[0])])
        ds = np.array([np.sum(dlogits * (self.bias[0] - D))])

        dW = self.backward_closure(dD, cache)
        # Chain rule through W = M * sig(U_sym) and U_sym = 0.5*(U + J U^T J)
        dU_sym = dW * (self.M * sig * (1.0 - sig))
        # Mild L2 push toward boundaries (crystallization regularizer = 0 for clean test)
        dU = 0.5 * (dU_sym + dU_sym.T[self.j_idx][:, self.j_idx])

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for p, g, m, v in [
            (self.U, dU, self.m_U, self.v_U),
            (self.bias, db, self.m_b, self.v_b),
            (self.scale, ds, self.m_s, self.v_s),
        ]:
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            m_h = m / (1.0 - b1**self.t)
            v_h = v / (1.0 - b2**self.t)
            p -= lr * m_h / (np.sqrt(v_h) + eps)

    def evaluate(self, mask_eval: np.ndarray, y_mat: np.ndarray, crystallize: bool = False) -> float:
        W, _ = self.get_W()
        if crystallize:
            # Threshold raw learned edge weights and run exact tau=0 min-plus closure
            thresh = min(max(self.bias[0] * 0.5, 0.3), self.M * 0.5)
            W_c = np.where(W < thresh, 0.0, self.M)
            np.fill_diagonal(W_c, 0.0)
            D = W_c.copy()
            for k in range(self.N):
                D = np.minimum(D, D[:, k : k + 1] + D[k : k + 1, :])
            pred = (D < 0.5).astype(np.float64)
        else:
            D, _ = self.forward_closure(W, self.tau)
            pred = (D < self.bias[0]).astype(np.float64)
        return float(np.mean(pred[mask_eval] == y_mat[mask_eval]))


class PairMLPBaseline:
    """Standard MLP baseline mapping one-hot(a, b) -> reachability probability."""

    def __init__(self, N: int, hidden: int = 64, seed: int = 0):
        rng = np.random.default_rng(seed)
        in_dim = 2 * N
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden), size=(hidden, hidden))
        self.b2 = np.zeros(hidden)
        self.W3 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
        self.b3 = np.zeros(1)
        self.params = [self.W1, self.b1, self.W2, self.b2, self.W3, self.b3]
        self.ms = [np.zeros_like(p) for p in self.params]
        self.vs = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def encode(self, N: int, pairs: np.ndarray) -> np.ndarray:
        X = np.zeros((len(pairs), 2 * N), dtype=np.float64)
        X[np.arange(len(pairs)), pairs[:, 0]] = 1.0
        X[np.arange(len(pairs)), N + pairs[:, 1]] = 1.0
        return X

    def fit_and_eval(self, N: int, mask_tr: np.ndarray, mask_te: np.ndarray, mask_mh: np.ndarray, y_mat: np.ndarray, steps: int = 400, lr: float = 5e-3):
        tr_idx = np.argwhere(mask_tr)
        te_idx = np.argwhere(mask_te)
        mh_idx = np.argwhere(mask_mh)
        X_tr, y_tr = self.encode(N, tr_idx), y_mat[mask_tr]
        X_te, y_te = self.encode(N, te_idx), y_mat[mask_te]
        X_mh, y_mh = self.encode(N, mh_idx), y_mat[mask_mh]

        for _ in range(steps):
            z1 = X_tr @ self.W1 + self.b1
            a1 = np.maximum(0.0, z1)
            z2 = a1 @ self.W2 + self.b2
            a2 = np.maximum(0.0, z2)
            logits = (a2 @ self.W3 + self.b3).ravel()
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            dl = ((probs - y_tr) / len(y_tr))[:, None]
            gW3 = a2.T @ dl
            gb3 = np.sum(dl, axis=0)
            dz2 = (dl @ self.W3.T) * (z2 > 0.0)
            gW2 = a1.T @ dz2
            gb2 = np.sum(dz2, axis=0)
            dz1 = (dz2 @ self.W2.T) * (z1 > 0.0)
            gW1 = X_tr.T @ dz1
            gb1 = np.sum(dz1, axis=0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            self.t += 1
            b1, b2, eps = 0.9, 0.999, 1e-8
            for p, g, m, v in zip(self.params, grads, self.ms, self.vs):
                m[:] = b1 * m + (1.0 - b1) * g
                v[:] = b2 * v + (1.0 - b2) * (g * g)
                p -= lr * (m / (1.0 - b1**self.t)) / (np.sqrt(v / (1.0 - b2**self.t)) + eps)

        def acc(X, y):
            if len(y) == 0:
                return 0.0
            a1 = np.maximum(0.0, X @ self.W1 + self.b1)
            a2 = np.maximum(0.0, a1 @ self.W2 + self.b2)
            p = (a2 @ self.W3 + self.b3).ravel() >= 0.0
            return float(np.mean(p == (y >= 0.5)))

        return acc(X_te, y_te), acc(X_mh, y_mh)


def run_part_c(n_vars: int = 8, seeds: list[int] = [0, 1, 2]) -> dict:
    N = 2 * n_vars
    modes = ["mlp_baseline", "clamped_soft_fw", "linear_soft_bf", "st_softmin"]
    results: dict[str, list[dict]] = {m: [] for m in modes}

    for seed in seeds:
        _, D_true, hop = make_hidden_stma_graph(n_vars, seed=100 + seed)
        y_mat = (D_true < 0.5).astype(np.float64)
        off_diag = ~np.eye(N, dtype=bool)
        # Split: train on 55% of off-diagonal pairs (preferring shorter hops + negative pairs),
        # test on remaining 45% unseen pairs, and specifically track unseen multi-hop (hop >= 2) reachability!
        rng = np.random.default_rng(500 + seed)
        rand_mat = rng.random((N, N))
        # Hold out 60% of multi-hop positive pairs (hop >= 2) to test true transitive generalization!
        multi_hop_pos = off_diag & (y_mat > 0.5) & (hop >= 2)
        other_pairs = off_diag & (~multi_hop_pos)
        mask_tr = (other_pairs & (rand_mat < 0.65)) | (multi_hop_pos & (rand_mat < 0.35))
        mask_te = off_diag & (~mask_tr)
        mask_mh_te = multi_hop_pos & mask_te

        # 1. MLP baseline
        mlp = PairMLPBaseline(N, hidden=64, seed=seed)
        te_acc, mh_acc = mlp.fit_and_eval(N, mask_tr, mask_te, mask_mh_te, y_mat, steps=400, lr=5e-3)
        results["mlp_baseline"].append({
            "seed": seed,
            "test_acc_soft": te_acc,
            "unseen_multihop_acc_soft": mh_acc,
            "test_acc_crystallized": te_acc,
            "unseen_multihop_acc_crystallized": mh_acc,
            "n_unseen_multihop": int(np.sum(mask_mh_te)),
        })

        # 2-4. STMA variants
        for mode in ["clamped_soft_fw", "linear_soft_bf", "st_softmin"]:
            learner = STMALearner(N, mode=mode, M=6.0, steps=6, tau=0.35, seed=seed)
            for step in range(250):
                # Mild annealing during last 100 steps
                tau_cur = 0.35 if step < 150 else max(0.08, 0.35 * (0.985 ** (step - 150)))
                learner.step_train(mask_tr, y_mat, lr=0.10, tau=tau_cur)
            results[mode].append({
                "seed": seed,
                "test_acc_soft": learner.evaluate(mask_te, y_mat, crystallize=False),
                "unseen_multihop_acc_soft": learner.evaluate(mask_mh_te, y_mat, crystallize=False),
                "test_acc_crystallized": learner.evaluate(mask_te, y_mat, crystallize=True),
                "unseen_multihop_acc_crystallized": learner.evaluate(mask_mh_te, y_mat, crystallize=True),
                "n_unseen_multihop": int(np.sum(mask_mh_te)),
            })

    summary = {}
    for m in modes:
        runs = results[m]
        summary[m] = {
            "test_acc_soft_mean": float(np.mean([r["test_acc_soft"] for r in runs])),
            "test_acc_soft_std": float(np.std([r["test_acc_soft"] for r in runs])),
            "unseen_multihop_soft_mean": float(np.mean([r["unseen_multihop_acc_soft"] for r in runs])),
            "test_acc_cryst_mean": float(np.mean([r["test_acc_crystallized"] for r in runs])),
            "test_acc_cryst_std": float(np.std([r["test_acc_crystallized"] for r in runs])),
            "unseen_multihop_cryst_mean": float(np.mean([r["unseen_multihop_acc_crystallized"] for r in runs])),
            "unseen_multihop_cryst_std": float(np.std([r["unseen_multihop_acc_crystallized"] for r in runs])),
        }
    return {"summary": summary, "runs": results}


def main():
    t0 = time.perf_counter()
    print("=== Exp-2: Soft-Tropical Drift, 2-SAT Completeness, and Crystallization ===")
    part_a = run_part_a()
    print("Part A1 (Geometric annealing failure on n=8 clique, tau0=0.2):",
          [(r["step"], round(r["min_diag"], 3)) for r in part_a["squaring_geometric_annealing"]])
    print("Part A2 (Unclamped FW vs Linear BF on 0-clique, tau=0.1):")
    for r in part_a["fw_vs_bf_clique_scaling"]:
        print(f"  n={r['n']:2d}: unclamped_FW={r['unclamped_fw_min']:8.3f} | linear_BF={r['linear_bf_min']:6.3f} | clamped_FW={r['clamped_fw_min']:.3f} | DAG_err={r['dag_chain_err']:.1e}")

    part_b = run_part_b()
    print(f"Part B (2-SAT Completeness, {part_b['n_instances']} random instances, {part_b['unsat_instances']} UNSAT):")
    print(f"  STMA  acc = {part_b['stma_accuracy']*100:.2f}% (missed UNSAT: {part_b['stma_missed_unsat']})")
    print(f"  HSTOL acc = {part_b['hstol_accuracy']*100:.2f}% (missed UNSAT: {part_b['hstol_missed_unsat']})")
    print(f"  Explicit CE-3 (oracle SAT={part_b['explicit_ce3_oracle_sat']}): STMA={part_b['explicit_ce3_stma_sat']}, HSTOL={part_b['explicit_ce3_hstol_sat']}")

    part_c = run_part_c(n_vars=8, seeds=[0, 1, 2])
    print("Part C (Endpoint-only 2-SAT Learning & tau->0 Crystallization, 3 seeds):")
    for m, s in part_c["summary"].items():
        print(
            f"  {m:16s} | soft_te={s['test_acc_soft_mean']:.4f} | cryst_te={s['test_acc_cryst_mean']:.4f}+/-{s['test_acc_cryst_std']:.4f} "
            f"| unseen_multihop_cryst={s['unseen_multihop_cryst_mean']:.4f}+/-{s['unseen_multihop_cryst_std']:.4f}"
        )

    elapsed = time.perf_counter() - t0
    out = {
        "meta": {
            "script": "exp2_tropical_drift_and_crystallization.py",
            "numpy_version": np.__version__,
            "total_elapsed_sec": elapsed,
        },
        "part_a": part_a,
        "part_b": part_b,
        "part_c": part_c,
    }
    out_path = Path(__file__).resolve().parent / "exp2_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
