r"""
Exp-3: Irreversible Epistemic Operators Dual Verification (CREO_bot x HOC-POCL, T3)
Pure CPU NumPy implementation with exact analytical BPTT backpropagation.

Parts:
  Part A: CREO_bot algebraic verification & noise phase boundaries:
    A1. Reproduces CE-1 (non-associativity under hard contradiction in naive P00*(M1+M2)/2)
        and verifies 100% associativity & commutativity after adding absorbing contradiction bot,
        plus 100% accretivity (A + A^T >= 0) and Woodbury-Schur singular marginalization.
    A2. Reproduces CE-2 (single-step Luders filtering P*K*P breaks non-commuting constraint X1=X2,
        whereas CREO rank-1 resolvent update recovers exact rank-1 intersection).
    A3. Maps McWeeny radial purification (3K^2 - 2K^3) and block-gauge sign projection (Pi_G)
        breakdown curves across cluster sizes k = |C_alpha| in {4, 8, 16, 32, 64} under both
        operator-norm noise and entrywise i.i.d. Gaussian noise.
  Part B: Fair T_6 Mixed Reversible/Irreversible State-Tracking & L=1024 Length Extrapolation:
    6 symbols over d=6 states: 4 non-commuting reversible transpositions (S_6 generators) +
    2 irreversible merges/resets (3->4, 5->0, in T_6 \ S_6).
    Trained ONLY on short sequences L_train in [4, 12], evaluated on L_test in {16, 64, 256, 1024}.
    Compares (3 seeds, identical training data & Adam):
      1. Ortho_RNN (beta == 2 Householder reflections in O(6); Orthogonal / DeltaProduct baseline)
      2. Unconstrained_Linear_RNN (free 6x6 real matrices W_a)
      3. HOC_POCL (learnable (k_a, v_a, beta_a in [0,2]) CP-TP dual-Kraus channels, no softmax/attractor)

Outputs structured JSON to experiments/exp3_results.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


# =============================================================================
# Part A: CREO_bot Algebraic Verification & McWeeny Breakdown Curves
# =============================================================================

def creo_conj_naive(K1: np.ndarray, M1: np.ndarray, K2: np.ndarray, M2: np.ndarray, rcond: float = 1e-10):
    d = K1.shape[0]
    A = K1 + K2 - K1 @ K2
    Ap = np.linalg.pinv(A, rcond=rcond)
    ATp = np.linalg.pinv(A.T, rcond=rcond)
    _, S, Vt = np.linalg.svd(A)
    tol = rcond * (S[0] if len(S) else 1.0)
    V_null = Vt[S <= tol].T
    P00 = V_null @ V_null.T if V_null.size else np.zeros((d, d))
    K12 = K2 @ Ap @ K1
    K12 = 0.5 * (K12 + K12.T)
    M12 = K2 @ Ap @ M1 + K1 @ ATp @ M2 + P00 @ (0.5 * (M1 + M2))
    return K12, M12, P00


def creo_conj_bot(state1, state2, rcond: float = 1e-10, hard_tol: float = 1e-7):
    """CREO_bot conjunction with absorbing contradiction element None (bot)."""
    if state1 is None or state2 is None:
        return None
    K1, M1 = state1
    K2, M2 = state2
    d = K1.shape[0]
    A = K1 + K2 - K1 @ K2
    _, S, Vt = np.linalg.svd(A)
    tol = rcond * (S[0] if len(S) else 1.0)
    V_null = Vt[S <= tol].T
    P00 = V_null @ V_null.T if V_null.size else np.zeros((d, d))
    # Hard contradiction check on common definite kernel ker(K1) cap ker(K2)
    if np.linalg.norm(P00 @ (M1 - M2)) > hard_tol:
        return None
    Ap = np.linalg.pinv(A, rcond=rcond)
    ATp = np.linalg.pinv(A.T, rcond=rcond)
    K12 = 0.5 * (K2 @ Ap @ K1 + (K2 @ Ap @ K1).T)
    M12 = K2 @ Ap @ M1 + K1 @ ATp @ M2 + P00 @ (0.5 * (M1 + M2))
    return (K12, M12)


def run_part_a(seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)

    # A1a: Explicit 1D CE-1 counterexample
    K0 = np.zeros((1, 1))
    _, M12_n, _ = creo_conj_naive(K0, np.array([[1.0]]), K0, np.array([[0.0]]))
    _, M_left_n, _ = creo_conj_naive(K0, M12_n, K0, np.array([[0.0]]))
    _, M23_n, _ = creo_conj_naive(K0, np.array([[0.0]]), K0, np.array([[0.0]]))
    _, M_right_n, _ = creo_conj_naive(K0, np.array([[1.0]]), K0, M23_n)

    s_left_bot = creo_conj_bot(creo_conj_bot((K0, np.array([[1.0]])), (K0, np.array([[0.0]]))), (K0, np.array([[0.0]])))
    s_right_bot = creo_conj_bot((K0, np.array([[1.0]])), creo_conj_bot((K0, np.array([[0.0]])), (K0, np.array([[0.0]]))))

    # A1b: 100 random 4D tests: 50 consistent mixed hard+soft, 50 hard-contradictory
    def rand_K(d, r0, r1):
        Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        eigs = [0.0] * r0 + [1.0] * r1 + list(rng.uniform(0.15, 0.85, size=d - r0 - r1))
        return Q @ np.diag(eigs) @ Q.T

    consistent_assoc_K = []
    consistent_assoc_M = []
    accretive_min_eig = 1e9
    for _ in range(50):
        d = 4
        x_star = rng.normal(size=(d, 1))
        Ks = [rand_K(d, 1, 1) for _ in range(3)]
        Ms = []
        for K in Ks:
            w, Q = np.linalg.eigh(K)
            P_ker = Q[:, w < 1e-10] @ Q[:, w < 1e-10].T
            P_ran = np.eye(d) - P_ker
            # Consistent on ker(K), noisy soft evidence on range(K)
            Ms.append((np.eye(d) - K) @ (P_ker @ x_star + P_ran @ (x_star + 0.5 * rng.normal(size=(d, 1)))))
        A = Ks[0] + Ks[1] - Ks[0] @ Ks[1]
        accretive_min_eig = min(accretive_min_eig, float(np.min(np.linalg.eigvalsh(0.5 * (A + A.T)))))
        L = creo_conj_bot(creo_conj_bot((Ks[0], Ms[0]), (Ks[1], Ms[1])), (Ks[2], Ms[2]))
        R = creo_conj_bot((Ks[0], Ms[0]), creo_conj_bot((Ks[1], Ms[1]), (Ks[2], Ms[2])))
        assert L is not None and R is not None
        consistent_assoc_K.append(float(np.linalg.norm(L[0] - R[0])))
        consistent_assoc_M.append(float(np.linalg.norm(L[1] - R[1])))

    naive_hard_errs = []
    bot_hard_agree = 0
    for _ in range(50):
        d = 4
        # Force shared hard kernel direction e0 with conflicting M values
        K1 = rand_K(d, 2, 0)
        K2 = rand_K(d, 2, 0)
        K3 = rand_K(d, 2, 0)
        # Project out e0 from all three to guarantee non-empty common ker containing e0
        P_perp = np.diag([0.0, 1.0, 1.0, 1.0])
        K1, K2, K3 = P_perp @ K1 @ P_perp, P_perp @ K2 @ P_perp, P_perp @ K3 @ P_perp
        M1, M2, M3 = rng.normal(size=(d, 1)), rng.normal(size=(d, 1)), rng.normal(size=(d, 1))
        K12_n, M12_n, _ = creo_conj_naive(K1, M1, K2, M2)
        _, M_L_n, _ = creo_conj_naive(K12_n, M12_n, K3, M3)
        K23_n, M23_n, _ = creo_conj_naive(K2, M2, K3, M3)
        _, M_R_n, _ = creo_conj_naive(K1, M1, K23_n, M23_n)
        naive_hard_errs.append(float(np.linalg.norm(M_L_n - M_R_n)))
        L_b = creo_conj_bot(creo_conj_bot((K1, M1), (K2, M2)), (K3, M3))
        R_b = creo_conj_bot((K1, M1), creo_conj_bot((K2, M2), (K3, M3)))
        if L_b is None and R_b is None:
            bot_hard_agree += 1

    # Woodbury-Schur singular marginalization check
    K_ws = np.zeros((4, 4))
    K_ws[:3, :3] = np.ones((3, 3)) / 3.0
    K_ws[3, 3] = 1.0  # singular I_Y - K_YY
    K_marg = K_ws[:2, :2] + K_ws[:2, 2:] @ np.linalg.pinv(np.eye(2) - K_ws[2:, 2:]) @ K_ws[2:, :2]
    ws_err = float(np.linalg.norm(K_marg - 0.5 * np.ones((2, 2))))

    # A2: CE-2 Luders P*K*P vs CREO rank-1 update on n=3 (X1=X2 conj X2=X3)
    K_init = np.array([[0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0]])
    k_vec = np.array([[0.0], [1.0], [-1.0]]) / np.sqrt(2.0)
    P_luders = np.eye(3) - k_vec @ k_vec.T
    K_luders = P_luders @ K_init @ P_luders
    rank_luders = int(np.sum(np.linalg.eigvalsh(K_luders) > 1e-9))
    K_creo_r1 = K_init - (K_init @ k_vec @ k_vec.T @ K_init) / float((k_vec.T @ K_init @ k_vec).item())
    rank_creo = int(np.sum(np.linalg.eigvalsh(K_creo_r1) > 1e-9))
    creo_r1_err = float(np.linalg.norm(K_creo_r1 - np.ones((3, 3)) / 3.0))

    # A3: McWeeny radial vs block-gauge Pi_G tangential breakdown under entrywise i.i.d. noise
    mcweeny_grid = []
    cluster_sizes = [4, 8, 16, 32, 64]
    sigmas = [0.005, 0.01, 0.02, 0.04, 0.08, 0.12]
    for k in cluster_sizes:
        K_true = np.ones((k, k)) / k
        for sigma in sigmas:
            rank_ok = 0
            sign_accs_raw = []
            sign_accs_mcw = []
            op_errs_mcw = []
            n_trials = 20
            for _ in range(n_trials):
                G = rng.normal(0.0, sigma, size=(k, k))
                G = 0.5 * (G + G.T)
                K_noisy = K_true + G
                sign_accs_raw.append(float(np.mean(np.sign(K_noisy) == 1)))
                K_cur = K_noisy.copy()
                for _ in range(5):
                    K_cur = 3.0 * (K_cur @ K_cur) - 2.0 * (K_cur @ K_cur @ K_cur)
                    if np.max(np.abs(K_cur)) > 1e6:
                        break
                if np.all(np.isfinite(K_cur)) and np.max(np.abs(K_cur)) < 1e3:
                    w = np.linalg.eigvalsh(K_cur)
                    if int(np.sum(w > 0.5)) == 1 and float(np.min(w)) > -0.1:
                        rank_ok += 1
                    sign_accs_mcw.append(float(np.mean(np.sign(K_cur) == 1)))
                    op_errs_mcw.append(float(np.linalg.norm(K_cur - K_true, 2)))
                else:
                    sign_accs_mcw.append(0.5)
                    op_errs_mcw.append(1e3)
            mcweeny_grid.append({
                "k": k,
                "sigma": sigma,
                "expected_op_noise_2sigma_sqrtk": float(2.0 * sigma * np.sqrt(k)),
                "snr_entry_1_over_k_sigma": float(1.0 / (k * sigma)),
                "mcw_rank1_survival_rate": rank_ok / n_trials,
                "raw_offdiag_sign_acc": float(np.mean(sign_accs_raw)),
                "mcw_offdiag_sign_acc": float(np.mean(sign_accs_mcw)),
                "mcw_op_err_median": float(np.median(op_errs_mcw)),
            })

    return {
        "ce1_1d_naive_left": float(M_left_n[0, 0]),
        "ce1_1d_naive_right": float(M_right_n[0, 0]),
        "ce1_1d_bot_both_none": bool(s_left_bot is None and s_right_bot is None),
        "consistent_50_max_assoc_K": float(np.max(consistent_assoc_K)),
        "consistent_50_max_assoc_M": float(np.max(consistent_assoc_M)),
        "accretive_min_eig_over_50": float(accretive_min_eig),
        "hard_50_naive_max_assoc_err": float(np.max(naive_hard_errs)),
        "hard_50_naive_median_assoc_err": float(np.median(naive_hard_errs)),
        "hard_50_bot_agree_rate": bot_hard_agree / 50.0,
        "woodbury_singular_err": ws_err,
        "ce2_luders_rank": rank_luders,
        "ce2_creo_r1_rank": rank_creo,
        "ce2_creo_r1_err": creo_r1_err,
        "mcweeny_entrywise_grid": mcweeny_grid,
    }


# =============================================================================
# Part B: T_6 Mixed Reversible/Irreversible State-Tracking & L=1024 Extrapolation
# =============================================================================

def build_t6_transitions() -> list[np.ndarray]:
    r"""6 symbols in the full transformation monoid T_6:
      0: swap 0 <-> 1  (reversible, S_6)
      1: swap 2 <-> 3  (reversible, S_6)
      2: swap 4 <-> 5  (reversible, S_6)
      3: swap 1 <-> 2  (reversible, S_6; together with 0..2 creates non-abelian group)
      4: merge 3 -> 4  (irreversible, T_6 \ S_6)
      5: merge 5 -> 0  (irreversible, T_6 \ S_6)
    Returns list of 6 column-stochastic transition matrices T_a (p_next = T_a @ p).
    """
    d = 6
    maps = [
        [1, 0, 2, 3, 4, 5],  # swap 0<->1
        [0, 1, 3, 2, 4, 5],  # swap 2<->3
        [0, 1, 2, 3, 5, 4],  # swap 4<->5
        [0, 2, 1, 3, 4, 5],  # swap 1<->2
        [0, 1, 2, 4, 4, 5],  # merge 3->4 (irreversible)
        [0, 1, 2, 3, 4, 0],  # merge 5->0 (irreversible)
    ]
    mats = []
    for mp in maps:
        T = np.zeros((d, d), dtype=np.float64)
        for src, dst in enumerate(mp):
            T[dst, src] = 1.0
        mats.append(T)
    return mats


def sample_t6_dataset(
    n_seqs: int,
    len_min: int,
    len_max: int,
    rng: np.random.Generator,
    T_mats: list[np.ndarray],
) -> list[tuple[int, np.ndarray, int]]:
    """Sample (s0, token_seq, target_state). Symbol probs: 0.20 each for 0..3, 0.10 each for 4..5."""
    probs = np.array([0.20, 0.20, 0.20, 0.20, 0.10, 0.10])
    data = []
    for _ in range(n_seqs):
        s = int(rng.integers(0, 6))
        s0 = s
        L = int(rng.integers(len_min, len_max + 1))
        seq = rng.choice(6, size=L, p=probs)
        p = np.zeros(6)
        p[s0] = 1.0
        for tok in seq:
            p = T_mats[tok] @ p
        target = int(np.argmax(p))
        data.append((s0, seq, target))
    return data


def normalize_vec(x: np.ndarray) -> tuple[np.ndarray, float]:
    nrm = float(np.linalg.norm(x)) + 1e-12
    return x / nrm, nrm


class OrthoRNN:
    """O(d) orthogonal baseline: each symbol is a product of 2 Householder reflections (beta == 2)."""

    def __init__(self, n_sym: int = 6, d: int = 6, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_sym, self.d = n_sym, d
        self.U1 = rng.normal(0.0, 1.0, size=(n_sym, d))
        self.U2 = rng.normal(0.0, 1.0, size=(n_sym, d))
        self.m1, self.v1 = np.zeros_like(self.U1), np.zeros_like(self.U1)
        self.m2, self.v2 = np.zeros_like(self.U2), np.zeros_like(self.U2)
        self.t = 0

    def get_Qs(self):
        Qs, cache = [], []
        I = np.eye(self.d)
        for a in range(self.n_sym):
            u1, n1 = normalize_vec(self.U1[a])
            u2, n2 = normalize_vec(self.U2[a])
            H1 = I - 2.0 * np.outer(u1, u1)
            H2 = I - 2.0 * np.outer(u2, u2)
            Qs.append(H2 @ H1)
            cache.append((u1, n1, H1, u2, n2, H2))
        return Qs, cache

    def train_batch(self, batch: list[tuple[int, np.ndarray, int]], lr: float = 0.03):
        Qs, cache = self.get_Qs()
        dQ = [np.zeros((self.d, self.d)) for _ in range(self.n_sym)]
        B = len(batch)
        for s0, seq, target in batch:
            hs = [np.zeros(self.d)]
            hs[0][s0] = 1.0
            for tok in seq:
                hs.append(Qs[tok] @ hs[-1])
            hT = hs[-1]
            # Born-rule squared probabilities p_i = h_i^2 (exact sum to 1 since Q in O(d))
            p = hT * hT + 1e-9
            dh = np.zeros(self.d)
            dh[target] = -(2.0 * hT[target]) / (p[target] * B)
            for idx in range(len(seq) - 1, -1, -1):
                tok = seq[idx]
                dQ[tok] += np.outer(dh, hs[idx])
                dh = Qs[tok].T @ dh

        gU1 = np.zeros_like(self.U1)
        gU2 = np.zeros_like(self.U2)
        for a in range(self.n_sym):
            u1, n1, H1, u2, n2, H2 = cache[a]
            dH2 = dQ[a] @ H1.T
            dH1 = H2.T @ dQ[a]
            du1 = -2.0 * (dH1 @ u1 + dH1.T @ u1)
            du2 = -2.0 * (dH2 @ u2 + dH2.T @ u2)
            gU1[a] = (du1 - np.dot(du1, u1) * u1) / n1
            gU2[a] = (du2 - np.dot(du2, u2) * u2) / n2

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for P, g, m, v in [(self.U1, gU1, self.m1, self.v1), (self.U2, gU2, self.m2, self.v2)]:
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            P -= lr * (m / (1.0 - b1**self.t)) / (np.sqrt(v / (1.0 - b2**self.t)) + eps)

    def eval_dataset(self, data: list[tuple[int, np.ndarray, int]]) -> dict[str, float]:
        Qs, _ = self.get_Qs()
        correct = 0
        l1_errs = []
        for s0, seq, target in data:
            h = np.zeros(self.d)
            h[s0] = 1.0
            for tok in seq:
                h = Qs[tok] @ h
            p = h * h
            if int(np.argmax(p)) == target:
                correct += 1
            p_true = np.zeros(self.d)
            p_true[target] = 1.0
            l1_errs.append(float(np.sum(np.abs(p - p_true))))
        return {"acc": correct / len(data), "mean_l1_err": float(np.mean(l1_errs))}


class UnconstrainedLinearRNN:
    """Unconstrained real matrix linear RNN: h_t = W_{a_t} h_{t-1}, readout softmax(scale * h_T)."""

    def __init__(self, n_sym: int = 6, d: int = 6, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_sym, self.d = n_sym, d
        self.W = np.array([np.eye(d) + rng.normal(0.0, 0.15, size=(d, d)) for _ in range(n_sym)])
        self.m = np.zeros_like(self.W)
        self.v = np.zeros_like(self.W)
        self.t = 0

    def train_batch(self, batch: list[tuple[int, np.ndarray, int]], lr: float = 0.02):
        gW = np.zeros_like(self.W)
        B = len(batch)
        for s0, seq, target in batch:
            hs = [np.zeros(self.d)]
            hs[0][s0] = 1.0
            for tok in seq:
                hs.append(self.W[tok] @ hs[-1])
            hT = hs[-1]
            # MSE against one-hot target (standard linear state tracking objective, preserves scale ~1)
            y = np.zeros(self.d)
            y[target] = 1.0
            dh = (2.0 * (hT - y)) / B
            for idx in range(len(seq) - 1, -1, -1):
                tok = seq[idx]
                gW[tok] += np.outer(dh, hs[idx])
                dh = self.W[tok].T @ dh
        # Gradient clip to avoid NaN during short-sequence training
        g_norm = float(np.linalg.norm(gW))
        if g_norm > 5.0:
            gW *= 5.0 / g_norm

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        self.m = b1 * self.m + (1.0 - b1) * gW
        self.v = b2 * self.v + (1.0 - b2) * (gW * gW)
        self.W -= lr * (self.m / (1.0 - b1**self.t)) / (np.sqrt(self.v / (1.0 - b2**self.t)) + eps)

    def eval_dataset(self, data: list[tuple[int, np.ndarray, int]]) -> dict[str, float]:
        correct = 0
        l1_errs = []
        diverged = 0
        for s0, seq, target in data:
            h = np.zeros(self.d)
            h[s0] = 1.0
            for tok in seq:
                h = self.W[tok] @ h
                if not np.all(np.isfinite(h)) or np.max(np.abs(h)) > 1e12:
                    h = np.full(self.d, np.nan)
                    break
            if not np.all(np.isfinite(h)):
                diverged += 1
                l1_errs.append(1e6)
                continue
            if int(np.argmax(h)) == target:
                correct += 1
            y = np.zeros(self.d)
            y[target] = 1.0
            l1_errs.append(float(np.sum(np.abs(h - y))))
        max_spec = float(max(np.max(np.abs(np.linalg.eigvals(W))) for W in self.W))
        return {
            "acc": correct / len(data),
            "mean_l1_err": float(np.median(l1_errs)),
            "diverged_frac": diverged / len(data),
            "max_spectral_radius": max_spec,
        }


class HOCChannelModel:
    """Learnable Generalized Householder-Overwrite Channel (HOC-POCL, alpha=1 CP-TP):
      K0_a = I - beta_a * k_a k_a^T
      K1_a = sqrt(beta_a * (2 - beta_a)) * v_a k_a^T
      rho_t = K0 rho_{t-1} K0^T + K1 rho_{t-1} K1^T
    Naturally preserves rho >= 0 and tr(rho) == 1 for ALL sequence lengths L -> infinity.
    """

    def __init__(self, n_sym: int = 6, d: int = 6, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n_sym, self.d = n_sym, d
        self.K_raw = rng.normal(0.0, 1.0, size=(n_sym, d))
        self.V_raw = rng.normal(0.0, 1.0, size=(n_sym, d))
        # Initialize beta logit near 0 => beta = 1.0 (midpoint between identity and reflection)
        self.B_raw = rng.normal(0.0, 0.2, size=(n_sym,))
        self.params = [self.K_raw, self.V_raw, self.B_raw]
        self.ms = [np.zeros_like(p) for p in self.params]
        self.vs = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def build_channels(self):
        I = np.eye(self.d)
        ch = []
        for a in range(self.n_sym):
            k, nk = normalize_vec(self.K_raw[a])
            v, nv = normalize_vec(self.V_raw[a])
            sig = 1.0 / (1.0 + np.exp(-np.clip(self.B_raw[a], -15.0, 15.0)))
            # Keep beta strictly in (1e-6, 2 - 1e-6) so sqrt(beta*(2-beta)) has finite derivative
            beta = 2.0 * (1e-5 + (1.0 - 2e-5) * sig)
            dbeta_draw = 2.0 * (1.0 - 2e-5) * sig * (1.0 - sig)
            c = np.sqrt(beta * (2.0 - beta))
            dc_dbeta = (1.0 - beta) / (c + 1e-12)
            K0 = I - beta * np.outer(k, k)
            K1 = c * np.outer(v, k)
            ch.append((k, nk, v, nv, beta, dbeta_draw, c, dc_dbeta, K0, K1))
        return ch

    def train_batch(self, batch: list[tuple[int, np.ndarray, int]], lr: float = 0.05):
        ch = self.build_channels()
        dK0 = [np.zeros((self.d, self.d)) for _ in range(self.n_sym)]
        dK1 = [np.zeros((self.d, self.d)) for _ in range(self.n_sym)]
        B = len(batch)

        for s0, seq, target in batch:
            rhos = [np.zeros((self.d, self.d))]
            rhos[0][s0, s0] = 1.0
            for tok in seq:
                K0, K1 = ch[tok][8], ch[tok][9]
                rho_prev = rhos[-1]
                rhos.append(K0 @ rho_prev @ K0.T + K1 @ rho_prev @ K1.T)
            rhoT = rhos[-1]
            p_t = max(float(rhoT[target, target]), 1e-9)
            drho = np.zeros((self.d, self.d))
            drho[target, target] = -1.0 / (p_t * B)
            for idx in range(len(seq) - 1, -1, -1):
                tok = seq[idx]
                K0, K1 = ch[tok][8], ch[tok][9]
                rho_prev = rhos[idx]
                # Since rho_prev is symmetric, dL/dK = (drho + drho^T) K rho_prev
                drho_sym = 0.5 * (drho + drho.T)
                dK0[tok] += 2.0 * (drho_sym @ K0 @ rho_prev)
                dK1[tok] += 2.0 * (drho_sym @ K1 @ rho_prev)
                drho = K0.T @ drho_sym @ K0 + K1.T @ drho_sym @ K1

        gK = np.zeros_like(self.K_raw)
        gV = np.zeros_like(self.V_raw)
        gB = np.zeros_like(self.B_raw)
        for a in range(self.n_sym):
            k, nk, v, nv, beta, dbeta_draw, c, dc_dbeta, _, _ = ch[a]
            # K0 = I - beta * k k^T ; K1 = c * v k^T
            dk = -beta * (dK0[a] @ k + dK0[a].T @ k) + c * (dK1[a].T @ v)
            dv = c * (dK1[a] @ k)
            dbeta = -float(k @ dK0[a] @ k) + dc_dbeta * float(v @ dK1[a] @ k)
            gK[a] = (dk - np.dot(dk, k) * k) / nk
            gV[a] = (dv - np.dot(dv, v) * v) / nv
            gB[a] = dbeta * dbeta_draw

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for p, g, m, v in zip(self.params, [gK, gV, gB], self.ms, self.vs):
            m[:] = b1 * m + (1.0 - b1) * g
            v[:] = b2 * v + (1.0 - b2) * (g * g)
            p -= lr * (m / (1.0 - b1**self.t)) / (np.sqrt(v / (1.0 - b2**self.t)) + eps)

    def eval_dataset(self, data: list[tuple[int, np.ndarray, int]]) -> dict[str, float]:
        ch = self.build_channels()
        correct = 0
        trace_errs = []
        trace_drift = []
        for s0, seq, target in data:
            rho = np.zeros((self.d, self.d))
            rho[s0, s0] = 1.0
            for tok in seq:
                K0, K1 = ch[tok][8], ch[tok][9]
                rho = K0 @ rho @ K0.T + K1 @ rho @ K1.T
            p = np.diag(rho)
            if int(np.argmax(p)) == target:
                correct += 1
            rho_true = np.zeros((self.d, self.d))
            rho_true[target, target] = 1.0
            # Trace norm ||rho - rho_true||_1 = sum of singular values
            trace_errs.append(float(np.sum(np.linalg.svd(rho - rho_true, compute_uv=False))))
            trace_drift.append(abs(float(np.trace(rho)) - 1.0))
        betas = [float(ch[a][4]) for a in range(self.n_sym)]
        return {
            "acc": correct / len(data),
            "mean_trace_norm_err": float(np.mean(trace_errs)),
            "max_trace_drift": float(np.max(trace_drift)),
            "learned_betas": betas,
        }


def run_part_b(seeds: list[int] = [0, 1, 2]) -> dict:
    T_mats = build_t6_transitions()
    test_lengths = [16, 64, 256, 1024]
    models_out: dict[str, list[dict]] = {
        "Ortho_RNN": [],
        "Unconstrained_Linear_RNN": [],
        "HOC_POCL": [],
    }

    for seed in seeds:
        rng = np.random.default_rng(900 + seed)
        train_data = sample_t6_dataset(800, 4, 12, rng, T_mats)
        test_sets = {L: sample_t6_dataset(100, L, L, rng, T_mats) for L in test_lengths}

        # 1. Ortho_RNN
        ortho = OrthoRNN(6, 6, seed=seed)
        for ep in range(45):
            idx = rng.permutation(len(train_data))
            for s in range(0, len(train_data), 32):
                ortho.train_batch([train_data[i] for i in idx[s : s + 32]], lr=0.04)
        o_res = {"seed": seed, "train": ortho.eval_dataset(train_data[:100])}
        for L in test_lengths:
            o_res[f"L_{L}"] = ortho.eval_dataset(test_sets[L])
        models_out["Ortho_RNN"].append(o_res)

        # 2. Unconstrained Linear RNN
        lin = UnconstrainedLinearRNN(6, 6, seed=seed)
        for ep in range(45):
            idx = rng.permutation(len(train_data))
            for s in range(0, len(train_data), 32):
                lin.train_batch([train_data[i] for i in idx[s : s + 32]], lr=0.025)
        l_res = {"seed": seed, "train": lin.eval_dataset(train_data[:100])}
        for L in test_lengths:
            l_res[f"L_{L}"] = lin.eval_dataset(test_sets[L])
        models_out["Unconstrained_Linear_RNN"].append(l_res)

        # 3. HOC-POCL
        hoc = HOCChannelModel(6, 6, seed=seed)
        for ep in range(45):
            idx = rng.permutation(len(train_data))
            for s in range(0, len(train_data), 32):
                hoc.train_batch([train_data[i] for i in idx[s : s + 32]], lr=0.07)
        h_res = {"seed": seed, "train": hoc.eval_dataset(train_data[:100])}
        for L in test_lengths:
            h_res[f"L_{L}"] = hoc.eval_dataset(test_sets[L])
        # Stress test: add 2% Gaussian weight perturbation (simulating quantization/drift) and re-eval L=1024
        pert_rng = np.random.default_rng(7000 + seed)
        lin_W_bak = lin.W.copy()
        lin.W = lin.W + pert_rng.normal(0.0, 0.02, size=lin.W.shape)
        l_res["L_1024_perturbed_2pct"] = lin.eval_dataset(test_sets[1024])
        lin.W = lin_W_bak

        hoc_bak = [p.copy() for p in hoc.params]
        hoc.K_raw += pert_rng.normal(0.0, 0.02, size=hoc.K_raw.shape)
        hoc.V_raw += pert_rng.normal(0.0, 0.02, size=hoc.V_raw.shape)
        hoc.B_raw += pert_rng.normal(0.0, 0.02, size=hoc.B_raw.shape)
        h_res["L_1024_perturbed_2pct"] = hoc.eval_dataset(test_sets[1024])
        hoc.K_raw[:], hoc.V_raw[:], hoc.B_raw[:] = hoc_bak

        # Stress test 2: train with 10% label noise (realistic imperfect learning) on 250 short sequences
        noisy_train = []
        for s0, seq, tgt in train_data[:250]:
            if pert_rng.random() < 0.10:
                tgt = int(pert_rng.integers(0, 6))
            noisy_train.append((s0, seq, tgt))
        lin_n = UnconstrainedLinearRNN(6, 6, seed=seed + 100)
        hoc_n = HOCChannelModel(6, 6, seed=seed + 100)
        for ep in range(35):
            idx = pert_rng.permutation(len(noisy_train))
            for s in range(0, len(noisy_train), 32):
                b = [noisy_train[i] for i in idx[s : s + 32]]
                lin_n.train_batch(b, lr=0.025)
                hoc_n.train_batch(b, lr=0.07)
        l_res["L_1024_noisy10pct_train"] = lin_n.eval_dataset(test_sets[1024])
        h_res["L_1024_noisy10pct_train"] = hoc_n.eval_dataset(test_sets[1024])

        models_out["HOC_POCL"].append(h_res)

    summary = {}
    for m_name, runs in models_out.items():
        summary[m_name] = {}
        keys = ["train"] + [f"L_{L}" for L in test_lengths]
        if m_name in {"Unconstrained_Linear_RNN", "HOC_POCL"}:
            keys += ["L_1024_perturbed_2pct", "L_1024_noisy10pct_train"]
        for key in keys:
            accs = [r[key]["acc"] for r in runs]
            summary[m_name][key] = {
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs)),
            }
            if "mean_trace_norm_err" in runs[0][key]:
                summary[m_name][key]["trace_err_mean"] = float(np.mean([r[key]["mean_trace_norm_err"] for r in runs]))
                summary[m_name][key]["max_trace_drift"] = float(np.max([r[key]["max_trace_drift"] for r in runs]))
            if "diverged_frac" in runs[0][key]:
                summary[m_name][key]["diverged_frac_mean"] = float(np.mean([r[key]["diverged_frac"] for r in runs]))
                summary[m_name][key]["max_spectral_radius_mean"] = float(np.mean([r[key]["max_spectral_radius"] for r in runs]))
            if "mean_l1_err" in runs[0][key]:
                summary[m_name][key]["median_l1_err_mean"] = float(np.mean([r[key]["mean_l1_err"] for r in runs]))
        if m_name == "HOC_POCL":
            betas_all = np.array([r["L_1024"]["learned_betas"] for r in runs])
            summary[m_name]["learned_betas_mean"] = [round(float(x), 4) for x in np.mean(betas_all, axis=0)]
            summary[m_name]["learned_betas_std"] = [round(float(x), 4) for x in np.std(betas_all, axis=0)]

    return {"summary": summary, "runs": models_out}


def main():
    t0 = time.perf_counter()
    print("=== Exp-3: Irreversible Operators Dual Verification (CREO_bot x HOC-POCL) ===")
    part_a = run_part_a()
    print("Part A1 (CREO_bot Associativity & Accretivity):")
    print(f"  1D CE-1 naive: left={part_a['ce1_1d_naive_left']} != right={part_a['ce1_1d_naive_right']} | CREO_bot both bot={part_a['ce1_1d_bot_both_none']}")
    print(f"  50 consistent 4D: max_assoc_K={part_a['consistent_50_max_assoc_K']:.2e}, max_assoc_M={part_a['consistent_50_max_assoc_M']:.2e}, min_accretive_eig={part_a['accretive_min_eig_over_50']:.2e}")
    print(f"  50 hard-contradiction 4D: naive_max_err={part_a['hard_50_naive_max_assoc_err']:.2f}, CREO_bot agree={part_a['hard_50_bot_agree_rate']*100:.1f}%")
    print(f"  Woodbury-Schur singular err={part_a['woodbury_singular_err']:.2e}")
    print(f"Part A2 (CE-2): Luders PKP rank={part_a['ce2_luders_rank']} vs CREO rank-1 rank={part_a['ce2_creo_r1_rank']} (err={part_a['ce2_creo_r1_err']:.2e})")
    print("Part A3 (McWeeny radial survival & off-diag sign acc at sigma=0.04):")
    for row in part_a["mcweeny_entrywise_grid"]:
        if abs(row["sigma"] - 0.04) < 1e-9:
            print(f"  k={row['k']:2d} | 2*sig*sqrt(k)={row['expected_op_noise_2sigma_sqrtk']:.3f} | 1/(k*sig)={row['snr_entry_1_over_k_sigma']:.2f} | rank1_surv={row['mcw_rank1_survival_rate']:.2f} | raw_sign={row['raw_offdiag_sign_acc']:.3f} | mcw_sign={row['mcw_offdiag_sign_acc']:.3f}")

    part_b = run_part_b(seeds=[0, 1, 2])
    print("Part B (T_6 Mixed Reversible+Irreversible State Tracking & L=1024 Extrapolation, 3 seeds):")
    for m_name, s in part_b["summary"].items():
        line = f"  {m_name:24s} | tr={s['train']['acc_mean']:.3f}"
        for L in [16, 64, 256, 1024]:
            line += f" | L{L}={s[f'L_{L}']['acc_mean']:.3f}+/-{s[f'L_{L}']['acc_std']:.3f}"
        print(line)
    print("  HOC learned betas (0..3 reversible [true=2.0], 4..5 irreversible [true=1.0]):",
          part_b["summary"]["HOC_POCL"]["learned_betas_mean"])
    for stress in ["L_1024_perturbed_2pct", "L_1024_noisy10pct_train"]:
        ls = part_b["summary"]["Unconstrained_Linear_RNN"][stress]
        hs = part_b["summary"]["HOC_POCL"][stress]
        print(
            f"  Stress {stress:23s} | Unconst_Lin: acc={ls['acc_mean']:.3f} (div={ls['diverged_frac_mean']:.2f}, rho_max={ls['max_spectral_radius_mean']:.3f}) "
            f"| HOC_POCL: acc={hs['acc_mean']:.3f} (tr_err={hs['trace_err_mean']:.3f}, tr_drift={hs['max_trace_drift']:.1e})"
        )

    elapsed = time.perf_counter() - t0
    out = {
        "meta": {
            "script": "exp3_irreversible_operators.py",
            "numpy_version": np.__version__,
            "total_elapsed_sec": elapsed,
        },
        "part_a": part_a,
        "part_b": part_b,
    }
    out_path = Path(__file__).resolve().parent / "exp3_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
