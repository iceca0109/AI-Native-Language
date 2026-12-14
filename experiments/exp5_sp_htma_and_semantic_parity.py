"""Exp-5: Sp-HTMA Counterexample Verification, Dense Multi-Path Horn Stress Test,
and Strict Same-Semantics Learning Comparison (T-R2-2, Critique §4.1, §4.2, Directions A/B).

Runs on RTX 4050 GPU (PyTorch 2.12+cu126).
  Part A1: Exact PyTorch autograd verification of CE-R2-1, CE-R2-2, CE-R2-3a, CE-R2-3b.
  Part A2: Dense Horn-SAT + Negative 3-OR (strictly beyond STMA Maj) with dense 0-clique,
           decoy rules, and 10% label noise (n=24): Sp-HTMA (annealed) vs ST-Softmin HTMA vs
           Log-Mean-Exp HTMA vs Linear Soft-BF vs Clamped Soft-FW (2-SAT pairwise ceiling).
  Part B:  Strict Same-Semantics Benchmark (Critique §4.1): 100% identical (x, y) multi-hop Horn-SAT
           + Rule-as-Data meta-rule activation task across Sp-HTMA, Probabilistic Circuit (Noisy-OR),
           VSA/HRR Bipolar Binding, Standard MLP, and 2-Layer Transformer (matched params, 3 seeds).
"""

import json
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# Differentiable Sparsemax-Tropical Operators (Exact Tsallis-2 Fenchel-Young)
# =============================================================================

def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Exact differentiable sparsemax projection onto the probability simplex."""
    z_sorted, _ = torch.sort(z, dim=dim, descending=True)
    k = torch.arange(1, z.size(dim) + 1, device=z.device, dtype=z.dtype)
    shape = [1] * z.dim()
    shape[dim] = -1
    k = k.view(shape)
    cumsum = torch.cumsum(z_sorted, dim=dim)
    cond = (1.0 + k * z_sorted) > cumsum
    k_z = cond.sum(dim=dim, keepdim=True).clamp(min=1)
    tau_z = (torch.gather(cumsum, dim, k_z - 1) - 1.0) / k_z.to(z.dtype)
    return torch.clamp(z - tau_z, min=0.0)


def sp_min(c: torch.Tensor, tau: float, dim: int = -1) -> torch.Tensor:
    """Shifted Tsallis-2 Sparsemax-Tropical min: min_p <p, c> + (tau/2)(||p||^2 - 1)."""
    if tau <= 1e-9:
        return c.min(dim=dim).values
    p = sparsemax(-c / tau, dim=dim)
    return (p * c).sum(dim=dim) + 0.5 * tau * ((p * p).sum(dim=dim) - 1.0)


def sp_max(c: torch.Tensor, tau: float, dim: int = -1) -> torch.Tensor:
    """Dual Sparsemax-Tropical max: -sp_min(-c, tau)."""
    return -sp_min(-c, tau, dim=dim)


def softmin_val(c: torch.Tensor, tau: float, dim: int = -1) -> torch.Tensor:
    if tau <= 1e-9:
        return c.min(dim=dim).values
    return -tau * torch.logsumexp(-c / tau, dim=dim)


def softmax_val(c: torch.Tensor, tau: float, dim: int = -1) -> torch.Tensor:
    if tau <= 1e-9:
        return c.max(dim=dim).values
    return tau * torch.logsumexp(c / tau, dim=dim)


def lme_min(c: torch.Tensor, tau: float, dim: int = -1) -> torch.Tensor:
    if tau <= 1e-9:
        return c.min(dim=dim).values
    return -tau * (torch.logsumexp(-c / tau, dim=dim) - math.log(c.size(dim)))


def lme_max(c: torch.Tensor, tau: float, dim: int = -1) -> torch.Tensor:
    if tau <= 1e-9:
        return c.max(dim=dim).values
    return tau * (torch.logsumexp(c / tau, dim=dim) - math.log(c.size(dim)))


class STMinFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, tau):
        ctx.save_for_backward(c)
        ctx.tau = tau
        return c.min(dim=-1).values

    @staticmethod
    def backward(ctx, grad_out):
        (c,) = ctx.saved_tensors
        p = F.softmax(-c / ctx.tau, dim=-1)
        return grad_out.unsqueeze(-1) * p, None


class STMaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, tau):
        ctx.save_for_backward(c)
        ctx.tau = tau
        return c.max(dim=-1).values

    @staticmethod
    def backward(ctx, grad_out):
        (c,) = ctx.saved_tensors
        p = F.softmax(c / ctx.tau, dim=-1)
        return grad_out.unsqueeze(-1) * p, None


class STSoftmin2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, tau):
        ctx.save_for_backward(a, b)
        ctx.tau = tau
        return torch.minimum(a, b)

    @staticmethod
    def backward(ctx, grad_out):
        a, b = ctx.saved_tensors
        m = torch.minimum(a, b)
        ea = torch.exp(-(a - m) / ctx.tau)
        eb = torch.exp(-(b - m) / ctx.tau)
        return grad_out * (ea / (ea + eb)), grad_out * (eb / (ea + eb)), None


# =============================================================================
# Part A1: Exact Counterexample Verification (CE-R2-1, CE-R2-2, CE-R2-3a/b)
# =============================================================================

def verify_counterexamples():
    ce = {}
    # CE-R2-1: ST-Softmin FW on k-zero-clique -> (3/2)^k - 5/4
    ce1 = {}
    for k in [3, 4, 8, 12, 16]:
        D0 = torch.zeros((k, k), dtype=torch.float64, requires_grad=True)
        D = D0
        idx = torch.arange(k)
        for r in range(k):
            mask = (idx[:, None] != idx[None, :]) & (idx[:, None] != r) & (idx[None, :] != r)
            upd = STSoftmin2.apply(D, D[:, r:r+1] + D[r:r+1, :], 1e-6)
            D = torch.where(mask, upd, D)
        D[0, 1].backward()
        g = D0.grad.clone()
        g.fill_diagonal_(0.0)
        emp = float(g.sum().item())
        pred = float(1.5 ** k - 1.25)
        ce1[f"k={k}"] = {"autograd": emp, "closed_form": pred, "abs_err": abs(emp - pred)}
    ce["CE_R2_1_ST_FW"] = ce1

    # CE-R2-2: Log-Mean-Exp +tau*ln(R+1) vs Sparsemax-Tropical 0.0000
    ce2 = {}
    for R in [10, 100, 1000]:
        c = torch.cat([torch.zeros(1, dtype=torch.float64), torch.full((R,), 10.0, dtype=torch.float64)])
        c_sp = c.clone().requires_grad_(True)
        v_sp = sp_min(c_sp, 0.5, dim=0)
        v_sp.backward()
        v_lme = float(lme_min(c, 0.5, dim=0).item())
        ce2[f"R={R}"] = {
            "LME_val": v_lme,
            "LME_pred": float(0.5 * math.log(R + 1)),
            "SpTrop_val": float(v_sp.item()),
            "SpTrop_opt_grad": float(c_sp.grad[0].item()),
        }
    ce["CE_R2_2_LME_vs_SpTrop"] = ce2

    # CE-R2-3a: Sparsemax-Tropical non-associativity at tau=1
    a = sp_min(torch.tensor([sp_min(torch.tensor([0.0, 0.0], dtype=torch.float64), 1.0), 0.5], dtype=torch.float64), 1.0).item()
    b = sp_min(torch.tensor([0.0, sp_min(torch.tensor([0.0, 0.5], dtype=torch.float64), 1.0)], dtype=torch.float64), 1.0).item()
    s = sp_min(torch.tensor([0.0, 0.0, 0.5], dtype=torch.float64), 1.0).item()
    ce["CE_R2_3a_non_assoc"] = {
        "left": a, "left_exact": -17.0 / 64.0,
        "right": b, "right_exact": -289.0 / 1024.0,
        "simultaneous": s, "sim_exact": -0.25,
    }

    # CE-R2-3b: Additive Horn body 2^L explosion on diamond Horn chain vs Idempotent Sp-HTMA <= 1.0
    ce3b = {}
    for L in [4, 8, 12]:
        # Diamond chain: x_{t+1,0} = (x_{t,0} AND x_{t,1}), x_{t+1,1} = (x_{t,0} AND x_{t,1})
        x0_add = torch.tensor([0.01, 0.01], dtype=torch.float64, requires_grad=True)
        x = x0_add
        for _ in range(L):
            x = torch.stack([x[0] + x[1], x[0] + x[1]])
        x[0].backward()
        grad_add = float(x0_add.grad.sum().item())

        x0_sp = torch.tensor([0.01, 0.01], dtype=torch.float64, requires_grad=True)
        y = x0_sp
        for _ in range(L):
            m = sp_max(y, 0.1, dim=0)
            y = torch.stack([m, m])
        y[0].backward()
        grad_sp = float(x0_sp.grad.sum().item())
        ce3b[f"L={L}"] = {"additive_body_grad_sum": grad_add, "exact_2^L": float(2 ** L), "sp_htma_grad_sum": grad_sp}
    ce["CE_R2_3b_diamond_horn"] = ce3b
    print("[Part A1] Verified CE-R2-1 (max err=%.2e), CE-R2-2 (R=1000 LME=+%.4f vs Sp=+%.4f), "
          "CE-R2-3b (L=12 Add=%.1f vs Sp=%.4f)" % (
              max(v["abs_err"] for v in ce1.values()),
              ce2["R=1000"]["LME_val"], ce2["R=1000"]["SpTrop_val"],
              ce3b["L=12"]["additive_body_grad_sum"], ce3b["L=12"]["sp_htma_grad_sum"],
          ))
    return ce


# =============================================================================
# Part A2 & Part B: Horn-SAT + Negative 3-OR + Rule-as-Data Benchmark (n=24)
# =============================================================================

def generate_horn_world(n_vars: int = 24, n_meta: int = 8, seed: int = 0):
    """Build a structured Horn-SAT + Negative 3-OR + Rule-as-Data world (strictly beyond Maj).
    Nodes 0..n_vars-1: propositional facts (nodes 0..5 form a dense 6-node equivalence clique!).
    Nodes n_vars..n_vars+n_meta-1: meta-rule activation switches (Rule-as-Data!).
    Includes:
      - Dense 6-node equivalence clique among {0..5} (2-SAT cyclic stress)
      - 2-body Horn rules: (A AND B -> C) [violates Maj!]
      - 3-body negative 3-OR / contradiction rules: (A AND B AND C -> bot_node) [violates Maj!]
      - Meta-rules: (fact_i AND fact_j -> activate meta_rule_r) -> (meta_rule_r AND fact_k -> target_fact)
    """
    rng = np.random.default_rng(seed)
    N = n_vars + n_meta  # last fact node (n_vars - 1) serves as contradiction/alarm atom bot
    rules = []  # list of (body_list, head_idx)
    # 1. Dense equivalence clique on nodes 0..5 (bi-directional implications)
    for i in range(6):
        for j in range(6):
            if i != j:
                rules.append(([i], j))
    # 2. Layer-1 Horn 2-body rules: combine clique/base facts -> mid facts 6..13
    for h in range(6, 14):
        a = int(rng.integers(0, 6))
        b = int(rng.integers(6, 10)) if h >= 10 else int(rng.integers(0, 6))
        while b == a:
            b = (b + 1) % 6
        rules.append(([a, b], h))
        # Add a second alternative path so multi-path reasoning is required
        a2 = int(rng.integers(0, 6))
        b2 = (a2 + 2) % 6
        rules.append(([a2, b2], h))
    # 3. Rule-as-Data meta-rules: facts -> activate meta switches (n_vars .. n_vars+n_meta-1)
    for m in range(n_meta):
        f1 = 6 + (m % 8)
        f2 = 6 + ((m + 3) % 8)
        rules.append(([f1, f2], n_vars + m))
    # 4. Layer-2 Horn rules gated by meta-rule activation -> target facts 14..22
    for idx, h in enumerate(range(14, n_vars - 1)):
        m_node = n_vars + (idx % n_meta)
        f_aux = 6 + ((idx * 2 + 1) % 8)
        rules.append(([m_node, f_aux], h))
        # Direct 2-body Horn route
        rules.append(([6 + (idx % 4), 10 + (idx % 4)], h))
    # 5. Negative 3-OR (3-body Horn -> bot = n_vars - 1)
    bot = n_vars - 1
    rules.append(([14, 15, 16], bot))
    rules.append(([17, 18, 19], bot))
    rules.append(([20, 21, 22], bot))
    return N, rules


def exact_horn_closure(x_init: np.ndarray, rules, n_steps: int = 8) -> np.ndarray:
    """Exact Boolean Horn forward-chaining oracle (0=False, 1=True)."""
    s = x_init.copy().astype(np.int8)
    for _ in range(n_steps):
        changed = False
        for body, head in rules:
            if len(body) == 1:
                trig = s[:, body[0]]
            elif len(body) == 2:
                trig = s[:, body[0]] & s[:, body[1]]
            else:
                trig = s[:, body[0]] & s[:, body[1]] & s[:, body[2]]
            new_h = s[:, head] | trig
            if not np.array_equal(new_h, s[:, head]):
                s[:, head] = new_h
                changed = True
        if not changed:
            break
    return s.astype(np.float32)


def sample_horn_dataset(N, rules, n_samples, seed, p_active=0.35, noise_rate=0.0):
    rng = np.random.default_rng(seed)
    # Activate random subset of base facts (0..13) and some meta switches
    X = np.zeros((n_samples, N), dtype=np.float32)
    X[:, :14] = (rng.random((n_samples, 14)) < p_active).astype(np.float32)
    X[:, 24:] = (rng.random((n_samples, N - 24)) < (p_active * 0.5)).astype(np.float32)
    Y_clean = exact_horn_closure(X, rules, n_steps=8)
    # Target nodes are multi-hop derived nodes 14..23 (10 nodes including 3-OR bot node 23!)
    Y_targets = Y_clean[:, 14:24].copy()
    if noise_rate > 0:
        flip = rng.random(Y_targets.shape) < noise_rate
        Y_targets = np.where(flip, 1.0 - Y_targets, Y_targets)
    return (
        torch.tensor(X, dtype=torch.float32, device=DEVICE),
        torch.tensor(Y_targets, dtype=torch.float32, device=DEVICE),
        torch.tensor(Y_clean[:, 14:24], dtype=torch.float32, device=DEVICE),
    )


class HTMAModule(nn.Module):
    """Unified Bipartite Horn-Tropical module supporting 4 relaxation modes:
       - 'sp_htma': Sparsemax-Tropical (idempotent max^sp body, min^sp head, annealed tau)
       - 'st_softmin': Straight-Through Softmax/Softmin Min-Max
       - 'lme_htma': Log-Mean-Exp Min-Max
       - 'soft_bf': Standard Softmax/Softmin Bellman-Ford
    """
    def __init__(self, N: int, R: int, depth: int = 5, mode: str = "sp_htma", M: float = 4.0):
        super().__init__()
        self.N = N
        self.R = R
        self.depth = depth
        self.mode = mode
        self.M = M
        # Rule body exemption A_bar in [0, M] (0=required, M=exempt)
        # Rule head cost W in [0, M] (0=fires to node i, M=disconnected)
        # Rule activation bias c_r in [0, M]
        self.A_raw = nn.Parameter(torch.randn(R, N) * 0.5 + 1.0)
        self.W_raw = nn.Parameter(torch.randn(N, R) * 0.5 + 1.0)
        self.c_raw = nn.Parameter(torch.randn(R) * 0.3)

    def forward(self, x_bin: torch.Tensor, tau: float):
        # Convert binary input facts (1=True -> cost 0, 0=False/Unknown -> cost M)
        M = self.M
        s = (1.0 - x_bin) * M  # (B, N)
        A_bar = torch.sigmoid(self.A_raw) * M  # (R, N)
        W = torch.sigmoid(self.W_raw) * M      # (N, R)
        c_r = torch.sigmoid(self.c_raw) * (0.5 * M)  # (R,)

        for _ in range(self.depth):
            # Body: b_r = max_u (s_u - A_bar_{ru})_+  combined with c_r
            diff = F.relu(s.unsqueeze(1) - A_bar.unsqueeze(0))  # (B, R, N)
            body_cand = torch.cat([c_r.view(1, self.R, 1).expand(s.size(0), -1, -1), diff], dim=-1)
            if self.mode == "sp_htma":
                b = sp_max(body_cand, tau, dim=-1)
            elif self.mode == "st_softmin":
                b = STMaxFn.apply(body_cand, max(tau, 1e-4)) if tau > 1e-9 else body_cand.max(dim=-1).values
            elif self.mode == "lme_htma":
                b = lme_max(body_cand, tau, dim=-1)
            elif self.mode == "soft_bf":
                b = softmax_val(body_cand, tau, dim=-1)
            else:
                raise ValueError(self.mode)
            b = b.clamp(0.0, M)

            # Head: s_i' = min(s_i, {W_{ir} + b_r})
            head_rules = W.unsqueeze(0) + b.unsqueeze(1)  # (B, N, R)
            head_cand = torch.cat([s.unsqueeze(-1), head_rules], dim=-1)  # (B, N, R+1)
            if self.mode == "sp_htma":
                s_new = sp_min(head_cand, tau, dim=-1)
            elif self.mode == "st_softmin":
                s_new = STMinFn.apply(head_cand, max(tau, 1e-4)) if tau > 1e-9 else head_cand.min(dim=-1).values
            elif self.mode == "lme_htma":
                s_new = lme_min(head_cand, tau, dim=-1)
            elif self.mode == "soft_bf":
                s_new = softmin_val(head_cand, tau, dim=-1)
            s = s_new.clamp(0.0, M)

        # Target nodes 14..23: cost 0 -> prob 1, cost M -> prob 0
        out_cost = s[:, 14:24]
        logits = (0.5 * M - out_cost) * 3.0
        return logits, out_cost


class ClampedSoftFW2SAT(nn.Module):
    """Pairwise 2-SAT Clamped Soft-FW (Pairwise STMA) — demonstrates Maj ceiling on Horn/3-OR."""
    def __init__(self, N: int, M: float = 4.0):
        super().__init__()
        self.N = N
        self.M = M
        self.D_raw = nn.Parameter(torch.randn(N, N) * 0.5 + 1.0)

    def forward(self, x_bin: torch.Tensor, tau: float):
        M = self.M
        D = torch.sigmoid(self.D_raw) * M
        D = D.clone()
        D.fill_diagonal_(0.0)
        # Clamped Soft-FW closure of pairwise implications
        for r in range(self.N):
            cand = torch.stack([D, D[:, r:r+1] + D[r:r+1, :]], dim=-1)
            D = softmin_val(cand, tau, dim=-1).clamp(0.0, M)
        # Propagate initial facts (1 -> 0, 0 -> M) through pairwise closure: s_j = min_i (s0_i + D_{ji})
        s0 = (1.0 - x_bin) * M
        cand = s0.unsqueeze(1) + D.unsqueeze(0)  # (B, N, N)
        s = softmin_val(cand, tau, dim=-1).clamp(0.0, M)
        out_cost = s[:, 14:24]
        return (0.5 * M - out_cost) * 3.0, out_cost


# =============================================================================
# Part B Baselines (Strict Same Semantics, Matched Parameter Budget)
# =============================================================================

class ProbCircuitNoisyOR(nn.Module):
    """Differentiable Probabilistic Soft-Logic / Sum-Product Noisy-OR baseline."""
    def __init__(self, N: int, R: int, depth: int = 5):
        super().__init__()
        self.depth = depth
        self.A_raw = nn.Parameter(torch.randn(R, N) * 0.5 - 1.0)
        self.W_raw = nn.Parameter(torch.randn(N, R) * 0.5 - 1.0)

    def forward(self, x_bin: torch.Tensor, tau: float = 0.0):
        p = x_bin.clamp(1e-5, 1.0 - 1e-5)
        A = torch.sigmoid(self.A_raw)  # membership prob
        W = torch.sigmoid(self.W_raw)  # rule head prob
        for _ in range(self.depth):
            # Soft AND: prod_j (1 - A_{rj} * (1 - p_j))
            log_body = torch.log((1.0 - A.unsqueeze(0) * (1.0 - p.unsqueeze(1))).clamp(min=1e-6)).sum(dim=-1)
            b = torch.exp(log_body)  # (B, R)
            # Noisy-OR: 1 - (1 - p_i) * prod_r (1 - W_{ir} * b_r)
            log_not = torch.log((1.0 - p).clamp(min=1e-6)) + \
                      torch.log((1.0 - W.unsqueeze(0) * b.unsqueeze(1)).clamp(min=1e-6)).sum(dim=-1)
            p = (1.0 - torch.exp(log_not)).clamp(1e-5, 1.0 - 1e-5)
        out_p = p[:, 14:24]
        return torch.logit(out_p), out_p


class VSAHRRBaseline(nn.Module):
    """Bipolar VSA/HRR binding (circular convolution + Hadamard superposition) baseline."""
    def __init__(self, N: int, d_hv: int = 96, depth: int = 4):
        super().__init__()
        self.N = N
        self.d_hv = d_hv
        self.depth = depth
        self.keys = nn.Parameter(torch.randn(N, d_hv) / math.sqrt(d_hv))
        self.val_true = nn.Parameter(torch.randn(d_hv) / math.sqrt(d_hv))
        self.val_false = nn.Parameter(torch.randn(d_hv) / math.sqrt(d_hv))
        self.rule_hvs = nn.ParameterList([nn.Parameter(torch.randn(d_hv, d_hv) * 0.1) for _ in range(depth)])
        self.head = nn.Linear(d_hv, 10)

    def forward(self, x_bin: torch.Tensor, tau: float = 0.0):
        # Bipolar bundle of key_i * (x_i ? val_true : val_false)
        v_t = torch.tanh(self.val_true)
        v_f = torch.tanh(self.val_false)
        K = torch.tanh(self.keys)  # (N, d)
        vals = x_bin.unsqueeze(-1) * v_t + (1.0 - x_bin).unsqueeze(-1) * v_f  # (B, N, d)
        # Circular convolution via FFT binding + superposition
        hv = torch.fft.irfft(torch.fft.rfft(K.unsqueeze(0), dim=-1) * torch.fft.rfft(vals, dim=-1),
                             n=self.d_hv, dim=-1).mean(dim=1)
        for W in self.rule_hvs:
            # Bipolar multiplicative binding + cleanup tanh
            hv = torch.tanh(hv * (hv @ W) + hv @ W)
        return self.head(hv), hv


class MatchedMLP(nn.Module):
    def __init__(self, N: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 10),
        )

    def forward(self, x_bin: torch.Tensor, tau: float = 0.0):
        return self.net(x_bin), None


class MatchedTransformer(nn.Module):
    def __init__(self, N: int, d_model: int = 32, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.emb_pos = nn.Parameter(torch.randn(1, N, d_model) * 0.1)
        self.emb_val = nn.Linear(1, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=64, dropout=0.0, batch_first=True
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x_bin: torch.Tensor, tau: float = 0.0):
        h = self.emb_val(x_bin.unsqueeze(-1)) + self.emb_pos
        h = self.enc(h)
        logits = self.head(h[:, 14:24, :]).squeeze(-1)
        return logits, None


def train_and_eval_horn(model_ctor, N, rules, n_train, noise_rate, seeds=(0, 1, 2),
                        epochs=260, batch_size=256, lr=0.04, is_tropical=True):
    test_clean_accs, test_crys_accs, ood_crys_accs = [], [], []
    params = 0
    for seed in seeds:
        set_seed(seed)
        X_tr, Y_tr_noisy, _ = sample_horn_dataset(N, rules, n_train, seed=seed + 10, p_active=0.35, noise_rate=noise_rate)
        X_te, _, Y_te_clean = sample_horn_dataset(N, rules, 2000, seed=seed + 200, p_active=0.35, noise_rate=0.0)
        # OOD sparser activation (harder multi-hop chains, different density p=0.22 vs 0.35)
        X_ood, _, Y_ood_clean = sample_horn_dataset(N, rules, 2000, seed=seed + 400, p_active=0.22, noise_rate=0.0)

        model = model_ctor().to(DEVICE)
        params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        n_batches = max(1, n_train // batch_size)

        for ep in range(epochs):
            # Annealing schedule: tau_init=2.0 -> tau_end=0.05 (prevents Sparsemax cold-start dead-zone!)
            frac = ep / max(1, epochs - 1)
            tau = 2.0 * ((0.05 / 2.0) ** frac)
            perm = torch.randperm(n_train, device=DEVICE)
            for b in range(n_batches):
                idx = perm[b * batch_size : (b + 1) * batch_size]
                opt.zero_grad()
                logits, _ = model(X_tr[idx], tau)
                loss = F.binary_cross_entropy_with_logits(logits, Y_tr_noisy[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

        model.eval()
        with torch.no_grad():
            log_soft, _ = model(X_te, 0.05)
            acc_soft = ((log_soft > 0).float() == Y_te_clean).float().mean().item()
            log_crys, _ = model(X_te, 0.0 if is_tropical else 0.05)
            acc_crys = ((log_crys > 0).float() == Y_te_clean).float().mean().item()
            log_ood, _ = model(X_ood, 0.0 if is_tropical else 0.05)
            acc_ood = ((log_ood > 0).float() == Y_ood_clean).float().mean().item()
        test_clean_accs.append(acc_soft)
        test_crys_accs.append(acc_crys)
        ood_crys_accs.append(acc_ood)
    return {
        "params": params,
        "test_soft_acc": float(np.mean(test_clean_accs)),
        "test_crys_acc": float(np.mean(test_crys_accs)),
        "test_crys_std": float(np.std(test_crys_accs)),
        "ood_crys_acc": float(np.mean(ood_crys_accs)),
        "ood_crys_std": float(np.std(ood_crys_accs)),
    }


def main():
    t0 = time.time()
    print(f"Running Exp-5 on device={DEVICE}")
    ce_res = verify_counterexamples()

    N, rules = generate_horn_world(n_vars=24, n_meta=8, seed=42)
    R_model = 64  # includes ample decoy rule slots beyond ~55 active rules

    # Part A2: Tropical Stress Test (10% noisy endpoint labels, N_train=4000, 3 seeds)
    print("\n--- Part A2: Dense Horn-SAT + 3-OR + 6-Clique (10% Label Noise) ---")
    part_a2 = {}
    a2_cfgs = [
        ("Sp_HTMA_annealed", lambda: HTMAModule(N, R_model, depth=5, mode="sp_htma"), 0.05, True),
        ("ST_Softmin_HTMA", lambda: HTMAModule(N, R_model, depth=5, mode="st_softmin"), 0.05, True),
        ("LME_HTMA", lambda: HTMAModule(N, R_model, depth=5, mode="lme_htma"), 0.05, True),
        ("Linear_SoftBF_HTMA", lambda: HTMAModule(N, R_model, depth=5, mode="soft_bf"), 0.05, True),
        ("Clamped_SoftFW_2SAT", lambda: ClampedSoftFW2SAT(N), 0.05, True),
    ]
    for name, ctor, lr, is_t in a2_cfgs:
        r = train_and_eval_horn(ctor, N, rules, n_train=4000, noise_rate=0.10, seeds=(0, 1, 2),
                                epochs=220, lr=lr, is_tropical=is_t)
        part_a2[name] = r
        print(f"[Part A2 10% noise] {name:20s} | params={r['params']:5d} | crys_acc={r['test_crys_acc']:.4f}+/-{r['test_crys_std']:.4f} "
              f"| ood_crys={r['ood_crys_acc']:.4f}")

    # Part B: Strict Same-Semantics Comparison across Sample Sizes (N_train in {600, 2000, 6000}, 10% noise)
    print("\n--- Part B: Strict Same-Semantics Benchmark (Critique §4.1, 10% Noise) ---")
    part_b = {}
    b_cfgs = [
        ("Sp_HTMA", lambda: HTMAModule(N, R_model, depth=5, mode="sp_htma"), 0.05, True),
        ("ProbCircuit_NoisyOR", lambda: ProbCircuitNoisyOR(N, R_model, depth=5), 0.05, False),
        ("VSA_HRR_Bipolar", lambda: VSAHRRBaseline(N, d_hv=48, depth=3), 0.01, False),
        ("Matched_MLP", lambda: MatchedMLP(N, hidden=64), 0.01, False),
        ("Matched_Transformer", lambda: MatchedTransformer(N, d_model=24, nhead=4, num_layers=2), 0.008, False),
    ]
    for n_tr in [600, 2000, 6000]:
        part_b[f"N={n_tr}"] = {}
        for name, ctor, lr, is_t in b_cfgs:
            r = train_and_eval_horn(ctor, N, rules, n_train=n_tr, noise_rate=0.10, seeds=(0, 1, 2),
                                    epochs=200, lr=lr, is_tropical=is_t)
            part_b[f"N={n_tr}"][name] = r
            print(f"[Part B N={n_tr:4d}] {name:20s} | params={r['params']:5d} | test={r['test_crys_acc']:.4f}+/-{r['test_crys_std']:.4f} "
                  f"| OOD={r['ood_crys_acc']:.4f}")

    elapsed = time.time() - t0
    out = {
        "device": str(DEVICE),
        "elapsed_sec": round(elapsed, 2),
        "part_a1_counterexamples": ce_res,
        "part_a2_tropical_stress_10pct_noise": part_a2,
        "part_b_same_semantics_10pct_noise": part_b,
    }
    out_path = os.path.join(os.path.dirname(__file__), "exp5_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
