"""Exp-4: Off-Diagonal Coherence Separation (Theorem-1 & Critique §4.4).

Two-sided honest empirical benchmark on RTX 4050 GPU (PyTorch):
  Part A: Pure discrete T_10 finite-state tracking (permutations + resets), L=1024 extrapolation.
          Tests our honest concession that Column-Stochastic RNN matches/beats HOC on fixed-basis T_d.
  Part B: CyclicLock_q (prime q in {5, 11, 23}) + Continuous SO(2) irrational angle reset-filtering.
          Tests Theorem Theorem-1: Column-Stochastic exhibits a sharp failure transition for D < q,
          HOC diagonal ablation collapses, while full HOC (d=2) achieves zero-false-positive L=1024 extrapolation.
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
# Models for Part A (T_10) & Part B (CyclicLock_q / Continuous SO(2))
# =============================================================================

class ColStochRNN(nn.Module):
    """Column-stochastic transition matrices S_a on probability vector p in Delta^{D-1}."""
    def __init__(self, num_ops: int, dim: int, out_mode: str = "state"):
        super().__init__()
        self.dim = dim
        self.out_mode = out_mode
        self.logits = nn.Parameter(torch.randn(num_ops, dim, dim) * 0.3)
        self.p0_logits = nn.Parameter(torch.randn(dim) * 0.3)
        if out_mode == "binary":
            self.w_logits = nn.Parameter(torch.randn(dim) * 0.3)

    def get_mats(self, perturb_std: float = 0.0):
        W = self.logits
        if perturb_std > 0:
            W = W + torch.randn_like(W) * (perturb_std * W.std().clamp(min=1e-4))
        return F.softmax(W, dim=1)  # columns sum to 1: S[i, j]

    def forward(self, ops: torch.Tensor, p0_idx: torch.Tensor = None, perturb_std: float = 0.0):
        B, L = ops.shape
        S = self.get_mats(perturb_std)
        if p0_idx is not None:
            p = F.one_hot(p0_idx, self.dim).float()
        else:
            p = F.softmax(self.p0_logits, dim=0).unsqueeze(0).expand(B, -1)
        for t in range(L):
            M = S[ops[:, t]]  # (B, D, D)
            p = torch.bmm(M, p.unsqueeze(-1)).squeeze(-1)
        if self.out_mode == "state":
            return torch.log(p.clamp(min=1e-7))
        w = torch.sigmoid(self.w_logits)
        return (p * w).sum(dim=-1).clamp(1e-6, 1.0 - 1e-6)


class OrthoRNN(nn.Module):
    """Pure orthogonal Householder transitions O(d) (cannot do irreversible resets)."""
    def __init__(self, num_ops: int, dim: int, n_house: int = 2, out_mode: str = "state"):
        super().__init__()
        self.dim = dim
        self.n_house = n_house
        self.out_mode = out_mode
        self.k_raw = nn.Parameter(torch.randn(num_ops, n_house, dim) * 0.5)
        self.v0 = nn.Parameter(torch.randn(dim) * 0.5)
        if out_mode == "binary":
            self.readout = nn.Parameter(torch.randn(dim) * 0.5)

    def forward(self, ops: torch.Tensor, p0_idx: torch.Tensor = None, perturb_std: float = 0.0):
        B, L = ops.shape
        K = self.k_raw
        if perturb_std > 0:
            K = K + torch.randn_like(K) * (perturb_std * K.std().clamp(min=1e-4))
        K = F.normalize(K, dim=-1)
        if p0_idx is not None:
            h = F.one_hot(p0_idx, self.dim).float()
        else:
            h = F.normalize(self.v0, dim=0).unsqueeze(0).expand(B, -1)
        for t in range(L):
            op = ops[:, t]
            for r in range(self.n_house):
                k = K[op, r]  # (B, D)
                h = h - 2.0 * (h * k).sum(dim=-1, keepdim=True) * k
        if self.out_mode == "state":
            probs = (h ** 2).clamp(min=1e-7)
            return torch.log(probs / probs.sum(dim=-1, keepdim=True))
        u = F.normalize(self.readout, dim=0)
        return ((h * u).sum(dim=-1) ** 2).clamp(1e-6, 1.0 - 1e-6)


class DeltaProductRNN(nn.Module):
    """DeltaProduct-style rank-2 Householder transition + gated additive write (vector state)."""
    def __init__(self, num_ops: int, dim: int, n_house: int = 2, out_mode: str = "state"):
        super().__init__()
        self.dim = dim
        self.n_house = n_house
        self.out_mode = out_mode
        self.k_raw = nn.Parameter(torch.randn(num_ops, n_house, dim) * 0.5)
        self.beta_raw = nn.Parameter(torch.zeros(num_ops, n_house))
        self.v_write = nn.Parameter(torch.randn(num_ops, dim) * 0.3)
        self.gamma_raw = nn.Parameter(torch.full((num_ops,), -2.0))
        self.h0 = nn.Parameter(torch.randn(dim) * 0.5)
        if out_mode == "binary":
            self.readout = nn.Parameter(torch.randn(dim) * 0.5)

    def forward(self, ops: torch.Tensor, p0_idx: torch.Tensor = None, perturb_std: float = 0.0):
        B, L = ops.shape
        K = self.k_raw
        beta = 2.0 * torch.sigmoid(self.beta_raw)
        V = self.v_write
        gamma = torch.sigmoid(self.gamma_raw)
        if perturb_std > 0:
            K = K + torch.randn_like(K) * (perturb_std * K.std().clamp(min=1e-4))
            V = V + torch.randn_like(V) * (perturb_std * V.std().clamp(min=1e-4))
            beta = (beta + torch.randn_like(beta) * perturb_std).clamp(0.0, 2.0)
            gamma = (gamma + torch.randn_like(gamma) * perturb_std).clamp(0.0, 1.0)
        K = F.normalize(K, dim=-1)
        if p0_idx is not None:
            h = F.one_hot(p0_idx, self.dim).float()
        else:
            h = F.normalize(self.h0, dim=0).unsqueeze(0).expand(B, -1)
        for t in range(L):
            op = ops[:, t]
            for r in range(self.n_house):
                k = K[op, r]
                b = beta[op, r].unsqueeze(-1)
                h = h - b * (h * k).sum(dim=-1, keepdim=True) * k
            g = gamma[op].unsqueeze(-1)
            h = (1.0 - g) * h + g * V[op]
        if self.out_mode == "state":
            return h  # logits for CE
        u = F.normalize(self.readout, dim=0)
        return ((h * u).sum(dim=-1) ** 2).clamp(1e-6, 1.0 - 1e-6)


class HOCDensityRNN(nn.Module):
    """HOC double-Kraus CP-TNI channel on real PSD density matrix rho in S_+^d."""
    def __init__(self, num_ops: int, dim: int, n_steps: int = 2, out_mode: str = "state",
                 diag_ablation: bool = False):
        super().__init__()
        self.dim = dim
        self.n_steps = n_steps
        self.out_mode = out_mode
        self.diag_ablation = diag_ablation
        self.k_raw = nn.Parameter(torch.randn(num_ops, n_steps, dim) * 0.5)
        self.v_raw = nn.Parameter(torch.randn(num_ops, n_steps, dim) * 0.5)
        self.beta_raw = nn.Parameter(torch.zeros(num_ops, n_steps))
        self.alpha_raw = nn.Parameter(torch.ones(num_ops, n_steps) * 2.0)
        self.u0 = nn.Parameter(torch.randn(dim) * 0.5)
        if out_mode == "binary":
            self.filt_k = nn.Parameter(torch.randn(dim) * 0.5)

    def _build_kraus(self, perturb_std: float = 0.0):
        K = self.k_raw
        V = self.v_raw
        beta = 2.0 * torch.sigmoid(self.beta_raw)
        alpha = torch.sigmoid(self.alpha_raw)
        if perturb_std > 0:
            K = K + torch.randn_like(K) * (perturb_std * K.std().clamp(min=1e-4))
            V = V + torch.randn_like(V) * (perturb_std * V.std().clamp(min=1e-4))
            beta = (beta + torch.randn_like(beta) * perturb_std).clamp(0.0, 2.0)
            alpha = (alpha + torch.randn_like(alpha) * perturb_std).clamp(0.0, 1.0)
        k = F.normalize(K, dim=-1)  # (O, S, d)
        v = F.normalize(V, dim=-1)  # (O, S, d)
        eye = torch.eye(self.dim, device=k.device).view(1, 1, self.dim, self.dim)
        K0 = eye - beta.unsqueeze(-1).unsqueeze(-1) * (k.unsqueeze(-1) * k.unsqueeze(-2))
        coeff = torch.sqrt((alpha * beta * (2.0 - beta)).clamp(min=1e-8))
        K1 = coeff.unsqueeze(-1).unsqueeze(-1) * (v.unsqueeze(-1) * k.unsqueeze(-2))
        return K0, K1

    def forward(self, ops: torch.Tensor, p0_idx: torch.Tensor = None, perturb_std: float = 0.0):
        B, L = ops.shape
        K0_all, K1_all = self._build_kraus(perturb_std)
        if p0_idx is not None:
            e = F.one_hot(p0_idx, self.dim).float()
            rho = e.unsqueeze(-1) * e.unsqueeze(-2)
        else:
            u = F.normalize(self.u0, dim=0)
            rho = (u.unsqueeze(-1) * u.unsqueeze(-2)).unsqueeze(0).expand(B, -1, -1)

        eye_mask = torch.eye(self.dim, device=ops.device).unsqueeze(0)
        for t in range(L):
            op = ops[:, t]
            for s in range(self.n_steps):
                k0 = K0_all[op, s]
                k1 = K1_all[op, s]
                rho = torch.bmm(torch.bmm(k0, rho), k0.transpose(1, 2)) + \
                      torch.bmm(torch.bmm(k1, rho), k1.transpose(1, 2))
                if self.diag_ablation:
                    rho = rho * eye_mask
        if self.out_mode == "state":
            diag = torch.diagonal(rho, dim1=1, dim2=2).clamp(min=1e-7)
            return torch.log(diag / diag.sum(dim=-1, keepdim=True))
        # Binary HOC filter readout: tr(u u^T rho)
        u = F.normalize(self.filt_k, dim=0)
        p_acc = torch.einsum("i,bij,j->b", u, rho, u)
        return p_acc.clamp(1e-6, 1.0 - 1e-6)


# =============================================================================
# Part A: Pure Discrete T_10 Tracking
# =============================================================================

def make_t10_ops():
    # 6 ops on 10 states: 4 reversible permutations/swaps + 2 irreversible resets
    ops = [
        [1, 0, 2, 3, 4, 5, 6, 7, 8, 9],  # swap 0<->1
        [0, 1, 3, 2, 4, 5, 6, 7, 8, 9],  # swap 2<->3
        [0, 1, 2, 3, 5, 6, 7, 4, 8, 9],  # 4-cycle on {4,5,6,7}
        [9, 1, 2, 3, 4, 5, 6, 7, 8, 0],  # swap 0<->9
        [0, 0, 0, 0, 0, 5, 6, 7, 8, 9],  # irreversible collapse {0..4} -> 0
        [0, 1, 2, 3, 4, 8, 8, 8, 8, 8],  # irreversible collapse {5..9} -> 8
    ]
    return np.array(ops, dtype=np.int64)


def gen_t10_batch(ops_table, batch_size, length, rng):
    s0 = rng.integers(0, 10, size=batch_size)
    seq = rng.integers(0, len(ops_table), size=(batch_size, length))
    s = s0.copy()
    for t in range(length):
        s = ops_table[seq[:, t], s]
    return (
        torch.tensor(seq, dtype=torch.long, device=DEVICE),
        torch.tensor(s0, dtype=torch.long, device=DEVICE),
        torch.tensor(s, dtype=torch.long, device=DEVICE),
    )


def run_part_a(seeds=(0, 1, 2)):
    ops_table = make_t10_ops()
    models_cfg = {
        "Column_Stochastic_d10": lambda: ColStochRNN(6, 10, out_mode="state"),
        "HOC_d10": lambda: HOCDensityRNN(6, 10, n_steps=4, out_mode="state"),
        "DeltaProduct_d10": lambda: DeltaProductRNN(6, 10, n_house=3, out_mode="state"),
        "Ortho_RNN_d10": lambda: OrthoRNN(6, 10, n_house=3, out_mode="state"),
    }
    res = {}
    for name, ctor in models_cfg.items():
        clean_1024, pert_1024, param_cnt = [], [], 0
        for seed in seeds:
            set_seed(seed)
            rng = np.random.default_rng(seed + 100)
            model = ctor().to(DEVICE)
            param_cnt = sum(p.numel() for p in model.parameters())
            opt = torch.optim.Adam(model.parameters(), lr=0.05)
            for step in range(450):
                L = int(rng.integers(2, 10))
                seq, s0, y = gen_t10_batch(ops_table, 256, L, rng)
                opt.zero_grad()
                out = model(seq, s0)
                loss = F.cross_entropy(out, y) if name == "DeltaProduct_d10" else F.nll_loss(out, y)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                seq_t, s0_t, y_t = gen_t10_batch(ops_table, 512, 1024, np.random.default_rng(999 + seed))
                acc_c = (model(seq_t, s0_t).argmax(dim=-1) == y_t).float().mean().item()
                acc_p = (model(seq_t, s0_t, perturb_std=0.02).argmax(dim=-1) == y_t).float().mean().item()
            clean_1024.append(acc_c)
            pert_1024.append(acc_p)
        res[name] = {
            "params": param_cnt,
            "clean_L1024_mean": float(np.mean(clean_1024)),
            "clean_L1024_std": float(np.std(clean_1024)),
            "pert2pct_L1024_mean": float(np.mean(pert_1024)),
            "pert2pct_L1024_std": float(np.std(pert_1024)),
        }
        print(f"[Part A T_10] {name:22s} | params={param_cnt:4d} | L=1024 clean={res[name]['clean_L1024_mean']:.4f} "
              f"| 2% pert={res[name]['pert2pct_L1024_mean']:.4f}")
    return res


# =============================================================================
# Part B: CyclicLock_q (q in {5, 11, 23}) & Continuous SO(2) Reset-Filter
# =============================================================================

def gen_cyclic_batch(q: int, batch_size: int, length: int, rng):
    # Op 0 = RESET (sets counter t = 0), Op 1 = STEP (sets t = (t+1) % q)
    # Guarantee at least one RESET near start, plus occasional mid-chain RESETs
    seq = np.ones((batch_size, length), dtype=np.int64)
    seq[:, 0] = 0
    reset_mask = rng.random((batch_size, length)) < (1.0 / max(q * 1.5, 6.0))
    reset_mask[:, 0] = True
    seq[reset_mask] = 0
    # Compute exact t mod q
    t_cnt = np.zeros(batch_size, dtype=np.int64)
    for pos in range(length):
        is_reset = (seq[:, pos] == 0)
        t_cnt = np.where(is_reset, 0, (t_cnt + 1) % q)
    y_bin = (t_cnt != 0).astype(np.float32)  # 0 iff t == 0 mod q, else 1
    return (
        torch.tensor(seq, dtype=torch.long, device=DEVICE),
        torch.tensor(y_bin, dtype=torch.float32, device=DEVICE),
        t_cnt,
    )


def eval_cyclic_metrics(model, q: int, length: int = 1024, perturb_std: float = 0.0, seed: int = 777):
    """Evaluate exact zero-false-positive condition:
       - FPR_zero: mean p_acc on t == 0 (mod q) [must be ~0]
       - TPR_nonzero_min: min p_acc on t != 0 (mod q) [must be > 0]
       - Acc_best_thresh: balanced accuracy at optimal decision threshold
    """
    model.eval()
    rng = np.random.default_rng(seed)
    # Construct deterministic coverage of all residues t = 0..q-1 after long chains
    B = 400
    seq, y, t_cnt = gen_cyclic_batch(q, B, length, rng)
    # Also force last segment to evenly cover all residues 0..q-1 at length L
    base = np.ones((q * 2, length), dtype=np.int64)
    base[:, 0] = 0
    for r in range(q * 2):
        # Place last RESET at index length - 1 - r so final residue is r % q
        base[r, length - 1 - r] = 0
        # Add an earlier reset at length // 2
        base[r, length // 2] = 0
    seq_det = torch.tensor(base, dtype=torch.long, device=DEVICE)
    t_det = np.array([r % q for r in range(q * 2)])
    with torch.no_grad():
        p_det = model(seq_det, perturb_std=perturb_std).cpu().numpy()
        p_rnd = model(seq, perturb_std=perturb_std).cpu().numpy()
    zero_mask = (t_det == 0)
    nz_mask = (t_det != 0)
    fpr_zero = float(p_det[zero_mask].max())
    min_nz = float(p_det[nz_mask].min())
    sep_margin = float(min_nz - fpr_zero)
    # Balanced accuracy using midpoint threshold between zero max and nonzero min (or 0.05)
    thr = 0.5 * (fpr_zero + min_nz) if sep_margin > 0 else 0.05
    y_np = y.cpu().numpy()
    acc_0 = float((p_rnd[y_np == 0] <= thr).mean()) if (y_np == 0).any() else 1.0
    acc_1 = float((p_rnd[y_np == 1] > thr).mean()) if (y_np == 1).any() else 1.0
    bal_acc = 0.5 * (acc_0 + acc_1)
    return {
        "max_p_on_zero": fpr_zero,
        "min_p_on_nonzero": min_nz,
        "separation_margin": sep_margin,
        "balanced_acc": bal_acc,
        "strictly_separable": bool(sep_margin > 1e-3),
    }


def train_cyclic_model(model, q: int, steps: int = 600, lr: float = 0.04, seed: int = 0):
    set_seed(seed)
    rng = np.random.default_rng(seed + 500)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Also build exact residue batch (0..2q-1) so every residue is seen cleanly every step!
    L_cov = 2 * q + 2
    cov_seq = np.ones((2 * q, L_cov), dtype=np.int64)
    cov_seq[:, 0] = 0
    cov_y = np.zeros(2 * q, dtype=np.float32)
    for r in range(2 * q):
        cov_seq[r, L_cov - 1 - r] = 0
        cov_y[r] = 0.0 if (r % q == 0) else 1.0
    cov_seq_t = torch.tensor(cov_seq, dtype=torch.long, device=DEVICE)
    cov_y_t = torch.tensor(cov_y, dtype=torch.float32, device=DEVICE)

    for step in range(steps):
        opt.zero_grad()
        p_cov = model(cov_seq_t)
        # Zero-false-positive asymmetric loss: force p(t=0 mod q) -> 0, push p(t!=0) >= sin^2(pi/q)
        target_nz = max(0.08, math.sin(math.pi / q) ** 2)
        loss_zero = (p_cov[cov_y_t == 0] ** 2).mean() * 10.0
        loss_nz = F.relu(target_nz - p_cov[cov_y_t == 1]).pow(2).mean() * 5.0
        loss_bce = F.binary_cross_entropy(p_cov, cov_y_t) * 0.2
        # Add random length sequence batch with multiple resets
        L_rnd = int(rng.integers(q + 2, 3 * q + 4))
        seq_r, y_r, _ = gen_cyclic_batch(q, 64, L_rnd, rng)
        p_r = model(seq_r)
        loss_r = ((p_r[y_r == 0] ** 2).mean() * 5.0 if (y_r == 0).any() else 0.0) + \
                 (F.relu(target_nz - p_r[y_r == 1]).pow(2).mean() * 2.0 if (y_r == 1).any() else 0.0)
        loss = loss_zero + loss_nz + loss_bce + loss_r
        loss.backward()
        opt.step()


def run_part_b(seeds=(0, 1, 2)):
    results = {}
    for q in [5, 11, 23]:
        q_res = {}
        # Models: HOC d=2, HOC_Diag_Ablation d=2, DeltaProduct d=2, Ortho_RNN d=2,
        # plus ColStoch sweeping D below and above q!
        sweep_dims = sorted(set([2, max(3, q - 1), q, q + 2]))
        configs = [
            ("HOC_d2", lambda: HOCDensityRNN(2, 2, n_steps=2, out_mode="binary", diag_ablation=False)),
            ("HOC_DiagAblation_d2", lambda: HOCDensityRNN(2, 2, n_steps=2, out_mode="binary", diag_ablation=True)),
            ("DeltaProduct_d2", lambda: DeltaProductRNN(2, 2, n_house=2, out_mode="binary")),
            ("Ortho_RNN_d2", lambda: OrthoRNN(2, 2, n_house=2, out_mode="binary")),
        ]
        for D in sweep_dims:
            configs.append((f"ColStoch_D{D}", lambda D=D: ColStochRNN(2, D, out_mode="binary")))

        for name, ctor in configs:
            m_clean_list, m_pert_list = [], []
            for seed in seeds:
                model = ctor().to(DEVICE)
                train_cyclic_model(model, q, steps=650 if "ColStoch" in name else 550, lr=0.05, seed=seed)
                m_c = eval_cyclic_metrics(model, q, length=1024, perturb_std=0.0, seed=700 + seed)
                m_p = eval_cyclic_metrics(model, q, length=1024, perturb_std=0.005, seed=800 + seed)
                m_clean_list.append(m_c)
                m_pert_list.append(m_p)
            q_res[name] = {
                "params": sum(p.numel() for p in ctor().parameters()),
                "clean_L1024_bal_acc": float(np.mean([m["balanced_acc"] for m in m_clean_list])),
                "clean_L1024_margin": float(np.mean([m["separation_margin"] for m in m_clean_list])),
                "clean_L1024_max_zero": float(np.mean([m["max_p_on_zero"] for m in m_clean_list])),
                "clean_separable_rate": float(np.mean([m["strictly_separable"] for m in m_clean_list])),
                "pert05pct_L1024_bal_acc": float(np.mean([m["balanced_acc"] for m in m_pert_list])),
            }
            r = q_res[name]
            print(f"[CyclicLock q={q:2d}] {name:20s} | bal_acc={r['clean_L1024_bal_acc']:.4f} "
                  f"| margin={r['clean_L1024_margin']:+.4f} | max_zero={r['clean_L1024_max_zero']:.4f} "
                  f"| sep_rate={r['clean_separable_rate']:.2f}")
        results[f"q={q}"] = q_res

    # Continuous SO(2) irrational angle theta = sqrt(2) rad/step + RESET
    theta = math.sqrt(2.0)
    so2_res = {}
    so2_configs = [
        ("HOC_d2", lambda: HOCDensityRNN(2, 2, n_steps=2, out_mode="binary", diag_ablation=False)),
        ("HOC_DiagAblation_d2", lambda: HOCDensityRNN(2, 2, n_steps=2, out_mode="binary", diag_ablation=True)),
        ("DeltaProduct_d2", lambda: DeltaProductRNN(2, 2, n_house=2, out_mode="binary")),
        ("ColStoch_D32", lambda: ColStochRNN(2, 32, out_mode="binary")),
    ]
    # Dataset: predict sin^2(t * theta) after RESET + t STEPs (train t in [0..24], test t in [0..256])
    L_tr = 25
    seq_tr = np.ones((L_tr, L_tr), dtype=np.int64)
    seq_tr[:, 0] = 0
    y_tr = np.zeros(L_tr, dtype=np.float32)
    for t in range(L_tr):
        seq_tr[t, L_tr - 1 - t] = 0
        y_tr[t] = math.sin(t * theta) ** 2
    seq_tr_t = torch.tensor(seq_tr, dtype=torch.long, device=DEVICE)
    y_tr_t = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)

    L_te = 256
    seq_te = np.ones((L_te, L_te), dtype=np.int64)
    seq_te[:, 0] = 0
    y_te = np.zeros(L_te, dtype=np.float32)
    for t in range(L_te):
        seq_te[t, L_te - 1 - t] = 0
        y_te[t] = math.sin(t * theta) ** 2
    seq_te_t = torch.tensor(seq_te, dtype=torch.long, device=DEVICE)
    y_te_t = torch.tensor(y_te, dtype=torch.float32, device=DEVICE)

    for name, ctor in so2_configs:
        mses_tr, mses_te = [], []
        for seed in seeds:
            set_seed(seed)
            model = ctor().to(DEVICE)
            opt = torch.optim.Adam(model.parameters(), lr=0.04)
            for _ in range(700):
                opt.zero_grad()
                pred = model(seq_tr_t)
                loss = F.mse_loss(pred, y_tr_t)
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                mses_tr.append(F.mse_loss(model(seq_tr_t), y_tr_t).item())
                mses_te.append(F.mse_loss(model(seq_te_t), y_te_t).item())
        so2_res[name] = {
            "params": sum(p.numel() for p in ctor().parameters()),
            "train_L25_mse": float(np.mean(mses_tr)),
            "extrap_L256_mse": float(np.mean(mses_te)),
            "extrap_L256_mse_std": float(np.std(mses_te)),
        }
        print(f"[Continuous SO(2) sqrt(2)] {name:20s} | train_MSE={so2_res[name]['train_L25_mse']:.5f} "
              f"| extrap_L256_MSE={so2_res[name]['extrap_L256_mse']:.5f}")
    results["continuous_SO2_sqrt2"] = so2_res
    return results


def main():
    t0 = time.time()
    print(f"Running Exp-4 on device={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    part_a = run_part_a(seeds=(0, 1, 2))
    part_b = run_part_b(seeds=(0, 1, 2))
    elapsed = time.time() - t0
    out = {
        "device": str(DEVICE),
        "elapsed_sec": round(elapsed, 2),
        "part_a_T10": part_a,
        "part_b_CyclicLock_and_SO2": part_b,
    }
    out_path = os.path.join(os.path.dirname(__file__), "exp4_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
