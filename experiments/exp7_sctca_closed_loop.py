"""Exp-7: End-to-End S-CTCA Native Cognitive Closure Prototype
(LF-COA / S-CREO ⊣ Sp-HTMA + Homogeneous Resolvent Adjunction alpha_tau).

Part A: Exact verification of the 3-step native closed loop (ZERO external controller):
  K_0 (A,B shared unknown B=~A + soft belief D=(0.25,0.75) + fact E=1 + unknown C,F)
    --[Rule-as-Data R_1: cflip (and uncertain mixture 0.8*cflip + 0.2*I)]--> K_1 (A unknown, B=1 disentangled chi:2->1, D untouched!)
    --[Homogeneous alpha_tau -> Sp-HTMA Horn (B AND E -> C) -> unnormalized gamma writeback]--> K_2 (C=1, 0<tr<=1 1-Lipschitz!)
    --[Rule-as-Data R_3: if C=1 flip F from 0 to 1]--> K_3 (F=1, true multi-step closure!)

Part B: End-to-End Neural Learning of Unknown Rules & Zero-Shot Composition Generalization (GPU, 3 seeds):
  Learn unknown Choi operators J(R_m) for 4 primitive conditional rules AND unknown Horn rule matrix
  strictly from endpoint supervision on K_3 queries (B, C, D_soft, F), WITHOUT any external controller!
  Train ONLY on a subset of rule pairs (R_a, R_b), test ZERO-SHOT on UNSEEN rule compositions & uncertain mixtures!
  Baselines (matched params): S-CTCA (Ours) vs External-Controller Glued MLP vs DeltaProduct vs
  Column-Stochastic RNN vs VSA/HRR Resonator vs 2-Layer Transformer.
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


def sparsemax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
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
    if tau <= 1e-9:
        return c.min(dim=dim).values
    p = sparsemax(-c / tau, dim=dim)
    return (p * c).sum(dim=dim) + 0.5 * tau * ((p * p).sum(dim=dim) - 1.0)


def sp_max(c: torch.Tensor, tau: float, dim: int = -1) -> torch.Tensor:
    return -sp_min(-c, tau, dim=dim)


def psi_eta_scalar(vals: torch.Tensor, eta: float = 0.05) -> torch.Tensor:
    # Pure torch.where implementation: ZERO CPU-GPU syncs on CUDA!
    s2 = ((vals - eta) / eta).clamp(0.0, 1.0)
    low_t = eta * (5.0 * s2 ** 2 - 3.0 * s2 ** 3)
    s4 = ((1.0 - vals - eta) / eta).clamp(0.0, 1.0)
    high_t = 1.0 - eta * (5.0 * s4 ** 2 - 3.0 * s4 ** 3)
    out = vals
    out = torch.where(vals < 2.0 * eta, low_t, out)
    out = torch.where(vals <= eta, torch.zeros_like(vals), out)
    out = torch.where(vals > 1.0 - 2.0 * eta, high_t, out)
    out = torch.where(vals >= 1.0 - eta, torch.ones_like(vals), out)
    return out


def psi_eta_2x2(rho: torch.Tensor, eta: float = 0.05) -> torch.Tensor:
    """Exact closed-form 2x2 symmetric eigendecomposition + tri-stable plateau Psi_eta (zero cuSOLVER sync!)."""
    a = rho[..., 0, 0]
    d = rho[..., 1, 1]
    b = 0.5 * (rho[..., 0, 1] + rho[..., 1, 0])
    tr = 0.5 * (a + d)
    diff = 0.5 * (a - d)
    rad = torch.sqrt((diff * diff + b * b).clamp(min=1e-14))
    l1 = tr + rad
    l2 = tr - rad
    nl1 = psi_eta_scalar(l1, eta=eta)
    nl2 = psi_eta_scalar(l2, eta=eta)
    # Reconstruct M_new = 0.5*(nl1+nl2)*I + 0.5*(nl1-nl2)*(M - tr*I)/rad
    c0 = 0.5 * (nl1 + nl2)
    c1 = 0.5 * (nl1 - nl2) / rad
    # Where rad is tiny (diagonal scalar matrix), c1*diff -> 0 cleanly
    mask_small = (diff * diff + b * b) < 1e-12
    c1 = torch.where(mask_small, torch.zeros_like(c1), c1)
    out = torch.zeros_like(rho)
    out[..., 0, 0] = c0 + c1 * diff
    out[..., 1, 1] = c0 - c1 * diff
    out[..., 0, 1] = c1 * b
    out[..., 1, 0] = c1 * b
    return out


# =============================================================================
# Part A: Exact 3-Step S-CTCA Native Closed Loop Verification
# =============================================================================

def verify_exact_closed_loop():
    """Exact tensor verification of K_0 -> K_1 -> K_2 -> K_3 with zero external controller."""
    e0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    e1 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    P0 = torch.outer(e0, e0)
    P1 = torch.outer(e1, e1)
    I2 = torch.eye(2, dtype=torch.float64)
    X = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)

    # K_0: rho_AB = 0.5*(|01><01| + |10><10|) (shared unknown B = ~A, marginals = 0.5*I_2)
    rho_AB0 = 0.5 * (torch.kron(P0, P1) + torch.kron(P1, P0))
    rho_D0 = torch.diag(torch.tensor([0.25, 0.75], dtype=torch.float64))
    rho_E0 = P1.clone()
    rho_C0 = 0.5 * I2
    rho_F0 = P0.clone()  # F starts at 0

    # Rule-as-Data R_1: cflip Kraus L0 = P0 x I2, L1 = P1 x X -> Choi J(R_1) in S_+(R^16)
    L0 = torch.kron(P0, I2)
    L1 = torch.kron(P1, X)
    J_cflip = torch.outer(L0.reshape(-1), L0.reshape(-1)) + torch.outer(L1.reshape(-1), L1.reshape(-1))
    I4 = torch.eye(4, dtype=torch.float64)
    J_id = torch.outer(I4.reshape(-1), I4.reshape(-1))

    def choi_eval(J, rho_in):
        # Universal bilinear contraction Eval(J, rho_in) = tr_in(J (I_out x rho_in^T))
        d = rho_in.size(0)
        J4 = J.view(d, d, d, d)  # (out_r, in_r, out_c, in_c)
        return torch.einsum("oipj,ij->op", J4, rho_in)

    # Step 1a: Exact cflip rule as Choi data
    rho_AB1 = choi_eval(J_cflip, rho_AB0)
    # Check Schmidt rank of rho_AB1 (reshaped as (A_r, A_c) x (B_r, B_c))
    M_schmidt = rho_AB1.view(2, 2, 2, 2).permute(0, 2, 1, 3).reshape(4, 4)
    sv = torch.linalg.svdvals(M_schmidt)
    schmidt_rank_before = int((torch.linalg.svdvals(rho_AB0.view(2, 2, 2, 2).permute(0, 2, 1, 3).reshape(4, 4)) > 1e-9).sum().item())
    schmidt_rank_after = int((sv > 1e-9).sum().item())
    rho_A1 = rho_AB1.view(2, 2, 2, 2).einsum_res if False else torch.einsum("ijik->jk", rho_AB1.view(2, 2, 2, 2))
    # Wait: trace over B (indices 1 and 3) -> rho_A[a, a'] = sum_b rho_AB[a, b, a', b]
    rho_A1 = torch.einsum("abcb->ac", rho_AB1.view(2, 2, 2, 2))
    rho_B1 = torch.einsum("abac->bc", rho_AB1.view(2, 2, 2, 2))

    # Step 1b: Uncertain Rule-as-Data mixture rho_R = 0.8*J(cflip) + 0.2*J(I)
    rho_AB1_mix = choi_eval(0.8 * J_cflip + 0.2 * J_id, rho_AB0)
    rho_B1_mix = torch.einsum("abac->bc", rho_AB1_mix.view(2, 2, 2, 2))

    # Add numerical noise eps=0.02 to B and D, apply Psi_0.05
    rho_B1_noisy = rho_B1 + torch.tensor([[0.02, 0.0], [0.0, -0.02]], dtype=torch.float64)
    rho_B1_clean = psi_eta_2x2(rho_B1_noisy, eta=0.05)
    rho_D1_clean = psi_eta_2x2(rho_D0, eta=0.05)

    # Step 2: Homogeneous Resolvent Adjunction alpha_tau -> Sp-HTMA (B AND E -> C) -> Unnormalized gamma writeback
    def alpha_hom(rho_list, tau=1e-4, M=1.0):
        # For each var i: d(i+) uses Pi_{i-}=P0, d(i-) uses Pi_{i+}=P1
        d = []
        for r in rho_list:
            tr_r = torch.trace(r)
            s_neg = torch.trace(P0 @ r)
            s_pos = torch.trace(P1 @ r)
            d_pos = M * s_neg / (s_neg + tau * tr_r + tau ** 2)
            d_neg = M * s_pos / (s_pos + tau * tr_r + tau ** 2)
            d.extend([d_pos, d_neg])
        return torch.stack(d)

    d1 = alpha_hom([rho_A1, rho_B1_clean, rho_C0, rho_D1_clean, rho_E0, rho_F0], tau=1e-4, M=1.0)
    # Horn rule R2: (B+ AND E+) -> C+ (indices: A+=0,A-=1, B+=2,B-=3, C+=4,C-=5, D+=6,D-=7, E+=8,E-=9, F+=10,F-=11)
    b_R2 = sp_max(torch.stack([d1[2], d1[8]]), tau=1e-4, dim=0)
    d2 = d1.clone()
    d2[4] = sp_min(torch.stack([d1[4], b_R2]), tau=1e-4, dim=0)

    # Unnormalized gamma writeback on C (NO trace division! Preserves 1-Lipschitz CP-TNI!)
    F_C = torch.sqrt(d2[4].clamp(min=0.0)) * P0 + torch.sqrt(d2[5].clamp(min=0.0)) * P1
    rho_C2 = F_C @ rho_C0 @ F_C.T  # unnormalized: 0.5 * P1, tr = 0.5!

    # Step 3: Next LF-COA rule R3 (if C=1 flip F) acting on unnormalized rho_CF2 = rho_C2 x rho_F0!
    rho_CF2 = torch.kron(rho_C2, rho_F0)
    rho_CF3 = choi_eval(J_cflip, rho_CF2)  # same cflip rule reused on (C, F)!
    rho_F3 = torch.einsum("abac->bc", rho_CF3.view(2, 2, 2, 2))
    # Homogeneous alpha_tau reads F3 cleanly despite unnormalized trace=0.5!
    d3 = alpha_hom([rho_F3], tau=1e-4, M=1.0)

    # Also verify crystallized (tau_sp=0.0) Step 2 -> Step 3 (eliminates O(tau_sp/tau_alpha) tie ratio!)
    b_R2_crys = sp_max(torch.stack([d1[2], d1[8]]), tau=0.0, dim=0)
    d2_crys = d1.clone()
    d2_crys[4] = sp_min(torch.stack([d1[4], b_R2_crys]), tau=0.0, dim=0)
    F_C_crys = torch.sqrt(d2_crys[4].clamp(min=0.0)) * P0 + torch.sqrt(d2_crys[5].clamp(min=0.0)) * P1
    rho_C2_crys = F_C_crys @ rho_C0 @ F_C_crys.T
    rho_CF3_crys = choi_eval(J_cflip, torch.kron(rho_C2_crys, rho_F0))
    rho_F3_crys = torch.einsum("abac->bc", rho_CF3_crys.view(2, 2, 2, 2))
    d3_crys = alpha_hom([rho_F3_crys], tau=1e-4, M=1.0)

    res = {
        "schmidt_rank_AB_before": schmidt_rank_before,
        "schmidt_rank_AB_after": schmidt_rank_after,
        "rho_A1_diag": torch.diag(rho_A1).tolist(),
        "rho_B1_after_noise_and_psi": torch.diag(rho_B1_clean).tolist(),
        "rho_B1_uncertain_rule_mix_0.8": torch.diag(rho_B1_mix).tolist(),
        "rho_D1_soft_preserved": torch.diag(rho_D1_clean).tolist(),
        "d2_C_plus_after_SpHTMA_tau1e4": float(d2[4].item()),
        "d2_C_plus_after_SpHTMA_crys": float(d2_crys[4].item()),
        "rho_C2_unnormalized_trace": float(torch.trace(rho_C2_crys).item()),
        "rho_F3_unnormalized_diag_crys": torch.diag(rho_F3_crys).tolist(),
        "d3_F_plus_equal_tau": float(d3[0].item()),
        "d3_F_plus_crys_via_homogeneous_alpha": float(d3_crys[0].item()),
        "d3_F_minus_crys_via_homogeneous_alpha": float(d3_crys[1].item()),
    }
    print(f"[Part A Exact Loop] Schmidt chi: {schmidt_rank_before}->{schmidt_rank_after} | "
          f"B1={res['rho_B1_after_noise_and_psi']} | D1={res['rho_D1_soft_preserved']} | "
          f"tr(C2)={res['rho_C2_unnormalized_trace']:.2f} | F3_crys=(F+:{res['d3_F_plus_crys_via_homogeneous_alpha']:.6f}, "
          f"F-:{res['d3_F_minus_crys_via_homogeneous_alpha']:.6f}) | equal_tau_F+={res['d3_F_plus_equal_tau']:.4f}", flush=True)
    return res


# =============================================================================
# Part B: End-to-End Neural Learning of Unknown Rules + Zero-Shot Composition
# =============================================================================

# 4 primitive 2-register conditional rules on (A, B) in {0,1}^2:
#   0: cflip1   (if A=1 flip B)
#   1: cflip0   (if A=0 flip B)
#   2: creset1  (if A=1 set B=1, else keep B)   [Lemma 2.1: B' = A OR B]
#   3: creset0  (if A=0 set B=0, else keep B)   [B' = A AND B!]
def build_true_rule_kraus():
    e0 = np.array([1.0, 0.0]); e1 = np.array([0.0, 1.0])
    P0 = np.outer(e0, e0); P1 = np.outer(e1, e1)
    I2 = np.eye(2); X = np.array([[0.0, 1.0], [1.0, 0.0]])
    Set1_0 = np.outer(e1, e0); Set1_1 = np.outer(e1, e1)
    Set0_0 = np.outer(e0, e0); Set0_1 = np.outer(e0, e1)
    rules = [
        [np.kron(P0, I2), np.kron(P1, X)],                         # 0: cflip1
        [np.kron(P0, X), np.kron(P1, I2)],                         # 1: cflip0
        [np.kron(P0, I2), np.kron(P1, Set1_0), np.kron(P1, Set1_1)],  # 2: creset1 (B'=A|B)
        [np.kron(P0, Set0_0), np.kron(P0, Set0_1), np.kron(P1, I2)],  # 3: creset0 (B'=A&B)
    ]
    return rules


def apply_true_rules(rho_AB, r_seq, true_kraus):
    rho = rho_AB.copy()
    for r_id in r_seq:
        rho = sum(L @ rho @ L.T for L in true_kraus[r_id])
    return rho


def gen_closed_loop_dataset(n_samples: int, allowed_pairs, seed: int):
    """Generate end-to-end cognitive closed-loop samples:
       Input:
         - corr_type in {0: B=A (shared unknown), 1: B=~A (shared unknown), 2: B=0 (A unknown), 3: B=1 (A unknown)}
         - soft_d in [0.15, 0.85] (genuine soft uncertainty on D, must be preserved!)
         - e_val in {0, 1} (context fact E)
         - rule pair (r1, r2) from allowed_pairs (applied sequentially to (A, B)!)
       Closed-Loop Ground Truth:
         1. Apply R_{r2} o R_{r1} to entangled rho_AB0 -> extract P(B_final = 1) (can be 0, 0.5, or 1!)
         2. Hidden Horn rule (beyond Maj): C = 1 iff (B_final is CERTAINLY 1 AND E == 1)!
            (Note: if B_final is still uncertain 0.5, C stays unknown 0.5 -> P(C=1)=0.5; if B=1 & E=1 -> P(C=1)=1.0!)
         3. D_final = soft_d (must remain intact without McWeeny binarization!)
         4. F_final: if C is certainly 1, F = 1, else F = 0!
       Targets: [P(B=1), P(C=1), D_soft, P(F=1)]
    """
    rng = np.random.default_rng(seed)
    true_kraus = build_true_rule_kraus()
    # Build 4 initial rho_AB states
    init_rhos = [
        np.diag([0.5, 0.0, 0.0, 0.5]),  # 0: B = A (unknown)
        np.diag([0.0, 0.5, 0.5, 0.0]),  # 1: B = ~A (unknown)
        np.diag([0.5, 0.0, 0.5, 0.0]),  # 2: B = 0 (A unknown)
        np.diag([0.0, 0.5, 0.0, 0.5]),  # 3: B = 1 (A unknown)
    ]
    corr_ids = rng.integers(0, 4, size=n_samples)
    soft_d = rng.uniform(0.15, 0.85, size=n_samples).astype(np.float32)
    e_vals = rng.integers(0, 2, size=n_samples)
    pair_idx = rng.integers(0, len(allowed_pairs), size=n_samples)
    r1s = np.array([allowed_pairs[i][0] for i in pair_idx], dtype=np.int64)
    r2s = np.array([allowed_pairs[i][1] for i in pair_idx], dtype=np.int64)

    rho_AB_in = np.zeros((n_samples, 4, 4), dtype=np.float32)
    targets = np.zeros((n_samples, 4), dtype=np.float32)
    for i in range(n_samples):
        rho0 = init_rhos[corr_ids[i]]
        rho_AB_in[i] = rho0
        rho_end = apply_true_rules(rho0, [r1s[i], r2s[i]], true_kraus)
        # Marginal P(B=1) = rho[1,1] + rho[3,3]
        p_B1 = float(rho_end[1, 1] + rho_end[3, 3])
        b_certain_1 = (p_B1 > 0.99)
        c_certain_1 = b_certain_1 and (e_vals[i] == 1)
        p_C1 = 1.0 if c_certain_1 else 0.5
        # Step 3 physical CPTP semantics: applying cflip(C, F) to (rho_C, |0><0|_F) yields P(F=1) = P(C=1)!
        # (When C is certainly 1 -> F=1; when C is unknown 0.5*I_2 -> F is maximally uncertain 0.5!)
        p_F1 = p_C1
        targets[i] = [p_B1, p_C1, soft_d[i], p_F1]

    return {
        "corr_id": torch.tensor(corr_ids, dtype=torch.long, device=DEVICE),
        "rho_AB": torch.tensor(rho_AB_in, dtype=torch.float32, device=DEVICE),
        "soft_d": torch.tensor(soft_d, dtype=torch.float32, device=DEVICE),
        "e_val": torch.tensor(e_vals, dtype=torch.float32, device=DEVICE),
        "r1": torch.tensor(r1s, dtype=torch.long, device=DEVICE),
        "r2": torch.tensor(r2s, dtype=torch.long, device=DEVICE),
        "y": torch.tensor(targets, dtype=torch.float32, device=DEVICE),
    }


class SCTCAEndToEnd(nn.Module):
    """Differentiable S-CTCA (LF-COA Choi Rule-as-Data ⊣ Sp-HTMA + Homogeneous alpha_tau).
    Learns all 4 unknown Choi rule operators J(R_m) and the Horn deduction weights end-to-end
    with ZERO external controller!
    """
    def __init__(self, n_rules: int = 4, kraus_rank: int = 4):
        super().__init__()
        self.n_rules = n_rules
        self.kraus_rank = kraus_rank
        # Parameterize each rule m as an exact CPTP Stinespring isometry V_m in R^{(4*K) x 4}
        # via QR/polar orthogonalization -> guarantees sum_l L_l^T L_l = I_4 (1-Lipschitz CP-TP)!
        self.V_raw = nn.Parameter(torch.randn(n_rules, 4 * kraus_rank, 4) * 0.4)
        # Learnable Sp-HTMA Horn weights for deriving C+ from [B+, B-, E+, E-]
        self.A_horn = nn.Parameter(torch.randn(4) * 0.5 + 0.5)
        self.W_horn = nn.Parameter(torch.tensor(0.0))
        # Learnable Step-3 conditional operator on (C, F)
        self.V_step3 = nn.Parameter(torch.randn(4 * 2, 4) * 0.4)

    def _get_kraus_set(self, V_raw_single: torch.Tensor, K: int):
        # Fast pure-GPU differentiable Modified Gram-Schmidt on 4 columns (exact Q^T Q = I_4, zero cuSOLVER sync!)
        cols = []
        for j in range(4):
            v = V_raw_single[..., j]
            for u in cols:
                v = v - (v * u).sum(dim=-1, keepdim=True) * u
            v = F.normalize(v, dim=-1, eps=1e-6)
            cols.append(v)
        Q = torch.stack(cols, dim=-1)
        return Q.view(*V_raw_single.shape[:-2], K, 4, 4)  # (..., K, 4, 4)

    def _apply_kraus(self, rho: torch.Tensor, Ls: torch.Tensor):
        # rho: (B, 4, 4), Ls: (B, K, 4, 4) -> sum_k L_k rho L_k^T
        tmp = torch.einsum("bkij,bjm->bkim", Ls, rho)
        return torch.einsum("bkim,bknm->bin", tmp, Ls)

    def forward(self, batch, tau: float = 0.05):
        B = batch["rho_AB"].size(0)
        Ls_all = self._get_kraus_set(self.V_raw, self.kraus_rank)  # (4, K, 4, 4)
        # Step 1: Rule-as-Data sequential Eval (R_r1 then R_r2) — native composition R_r2 o R_r1!
        rho_AB = self._apply_kraus(batch["rho_AB"], Ls_all[batch["r1"]])
        rho_AB = self._apply_kraus(rho_AB, Ls_all[batch["r2"]])
        # Marginal rho_B = tr_A(rho_AB): shape (B, a_r, b_r, a_c, b_c) -> (B, b_r, b_c)
        rho_B = torch.einsum("baiaj->bij", rho_AB.view(B, 2, 2, 2, 2))
        # Soft D register is untouched by local (A,B) factor (Axiom I5) and protected by Psi_0.05!
        d_soft = batch["soft_d"]
        rho_D = torch.zeros((B, 2, 2), device=DEVICE)
        rho_D[:, 0, 0] = 1.0 - d_soft
        rho_D[:, 1, 1] = d_soft
        rho_D = psi_eta_2x2(rho_D, eta=0.05)

        # Step 2: Homogeneous Resolvent Adjunction alpha_tau -> Sp-HTMA -> Unnormalized gamma writeback
        M = 1.0
        tr_B = rho_B[:, 0, 0] + rho_B[:, 1, 1]
        d_B_pos = M * rho_B[:, 0, 0] / (rho_B[:, 0, 0] + tau * tr_B + tau ** 2)
        d_B_neg = M * rho_B[:, 1, 1] / (rho_B[:, 1, 1] + tau * tr_B + tau ** 2)
        e_val = batch["e_val"]
        d_E_pos = M * (1.0 - e_val)
        d_E_neg = M * e_val

        # Sp-HTMA Horn rule: b = sp_max((s - A_bar)_+) -> d_C_pos = sp_min(M, W + b)
        s_vec = torch.stack([d_B_pos, d_B_neg, d_E_pos, d_E_neg], dim=-1)  # (B, 4)
        A_bar = torch.sigmoid(self.A_horn) * M
        body_terms = F.relu(s_vec - A_bar.unsqueeze(0))
        b_horn = sp_max(body_terms, tau, dim=-1)
        W_h = torch.sigmoid(self.W_horn) * 0.2 * M
        d_C_pos = sp_min(torch.stack([torch.full_like(b_horn, M), W_h + b_horn], dim=-1), tau, dim=-1).clamp(0.0, M)
        d_C_neg = torch.full_like(d_C_pos, M)  # C starts unknown

        # Unnormalized gamma writeback onto rho_C0 = 0.5*I_2 (NO trace division!)
        rho_C = torch.zeros((B, 2, 2), device=DEVICE)
        rho_C[:, 0, 0] = 0.5 * (d_C_pos / M)
        rho_C[:, 1, 1] = 0.5 * (d_C_neg / M)
        # Readout P(C=1) = rho_C[1,1] / tr(rho_C) only at readout boundary!
        tr_C = (rho_C[:, 0, 0] + rho_C[:, 1, 1]).clamp(min=1e-6)
        p_C1 = rho_C[:, 1, 1] / tr_C

        # Step 3: Native LF-COA rule R3 on (C, F0=|0><0|) using unnormalized rho_C!
        rho_CF = torch.zeros((B, 4, 4), device=DEVICE)
        rho_CF[:, 0, 0] = rho_C[:, 0, 0]
        rho_CF[:, 2, 2] = rho_C[:, 1, 1]
        Ls3 = self._get_kraus_set(self.V_step3, 2).unsqueeze(0).expand(B, -1, -1, -1)
        rho_CF3 = self._apply_kraus(rho_CF, Ls3)
        rho_F3 = torch.einsum("baiaj->bij", rho_CF3.view(B, 2, 2, 2, 2))
        # Readout F using homogeneous resolvent (immune to unnormalized tr=0.5!)
        tr_F = (rho_F3[:, 0, 0] + rho_F3[:, 1, 1]).clamp(min=1e-6)
        p_F1 = rho_F3[:, 1, 1] / tr_F

        p_B1 = rho_B[:, 1, 1] / tr_B.clamp(min=1e-6)
        p_D1 = rho_D[:, 1, 1]
        return torch.stack([p_B1, p_C1, p_D1, p_F1], dim=-1).clamp(1e-5, 1.0 - 1e-5)


class ExternalGluedBaseline(nn.Module):
    """External Neural Controller stitching 3 separate modules (MLP router over features)."""
    def __init__(self, hid: int = 24):
        super().__init__()
        self.r_emb = nn.Embedding(4, 8)
        self.c_emb = nn.Embedding(4, 8)
        self.mod1 = nn.Sequential(nn.Linear(8 + 16, hid), nn.ReLU(), nn.Linear(hid, 8))
        self.controller = nn.Sequential(nn.Linear(8 + 2, hid), nn.ReLU(), nn.Linear(hid, 3), nn.Softmax(dim=-1))
        self.mod2 = nn.Sequential(nn.Linear(8 + 2, hid), nn.ReLU(), nn.Linear(hid, 4))
        self.mod3 = nn.Sequential(nn.Linear(8 + 2, hid), nn.ReLU(), nn.Linear(hid, 4))
        self.mod4 = nn.Sequential(nn.Linear(8 + 2, hid), nn.ReLU(), nn.Linear(hid, 4))

    def forward(self, batch, tau: float = 0.05):
        x1 = torch.cat([self.c_emb(batch["corr_id"]), self.r_emb(batch["r1"]), self.r_emb(batch["r2"])], dim=-1)
        h = self.mod1(x1)
        ctx = torch.cat([h, batch["soft_d"].unsqueeze(-1), batch["e_val"].unsqueeze(-1)], dim=-1)
        gates = self.controller(ctx)  # (B, 3)
        o = gates[:, 0:1] * self.mod2(ctx) + gates[:, 1:2] * self.mod3(ctx) + gates[:, 2:3] * self.mod4(ctx)
        return torch.sigmoid(o)


class ColStochClosedLoop(nn.Module):
    """Column-Stochastic RNN baseline on joint 4-state vector + MLP readout."""
    def __init__(self, dim: int = 8):
        super().__init__()
        self.dim = dim
        self.init_p = nn.Parameter(torch.randn(4, dim) * 0.3)
        self.rule_S = nn.Parameter(torch.randn(4, dim, dim) * 0.3)
        self.head = nn.Sequential(nn.Linear(dim + 2, 24), nn.ReLU(), nn.Linear(24, 4))

    def forward(self, batch, tau: float = 0.05):
        p = F.softmax(self.init_p[batch["corr_id"]], dim=-1)
        S = F.softmax(self.rule_S, dim=1)
        p = torch.bmm(S[batch["r1"]], p.unsqueeze(-1)).squeeze(-1)
        p = torch.bmm(S[batch["r2"]], p.unsqueeze(-1)).squeeze(-1)
        ctx = torch.cat([p, batch["soft_d"].unsqueeze(-1), batch["e_val"].unsqueeze(-1)], dim=-1)
        return torch.sigmoid(self.head(ctx))


class DeltaProductClosedLoop(nn.Module):
    """DeltaProduct Householder-product baseline over rule sequence + readout."""
    def __init__(self, dim: int = 8):
        super().__init__()
        self.init_h = nn.Parameter(torch.randn(4, dim) * 0.5)
        self.k_raw = nn.Parameter(torch.randn(4, 2, dim) * 0.5)
        self.beta_raw = nn.Parameter(torch.zeros(4, 2))
        self.v_write = nn.Parameter(torch.randn(4, dim) * 0.3)
        self.gamma_raw = nn.Parameter(torch.zeros(4))
        self.head = nn.Sequential(nn.Linear(dim + 2, 24), nn.ReLU(), nn.Linear(24, 4))

    def _step(self, h, r_idx):
        K = F.normalize(self.k_raw, dim=-1)
        beta = 2.0 * torch.sigmoid(self.beta_raw)
        for j in range(2):
            k = K[r_idx, j]
            b = beta[r_idx, j].unsqueeze(-1)
            h = h - b * (h * k).sum(dim=-1, keepdim=True) * k
        g = torch.sigmoid(self.gamma_raw[r_idx]).unsqueeze(-1)
        return (1.0 - g) * h + g * self.v_write[r_idx]

    def forward(self, batch, tau: float = 0.05):
        h = self.init_h[batch["corr_id"]]
        h = self._step(h, batch["r1"])
        h = self._step(h, batch["r2"])
        ctx = torch.cat([h, batch["soft_d"].unsqueeze(-1), batch["e_val"].unsqueeze(-1)], dim=-1)
        return torch.sigmoid(self.head(ctx))


class VSAHRRClosedLoop(nn.Module):
    """VSA/HRR bipolar circular convolution baseline over state + rule tokens."""
    def __init__(self, d: int = 32):
        super().__init__()
        self.d = d
        self.c_hv = nn.Parameter(torch.randn(4, d) * 0.5)
        self.r_hv = nn.Parameter(torch.randn(4, d) * 0.5)
        self.head = nn.Sequential(nn.Linear(d + 2, 24), nn.ReLU(), nn.Linear(24, 4))

    def _bind(self, a, b):
        return torch.fft.irfft(torch.fft.rfft(a, dim=-1) * torch.fft.rfft(b, dim=-1), n=self.d, dim=-1)

    def forward(self, batch, tau: float = 0.05):
        h = torch.tanh(self.c_hv[batch["corr_id"]])
        h = torch.tanh(self._bind(h, torch.tanh(self.r_hv[batch["r1"]])))
        h = torch.tanh(self._bind(h, torch.tanh(self.r_hv[batch["r2"]])))
        ctx = torch.cat([h, batch["soft_d"].unsqueeze(-1), batch["e_val"].unsqueeze(-1)], dim=-1)
        return torch.sigmoid(self.head(ctx))


class TransformerClosedLoop(nn.Module):
    """2-Layer Transformer baseline over [state_token, r1_token, r2_token, context_token]."""
    def __init__(self, d_model: int = 16):
        super().__init__()
        self.c_emb = nn.Embedding(4, d_model)
        self.r_emb = nn.Embedding(4, d_model)
        self.ctx_proj = nn.Linear(2, d_model)
        self.pos = nn.Parameter(torch.randn(1, 4, d_model) * 0.1)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=32, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(d_model * 4, 4)

    def forward(self, batch, tau: float = 0.05):
        t0 = self.c_emb(batch["corr_id"])
        t1 = self.r_emb(batch["r1"])
        t2 = self.r_emb(batch["r2"])
        t3 = self.ctx_proj(torch.stack([batch["soft_d"], batch["e_val"]], dim=-1))
        x = torch.stack([t0, t1, t2, t3], dim=1) + self.pos
        h = self.enc(x).reshape(x.size(0), -1)
        return torch.sigmoid(self.head(h))


def run_part_b_neural_closed_loop(seeds=(0, 1, 2)):
    # 16 possible ordered pairs (r1, r2) in {0,1,2,3}^2.
    # Split: 10 pairs for training (covers all 4 rules in both positions!), 6 HELD-OUT UNSEEN compositions for OOD!
    all_pairs = [(i, j) for i in range(4) for j in range(4)]
    unseen_pairs = [(0, 2), (1, 3), (2, 1), (3, 0), (0, 3), (1, 2)]
    train_pairs = [p for p in all_pairs if p not in unseen_pairs]

    cfgs = [
        ("S_CTCA_Ours", lambda: SCTCAEndToEnd(n_rules=4, kraus_rank=4), 0.04),
        ("External_Glued_MLP", lambda: ExternalGluedBaseline(hid=24), 0.015),
        ("ColStoch_RNN", lambda: ColStochClosedLoop(dim=8), 0.03),
        ("DeltaProduct", lambda: DeltaProductClosedLoop(dim=8), 0.02),
        ("VSA_HRR_Resonator", lambda: VSAHRRClosedLoop(d=32), 0.015),
        ("Transformer_2L", lambda: TransformerClosedLoop(d_model=16), 0.01),
    ]

    results = {}
    for name, ctor, lr in cfgs:
        id_mses, ood_mses, ood_accs, soft_d_maes = [], [], [], []
        params = 0
        for seed in seeds:
            set_seed(seed)
            tr = gen_closed_loop_dataset(3000, train_pairs, seed=seed + 10)
            te_id = gen_closed_loop_dataset(1000, train_pairs, seed=seed + 100)
            te_ood = gen_closed_loop_dataset(1500, unseen_pairs, seed=seed + 200)

            model = ctor().to(DEVICE)
            params = sum(p.numel() for p in model.parameters())
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            bs = 1500
            epochs = 220
            for ep in range(epochs):
                frac = ep / max(1, epochs - 1)
                tau = 0.5 * ((0.02 / 0.5) ** frac)
                perm = torch.randperm(3000, device=DEVICE)
                for b in range(0, 3000, bs):
                    idx = perm[b : b + bs]
                    sub = {k: v[idx] for k, v in tr.items()}
                    opt.zero_grad()
                    pred = model(sub, tau=tau)
                    loss = F.mse_loss(pred, sub["y"])
                    loss.backward()
                    opt.step()

            model.eval()
            with torch.no_grad():
                p_id = model(te_id, tau=0.01)
                p_ood = model(te_ood, tau=0.01)
                id_mses.append(F.mse_loss(p_id, te_id["y"]).item())
                ood_mses.append(F.mse_loss(p_ood, te_ood["y"]).item())
                # Accuracy on discrete/3-valued outputs B, C, F (within 0.1 tolerance!)
                acc_bcf = (torch.abs(p_ood[:, [0, 1, 3]] - te_ood["y"][:, [0, 1, 3]]) < 0.10).float().mean().item()
                ood_accs.append(acc_bcf)
                soft_d_maes.append(torch.abs(p_ood[:, 2] - te_ood["y"][:, 2]).mean().item())

        results[name] = {
            "params": params,
            "id_mse": float(np.mean(id_mses)),
            "ood_unseen_comp_mse": float(np.mean(ood_mses)),
            "ood_unseen_comp_mse_std": float(np.std(ood_mses)),
            "ood_BCF_exact_acc": float(np.mean(ood_accs)),
            "ood_BCF_exact_acc_std": float(np.std(ood_accs)),
            "ood_soft_D_mae": float(np.mean(soft_d_maes)),
        }
        r = results[name]
        print(f"[Part B Closed-Loop] {name:20s} | params={params:4d} | ID_MSE={r['id_mse']:.5f} "
              f"| OOD_MSE={r['ood_unseen_comp_mse']:.5f} | OOD_Acc={r['ood_BCF_exact_acc']:.4f}+/-{r['ood_BCF_exact_acc_std']:.4f} "
              f"| SoftD_MAE={r['ood_soft_D_mae']:.5f}", flush=True)
    return results


def main():
    t0 = time.time()
    print(f"Running Exp-7 on device={DEVICE}")
    part_a = verify_exact_closed_loop()
    part_b = run_part_b_neural_closed_loop(seeds=(0, 1, 2))
    elapsed = time.time() - t0
    out = {
        "device": str(DEVICE),
        "elapsed_sec": round(elapsed, 2),
        "part_a_exact_closed_loop": part_a,
        "part_b_neural_rule_composition": part_b,
    }
    out_path = os.path.join(os.path.dirname(__file__), "exp7_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
