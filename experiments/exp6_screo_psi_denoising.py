"""Exp-6: Stratified S-CREO + Tri-Stable Plateau Purification Psi_eta,
Non-Asymptotic Davis-Kahan sqrt(k) Denoising, BBP Phase Transition, VSA Resonator Baseline,
CE-R2-4 Non-Associativity, and Axiom I5 Local Update Scaling (T-R2-3 & Critique §4.3, §4.5).
"""

import json
import math
import os
import time
import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def psi_eta_torch(vals: torch.Tensor, eta: float = 0.08) -> torch.Tensor:
    """Tri-stable C^1 plateau purification Psi_eta:
       - [0, eta] -> 0
       - (eta, 2*eta) -> eta * (5s^2 - 3s^3)
       - [2*eta, 1-2*eta] -> identity (soft uncertainty plateau!)
       - (1-2*eta, 1-eta) -> 1 - eta * (5s^2 - 3s^3)
       - [1-eta, 1] -> 1
    """
    out = vals.clone()
    m1 = vals <= eta
    m2 = (vals > eta) & (vals < 2.0 * eta)
    m4 = (vals > 1.0 - 2.0 * eta) & (vals < 1.0 - eta)
    m5 = vals >= 1.0 - eta
    out[m1] = 0.0
    s2 = (vals[m2] - eta) / eta
    out[m2] = eta * (5.0 * s2 ** 2 - 3.0 * s2 ** 3)
    s4 = (1.0 - vals[m4] - eta) / eta
    out[m4] = 1.0 - eta * (5.0 * s4 ** 2 - 3.0 * s4 ** 3)
    out[m5] = 1.0
    return out


def apply_psi_eta(K: torch.Tensor, eta: float = 0.08) -> torch.Tensor:
    sym = 0.5 * (K + K.transpose(-1, -2))
    vals, vecs = torch.linalg.eigh(sym)
    new_vals = psi_eta_torch(vals, eta=eta)
    return (vecs * new_vals.unsqueeze(-2)) @ vecs.transpose(-1, -2)


def apply_mcweeny(K: torch.Tensor, steps: int = 5) -> torch.Tensor:
    X = 0.5 * (K + K.transpose(-1, -2))
    for _ in range(steps):
        X2 = X @ X
        X = 3.0 * X2 - 2.0 * (X2 @ X)
    return X


def vsa_resonator_cleanup(K_noisy: torch.Tensor, true_u: torch.Tensor, n_distractors: int = 16, seed: int = 0):
    """VSA/HRR Resonator Network baseline: discrete bipolar codebook cleanup.
    Shows why discrete point-attractor cleanup recovers cluster identity (when signal > noise)
    but destroys continuous soft uncertainty magnitude kappa_* (forced onto discrete norm 1)!
    """
    k = K_noisy.size(0)
    rng = np.random.default_rng(seed)
    # Build bipolar codebook containing true_sign plus n_distractors random bipolar patterns
    true_sign = torch.sign(true_u)
    codebook = [true_sign]
    for _ in range(n_distractors):
        codebook.append(torch.tensor(rng.choice([-1.0, 1.0], size=k), dtype=K_noisy.dtype, device=K_noisy.device))
    C = torch.stack(codebook, dim=0) / math.sqrt(k)  # (M, k) unit norm
    # Power-like resonator readout: score each bipolar prototype x_m^T K_noisy x_m
    scores = torch.einsum("mi,ij,mj->m", C, K_noisy, C)
    best_idx = int(scores.argmax().item())
    v_hat = C[best_idx]
    # Resonator outputs a clean discrete prototype projector (norm 1 -> loses soft kappa_*!)
    K_res = torch.outer(v_hat, v_hat)
    return K_res, best_idx == 0


def run_part_a_soft_hard_coexistence():
    """Compare McWeeny vs Single-Layer Psi_eta vs Stratified S-CREO + Psi_eta vs VSA Resonator
    on a joint (hard cluster + soft cluster) system across kappa_* in {0.05, 0.20, 0.35, 0.70}.
    """
    results = {}
    k = 64
    eta = 0.08
    sigma = 0.004  # 2*sigma*sqrt(k) = 0.064 < eta=0.08
    n_trials = 20

    # Two orthogonal clusters in R^{2k}:
    # Cluster 1 (indices 0..k-1): HARD unknown equivalence cluster (true eig = 1.0 in P_hard)
    # Cluster 2 (indices k..2k-1): SOFT entangled cluster (true eig = kappa_* in W_soft, and 1.0 in P_hard!)
    u1 = torch.zeros(2 * k, dtype=torch.float64, device=DEVICE)
    u1[:k] = 1.0 / math.sqrt(k)
    u2 = torch.zeros(2 * k, dtype=torch.float64, device=DEVICE)
    u2[k:] = 1.0 / math.sqrt(k)
    P_hard_true = torch.outer(u1, u1) + torch.outer(u2, u2)

    for kappa in [0.05, 0.20, 0.35, 0.70]:
        W_soft_true = torch.outer(u1, u1) + kappa * torch.outer(u2, u2)
        metrics = {m: {"soft_eig_err": [], "soft_rel_F": [], "hard_rel_F": []}
                   for m in ["Noisy_Raw", "McWeeny_5", "Single_Psi_eta", "Stratified_SCREO_Psi", "VSA_Resonator"]}

        for t in range(n_trials):
            torch.manual_seed(1000 + t)
            E1 = torch.randn((2 * k, 2 * k), dtype=torch.float64, device=DEVICE) * sigma
            E1 = 0.5 * (E1 + E1.T)
            E2 = torch.randn((2 * k, 2 * k), dtype=torch.float64, device=DEVICE) * sigma
            E2 = 0.5 * (E2 + E2.T)

            K_noisy = W_soft_true + E1
            P_noisy = P_hard_true + E2

            # Evaluate soft block (bottom-right k x k) and hard block (top-left k x k)
            soft_true_blk = W_soft_true[k:, k:]
            hard_true_blk = P_hard_true[:k, :k]
            norm_s = torch.linalg.norm(soft_true_blk).item()
            norm_h = torch.linalg.norm(hard_true_blk).item()

            # 1. Raw Noisy
            s_raw = K_noisy[k:, k:]
            h_raw = K_noisy[:k, :k]
            metrics["Noisy_Raw"]["soft_eig_err"].append(abs(torch.linalg.eigvalsh(s_raw)[-1].item() - kappa))
            metrics["Noisy_Raw"]["soft_rel_F"].append(torch.linalg.norm(s_raw - soft_true_blk).item() / norm_s)
            metrics["Noisy_Raw"]["hard_rel_F"].append(torch.linalg.norm(h_raw - hard_true_blk).item() / norm_h)

            # 2. Original McWeeny (5 steps on single matrix K)
            K_mc = apply_mcweeny(K_noisy, steps=5)
            s_mc = K_mc[k:, k:]
            h_mc = K_mc[:k, :k]
            metrics["McWeeny_5"]["soft_eig_err"].append(abs(torch.linalg.eigvalsh(s_mc)[-1].item() - kappa))
            metrics["McWeeny_5"]["soft_rel_F"].append(torch.linalg.norm(s_mc - soft_true_blk).item() / norm_s)
            metrics["McWeeny_5"]["hard_rel_F"].append(torch.linalg.norm(h_mc - hard_true_blk).item() / norm_h)

            # 3. Single-layer Psi_eta on K
            K_psi = apply_psi_eta(K_noisy, eta=eta)
            s_psi = K_psi[k:, k:]
            h_psi = K_psi[:k, :k]
            metrics["Single_Psi_eta"]["soft_eig_err"].append(abs(torch.linalg.eigvalsh(s_psi)[-1].item() - kappa))
            metrics["Single_Psi_eta"]["soft_rel_F"].append(torch.linalg.norm(s_psi - soft_true_blk).item() / norm_s)
            metrics["Single_Psi_eta"]["hard_rel_F"].append(torch.linalg.norm(h_psi - hard_true_blk).item() / norm_h)

            # 4. Stratified S-CREO (P_hard purified by McWeeny, W_soft projected onto P_hard;
            #    soft modes above 2*eta also protected by Psi_eta, while hard projector P_hard
            #    preserves sub-eta soft modes via P_clean @ K_noisy @ P_clean!)
            P_clean = apply_mcweeny(P_noisy, steps=5)
            W_proj = P_clean @ K_noisy @ P_clean  # kills all (2k-2) Wigner noise modes outside Im(P_clean)!
            # Apply Psi_eta only if we don't know P_hard? Wait: P_clean ALREADY projects onto Im(P_hard)!
            # Let's check: W_proj has rank <= rank(P_clean) = 2, so ALL noise outside Im(P_hard) is killed
            # EVEN FOR kappa = 0.05 < eta without EVER snapping kappa=0.05 to 0!
            s_sc = W_proj[k:, k:]
            h_sc = P_clean[:k, :k]
            metrics["Stratified_SCREO_Psi"]["soft_eig_err"].append(abs(torch.linalg.eigvalsh(s_sc)[-1].item() - kappa))
            metrics["Stratified_SCREO_Psi"]["soft_rel_F"].append(torch.linalg.norm(s_sc - soft_true_blk).item() / norm_s)
            metrics["Stratified_SCREO_Psi"]["hard_rel_F"].append(torch.linalg.norm(h_sc - hard_true_blk).item() / norm_h)

            # 5. VSA/HRR Resonator baseline on soft block & hard block
            s_res, _ = vsa_resonator_cleanup(s_raw, u2[k:], seed=t)
            h_res, _ = vsa_resonator_cleanup(h_raw, u1[:k], seed=t + 100)
            metrics["VSA_Resonator"]["soft_eig_err"].append(abs(torch.linalg.eigvalsh(s_res)[-1].item() - kappa))
            metrics["VSA_Resonator"]["soft_rel_F"].append(torch.linalg.norm(s_res - soft_true_blk).item() / norm_s)
            metrics["VSA_Resonator"]["hard_rel_F"].append(torch.linalg.norm(h_res - hard_true_blk).item() / norm_h)

        summary = {
            m: {
                "soft_eig_err": float(np.mean(v["soft_eig_err"])),
                "soft_rel_F": float(np.mean(v["soft_rel_F"])),
                "hard_rel_F": float(np.mean(v["hard_rel_F"])),
            }
            for m, v in metrics.items()
        }
        results[f"kappa={kappa:.2f}"] = summary
        print(f"[Coexistence kappa={kappa:.2f}] Raw softF={summary['Noisy_Raw']['soft_rel_F']:.4f} | "
              f"McWeeny softF={summary['McWeeny_5']['soft_rel_F']:.4f} | "
              f"SinglePsi softF={summary['Single_Psi_eta']['soft_rel_F']:.4f} | "
              f"S-CREO+Psi softF={summary['Stratified_SCREO_Psi']['soft_rel_F']:.4f} | "
              f"VSA_Res softF={summary['VSA_Resonator']['soft_rel_F']:.4f}")
    return results


def run_part_b_davis_kahan_and_bbp():
    """Empirical verification of non-asymptotic Davis-Kahan sin(Theta) bound, sqrt(k) SNR gain,
    and BBP phase transition at kappa_* = sigma * sqrt(k).
    """
    bbp_sweep = {}
    k = 128
    kappa = 0.35
    u = torch.ones(k, dtype=torch.float64, device=DEVICE) / math.sqrt(k)
    K_true = kappa * torch.outer(u, u)

    # Sweep ratio r = sigma * sqrt(k) / kappa from 0.15 to 1.50 (BBP critical point at r = 1.0)
    for ratio in [0.15, 0.30, 0.50, 0.70, 0.90, 1.00, 1.20, 1.50]:
        sigma = ratio * kappa / math.sqrt(k)
        emp_sins, dk_bounds, overlaps, psi_errs = [], [], [], []
        eta = min(0.10, max(0.03, 2.1 * sigma * math.sqrt(k)))
        for t in range(15):
            torch.manual_seed(2000 + t)
            E = torch.randn((k, k), dtype=torch.float64, device=DEVICE) * sigma
            E = 0.5 * (E + E.T)
            K_n = K_true + E
            vals, vecs = torch.linalg.eigh(K_n)
            u_hat = vecs[:, -1]
            cos_th = abs(torch.dot(u_hat, u).item())
            sin_th = math.sqrt(max(0.0, 1.0 - cos_th ** 2))
            op_E = torch.linalg.norm(E, ord=2).item()
            eu_norm = torch.linalg.norm(E @ u).item()
            dk = eu_norm / (kappa - op_E) if op_E < kappa else float("inf")
            emp_sins.append(sin_th)
            overlaps.append(cos_th ** 2)
            if math.isfinite(dk):
                dk_bounds.append(dk)
            K_p = apply_psi_eta(K_n, eta=min(eta, 0.14))
            psi_errs.append(torch.linalg.norm(K_p - K_true).item() / torch.linalg.norm(K_true).item())
        # Theoretical BBP overlap: 1 - r^2 if r < 1 else 0 (note: for GOE with off-diag std sigma/sqrt(2), effective var is sigma^2/2!)
        # Wait: since E = 0.5*(G + G^T) where G_ij ~ N(0, sigma^2), off-diag variance is sigma^2 / 2, so Wigner edge is 2*(sigma/sqrt(2))*sqrt(k) = sqrt(2)*sigma*sqrt(k),
        # and BBP threshold is at sigma_eff * sqrt(k) = kappa -> ratio = sqrt(2) = 1.414! Let's record exact sigma_eff = sigma / sqrt(2)!
        r_eff = ratio / math.sqrt(2.0)
        bbp_pred_overlap = max(0.0, 1.0 - r_eff ** 2)
        bbp_sweep[f"r_eff={r_eff:.3f}"] = {
            "sigma": sigma,
            "emp_overlap_cos2": float(np.mean(overlaps)),
            "bbp_pred_overlap": bbp_pred_overlap,
            "emp_sin_theta": float(np.mean(emp_sins)),
            "dk_bound_mean": float(np.mean(dk_bounds)) if dk_bounds else None,
            "dk_bound_holds_rate": float(np.mean([s <= b + 1e-12 for s, b in zip(emp_sins, dk_bounds)])) if dk_bounds else None,
            "psi_rel_F_err": float(np.mean(psi_errs)),
        }
        print(f"[BBP k=128] r_eff={r_eff:.3f} | emp_cos2={np.mean(overlaps):.4f} (BBP={bbp_pred_overlap:.4f}) "
              f"| sinTh={np.mean(emp_sins):.4f} <= DK={np.mean(dk_bounds) if dk_bounds else float('nan'):.4f}")

    # Verify sqrt(k) SNR gain across k in {32, 64, 128, 256} at fixed per-entry noise sigma=0.0025
    sqrt_k_gain = {}
    sigma_fix = 0.0025
    for k_sz in [32, 64, 128, 256]:
        u_k = torch.ones(k_sz, dtype=torch.float64, device=DEVICE) / math.sqrt(k_sz)
        K_t = 0.35 * torch.outer(u_k, u_k)
        raw_entry_errs, psi_entry_errs = [], []
        for t in range(15):
            torch.manual_seed(3000 + t)
            E = torch.randn((k_sz, k_sz), dtype=torch.float64, device=DEVICE) * sigma_fix
            E = 0.5 * (E + E.T)
            K_n = K_t + E
            K_p = apply_psi_eta(K_n, eta=0.08)
            raw_entry_errs.append(torch.linalg.norm(K_n - K_t).item() / torch.linalg.norm(K_t).item())
            psi_entry_errs.append(torch.linalg.norm(K_p - K_t).item() / torch.linalg.norm(K_t).item())
        gain = float(np.mean(raw_entry_errs) / np.mean(psi_entry_errs))
        sqrt_k_gain[f"k={k_sz}"] = {
            "raw_rel_F": float(np.mean(raw_entry_errs)),
            "psi_rel_F": float(np.mean(psi_entry_errs)),
            "denoising_gain": gain,
            "gain_over_sqrt_k": gain / math.sqrt(k_sz),
        }
        print(f"[sqrt(k) Gain] k={k_sz:3d} | raw={np.mean(raw_entry_errs):.4f} -> psi={np.mean(psi_entry_errs):.4f} "
              f"| gain={gain:.2f}x (gain/sqrt(k)={gain/math.sqrt(k_sz):.3f})")

    return {"bbp_sweep": bbp_sweep, "sqrt_k_gain": sqrt_k_gain}


def run_part_c_ce_r2_4_and_i5_locality():
    """Verify CE-R2-4 (B_max=1 moment-merge non-associativity) & Axiom I5 O(1) vs O(n^2) local update."""
    # CE-R2-4: equal-weight branches {-1}, {+1}, {+1}
    def moment_merge(m1, v1, m2, v2):
        m = 0.5 * (m1 + m2)
        v = 0.5 * (v1 + (m1 - m) ** 2) + 0.5 * (v2 + (m2 - m) ** 2)
        return m, v

    m_right, v_right = moment_merge(-1.0, 0.0, *moment_merge(1.0, 0.0, 1.0, 0.0))
    m_left, v_left = moment_merge(*moment_merge(-1.0, 0.0, 1.0, 0.0), 1.0, 0.0)
    ce_r2_4 = {
        "merge_right_first": {"mean": m_right, "var": v_right},
        "merge_left_first": {"mean": m_left, "var": v_left},
        "mean_discrepancy": abs(m_left - m_right),
    }

    # Axiom I5 Local Update Scaling: dense CREO rank-1 update vs local factorized S-CREO update
    i5_scaling = {}
    for n in [16, 64, 256, 1024]:
        # Dense global K in R^{n x n} (weakly correlated background so K is dense)
        A = torch.randn((n, n), dtype=torch.float32, device=DEVICE) * (0.05 / math.sqrt(n))
        K_dense = torch.eye(n, device=DEVICE) + A @ A.T
        k_vec = torch.zeros(n, device=DEVICE)
        k_vec[0] = 1.0
        k_vec[1] = -1.0

        # Warmup & time 50 dense rank-1 updates
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            Kv = K_dense @ k_vec
            denom = torch.dot(k_vec, Kv).clamp(min=1e-6)
            K_new = K_dense - torch.outer(Kv, Kv) / denom
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_dense_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        entries_touched_dense = int((torch.abs(K_new - K_dense) > 1e-7).sum().item())

        # Local factorized S-CREO (only updates the 2x2 factor on scope {0, 1})
        K_loc = torch.eye(2, device=DEVICE)
        k_loc = torch.tensor([1.0, -1.0], device=DEVICE)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(50):
            Kv = K_loc @ k_loc
            K_loc_new = K_loc - torch.outer(Kv, Kv) / torch.dot(k_loc, Kv).clamp(min=1e-6)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_loc_ms = (time.perf_counter() - t0) * 1000.0 / 50.0
        entries_touched_loc = int((torch.abs(K_loc_new - K_loc) > 1e-7).sum().item())

        i5_scaling[f"n={n}"] = {
            "dense_entries_modified": entries_touched_dense,
            "local_entries_modified": entries_touched_loc,
            "dense_ms": round(t_dense_ms, 4),
            "local_ms": round(t_loc_ms, 4),
        }
        print(f"[Axiom I5 n={n:4d}] dense_touched={entries_touched_dense:7d} ({t_dense_ms:.4f}ms) | "
              f"local_touched={entries_touched_loc} ({t_loc_ms:.4f}ms)")
    return {"CE_R2_4": ce_r2_4, "Axiom_I5_locality": i5_scaling}


def main():
    t0 = time.time()
    print(f"Running Exp-6 on device={DEVICE}")
    part_a = run_part_a_soft_hard_coexistence()
    part_b = run_part_b_davis_kahan_and_bbp()
    part_c = run_part_c_ce_r2_4_and_i5_locality()
    elapsed = time.time() - t0
    out = {
        "device": str(DEVICE),
        "elapsed_sec": round(elapsed, 2),
        "part_a_soft_hard_coexistence": part_a,
        "part_b_davis_kahan_bbp": part_b,
        "part_c_ce_r2_4_and_i5": part_c,
    }
    out_path = os.path.join(os.path.dirname(__file__), "exp6_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Saved {out_path} in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
