"""
Exp-1: Strict Equal 1-Bit Endpoint Supervision Learnability Separation (T1)
Pure CPU NumPy implementation (zero intermediate labels, identical MLP architecture & Adam).

Compares four target families over n=40 uniform binary inputs x in {0, 1}^40
with identical 1-bit endpoint supervision (and label flip noise eta in {0.0, 0.05, 0.10}):
  1. F2_Quad8:     XOR_{r=1}^8 (x_{i_r} AND x_{j_r})       [F2 quadratic composition]
  2. F2_Parity8:   XOR_{r=1}^8 x_{i_r}                     [Pure 8-parity reference]
  3. Cone_Thresh8: I[ sum_{r=1}^8 (x_{i_r} AND x_{j_r}) >= 2 ]  [Monotone cone threshold]
  4. STMA_Imp8:    I[ violations(ChainA_4) < violations(ChainB_4) ] (tie broken by x_{i_0})
                   where ChainA and ChainB are two hidden 4-edge implication chains
                   (8 hidden binary implication rules total, balanced ~50/50).

Outputs structured JSON to experiments/exp1_results.json.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np


def generate_dataset(
    task: str,
    n_bits: int,
    m_pairs: int,
    n_samples: int,
    rng: np.random.Generator,
    pairs: list[tuple[int, int]],
    noise_rate: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_pm1, y_noisy, y_clean) where X_pm1 in {-1, +1}."""
    X = rng.integers(0, 2, size=(n_samples, n_bits), dtype=np.int8)
    X_pm1 = (2 * X - 1).astype(np.float64)

    if task == "F2_Quad8":
        acc = np.zeros(n_samples, dtype=np.int8)
        for i, j in pairs[:m_pairs]:
            acc ^= (X[:, i] & X[:, j])
        y_clean = acc.astype(np.float64)
    elif task == "F2_Parity8":
        acc = np.zeros(n_samples, dtype=np.int8)
        for i, _ in pairs[:m_pairs]:
            acc ^= X[:, i]
        y_clean = acc.astype(np.float64)
    elif task == "Cone_Thresh8":
        acc = np.zeros(n_samples, dtype=np.int32)
        for i, j in pairs[:m_pairs]:
            acc += (X[:, i] & X[:, j])
        # Threshold at 2 (median of Binomial(8, 0.25) is 2)
        y_clean = (acc >= 2).astype(np.float64)
    elif task == "STMA_Imp8":
        # Two disjoint 4-edge hidden implication chains (8 implication edges total):
        # Violation of (u -> v) is I[u=1 and v=0]
        # Chain A: pairs[0..3], Chain B: pairs[4..7]
        viol_a = np.zeros(n_samples, dtype=np.int32)
        viol_b = np.zeros(n_samples, dtype=np.int32)
        for i, j in pairs[: m_pairs // 2]:
            viol_a += (X[:, i] & (1 - X[:, j]))
        for i, j in pairs[m_pairs // 2 : m_pairs]:
            viol_b += (X[:, i] & (1 - X[:, j]))
        # Compare skepticism cost (0/1 tie-breaker on first active variable for exact ~50% balance)
        tie_bit = X[:, pairs[0][0]]
        y_clean = ((viol_a < viol_b) | ((viol_a == viol_b) & (tie_bit == 1))).astype(np.float64)
    else:
        raise ValueError(f"Unknown task: {task}")

    y_noisy = y_clean.copy()
    if noise_rate > 0.0:
        flip = rng.random(n_samples) < noise_rate
        y_noisy[flip] = 1.0 - y_noisy[flip]
    return X_pm1, y_noisy, y_clean


def measure_walsh_correlations(
    X_pm1: np.ndarray, y_bin: np.ndarray, active_vars: set[int], active_pairs: set[tuple[int, int]]
) -> dict[str, float]:
    """Compute empirical degree-1 and degree-2 Walsh correlations on active vs. inactive features."""
    y_pm1 = 2.0 * y_bin - 1.0
    n_samples, n_bits = X_pm1.shape
    # Degree 1: E[y * s_i]
    c1 = np.abs((X_pm1.T @ y_pm1) / n_samples)
    act_idx = sorted(active_vars)
    inact_idx = [i for i in range(n_bits) if i not in active_vars]
    # Degree 2: E[y * s_i * s_j]
    act_c2 = []
    inact_c2 = []
    for i in range(n_bits):
        for j in range(i + 1, n_bits):
            val = float(np.abs(np.mean(y_pm1 * X_pm1[:, i] * X_pm1[:, j])))
            if (i, j) in active_pairs or (j, i) in active_pairs:
                act_c2.append(val)
            elif i not in active_vars and j not in active_vars:
                inact_c2.append(val)
    return {
        "deg1_active_max": float(np.max(c1[act_idx])),
        "deg1_active_mean": float(np.mean(c1[act_idx])),
        "deg1_inactive_max": float(np.max(c1[inact_idx])),
        "deg2_active_pair_max": float(np.max(act_c2)) if act_c2 else 0.0,
        "deg2_active_pair_mean": float(np.mean(act_c2)) if act_c2 else 0.0,
        "deg2_inactive_max": float(np.max(inact_c2)) if inact_c2 else 0.0,
    }


class MLPClassifierNumPy:
    """2-hidden-layer ReLU MLP trained with Adam on Binary Cross-Entropy."""

    def __init__(self, in_dim: int, h1: int, h2: int, seed: int):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, h1)),
            "b1": np.zeros(h1),
            "W2": rng.normal(0.0, np.sqrt(2.0 / h1), size=(h1, h2)),
            "b2": np.zeros(h2),
            "W3": rng.normal(0.0, np.sqrt(1.0 / h2), size=(h2, 1)),
            "b3": np.zeros(1),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward_cache(self, X: np.ndarray):
        z1 = X @ self.params["W1"] + self.params["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.maximum(0.0, z2)
        logits = (a2 @ self.params["W3"] + self.params["b3"]).ravel()
        logits_clip = np.clip(logits, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits_clip))
        return probs, (X, z1, a1, z2, a2, probs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs, _ = self.forward_cache(X)
        return (probs >= 0.5).astype(np.float64)

    def grads(self, cache, y: np.ndarray) -> dict[str, np.ndarray]:
        X, z1, a1, z2, a2, probs = cache
        B = X.shape[0]
        dlogits = ((probs - y) / B)[:, None]
        dW3 = a2.T @ dlogits
        db3 = np.sum(dlogits, axis=0)
        da2 = dlogits @ self.params["W3"].T
        dz2 = da2 * (z2 > 0.0)
        dW2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * (z1 > 0.0)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}

    def step_adam(self, g: dict[str, np.ndarray], lr: float = 3e-3, wd: float = 1e-4):
        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            gk = g[k]
            if k.startswith("W"):
                gk = gk + wd * self.params[k]
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (gk * gk)
            m_hat = self.m[k] / (1.0 - b1 ** self.t)
            v_hat = self.v[k] / (1.0 - b2 ** self.t)
            self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def compute_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = y_true == 1.0
    neg = y_true == 0.0
    tpr = float(np.mean(y_pred[pos] == 1.0)) if np.any(pos) else 0.0
    tnr = float(np.mean(y_pred[neg] == 0.0)) if np.any(neg) else 0.0
    return 0.5 * (tpr + tnr)


def run_single(
    task: str,
    noise_rate: float,
    seed: int,
    n_bits: int = 40,
    m_pairs: int = 8,
    n_train: int = 10000,
    n_test: int = 3000,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 3e-3,
) -> dict:
    rng = np.random.default_rng(seed * 1000 + int(noise_rate * 100))
    perm = rng.permutation(n_bits)
    pairs = [(int(perm[2 * r]), int(perm[2 * r + 1])) for r in range(m_pairs)]
    if task == "F2_Parity8":
        active_vars = {p[0] for p in pairs}
        active_pairs: set[tuple[int, int]] = set()
    else:
        active_vars = {idx for p in pairs for idx in p}
        active_pairs = set(pairs)

    X_tr, y_tr_noisy, y_tr_clean = generate_dataset(task, n_bits, m_pairs, n_train, rng, pairs, noise_rate)
    X_te, _, y_te_clean = generate_dataset(task, n_bits, m_pairs, n_test, rng, pairs, 0.0)

    walsh = measure_walsh_correlations(X_tr, y_tr_noisy, active_vars, active_pairs)

    model = MLPClassifierNumPy(n_bits, 128, 64, seed=seed + 777)

    # Measure initial first-layer gradient SNR (active input rows vs inactive input rows)
    _, init_cache = model.forward_cache(X_tr[:2048])
    init_g = model.grads(init_cache, y_tr_noisy[:2048])["W1"]
    row_norms = np.linalg.norm(init_g, axis=1)
    act_idx = sorted(active_vars)
    inact_idx = [i for i in range(n_bits) if i not in active_vars]
    grad_snr = float(np.mean(row_norms[act_idx]) / (np.mean(row_norms[inact_idx]) + 1e-12))

    t0 = time.perf_counter()
    for ep in range(epochs):
        order = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            idx = order[start : start + batch_size]
            _, cache = model.forward_cache(X_tr[idx])
            g = model.grads(cache, y_tr_noisy[idx])
            model.step_adam(g, lr=lr, wd=1e-4)
    elapsed = time.perf_counter() - t0

    pred_tr = model.predict(X_tr)
    pred_te = model.predict(X_te)
    acc_tr_clean = float(np.mean(pred_tr == y_tr_clean))
    acc_te_clean = float(np.mean(pred_te == y_te_clean))
    bal_acc_te = compute_balanced_accuracy(y_te_clean, pred_te)
    maj_base = float(max(np.mean(y_te_clean == 1.0), np.mean(y_te_clean == 0.0)))

    return {
        "task": task,
        "noise_rate": noise_rate,
        "seed": seed,
        "n_params": model.param_count(),
        "train_clean_acc": acc_tr_clean,
        "test_clean_acc": acc_te_clean,
        "test_bal_acc": bal_acc_te,
        "majority_baseline": maj_base,
        "init_grad_snr": grad_snr,
        "walsh": walsh,
        "elapsed_sec": elapsed,
    }


def main():
    tasks = ["F2_Quad8", "F2_Parity8", "Cone_Thresh8", "STMA_Imp8"]
    noises = [0.0, 0.05, 0.10]
    seeds = [0, 1, 2]

    all_runs = []
    summary = {}
    t_total = time.perf_counter()
    print("=== Exp-1: Strict Equal 1-Bit Endpoint Supervision Learnability (n=40, m=8, N_train=10000) ===")
    for task in tasks:
        summary[task] = {}
        for eta in noises:
            runs = [run_single(task, eta, s) for s in seeds]
            all_runs.extend(runs)
            te_accs = [r["test_clean_acc"] for r in runs]
            bal_accs = [r["test_bal_acc"] for r in runs]
            snrs = [r["init_grad_snr"] for r in runs]
            d1_max = [r["walsh"]["deg1_active_max"] for r in runs]
            d2_max = [r["walsh"]["deg2_active_pair_max"] for r in runs]
            maj = runs[0]["majority_baseline"]
            entry = {
                "test_acc_mean": float(np.mean(te_accs)),
                "test_acc_std": float(np.std(te_accs)),
                "bal_acc_mean": float(np.mean(bal_accs)),
                "bal_acc_std": float(np.std(bal_accs)),
                "majority_baseline": float(maj),
                "init_grad_snr_mean": float(np.mean(snrs)),
                "walsh_deg1_active_max_mean": float(np.mean(d1_max)),
                "walsh_deg2_active_max_mean": float(np.mean(d2_max)),
                "n_params": runs[0]["n_params"],
            }
            summary[task][f"eta_{eta:.2f}"] = entry
            print(
                f"  {task:13s} | eta={eta:.2f} | test_acc={entry['test_acc_mean']:.4f}+/-{entry['test_acc_std']:.4f} "
                f"| bal_acc={entry['bal_acc_mean']:.4f} (maj={maj:.3f}) "
                f"| grad_SNR={entry['init_grad_snr_mean']:.2f} "
                f"| W1={entry['walsh_deg1_active_max_mean']:.4f} W2={entry['walsh_deg2_active_max_mean']:.4f}"
            )

    total_sec = time.perf_counter() - t_total
    out = {
        "meta": {
            "script": "exp1_endpoint_learnability.py",
            "n_bits": 40,
            "m_pairs": 8,
            "n_train": 10000,
            "n_test": 3000,
            "arch": "MLP(40->128->64->1, ReLU, Adam lr=3e-3, wd=1e-4, batch=256, epochs=35)",
            "seeds": seeds,
            "noises": noises,
            "total_elapsed_sec": total_sec,
            "numpy_version": np.__version__,
        },
        "summary": summary,
        "runs": all_runs,
    }
    out_path = Path(__file__).resolve().parent / "exp1_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path} in {total_sec:.1f}s")


if __name__ == "__main__":
    main()
