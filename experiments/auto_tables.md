# v3 Automated Verified Markdown Tables (`auto_tables.md`)

## Table 1: Strict Zero-Leakage All-Entity KG (`FB15k-237` All-14,541 + `UMLS` + `Kinship`, 3 seeds)

| Model | `UMLS` MRR (135) | `Kinship` MRR (104) | `FB15k-237` All-14,541 MRR (4k×2) | `FB15k-237` H@1 | `FB15k-237` H@10 | Full 40,932 (s42) |
|---|---:|---:|---:|---:|---:|---:|
| Triad-CTCA v3 (PMI+Rel+Chol) | 0.8741 ± 0.0023 | 0.7582 ± 0.0478 | 0.0760 ± 0.0177 | 0.0222 | 0.1758 | 0.0455 |
| Abl: w/o Kirchhoff (Unif) | 0.8244 ± 0.0131 | 0.7892 ± 0.0138 | 0.2010 ± 0.0120 | 0.1319 | 0.3328 | — |
| Abl: w/o PMI+ RelGraph | 0.8071 ± 0.0112 | 0.6142 ± 0.1161 | 0.0344 ± 0.0049 | 0.0103 | 0.0825 | — |
| ULTRA-style (ICLR 2024) | 0.9617 ± 0.0046 | 0.3875 ± 0.1338 | 0.1834 ± 0.0147 | 0.1156 | 0.3000 | 0.1633 |
| NBFNet (NeurIPS 2021) | 0.9122 ± 0.0037 | 0.8678 ± 0.0035 | 0.0266 ± 0.0007 | 0.0122 | 0.0456 | 0.0227 |
| A*Net-style (NeurIPS 2023) | 0.8891 ± 0.0138 | 0.8638 ± 0.0013 | 0.0207 ± 0.0054 | 0.0083 | 0.0386 | — |
| AdaProp-style (KDD 2023) | 0.6552 ± 0.0407 | 0.3099 ± 0.0727 | 0.0237 ± 0.0071 | 0.0131 | 0.0430 | — |
| CompGCN (fixed drop_mask) | 0.4302 ± 0.0197 | 0.0602 ± 0.0012 | — | — | — | — |

## Table 2A: CLUTRR 1A & 1B vs. 2025-2026 JEPA Baselines & Leave-One-Out Ablations (3 seeds)

| Track & Model | Params | `Avg(4-10)` | `k=10` | `Abd Top-1` | `Abd Top-3` |
|---|---:|---:|---:|---:|---:|
| 1A-Sym · Triad-CTCA v3 (Full JEPA) | 119,347 | 0.6619 ± 0.0407 | 0.5686 | 0.0476 | 0.2460 |
| 1A-Sym · Abl: Pure Triad v3 (No JEPA) | 119,347 | 0.6698 ± 0.0355 | 0.5210 | 0.0238 | 0.0476 |
| 1A-Sym · Abl: Triad v3 (+SIGReg only) | 119,347 | 0.6457 ± 0.0131 | 0.5014 | 0.0714 | 0.0952 |
| 1A-Sym · Abl: Triad v3 (+InvDyn only) | 119,347 | 0.6678 ± 0.0606 | 0.5350 | 0.0873 | 0.2222 |
| 1A-Sym · Abl: Triad v3 (+SADL only) | 119,347 | 0.6638 ± 0.0393 | 0.5574 | 0.0238 | 0.0714 |
| 1A-Sym · StepJEPA-style (EndOnly) | 39,205 | 0.3801 ± 0.0423 | 0.2129 | 0.0476 | 0.0952 |
| 1A-Sym · StepJEPA-style (OracleSteps) | 39,205 | 0.3547 ± 0.0633 | 0.2129 | 0.0476 | 0.0714 |
| 1A-Sym · JEPA-Reasoner-style | 54,780 | 0.3882 ± 0.0201 | 0.2073 | 0.0238 | 0.0476 |
| 1A-Sym · Inside-JEPA-style | 24,804 | 0.3531 ± 0.0383 | 0.1680 | 0.1191 | 0.3809 |
| 1B-NL · Triad-CTCA v3 NL (Full JEPA) | 249,716 | 0.2983 ± 0.0444 | 0.2661 | 0.0476 | 0.1191 |
| 1B-NL · Abl: Pure Triad v3 NL | 249,716 | 0.2665 ± 0.0365 | 0.2661 | 0.0238 | 0.1111 |
| 1B-NL · StepJEPA-style NL (EndOnly) | 169,966 | 0.2350 ± 0.0373 | 0.1877 | 0.0460 | 0.1238 |
| 1B-NL · JEPA-Reasoner-style NL | 185,737 | 0.1665 ± 0.0105 | 0.1793 | 0.0460 | 0.1064 |
| 1B-NL · Inside-JEPA-style NL | 155,173 | 0.1939 ± 0.0170 | 0.1989 | 0.0063 | 0.0857 |
| 1B-NL · Recurrent-Depth NL (NeurIPS25) | 166,173 | 0.2740 ± 0.0238 | 0.2157 | 0.0000 | 0.0000 |

## Table 2B: ProofWriter-OWA 3A & 3B vs. StepJEPA (EndOnly/OracleSteps) & JEPA-Reasoner (3 seeds)

| Track & Model | Params | `All Acc` | `OOD D4-5` | `NatLang` | `UnkAUROC` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|
| 3A-Hyper · Triad-CTCA v3 (Hyper-Q-TRW) | 40,206 | 0.9178 | 0.9359 | 0.9884 | 0.9409 | 0.0187 |
| 3A-Hyper · StepJEPA-style (EndOnly) | 44,886 | 0.9896 | 0.9819 | 0.9989 | 0.9931 | 0.0055 |
| 3A-Hyper · StepJEPA-style (OracleSteps) | 44,886 | 0.9893 | 0.9831 | 0.9909 | 0.9942 | 0.0050 |
| 3A-Hyper · JEPA-Reasoner-style | 44,886 | 0.9685 | 0.9711 | 0.9518 | 0.9823 | 0.0122 |
| 3A-Hyper · Looped-TF (ICLR 2025) | 44,886 | 0.9908 | 0.9875 | 0.9988 | 0.9927 | 0.0046 |
| 3B-NL · Triad-CTCA v3 (Hyper-Q-TRW) | 56,383 | 0.7627 | 0.6105 | 0.8672 | 0.8074 | 0.0291 |
| 3B-NL · StepJEPA-style (EndOnly) | 61,259 | 0.9696 | 0.9342 | 0.9985 | 0.9944 | 0.0208 |
| 3B-NL · StepJEPA-style (OracleSteps) | 61,259 | 0.9473 | 0.8845 | 0.9958 | 0.9803 | 0.0229 |
| 3B-NL · JEPA-Reasoner-style | 61,259 | 0.9101 | 0.8835 | 0.9332 | 0.9692 | 0.0247 |
| 3B-NL · Looped-TF (ICLR 2025) | 61,259 | 0.9582 | 0.9446 | 0.9993 | 0.9835 | 0.0194 |

## Table 3: Official NeurIPS 2023 `BoardgameQA` Defeasible Reasoning (3 seeds)

| Model | Params | `Main-D2` | `OOD-D3` | `OOD-D4` | `DiffConflict` | `ManyDistract` | `UnkAUROC` | `ECE` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Triad-CTCA v3 (Defeasible+POVM) | 81,055 | 0.7248 | 0.6476 | 0.5876 | 0.6867 | 0.6771 | 0.7567 | 0.0560 |
| Abl: w/o Defeasible Priority | 81,055 | 0.7686 | 0.6991 | 0.6047 | 0.7914 | 0.7543 | 0.8370 | 0.0623 |
| Abl: w/o Dual-Layer POVM | 81,055 | 0.7809 | 0.7133 | 0.6419 | 0.7276 | 0.7429 | 0.7862 | 0.0738 |
| StepJEPA-style (EndOnly) | 116,622 | 0.7905 | 0.7400 | 0.7210 | 0.8171 | 0.7810 | 0.8777 | 0.0580 |
| StepJEPA-style (OracleSteps) | 116,622 | 0.8162 | 0.7552 | 0.7057 | 0.8200 | 0.8000 | 0.8832 | 0.0608 |
| JEPA-Reasoner-style | 116,622 | 0.7600 | 0.7257 | 0.7162 | 0.7429 | 0.7705 | 0.8228 | 0.0558 |
| Looped-TF (ICLR 2025) | 116,622 | 0.8257 | 0.7562 | 0.7305 | 0.8010 | 0.8124 | 0.8656 | 0.0501 |
| EBT-style (2025) | 116,622 | 0.8086 | 0.7610 | 0.7343 | 0.7895 | 0.7743 | 0.8580 | 0.0660 |
| BiGRU+Attn (Pure NL) | 186,757 | 0.4105 | 0.3705 | 0.3667 | 0.3933 | 0.3409 | 0.5836 | 0.3138 |

## Table 4: Non-BPTT Free-Energy Engines vs. IFT / BPTT Complete Phase Diagram (3 seeds)

| Engine | Clean OOD (`T=12`) | Noisy-15% (`T=20`) | Noisy-30% (`T=20`) | `T=20` s/ep | `T=20` VRAM | `T=50` Acc / s/ep / VRAM |
|---|---:|---:|---:|---:|---:|---:|
| Full BPTT | 0.3190 ± 0.0861 | 0.3750 ± 0.0286 | 0.3383 ± 0.0225 | 7.18s | 1047MB | 0.3600 / 18.44s / 2256MB |
| CUDA-Graph + GMRES-IFT(K=8) | 0.3526 ± 0.0640 | 0.3767 ± 0.0429 | 0.3467 ± 0.0143 | 2.84s | 505MB | 0.3700 / 3.73s / 378MB |
| CUDA-Graph + Neumann-IFT(K=16) | 0.2862 ± 0.0820 | 0.3733 ± 0.0429 | 0.3250 ± 0.0294 | 4.03s | 498MB | 0.3600 / 4.67s / 367MB |
| RR-IFT Safe (p=0.12) | 0.2778 ± 0.0385 | 0.3783 ± 0.0470 | 0.3517 ± 0.0205 | 2.99s | 499MB | — |
| Warm-ModHybrid (±0.05) | 0.2433 ± 0.0367 | 0.3383 ± 0.0397 | 0.3133 ± 0.0249 | 1.74s | 522MB | 0.3550 / 3.02s / 401MB |
| Asym-Warm-ModHybrid (+0.04/-0.06) | 0.2500 ± 0.0456 | 0.3600 ± 0.0294 | 0.3150 ± 0.0294 | 1.73s | 522MB | — |
| Asym-CFE-TRAME (-0.06, 2-ph) | 0.1274 ± 0.0206 | 0.3467 ± 0.0694 | 0.2867 ± 0.0401 | 1.57s | 520MB | 0.3850 / 2.84s / 398MB |
| Schur-ModHybrid (scaled m=1) | 0.2300 ± 0.0428 | 0.3500 ± 0.0268 | 0.3217 ± 0.0272 | 2.03s | 522MB | — |
| DualProp-Triad (6-step) | 0.2492 ± 0.0427 | 0.3500 ± 0.0471 | 0.3150 ± 0.0308 | 1.71s | 522MB | — |
| muPC-Triad (local 1/sqrtT) | 0.2426 ± 0.0358 | 0.3900 ± 0.0495 | 0.3317 ± 0.0340 | 1.11s | 498MB | 0.4050 / 1.81s / 366MB |
