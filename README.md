# AI-Native Computational Language & `Triad-CTCA v3`

**English** | [繁體中文 (Traditional Chinese)](README.zh-TW.md)

[![DOI](https://zenodo.org/badge/github/1496606109.svg)](https://doi.org/10.5281/zenodo.25294456)
[![License: MIT (Code)](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![License: CC BY 4.0 (Docs)](https://img.shields.io/badge/Docs%20License-CC--BY--4.0-lightgrey.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Version-v1.0.0-brightgreen.svg)](CITATION.cff)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--7049--3295-A6CE39.svg)](https://orcid.org/0009-0006-7049-3295)

> **Research Design & Preliminary Results (`v1.0.0`)**  
> Read the full self-contained English technical report:  
> 📄 **[`docs/Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md`](docs/Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md)**  
> 🔗 **Zenodo DOI**: [https://doi.org/10.5281/zenodo.25294456](https://doi.org/10.5281/zenodo.25294456)

> **Core Research Question**  
> *In what mathematical form should information exist—and what bidirectional neural architecture does it unlock—so that AI systems can learn, reason, store knowledge, and compute more efficiently?*

This repository presents an **AI-Native Computational Language** (`S-CTCA` / `Triad-CTCA v3`) paired with a **Triadic Bidirectional Cognitive Architecture** that unifies continuous representation learning, exact algebraic reasoning, active continual memory, non-destructive epistemic observation, and $O(1)$-VRAM non-BPTT learning inside polynomial-dimensional real matrix spaces.

```text
External World Information
          ↓
   Shared Encoder (Graph / Text / Symbolic)
          ↓
  AI-Native Language (S-CTCA: Gibbs–Choi / Sparsemax-Tropical / Stratified S-CREO)
          ↕
┌──────────────────────────────────────────────────────────┐
│   Bidirectional Latent Dynamics (Energy / TRW Core)      │
│             ↕                               ↕            │
│  Intrinsic Algebraic Reasoning  ⇄  Active Knowledge      │
│  (Hyper-Q-TRW / PH-MON / PMI+)     Memory (Convex-HARM)  │
└──────────────────────────────────────────────────────────┘
          ↓
   Non-Destructive Observation Decoder (Dual-Layer POVM / Lüders)
          ↓
      External Output & Epistemic Calibration (Known / Unknown / Contradiction)
```

Unlike standard unidirectional neural networks (Transformers, RNNs, SSMs) or purely continuous latent-prediction architectures (e.g., JEPA), knowledge, shared unknown variables, conditional rules (**Rule-as-Data**), and active memory share one algebraic substrate and interact via **bidirectional convex free-energy relaxation, Heisenberg adjoint pullbacks, and non-destructive POVM observation**.

---

## Key Architectural Innovations (`Triad-CTCA v3`)

1. **Unified Algebraic Substrate (`S-CTCA`) & Five Independent Axioms (`I1–I5`)**
   - Unifies three polynomial-dimensional real-operator primitives: **Stratified CREO (`S-CREO + Psi_eta`)** for shared unknown relations and soft-preserving tristable spectral denoising, **Sparsemax Horn-Tropical Matrix Algebra (`Sp-HTMA`)** for P-complete deductive reasoning with conservative Danskin gradients, and **Local-Factorized Choi Operator Algebra (`LF-COA`)** for Rule-as-Data and reversible/irreversible channel composition.
   - Governed by five logically independent axioms (**I1** Ordered Two-Port Irreversible Closure, **I2** Polynomial Real-Operator Realizability & Gauge Equivariance, **I3** Tristable Soft-Preserving Attractors & 1-Lipschitz Stability, **I4** Non-Antipodal Conservative Substochastic Gradient Geometry, **I5** Hypergraph Local Factorization & $O(q^2)$ Local Updates).

2. **Triadic Bidirectional Core (`Triad-CTCA v3`)**
   - **Symmetric Lifting of Asymmetric Rules (`B-FECA-TRW` & `DefeasibleHyperQTRW`)**: Lifts Horn and defeasible rules into strictly convex **Lieb Quantum–Classical Tree-Reweighted (`Q-TRW`)** free energy with $O(k)$ subtraction-free rank-1 log-cavity messages, natively supporting **forward deduction**, **backward Modus Tollens**, **competitive abduction**, **defeasible priority overrides**, and **top-down noisy perception repair** with a single set of weights.
   - **Inductive Relational Geometry (`PMI_+` Relation Graph + Uniform $\rho$-Regularization)**: Compiles higher-order entity–relation message passing over non-negative pointwise mutual information (`PMI_+`) relation-correlation graphs without entity-ID leakage.
   - **Dual-Layer Non-Destructive Observation (`POVM / Lüders`)**: Separates classification evidence from epistemic ambiguity/contradiction so answering one query never collapses unobserved shared entanglement, delivering strong out-of-distribution `Unknown` and `Contradiction` detection.

3. **Active Bidirectional Knowledge Memory (`Convex-HARM` + Unnormalized `SIGReg`)**
   - Combines high-dimensional **Sparsemax** semantic-key routing with convex-hull operator potentials under a bilateral key-resonance margin, gating distractor rules to **exact zero** across 1,000+ rules.
   - Pairing `MLP_key(128)` with **unnormalized isotropic Gaussian regularization (`SIGReg`)** achieves **100% (64/64) continual zero-forgetting test-time I5 writes** (`0/288` flips on existing rules, `TV = 0`).

4. **$O(1)$-VRAM Non-BPTT Learning & `CUDA Graph` Acceleration**
   - Maps a 10-engine non-BPTT learning phase diagram across clean, noisy, and deep ($T = 50$–$100$) regimes: **`GMRES-IFT (K=8)`** leads clean OOD generalization (`4.94×` faster, `5.96×` less VRAM at $T=50$), **`RR-IFT Safe`** leads 30% label-noise robustness, **`μPC-Triad`** (zero-Jacobian local predictive coding) achieves the best overall $T=50$ accuracy (`0.4050`, `10.19×` faster, `6.17×` less VRAM than BPTT), and **`O-EP`** reaches `66.0×` VRAM reduction at $T=100$ on stiff monotone/port-Hamiltonian flows.
   - Fusing the fixed-point relaxation loop into a **`CUDA Graph`** eliminates Python launch overhead by **`6.41×–9.57×`** (`max_diff <= 4.41e-06`).

---

## Summary of Preliminary Experimental Results (16 Reproducible Benchmarks)

All scripts (`experiments/exp1`–`exp16`) use fixed seeds and include raw saved JSON outputs. See [`docs/Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md`](docs/Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md) and [`experiments/auto_tables.md`](experiments/auto_tables.md) for complete multi-seed mean ± std tables and honest failure/limitation analyses.

| Benchmark | Public Task & Baselines | Key Verified Quantitative Result (Multi-Seed) |
|---|---|---|
| **`exp12_kg_strict_full_entity.py`** | Strict zero-leakage full-14,541-entity **FB15k-237** (0-param degree `0.0349`), **UMLS**, **Kinship** vs. `ULTRA-style`, `NBFNet`, `AdaProp` | **`Triad-CTCA v3 (PMI_+ RelGraph + Unif Rho)` wins #1** on full-entity FB15k-237: **`MRR = 0.2010 ± 0.0120`**, `H@10 = 0.3328` (vs. `ULTRA-style` `0.1834`); **UMLS `0.8741`**, **Kinship `0.7892`**. |
| **`exp13_jepa_head_to_head.py`** | Head-to-head vs. 2025–2026 **JEPA** (`StepJEPA`, `JEPA-Reasoner`, `Inside-JEPA`, `Recurrent-Depth`, `Looped-TF`, `EBT`) on **CLUTRR-1A**, **CLUTRR-1B (NL)**, **ProofWriter OWA** | **CLUTRR-1A (k=2..4 → k=5..10)**: `Pure Triad v3 = 0.6698` / `Full JEPA = 0.6619` (`k=10 = 0.5686`), beating all JEPA baselines (`0.3531–0.3882`) by **`+28–32%`**. **CLUTRR-1B (NL)**: `Triad v3 (Full JEPA)` wins **#1 (`0.2983 ± 0.0444`)**, beating `Recurrent-Depth (0.2740)` and `StepJEPA (0.2350)`. *(On ProofWriter explicit 3-way hypergraph supervision, unconstrained 56D `Looped-TF`/`EBT`/`StepJEPA` lead `Triad v3`, documenting an explicit architectural trade-off.)* |
| **`exp14_boardgameqa.py`** | Official **BoardgameQA** (Defeasible Reasoning: `Main-D2`, `OOD-D4`, `Contra-D2`) vs. `BiGRU+Attn`, `Looped-TF`, `EBT`, `StepJEPA` | **`Triad v3 (detached POVM)`** reaches **`Main-D2 = 0.7809`**, **`OOD-D4 = 0.6419`** (`+3.72%` from defeasible priority), beats `BiGRU+Attn` by **`+22–37%`**, and delivers `11×–142×` epistemic ratio via dual-layer POVM. *(Unconstrained 56D `Looped-TF`/`EBT` remain ahead on `Main-D2`/`OOD-D4`.)* |
| **`exp15_nonbptt_learning.py`** | 10-Engine Non-BPTT Phase Diagram (`BPTT`, `GMRES-IFT`, `RR-IFT Safe`, `μPC-Triad`, `Phantom-IFT`, `O-EP`, `ModHybrid`) across Clean, 15%/30% Noise, and $T=50$ | **`GMRES-IFT (K=8)`**: Clean-OOD #1 (`0.3526`), `T=50` `4.94×` faster & `5.96×` less VRAM; **`RR-IFT Safe`**: Noisy-30% #1 (`0.3517`); **`μPC-Triad`**: Noisy-15% #1 (`0.3900`, `6.47×` faster) and **`T=50` #1 overall (`0.4050`, `10.19×` faster, `6.17×` less VRAM than BPTT)**. |
| **`exp16_calibration_i5_cudagraph.py`** | Epistemic OOD calibration, 64-step continual I5 writes (`SIGReg`), & `CUDA Graph` speedup | **`64/64` (100%) zero-forgetting writes** (`min_sin = 0.0524`, `0/288` flips, `TV = 0`); **`UnkAUROC = 0.9646`**, **`ContraAUROC = 0.9962`**; **`CUDA Graph` `6.41×–9.57×`** speedup (`max_diff <= 4.41e-06`). |
| **`exp8`–`exp11`** | Zero-retraining tri-directional reasoning, top-down noisy perception, 1,000-rule `Convex-HARM`, $T=100$ `O-EP`, `PH-MON` & $\mathsf{CyclicLock}_{11,23}$ | 38-param `B-FECA-TRW`: `Fwd=0.9978`, Modus Tollens `0.8750`, $D=3 \to 10$ extrapolation `1.0000`; 1,000-rule `Convex-HARM` `99.90%` exact zero gating & `4.21×` Choi compilation; `O-EP` `66.0×` VRAM reduction at $T=100$; `MultiScale-Bi` solves $\mathsf{CyclicLock}_{11,23}$ `10/10`. |
| **`exp1`–`exp7`** | Equal 1-bit endpoint learnability, tropical drift hierarchy, off-diagonal coherence, `S-CREO + Psi_eta` denoising & closed-loop `S-CTCA` | `F2_Quad8` `0.5130` vs. monotone/tropical `0.9982`; `S-CREO + Psi_eta` `0.70√k` denoising (`11.18×` at $k=256$); `Sp-HTMA` `0.9943` / OOD `0.9910`; closed-loop `S-CTCA` (`293` params) beats glued controller `+18.0%` & 17× Transformer `+37.2%`. |

---

## Repository Structure

```text
AI-Native-Language/
├── README.md                                                        # English overview (this file)
├── README.zh-TW.md                                                  # Traditional Chinese overview
├── LICENSE                                                          # MIT (Code) + CC-BY-4.0 (Docs)
├── CITATION.cff                                                     # Citation metadata (v1.0.0)
├── .zenodo.json                                                     # Zenodo release archiving metadata
├── docs/
│   ├── Triad-CTCA-v3-Research-Design-and-Preliminary-Results.md     # Primary English research report (v1.0.0)
│   ├── architecture-and-results-zh.md                               # Foundational technical overview (Traditional Chinese)
│   └── counterexamples-and-insights.md                              # Documented counterexamples & design laws
└── experiments/
    ├── public_datasets.py                                           # Unified standalone public dataset loader & metrics
    ├── triad_ctca_v3.py                                             # Triad-CTCA v3 core architecture & non-BPTT engines
    ├── auto_tables.md                                               # Auto-generated multi-seed benchmark summary tables
    ├── exp1_endpoint_learnability.py                                # Equal 1-bit endpoint supervision separation
    ├── exp2_tropical_drift_and_crystallization.py                   # Soft-tropical drift hierarchy & 2-SAT crystallization
    ├── exp3_irreversible_operators.py                               # Resolvent associativity, McWeeny denoising & HOC L=1024
    ├── exp4_offdiag_separation.py                                   # Pure T_10 vs CyclicLock_q off-diagonal separation
    ├── exp5_sp_htma_and_semantic_parity.py                          # Sp-HTMA vs ST-Softmin/LME & same-semantics baselines
    ├── exp6_screo_psi_denoising.py                                  # Stratified S-CREO + Psi_eta vs McWeeny/VSA & Axiom I5
    ├── exp7_sctca_closed_loop.py                                    # End-to-end S-CTCA closed-loop & zero-shot OOD
    ├── exp8_tridirectional_and_depth_extrap.py                      # Zero-retraining tri-directional reasoning & D=3->10
    ├── exp9_topdown_perception_and_povm.py                          # Top-down noisy perception, Heisenberg pullback & POVM
    ├── exp10_convex_harm_memory_and_i5.py                           # 1,000-rule Convex-HARM recall, I5 writeback & Choi compile
    ├── exp11_nobptt_learning_and_phmon.py                           # O-EP / Phantom-IFT O(1) VRAM, PH-MON & CyclicLock 10/10
    ├── exp12_kg_strict_full_entity.py                               # Strict zero-leakage full-entity FB15k-237 / UMLS / Kinship
    ├── exp13_jepa_head_to_head.py                                   # Head-to-head vs 2025-2026 JEPA on CLUTRR-1A/1B & ProofWriter
    ├── exp14_boardgameqa.py                                         # Official BoardgameQA defeasible reasoning & dual-layer POVM
    ├── exp15_nonbptt_learning.py                                    # 10-engine non-BPTT phase diagram (clean / noisy / T=50)
    ├── exp16_calibration_i5_cudagraph.py                            # Epistemic calibration, 64/64 SIGReg I5 writes & CUDA Graph
    └── exp*_results.json                                            # Saved raw reproducible experimental JSON logs
```

---

## Reproducing the Experiments

Requirements: Python 3.10+, `numpy`, `torch` (CUDA recommended for `exp12`–`exp16`), `scikit-learn`, `requests`.

```bash
# Foundational benchmarks (NumPy / PyTorch)
python experiments/exp1_endpoint_learnability.py
python experiments/exp2_tropical_drift_and_crystallization.py
python experiments/exp3_irreversible_operators.py
python experiments/exp4_offdiag_separation.py
python experiments/exp5_sp_htma_and_semantic_parity.py
python experiments/exp6_screo_psi_denoising.py
python experiments/exp7_sctca_closed_loop.py
python experiments/exp8_tridirectional_and_depth_extrap.py
python experiments/exp9_topdown_perception_and_povm.py
python experiments/exp10_convex_harm_memory_and_i5.py
python experiments/exp11_nobptt_learning_and_phmon.py

# Triad-CTCA v3 public benchmarks (auto-downloads datasets into ./data/)
python experiments/exp12_kg_strict_full_entity.py
python experiments/exp13_jepa_head_to_head.py
python experiments/exp14_boardgameqa.py
python experiments/exp15_nonbptt_learning.py
python experiments/exp16_calibration_i5_cudagraph.py
```

---

## Citation & Authorship

- **Author**: Yu-Hao Wu  
- **Affiliation**: National Tsing Hua University, Hsinchu, Taiwan  
- **ORCID**: [https://orcid.org/0009-0006-7049-3295](https://orcid.org/0009-0006-7049-3295)  
- **Version**: `v1.0.0` (2026-12-16)  
- **DOI**: [https://doi.org/10.5281/zenodo.25294456](https://doi.org/10.5281/zenodo.25294456)  
- **License**: Code under [MIT License](LICENSE); technical reports and documentation under [CC-BY-4.0](LICENSE).

```bibtex
@techreport{wu2026triadctcav3,
  author      = {Wu, Yu-Hao},
  title       = {Triad-CTCA v3: An AI-Native Computational Language and Bidirectional Cognitive Architecture — Research Design and Preliminary Results},
  institution = {National Tsing Hua University},
  address     = {Hsinchu, Taiwan},
  year        = {2026},
  month       = dec,
  version     = {1.0.0},
  doi         = {10.5281/zenodo.25294456},
  url         = {https://github.com/iceca0109/AI-Native-Language}
}
```
