# AI-Native Computational Language (`S-CTCA` & `B-FECA-TRW`)

**English** | [繁體中文 (Traditional Chinese)](README.zh-TW.md)

> **Core Research Question**  
> *In what mathematical form should information exist—and what bidirectional neural architecture does it unlock—so that AI systems can learn, reason, store knowledge, and compute more efficiently?*

This project explores an **AI-Native Computational Language** paired with a **Bidirectional Brain-Like Neural Architecture**:

```text
External World Information
          ↓
       Encoder
          ↓
  AI-Native Language (S-CTCA / Gibbs-Choi / Sparsemax-Tropical)
          ↕
 Bidirectional Neural Network (B-FECA-TRW) ←→ Intrinsic Math Reasoning (PH-MON)
          ↕
 Active Knowledge Memory (Convex-HARM)
          ↓
 Observation / Measurement Decoder (POVM / Lüders)
          ↓
    External Output
```

Unlike traditional unidirectional neural networks (MLPs, Transformers, RNNs, SSMs), information, shared unknown relations, conditional rules (**Rule-as-Data**), and long-term memory coexist natively in polynomial-dimensional real matrix spaces and interact through **bidirectional convex free-energy relaxation, Heisenberg adjoint pullbacks, and non-destructive observation**.

---

## Core Architecture

### 1. Bidirectional Convex Free-Energy Core (`B-FECA-TRW`) & Observation Readout
- **Resolving Logical Asymmetry vs. Energy Symmetry**: Asymmetric Horn rules ($A \wedge B \Rightarrow C$) are lifted into **symmetric positive-semidefinite forbidden-state Hamiltonians** ($H_c = \lambda_c |110\rangle\langle 110|$) on local hypergraph operator cliques, paired with symmetric Clark / Noisy-OR abduction completion potentials and weak Occam priors inside one strictly convex **Lieb Quantum–Classical Tree-Reweighted (`Q-TRW`) Free Energy**.
- **$O(k)$ Subtraction-Free Rank-1 Log-Cavity Messages**: Eliminates $2^{k+1}$ clique blowup and numerical underflow, natively unifying **forward deduction**, **backward Modus Tollens**, **competitive abduction**, and **top-down noisy perception repair** within a single equilibrium dynamics.
- **Gibbs-Choi Fusion & POVM/Lüders Observation Decoder**: Unifies forward Schrödinger evolution and one-step backward Heisenberg entanglement pullback via Choi matrices $J(\mathcal{R})$; readout uses local weak measurement (`POVM`) so answering queried variables never collapses or hallucinates unobserved shared entanglement.

### 2. Active Bidirectional Knowledge Memory (`Convex-HARM`)
- Combines high-dimensional **Sparsemax semantic-key routing** with convex-hull operator potentials under a proven **bilateral key-resonance margin**: distractor rules are gated to **exact zero** ($a_m^* \equiv 0$, zero interference across 1,000+ rules) while active rules stay saturated ($a_m^* \equiv 1$) until full crystallization.
- Supports **multi-hop progressive recall**, test-time **$O(1)$ zero-forgetting local writeback** (Hypergraph Locality Axiom **I5**), and lossless **Choi link-product rule compilation** (compressing 4-hop chains into 1-hop shortcuts).

### 3. No-BPTT Learning (`O-EP` / `Phantom-IFT`) & Port-Hamiltonian Interface (`PH-MON` / `TR-AME`)
- **Non-Commutative Operator Equilibrium Propagation (`O-EP`)**: Computes exact gradients via local free/nudged equilibrium contrast ($\beta \le 0.1\tau$, error $O((\beta/\tau)^2)$) in **$O(1)$ depth memory**—eliminating $O(T)$ BPTT memory explosion.
- **Port-Hamiltonian Monotone Operators (`PH-MON`) & Time-Reversal Adjoint Equilibrium (`TR-AME`)**: Turns directed continuous flows into antisymmetric symplectic flows ($M = R - J,\; R \succeq \mu I,\; J = -J^\top$) with unconditionally contractive implicit Cayley resolvents ($O(\kappa^2) \to O(\kappa)$) and exact $O(1)$-memory adjoint gradients ($J \mapsto -J$). Combined with **dyadic multiscale bidirectional midpoint alignment (`MultiScale-Bi`)** and **gauge-fixed adjoint cycle consistency**, this resolves both high-frequency rotational BPTT local minima and unstructured Rule-as-Data gauge ambiguity.

### 4. Unified Algebraic Substrate (`S-CTCA`: `LF-COA / S-CREO ⊣ Sp-HTMA`) & Five Independent Axioms (`I1–I5`)
- Built upon **Stratified Choi–Tropical Cognitive Algebra**: `LF-COA` (discrete Choi `LPDO` Rule-as-Data), `S-CREO + Psi_eta` (stratified resolvent + tristable plateau spectral purification achieving non-asymptotic $\tilde{\Omega}(\sqrt{k})$ denoising with zero soft-uncertainty drift), `Sp-HTMA` (P-complete Horn-SAT with conservative Danskin gradients and graph-size-independent $\frac{L\tau}{2}$ crystallization), bridged by the globally $C^\infty$ homogeneous resolvent adjunction $\alpha_\tau \dashv \gamma$.
- **Five Logically Independent Axioms**: **I1** Ordered Two-Port Irreversible Closure, **I2** Polynomial Real-Operator Realizability & Gauge Equivariance, **I3** Variable-Rank / Tristable Soft-Preserving Attractors & 1-Lipschitz Stability, **I4** Non-Antipodal Conservative Substochastic Gradient Geometry, **I5** Hypergraph Local Factorization & $O(q^2)$ Local Updates.

---

## Summary of Main Experimental Results (11 Reproducible Benchmarks)

All scripts (`experiments/exp1`–`exp11`) include fixed seeds and saved raw JSON logs:

| Benchmark | Task & Fair Baselines | Key Quantitative Result |
|---|---|---|
| **`exp8_tridirectional_and_depth_extrap.py`** | Single-weight zero-retraining tri-directional reasoning (trained **forward-only**) & zero-shortcut depth extrapolation ($D=3 \to 10$) | **38-param `B-FECA-TRW`**: `Fwd=0.9978`, controlled Modus Tollens **`0.8750` ($\Delta P=+0.745$)** (beats 689×-param omni-masked Transformer `+0.695`; all forward baselines = `0.0000`), `Occam=1.00`; **$D=3 \to 10$ bidirectional extrapolation = `1.0000`** (unidirectional `Sp-HTMA` `0.4909`, `Graph-Trans` `0.5117`, `DEQ-GNN` `0.4805`). |
| **`exp9_topdown_perception_and_povm.py`** | Top-down noisy perception repair ($\sigma=1.8$), Heisenberg entanglement pullback & 1,000-round POVM observation | `B-FECA-TRW` (`915` params) repairs noisy perception **`+12.31%`** (`0.6477 -> 0.7708`; 45×-param Transformer `0.8074`); one-step Heisenberg pullback recovers **`1.0000 bit`** entanglement (`Schmidt 1->2`); 1,000-round POVM preserves **`1.0000 bits`** / lock-in **`1.0000`** (collapsing decoder `0.4920`). |
| **`exp10_convex_harm_memory_and_i5.py`** | Active multi-hop recall over $S=50, 200, 1000$ distractor rules, test-time I5 writeback & Choi compilation | **`Convex-HARM`**: `1.0000 / 1.0000 / 0.9056` (**`99.90%` exact zero distractor gating** vs. `Softmax-Hopfield` `0.4917`, `RAG` `0.4972`); test-time I5 writeback achieves **`0.0000` forgetting / `1.0000` new-rule acc in `1.66 ms`** (`Online SGD` forgets `0.6700`); 4-hop $\to$ 1-hop Choi compilation: **`0.00e+00` error, `4.21×` speedup**. |
| **`exp11_nobptt_learning_and_phmon.py`** | No-BPTT learning ($T=100$ VRAM/speed), stiff `PH-MON/TR-AME`, $\mathsf{CyclicLock}_{q=11,23}$ & gauge-fixed OOD | At $T=100$, `BPTT` explodes to **`7,467.8 MB` (`5,585 ms`)**, while **`O-EP`** stays constant **`113.1 MB` (`66.0×` less VRAM, `19.4×` faster, `cos=1.000000`)**; `MultiScale-Bi` solves $\mathsf{CyclicLock}_{q=11, 23}$ **`10/10` on both primes** (vs. `0/10` single-stage Cayley); **69-param gauge-fixed `S-CTCA`** reaches **`0.9461`** zero-shot unseen rule-composition OOD (`SoftD_MAE=0.00000`). |
| **`exp5` & `exp7`** | Same-semantics multi-step Horn+3-OR & 3-step closed-loop OOD | `Sp-HTMA` (`4,160` params) achieves **`0.9943`** / OOD **`0.9910`** (beats 3×-param Transformer, VSA, ProbCircuit `+18.3%` low-data OOD); closed-loop `S-CTCA` (`293` params) outperforms external glued controller (`+18.0%`), DeltaProduct (`+12.1%`), 17× Transformer (`+37.2%`). |
| **`exp1`–`exp4`, `exp6`** | Equal 1-bit endpoint learning, soft-tropical drift hierarchy, off-diagonal coherence & soft denoising | Equal 1-bit separation: `F2_Quad8` `0.5130` vs. monotone/tropical **`0.9982`**; $\mathsf{CyclicLock}_5$ `HOC_d2` `+0.1023` vs. diagonal ablation `0.00`; `S-CREO + Psi_eta` `0.033–0.063` soft error & **`0.70√k`** denoising (`11.18×` at $k=256$). |

---

## Repository Structure

```text
AI-Native-Language/
├── README.md                                        # English overview (this file)
├── README.zh-TW.md                                  # Traditional Chinese overview
├── docs/
│   ├── architecture-and-results-zh.md               # Unified technical report (Traditional Chinese)
│   └── counterexamples-and-insights.md              # 15 documented counterexamples (CE-1 – CE-15) & design laws
└── experiments/
    ├── exp1_endpoint_learnability.py                # Equal 1-bit endpoint supervision separation (NumPy)
    ├── exp2_tropical_drift_and_crystallization.py   # Soft-tropical drift hierarchy & 2-SAT crystallization (NumPy)
    ├── exp3_irreversible_operators.py               # Resolvent associativity, McWeeny denoising & HOC L=1024 (NumPy)
    ├── exp4_offdiag_separation.py                   # Pure T_10 vs CyclicLock_q off-diagonal separation (PyTorch)
    ├── exp5_sp_htma_and_semantic_parity.py          # Sp-HTMA vs ST-Softmin/LME & same-semantics baselines (PyTorch)
    ├── exp6_screo_psi_denoising.py                  # Stratified S-CREO + Psi_eta vs McWeeny/VSA & Axiom I5 (PyTorch)
    ├── exp7_sctca_closed_loop.py                    # End-to-end S-CTCA closed-loop & zero-shot OOD (PyTorch)
    ├── exp8_tridirectional_and_depth_extrap.py      # Zero-retraining tri-directional reasoning & D=3->10 (PyTorch)
    ├── exp9_topdown_perception_and_povm.py          # Top-down noisy perception, Heisenberg pullback & POVM (PyTorch)
    ├── exp10_convex_harm_memory_and_i5.py           # 1,000-rule Convex-HARM recall, I5 writeback & Choi compile (PyTorch)
    ├── exp11_nobptt_learning_and_phmon.py           # O-EP / Phantom-IFT O(1) VRAM, PH-MON & CyclicLock 10/10 (PyTorch)
    └── exp*_results.json                            # Saved raw experimental outputs
```

## Reproducing the Experiments

```bash
# Pure CPU (NumPy only)
python experiments/exp1_endpoint_learnability.py
python experiments/exp2_tropical_drift_and_crystallization.py
python experiments/exp3_irreversible_operators.py

# PyTorch (GPU recommended; CPU supported)
python experiments/exp4_offdiag_separation.py
python experiments/exp5_sp_htma_and_semantic_parity.py
python experiments/exp6_screo_psi_denoising.py
python experiments/exp7_sctca_closed_loop.py
python experiments/exp8_tridirectional_and_depth_extrap.py
python experiments/exp9_topdown_perception_and_povm.py
python experiments/exp10_convex_harm_memory_and_i5.py
python experiments/exp11_nobptt_learning_and_phmon.py
```

## Open Problems
1. **Joint Bidirectional Training of Clark Abduction Potentials**: Closing the remaining gap on deep 3-hop abduction (`0.3333`) and extreme noisy perception when trained purely forward.
2. **Real-World Neuro-Symbolic & Dynamic Knowledge Graph Benchmarks**: End-to-end evaluation on **CLUTRR**, **ProofWriter**, and 10,000+ rule dynamic knowledge bases.
3. **Adaptive Clique Merging & Fused Sparse Triton/CUDA Kernels**: Narrowing the odd-XOR Sherali–Adams integrality gap and eliminating shallow-depth Python relaxation latency.
