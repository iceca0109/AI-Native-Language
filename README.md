# AI-Native Computational Language (`S-CTCA`)

**English** | [繁體中文 (Traditional Chinese)](README.zh-TW.md)

> **Core Research Question**  
> *In what mathematical form should information exist so that neural networks can learn, reason, store knowledge, and compute more efficiently?*

This project investigates an **AI-Native Computational Language**—not a human text syntax or an external symbolic solver bolted onto a neural network, but an intrinsic mathematical representation and algebra in which **data, shared unknown relations, conditional rules (Rule-as-Data), and reversible/irreversible state updates** live natively in polynomial-dimensional real matrix spaces and remain end-to-end differentiable.

---

## Core Ideas & Architecture

### 1. Structural Bottlenecks of Single-Algebra Approaches
- **$\mathbb{F}_2$ / Modulo-2 Representations**: Suffer from exponential real linear representation dimension ($2^n - 1$) and antipodal phase cancellation ($\pm 2^{-m}$ Walsh spectrum), producing flat statistical-query (SQ) deserts under endpoint-only supervision.
- **Pure Orthogonal Groups ($O(d)$) + Point Attractors**: In $O(d)$, the only idempotent element ($e^2 = e$) is $I_d$, making it impossible to natively embed irreversible cognitive operations (conjunction, marginalization/forgetting, state overwrite, deductive closure). Moreover, 0D point attractors force hallucination on shared unknown variables.
- **Single-View Impossibility**: Even the simplest conditional update $B' = A \vee B$ simultaneously violates $\mathbb{F}_2$-affine closure, $\mathbb{R}$-affine closure, and Schaefer's majority polymorphism ($\operatorname{Maj}$), proving that neither an affine/quadratic operator nor a pairwise 2-SAT tropical matrix alone can form a closed cognitive loop.

### 2. Unified Cognitive Closure Architecture: **`S-CTCA`**
We introduce **Stratified Choi–Tropical Cognitive Algebra (`S-CTCA`: `LF-COA / S-CREO ⊣ Sp-HTMA`)**, enabling native cross-type interoperability and closed-loop reasoning $K_{t+1} = \operatorname{Reason}(K_t, R_t)$ without an external neural switching controller:

| Component | Mathematical Object | Cognitive Role | Key Properties |
|---|---|---|---|
| **`LF-COA`** | Locally Factorized Choi PSD Operators (`LPDO`) | Discrete shared unknown entanglement, conditional transforms & **Rule-as-Data** | States and rules share one PSD operator type; universal contraction $\operatorname{Eval}(J(\mathcal{R}), \rho)$ automatically sums conditional branches and disentangles (`Schmidt rank 2 -> 1`). Achieves $d=2$ vs. classical column-stochastic $D \ge q$ separation on $\mathsf{CyclicLock}_q$. |
| **`S-CREO`** | Stratified Resolvent $(w, P, W, \mu)$ + Tristable Plateau Purification $\Psi_\eta$ | Continuous affine/Gaussian constraints, high-treewidth equality rings & soft uncertainty | Decouples hard projector $P^2=P$ from soft precision $W|_{\operatorname{Im}P}\succ 0$ (eliminating $\infty-\infty$ singularities); non-asymptotic Davis–Kahan bound proves $\tilde{\Omega}(\sqrt{k})$ per-entry spectral denoising while preserving genuine soft uncertainty with zero drift. |
| **`Sp-HTMA`** | Bipartite Idempotent-Body Sparsemax Tropical Algebra ($\max^{\text{sp}}_\tau / \min^{\text{sp}}_\tau$) | Multi-step logical deduction & **Horn-SAT (P-complete)**, breaking the $\operatorname{Maj}$ ceiling | Exact $C^1$ conservative Danskin gradients (zero curl), row-substochastic Jacobian ($\|J^{(t)}\|_\infty \le 1$), zero decoy gradient leakage, and graph-size-independent crystallization error $\le \frac{L\tau}{2}$. |
| **Homogeneous Resolvent Adjunction ($\alpha_\tau \dashv \gamma$)** | $\alpha_\tau(K)(\ell) = M \cdot \frac{\operatorname{tr}(\Pi_{\bar\ell}K)}{\operatorname{tr}(\Pi_{\bar\ell}K)+\tau\operatorname{tr}(K)+\tau^2}$ | Native bidirectional bridge between operator states and logical deduction | Globally $C^\infty$ with zero $0/0$ singularity; keeps intermediate CP-TNI operator states unnormalized for unconditional trace-norm 1-Lipschitz stability all the way to contradiction $\bot \equiv 0$. |

### 3. Five Logically Independent Generating Axioms (`I1–I5`)
1. **I1 — Ordered Two-Port Irreversible Cognitive Closure** (states, shared unknown relations, and rules closed under associative composition, idempotent conjunction, and forgetting).
2. **I2 — Polynomial Real-Operator Realizability & Gauge Equivariance**.
3. **I3 — Variable-Rank / Tristable Soft-Preserving Attractors & 1-Lipschitz Stability**.
4. **I4 — Non-Antipodal Conservative Substochastic Gradient Geometry** (Low-Leap learnability).
5. **I5 — Hypergraph Local Factorization & $O(q^2)$ Local Updates** (proven logically independent of `I1–I4`).

---

## Key Experimental Results

All 7 experiments are fully reproducible with fixed seeds and raw JSON logs included in `experiments/`:

- **Strict Equal 1-Bit Endpoint Learnability (`exp1_endpoint_learnability.py`, NumPy CPU)**:  
  Under identical 2-layer MLP (`13,569` params) and zero intermediate labels ($n=40, m=8$), $\mathbb{F}_2$ quadratic composition collapses to random guessing (`0.5130 ± 0.0107`), whereas monotone threshold cones and balanced tropical implication chains reach **`0.9982 ± 0.0009`** and **`0.9982 ± 0.0004`** (`0.8487 / 0.8493` under 10% label noise).
- **Native Closed-Loop Interoperability & Zero-Shot Unseen Rule Composition (`exp7_sctca_closed_loop.py`, PyTorch CUDA, 5 seeds)**:  
  On a 3-step closed-loop reasoning benchmark (shared unknown entanglement $\to$ Rule-as-Data conditional transform preserving independent soft knowledge $D$ $\to$ Horn deduction via $\alpha_\tau$ $\to$ write-back to operator state), **`S-CTCA` (only 293 parameters)** achieves **`OOD_Acc = 0.7763`** and **`SoftD_MAE = 0.00000`**, outperforming:
  - External Controller Glued MLP (`0.5959`, **+18.0%**)
  - DeltaProduct (`0.6551`, **+12.1%**) & Column-Stochastic RNN (`0.7125`, **+6.4%**)
  - 17×-parameter Transformer (`0.4047`, **+37.2%**) & VSA/HRR (`0.3699`, **+40.6%**)
- **Same-Semantics Multi-Step Horn+3-OR Reasoning (`exp5_sp_htma_and_semantic_parity.py`, PyTorch CUDA)**:  
  With identical input-output semantics and 1-bit endpoint supervision, **`Sp-HTMA` (4,160 params)** reaches **`0.9943`** test / **`0.9910`** OOD accuracy, outperforming a 3×-parameter Transformer (`0.9897`), VSA/HRR (`0.9895`), Probabilistic Circuits (`0.9871`, **+18.3%** OOD advantage in low-data regime), and MLP (`0.9726`). Under 10% label noise and dense equivalence cliques ($n=24$), `Sp-HTMA` achieves **`0.9928`** vs. `ST-Softmin` (`0.8569`) and `Log-Mean-Exp` (`0.7910`).
- **Off-Diagonal Coherence Boundary (`exp4_offdiag_separation.py`) & Soft-Uncertainty Denoising (`exp6_screo_psi_denoising.py`)**:  
  - Pure discrete $T_{10}$ ($L=1024$): Column-Stochastic (`1.0000`) matches `HOC` (`1.0000`), confirming off-diagonal terms are unnecessary for fixed-basis discrete monoids.
  - $\mathsf{CyclicLock}_5$ ($L=1024$): `HOC_d2` (28 params) achieves positive zero-false-positive margin `+0.1023`, while ablating off-diagonal terms collapses to `0.00` and `ColStoch_D2` fails (`-0.0160`). *(Honest limitation: large primes $q=11, 23$ and continuous $SO(2)$ hit high-frequency trigonometric local minima under single-stage random-init BPTT.)*
  - `S-CREO + Psi_eta` maintains soft-uncertainty error at `0.033–0.063` across $\kappa_* \in \{0.05, 0.20, 0.35, 0.70\}$ (vs. `0.9925` collapse for standard McWeeny) with consistent **`0.70√k`** denoising gain (`11.18×` at $k=256$).
- **Eight Rigorously Documented Counterexamples (`docs/counterexamples-and-insights.md`)**:  
  Including the $-\Theta(2^k\tau)$ self-intersecting binary-tree walk drift explosion in unclamped Soft Floyd–Warshall, the exact $(3/2)^k - 5/4$ backward gradient explosion of `ST-Softmin` Floyd–Warshall (`0.00e+00` error vs. PyTorch autograd), $+\tau\ln(R+1)$ false-doubt drift in `Log-Mean-Exp`, and the coupled two-timescale crystallization condition $\tau_{\text{sp}} \ll \tau_\alpha$.

---

## Repository Structure

```text
AI-Native-Language/
├── README.md                                        # English overview (this file)
├── README.zh-TW.md                                  # Traditional Chinese overview
├── docs/
│   ├── architecture-and-results-zh.md               # Unified technical report (Traditional Chinese)
│   └── counterexamples-and-insights.md              # Consolidated counterexamples & structural insights
└── experiments/
    ├── exp1_endpoint_learnability.py                # Equal 1-bit endpoint supervision separation (NumPy)
    ├── exp2_tropical_drift_and_crystallization.py   # Soft-tropical drift hierarchy & 2-SAT crystallization (NumPy)
    ├── exp3_irreversible_operators.py               # CREO_bot associativity, McWeeny denoising & HOC L=1024 (NumPy)
    ├── exp4_offdiag_separation.py                   # Pure T_10 vs CyclicLock_q off-diagonal separation (PyTorch)
    ├── exp5_sp_htma_and_semantic_parity.py          # Sp-HTMA vs ST-Softmin/LME & same-semantics baselines (PyTorch)
    ├── exp6_screo_psi_denoising.py                  # Stratified S-CREO + Psi_eta vs McWeeny/VSA & Axiom I5 (PyTorch)
    ├── exp7_sctca_closed_loop.py                    # End-to-end S-CTCA closed-loop & zero-shot OOD (PyTorch)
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
```

## Open Problems
1. **High-Frequency Rotational BPTT Local Minima**: Frequency curricula, spectral initialization, or Lie-algebra parameterization for large-prime $\mathsf{CyclicLock}_q$ ($q=11, 23$) and $SO(2)$.
2. **Structured Low-Rank Rule-as-Data & Automated Two-Timescale Annealing**: Gauge-fixing `LF-COA` rule operators to push zero-shot unseen composition accuracy beyond `0.7763` toward `>0.95`.
3. **Real-World Neuro-Symbolic Benchmarks**: Same-budget evaluation on **CLUTRR**, **ProofWriter**, and noisy multi-hop knowledge graphs.
