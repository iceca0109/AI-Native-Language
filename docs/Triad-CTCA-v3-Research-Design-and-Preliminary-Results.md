# Triad-CTCA v3: An AI-Native Computational Language and Bidirectional Cognitive Architecture — Research Design and Preliminary Results

**Author:** Yu-Hao Wu  
**Affiliation:** National Tsing Hua University, Hsinchu, Taiwan  
**ORCID:** [https://orcid.org/0009-0006-7049-3295](https://orcid.org/0009-0006-7049-3295)  
**Version:** `v1.0.0` (December 16, 2026)  
**DOI:** [https://doi.org/10.5281/zenodo.25294456](https://doi.org/10.5281/zenodo.25294456)  
**Repository:** [https://github.com/iceca0109/AI-Native-Language](https://github.com/iceca0109/AI-Native-Language)  
**License:** Code under MIT License; Document under CC-BY-4.0

---

## Abstract

Most contemporary neural reasoning systems either operate autoregressively in surface human token space (e.g., Chain-of-Thought LLMs) or perform unidirectional continuous latent prediction (e.g., recent Joint-Embedding Predictive Architectures such as `StepJEPA`, `JEPA-Reasoner`, and `Inside-JEPA`). While moving computation out of surface tokens into abstract latent spaces is a major step forward, unidirectional predictors still lack intrinsic mathematical mechanisms for exact bidirectional logical deduction and abduction, zero-leakage open-world abstention, orthogonal separation of *lack of evidence* (*Unknown*) from *conflicting evidence* (*Contradiction*), defeasible rule override, and zero-forgetting test-time rule insertion.

This technical report documents the research design, mathematical specification, and preliminary reproducible GPU results of **`Triad-CTCA v3`** (*Triadic Choi–Tropical Cognitive Architecture*), an **AI-native computational language** paired with a **bidirectional triadic cognitive architecture**. Within a single block-strictly-convex free-energy functional $\mathcal{F}_{\text{uni}}$, three subsystems co-compute and co-learn over a shared AI-native workspace: (1) a strongly monotone Port-Hamiltonian recurrent neural core (`PH-RNN`), (2) an intrinsic mathematical reasoning core (`Q-TRW` / multi-rank defeasible `Hyper-Q-TRW`), and (3) a sparse active knowledge memory (`Convex-HARM`) supporting $O(1)$ test-time zero-forgetting rule insertion (`64/64` continual writes with exact $\operatorname{TV} \equiv 0$). Readout is performed via a detached non-destructive dual-layer `POVM` observer, and deep recurrent training ($T \in \{12, 20, 32, 50\}$) operates in $O(1)$ depth VRAM via `CUDA-Graph + 1-Step GMRES-IFT`, `RR-IFT Safe`, and local predictive coding (`μPC-Triad`, achieving `10.19×` speedup and `6.17×` lower VRAM than full BPTT at $T=50$ while outperforming BPTT in accuracy). Across seven public benchmarks (`CLUTRR` dual-track, `ProofWriter-OWA`, `BoardgameQA`, `UMLS`, `Kinship`, strict full-14,541-entity `FB15k-237`, and `WN18RR`), we report both strong empirical advantages over 2023–2026 baselines and honest architectural limitations that motivate our next-generation research.

---

## 1. Research Motivation and Core Vision

### 1.1 The Fundamental Question

> **In what mathematical form should information exist—and what bidirectional neural architecture does it unlock—so that AI systems can learn, reason, store knowledge, and compute more efficiently?**

Standard deep learning architectures inherit two deep structural bottlenecks:
1. **Unidirectional Pipeline Fragility**: Conventional pipelines chain perception, memory retrieval (e.g., RAG), reasoning, and decoding unidirectionally. Downstream logical contradictions cannot flow backward to repair upstream perceptual or linguistic ambiguities; test-time missing-edge abduction requires expensive brute-force search; and updating knowledge requires gradient fine-tuning that causes catastrophic forgetting.
2. **Surface-Token vs. Unstructured-Latent Dichotomy**: Reasoning in human token space wastes capacity on surface syntax and accumulates autoregressive errors. Conversely, recent latent-reasoning architectures (`StepJEPA`, `JEPA-Reasoner`, `Inside-JEPA`, `Looped Transformer`, `Recurrent-Depth / Huginn`, `EBT`) operate in unstructured Euclidean latent spaces without variational convexity, conditional calibration, or explicit rule-memory separation—making them prone to overconfident hallucinations on unreachable open-world queries, inability to distinguish *Unknown* from *Contradiction*, and lack of zero-forgetting rule editability.

### 1.2 System Blueprint: From Modular Pipelines to Triadic Co-Computation

Rather than gluing separate neural networks and symbolic solvers together with an external controller, `Triad-CTCA v3` embeds perception, reasoning, and memory inside a single coupled dynamical workspace:

```text
           External World Input (Graphs, Knowledge Bases, Natural Language)
                                         ↓
             Encoder Enc_φ (Symbolic Embeddings / From-Scratch Text Encoder)
                                         ↓
     ┌───────────────────────────────────────────────────────────────────────┐
     │   AI-Native Workspace  Z = (H, (Q, B), a)  +  Edge Uncertainty u_e   │
     └───────────────────────────────────────────────────────────────────────┘
                     ↕  (Contractive Bidirectional Free-Energy Loop)
     ┌───────────────────────────────────────────────────────────────────────┐
     │      Port-Hamiltonian Recurrent Neural Network  PH-RNN (Cayley)       │
     │               ↕                                      ↕                │
     │   Calibrated Math Reasoning        ⇄       Active Knowledge Memory    │
     │   (Q-TRW / Defeasible Hyper-Q-TRW)         (Convex-HARM + I5 Write)   │
     └───────────────────────────────────────────────────────────────────────┘
                                         ↓
       Non-Destructive Detached Dual-Layer POVM Observer (p_obs, u, ΔF_raw, ΔF_res)
                                         ↓
                                  External Output
```

Every double-headed arrow in the diagram is derived directly from the first-order optimality conditions of a single joint free-energy functional $\mathcal{F}_{\text{uni}}$ (augmented with an antisymmetric symplectic flow $J = -J^\top$ for sequential/contextual dynamics in `PH-RNN`).

---

## 2. Mathematical Definition of the AI-Native Computational Language

### 2.1 Five Independent Design Axioms (`I1–I5`)

Our information representation is governed by five logically independent algebraic and geometric axioms:
- **I1 (Ordered Two-Port Irreversible Closure)**: States, shared unknown relations, and conditional rules (*Rule-as-Data*) inhabit a unified operator/belief space closed under associative composition, idempotent conjunction, and existential forgetting.
- **I2 (Polynomial Real-Operator Realizability & Gauge Equivariance)**: All objects live in $\operatorname{poly}(n)$-dimensional real matrix or belief-polytope spaces and are equivariant under entity renaming and local basis changes.
- **I3 (Soft-Preserving Attractors & 1-Lipschitz Stability)**: Unobserved degrees of freedom remain maximum-entropy (*Unknown*) without hallucinating spurious certainty, while long multi-hop chains avoid drift or variance explosion.
- **I4 (Non-Antipodal Conservative Gradient Geometry)**: Compositional primitives avoid $\mathbb{F}_2$ parity phase cancellation ($\pm 2^{-m}$ Walsh flatlands) by preserving monotone/substochastic gradient geometry.
- **I5 (Hypergraph Locality & $O(1)$ Zero-Forgetting Writeback)**: Adding a new rule atom modifies only a local memory slot with exact zero perturbation ($\operatorname{TV} \equiv 0$) to previously learned queries whenever a bilateral key-margin condition holds.

### 2.2 Unified Workspace $\mathbf{Z} = (\mathbf{H}, (\mathbf{Q}, \mathbf{B}), \mathbf{a})$

Given an inverse-edge augmented entity graph $G = (V, E)$ (or a grounded proposition–rule hypergraph for open-world logic), the AI-native workspace couples three native views:

1. **Continuous Semantic State $\mathbf{H} = (\{h_e\}_{e\in E}, \{h_v\}_{v\in V})$**: Encodes continuous linguistic context, pronoun/gender cues, and local neighborhood features initialized from encoder anchors $x_e^{\text{enc}} \in \mathbb{R}^{d_h}$. A projection head $W_{\text{rel}}$ induces a soft edge relation distribution $\pi_e(h_e) = \operatorname{softmax}(W_{\text{rel}} h_e / \tau_{\text{enc}})$ and the **normalized edge uncertainty gate**:
   $$u_e(h_e) \;:=\; \frac{H(\pi_e(h_e))}{\ln R} \;\in\; [0, 1]$$
   which satisfies $u_e \to 0$ on crisp observed edges and $u_e = 1$ on masked/unobserved edges, with dimension-independent global Lipschitz bound $L_u = \big(1 + \frac{1}{e\ln R}\big)\frac{\|W_{\text{rel}}\|_2}{\tau_{\text{enc}}}$.
2. **Query-Conditioned Variational Belief State $(\mathbf{Q}, \mathbf{B}) \in \mathcal{L}(G)$**: Lies on the local marginal consistency polytope ($\sum_{r_3} b_e(r_1, r_3) = q_u(r_1)$, $\sum_{r_1} b_e(r_1, r_3) = q_v(r_3)$). Rather than expanding $O(N^3)$ all-pairs tensors, beliefs are query-conditioned on source $s$ (clamped to canonical `SELF`), compressing message passing to **$O(|E|)$** per step. Depending on task semantics, node beliefs take either:
   - **Mutually Exclusive Simplex $\Delta_{R+1}$** (e.g., single-label kinship composition in `CLUTRR`), or
   - **Channel-Normalized Independent Binary Channels $\Delta_2^C$** (eliminating the $1/m$ simplex ceiling on multi-label dense KGs such as `UMLS`, `Kinship`, `FB15k-237`, and unifying open-world truth values in `ProofWriter-OWA` and `BoardgameQA`).
3. **Active Rule-Memory Activations $\mathbf{a} \in [0, 1]^{|E|\times M}$**: Selects sparse low-rank first-order rule atoms $\mathcal{M} = \{(\mathbf{k}_m, \mathbf{u}_m, \mathbf{e}_m, \mathbf{v}_m, \lambda_m)\}_{m=1}^M$ via box-constrained convex projection, gating distractor rules to **exact zero** ($a_{e,m}^* \equiv 0$).

### 2.3 Inner-Temperature Conditionally Calibrated Potential (Exact Zero Leakage)

A core mathematical pitfall in multi-relation energy-based reasoning is **uncalibrated forbidden-state entropy leakage**: penalizing forbidden conclusions on an edge whose endpoint $v$ is unobserved leaks a spurious backward bias $\Delta\theta_{\text{leak}} = \tau \ln \frac{R}{k_0 + (R-k_0)e^{-\lambda/\tau}} > 0$ (e.g., `1.497808` at $R=20, \tau=0.5, \lambda=6$, collapsing valid premises by `19×`). Furthermore, multiplying a calibrated log-potential externally by any sharpening factor $\gamma \neq 1$ resurrects leakage by Jensen's inequality (e.g., `-1.497749` at $\gamma=2$).

`Triad-CTCA` resolves both failures uniquely via the **row-normalized inner-temperature conditional potential**:
$$S_e(r_1, r_3; h_e, a_e) = \sum_{m=1}^M a_{e,m} \lambda_m \langle \pi_e(h_e), \mathbf{e}_m \rangle u_{m, r_1} v_{m, r_3} + \gamma_{\text{nn}}\psi_{\text{nn}}(h_e)_{r_1, r_3}$$
$$P_e(r_3 \mid r_1) = \operatorname{softmax}_{r_3}\!\left(\frac{S_e(r_1, \cdot)}{\tau_{\text{rule}}}\right), \qquad \Phi^{\text{cal}}_e(r_1, r_3) := -\tau \ln P_e(r_3 \mid r_1), \qquad \tau_{\text{rule}} \ll \tau$$
Because $\sum_{r_3}\exp(-\Phi^{\text{cal}}_e(r_1, r_3)/\tau) \equiv 1$ and spanning-tree weights $\rho_e$ cancel identically in the TRW stationary exponent ratio, **any unobserved free subgraph returns exact zero backward cavity message** (`0.00000000`), while $\tau_{\text{rule}} \ll \tau$ performs hop-wise nonlinear denoising crystallization across arbitrary chain lengths.

### 2.4 Multi-Rank $O(k+r)$ Disjunctive & Defeasible `Hyper-Q-TRW`

To support general open-world logic with multi-premise conjunction, negation, multi-head disjunction ($A_1 \land \dots \land A_k \Rightarrow B_1 \lor \dots \lor B_r$), and conflicting rule priorities ($f \succ g$, defeasible logic), we generalize edge potentials to bipartite proposition–rule hypergraphs in **$O(k+r)$** instead of $O(2^{k+r})$:

1. **Excess-Confidence Crystallization Gate**: Using linear binary entropy $1 - H_2(q)/\ln 2$ suffers from a logarithmic derivative singularity $c'(q) = \frac{1}{\ln 2}\ln\frac{q}{1-q} \to +\infty$ as $q \to 1^-$, amplifying small noise across multi-hop conjunctions. Replacing it with the **excess-confidence crystallization gate**:
   $$\tilde{p}_j^{\text{eff}} := \tanh\!\big(4.5\,(2 q_j^{\text{cav}}(s_j) - 1)_+\big)$$
   preserves exact zero false firing at `Unknown` ($q=0.5 \implies \tilde{p}_j^{\text{eff}} \equiv 0$) while contracting the boundary slope to `0.00443` as $q \to 1^-$, achieving `4.44e-16` algebraic equivalence to brute-force $2^{k+r}$ marginalization with exact `[0.0, 0.0, 0.0]` open-world leakage, `0.9699` unit resolution, and `0.9608` differentiable Modus Tollens.
2. **Multiplicative Defeasible Priority Suppression**: For rules with explicit priority preferences $f \in \operatorname{Def}(g)$ ($f$ defeats $g$), the effective strength of rule $g$ is modulated by:
   $$\gamma_g^{\text{def}} := \prod_{f \in \operatorname{Def}(g)} \big(1 - \kappa_{\text{def}} P_{\text{body}}^{\text{eff}}(f)\big), \qquad \kappa_{\text{def}} \in [0.96, 0.99] < 1$$
   This guarantees: (i) zero collateral damage when defeater $f$ is inactive ($\gamma_g^{\text{def}} \equiv 1$); (ii) immunity to gang-up overrides by $M$ low-priority rules; (iii) automatic multi-level reinstatement ($f_0 \succ f_1 \succ f_2$); and (iv) strict Banach contraction even under cyclic priority preferences ($f_1 \succ f_2 \succ f_1$).

---

## 3. Triadic Bidirectional Neural Architecture (`Triad-CTCA v3`)

### 3.1 Single Joint Triadic Free Energy and Small-Gain Loop Stability

The workspace minimizes a single joint functional (plus antisymmetric symplectic operator $J = -J^\top$ on `PH-RNN`):
$$\mathcal{F}_{\text{uni}}(\mathbf{H}, \mathbf{Q}, \mathbf{B}, \mathbf{a}; \mathbf{x}) \;=\; \mathcal{F}_{\text{PH-RNN}}(\mathbf{H}; \mathbf{x}) + \mathcal{F}_{\text{Q-TRW}}(\mathbf{Q}, \mathbf{B}; \mathbf{H}, \mathbf{a}) + \mathcal{F}_{\text{HARM}}(\mathbf{a}; \mathbf{H}, \mathbf{Q}, \mathbf{B})$$

1. **Port-Hamiltonian Recurrent Core (`PH-RNN`) with Edge-Cavity-Surprise Composite Gating**:
   Updated via a shared $d_h \times d_h$ Cayley resolvent $(I + \gamma(R_{\text{diss}} - J))^{-1}$ ($R_{\text{diss}} \succeq \mu_h I$). To unify crisp symbolic graphs (where un-gated continuous perturbations hurt long-chain extrapolation) with noisy natural language and corrupted edges (where `PH-RNN` is essential), we reparameterize $h_e = x_e^{\text{enc}} + \omega_e \delta_e$ with a **composite gate** driven by initial uncertainty $u_e^{(0)}$ and **edge-cavity surprise** $s_e^{\text{cav}} = D_{\text{KL}}(q_t^{\text{cav}\setminus e} \| p_{e\to t})$. This achieves **`242×` SNR separation** between corrupted edges ($\omega = 0.9972$) and clean neighboring edges ($\omega = 0.0004$) with zero false unlocking.
2. **Exact-Polytope Kirchhoff Effective Resistance & Topological Phase Boundary**:
   On uniform dense cyclic graphs (`UMLS`, `Kinship`), uniform spanning-tree weights $\bar{\rho}_{\text{tree}} \approx (N-1)/|E|$ over-damp valid paths by `40–80×`. Computing **two-timescale Kirchhoff matrix-tree effective resistances** $\rho_e^{\text{eff}}(\mathbf{w}) = w_e(\mathbf{e}_u - \mathbf{e}_v)^\top L(\mathbf{w})^+(\mathbf{e}_u - \mathbf{e}_v)$ guarantees exact membership in the spanning-tree polytope $\mathbb{T}(G)$ ($\sum_e \rho_e^{\text{eff}} = N-1$, strictly preserving Lieb convexity) while amplifying active subgraph signals (`+9.29×` on `Kinship`, `+6.59×` on `UMLS` in `~10 ms`). For large graphs, conservative JL-PCG scaling $\frac{1}{1+\varepsilon_{\text{JL}}}\hat{\boldsymbol{\rho}}^{(c)}$ guarantees strict membership in the spanning-forest polytope $\mathbb{F}(G)$. Empirically, we also identify a clear **topological phase boundary**: on scale-free power-law graphs (`FB15k-237`), Kirchhoff resistance over-damps high-degree hubs (`d > 500`), where `PMI_+` relation-interaction keys paired with uniform/annealed weights perform dramatically better.
3. **Three-Block Small-Gain Criterion**: Letting $\Gamma \in \mathbb{R}_{\ge 0}^{3\times 3}$ be the cross-block Lipschitz gain matrix across the six bidirectional channels, the spectral radius satisfies $\rho(\Gamma) < 1$ if and only if the sum of all two-block and three-block loop gains satisfies $c_1 + c_0 < 1$, guaranteeing a unique global equilibrium $\mathbf{Z}^*(\mathbf{x})$ with geometric convergence $\rho(\Gamma)^t$ (preventing limit-cycle divergence seen in unconstrained `DEQ-GNN`).
4. **Detached Non-Destructive Dual-Layer `POVM` Observer & Piecewise Markov Calibration**:
   At equilibrium, the observer reads out: (i) predicted distribution $p_{\text{obs}}$, (ii) normalized epistemic uncertainty $u_{\text{node}}(t) = H(q_t^*)/\ln D_r$, and (iii) **dual-layer contradiction divergence**: raw conflict $\Delta\mathcal{F}_{\text{raw}}$ (before defeasible suppression) versus residual conflict $\Delta\mathcal{F}_{\text{res}}$ (after defeasible suppression), separating resolved priority conflicts from genuinely unresolvable contradictions by `11×–142×` on `BoardgameQA` (`15,872×` on controlled probes). Crucially, `POVM` diagnostics must be strictly `.detach()`ed from classification loss gradients to prevent log-singularity gradient instability. For OOD length calibration without OOD labels, piecewise Markov temperature scaling preserves Top-1 accuracy, `UnkAUROC`, and `ContraAUROC` with exact `0.000000` invariance.

---

## 4. Active Knowledge Memory and Deep $O(1)$-VRAM Learning Mechanisms

### 4.1 `Convex-HARM`: Linearized Boundary Resonance, `MLP_key + SIGReg`, and `64/64` Zero-Forgetting I5 Writes

The memory energy couples semantic-key resonance with **linearized pairwise boundary resonance**:
$$\mathcal{F}_{\text{HARM}} = \sum_{e=(u,v)\in E}\left[\frac{\tau_{\text{mem}}}{2}\|a_e\|_2^2 - \sum_{m=1}^M a_{e,m}\Big(r_{\text{key}}(h_e, \mathbf{k}_m) + \eta_s\big[(1-u_e)g_m\langle q_u, \mathbf{u}_m\rangle + u_e\langle b_e, \mathbf{u}_m\mathbf{v}_m^\top\rangle\big] - \theta_{\text{thr}}\Big)\right] + \mathbb{I}_{[0,1]^M}(a_e)$$
- Because $\langle b_e, \mathbf{u}_m\mathbf{v}_m^\top\rangle$ is **linear in $b_e$**, it unlocks single-pass zero-retraining masked-edge abduction without breaking the block strict convexity of `Q-TRW` or `Convex-HARM`.
- **Unlocking Full $d_k$-Dimensional Continual I5 Capacity**: A linear key map $W_{\text{key}}: \mathbb{R}^{48}\to\mathbb{R}^{128}$ traps the image space at rank $\le 48$, causing Gram–Schmidt orthogonalized continual writes to collapse after ~25 rules (`min_sin = 0.0000`). Upgrading to a 2-layer nonlinear **`MLP_key(48→128→GELU→128)`** paired with un-normalized **`LeJEPA` `SIGReg`** (no per-direction z-score division, `< 0.3 ms/step`, zero impact on inner convexity) unlocks full 128D isotropy: continually injecting **64 new rules** achieves **`64/64` (100%) orthogonal valid writes (`min_sin = 0.0524`) with `0/288` flips on old tasks (exact $\operatorname{TV} = 0.000000$)** while improving base old-task accuracy by `+16.32%`.
- **Target-Clamped Inverse-Dynamics Self-Supervision (Inspired by `Inside-JEPA`)**: On tree-structured graphs (`CLUTRR`), all path edges are cut-edges; clamping query endpoints during training (`clamp_dst_rel = target`) on randomly masked edges boosts `Math→RNN` gradient norms by **`340.0×`**, lifting single-pass masked-edge abduction by **`3.67×–5.17×`** and lifting NL accuracy to `#1` overall.
- **Query-Conditioned `PMI_+` Relation-Interaction Keys**: For large high-relation KGs (`FB15k-237`), weighting the 4-type relation interaction graph (`h2h/t2t/h2t/t2h`) by positive pointwise mutual information (`PMI_+`) prevents complete-graph degeneration on dense KGs (`Kinship` density `0.942 → 0.446`) and boosts low-shot full-14,541-entity `FB15k-237` MRR by **`5.84×`**.

### 4.2 Deep Recurrent Learning ($T \gg 4$) in $O(1)$ VRAM: Exact IFT vs. Non-BPTT Phase Diagram

We systematically evaluated **10 learning engines** across clean OOD, 15%/30% noisy deep chains, and ultra-deep $T=50$ training on a single 6 GB RTX 4050 GPU—rigorously separating theoretical failures from genuine winners:
- **Disproved / Demoted Engines**:
  - *Positive-Nudge Contrastive Free Energy (`Pos-CFE +β`)*: Its second-order curvature term $-\frac{\beta}{2}\|\nabla_{\mathbf{Z}}\mathcal{L}\|_{H^{-1}}^2$ is negative, inducing rule-stiffness collapse (`λ → 0+`, initial cosine `-0.3407`).
  - *Pure Symmetric EP under Strong Symplectic Flow (`J = -J^T`)*: Gradient alignment obeys $\cos\theta = \frac{\varepsilon^2-\omega^2}{\varepsilon^2+\omega^2}$ (verified `-0.969231` at $\omega/\varepsilon=8$, 165.75° divergence), requiring time-reversal adjoint `TR-AME` ($J \mapsto -J$, restoring `+1.000000`).
  - *Four multi-phase hybrid proxies (`Warm-ModHybrid`, `Asym-Warm-ModHybrid`, `Schur-ModHybrid`, `DualProp-Triad`)*: Underperformed `GMRES-IFT` and `μPC-Triad` in multi-epoch 3-seed benchmarks and were formally demoted.
- **Retained Three Complementary Winners (All $O(1)$ VRAM in both $T$ and $K$, accelerated `6.4×–12.4×` by static-bucketed `CUDA Graph`)**:
  1. **`CUDA-Graph + 1-Step GMRES-IFT(K=8)` (All-Purpose Exact Backbone)**: Beats `Full BPTT` across all 4 regimes (`Clean-OOD 0.3526 > 0.3190`, `T=50`: `4.94×` faster, `5.96×` less VRAM, full-epoch gradient cosine `0.9998–1.0000`).
  2. **`RR-IFT Safe (p=0.12)` (Unbiased Extreme-Noise Specialist)**: Satisfies the exact finite-variance phase criterion $p < 1 - q^2$; ranks `#1` on `Noisy-30%` (`0.3517`).
  3. **`μPC-Triad (local 1/√T)` (Non-BPTT Local Learning Breakout)**: Ranks **`#1` on `Noisy-15%` (`0.3900`, `6.47×` faster than BPTT)** and **`#1` overall at $T=50$ (`0.4050`, beating BPTT `+4.50%`, `10.19×` faster, `6.17×` less VRAM)**—while dropping on `Clean-OOD (0.2426)` exactly as predicted by its Depth-$\mu$P multi-hop credit horizon.

---

## 5. Preliminary Empirical Results and Honest Limitations

All results below are **3-seed (`[42, 123, 777]`) GPU measurements** trained from scratch (zero pretrained LLMs, zero hardcoded rule tables), exported directly from saved JSON logs.

### 5.1 Head-to-Head vs. 2025–2026 JEPA Baselines (`CLUTRR` Dual-Track & `ProofWriter-OWA`)

| Benchmark & Model (3 seeds, from scratch) | Params | `Avg(4-10)` / `All` | `k=10` / `OOD D4-5` | `Abd Top-1 / Top-3` | `UnkAUROC` |
|---|---:|---:|---:|---:|---:|
| **CLUTRR-1A (Sym) · `Triad-CTCA v3 (Full JEPA)`** | `119,347` | **`0.6619 ± 0.0407`** | **`0.5686`** | `0.0476 / 0.2460` | **`0.9646`** |
| CLUTRR-1A · `Pure Triad v3` (No JEPA losses) | `119,347` | **`0.6698 ± 0.0355`** | `0.5210` | `0.0238 / 0.0476` | `0.9646` |
| CLUTRR-1A · `Triad v3 (+InvDyn only)` | `119,347` | `0.6678 ± 0.0606` | `0.5350` | **`0.0873 / 0.2222`** | — |
| CLUTRR-1A · `JEPA-Reasoner-style` (`2512.19171`) | `54,780` | `0.3882 ± 0.0201` | `0.2073` | `0.0238 / 0.0476` | — |
| CLUTRR-1A · `StepJEPA-style (EndOnly)` (`2611.40377`) | `39,205` | `0.3801 ± 0.0423` | `0.2129` | `0.0476 / 0.0952` | — |
| CLUTRR-1A · `StepJEPA-style (OracleSteps)` | `39,205` | `0.3547 ± 0.0633` | `0.2129` | `0.0476 / 0.0714` | — |
| CLUTRR-1A · `Inside-JEPA-style` (`2610.31194`) | `24,804` | `0.3531 ± 0.0383` | `0.1680` | `0.1191 / 0.3809` | — |
| **CLUTRR-1B (NL) · `Triad-CTCA v3 NL (Full JEPA)`** | `249,716` | **`0.2983 ± 0.0444`** | **`0.2661`** | `0.0476 / 0.1191` | — |
| CLUTRR-1B (NL) · `Pure Triad v3 NL` | `249,716` | `0.2665 ± 0.0365` | `0.2661` | `0.0238 / 0.1111` | — |
| CLUTRR-1B (NL) · `Recurrent-Depth NL` (NeurIPS 2025) | `166,173` | `0.2740 ± 0.0238` | `0.2157` | `0.0000 / 0.0000` | — |
| CLUTRR-1B (NL) · `StepJEPA-style NL (EndOnly)` | `169,966` | `0.2350 ± 0.0373` | `0.1877` | `0.0460 / 0.1238` | — |
| CLUTRR-1B (NL) · `Inside-JEPA-style NL` | `155,173` | `0.1939 ± 0.0170` | `0.1989` | `0.0063 / 0.0857` | — |
| CLUTRR-1B (NL) · `JEPA-Reasoner-style NL` | `185,737` | `0.1665 ± 0.0105` | `0.1793` | `0.0460 / 0.1064` | — |
| **ProofWriter-3A (Hyper) · `Triad-CTCA v3`** | `40,206` | `0.9178` (`NatLang 0.9884`) | `0.9359` | — | `0.9409` (`ECE 0.0187`) |
| ProofWriter-3A · `StepJEPA (EndOnly)` / `Looped-TF` | `44,886` | `0.9896` / **`0.9908`** | `0.9819` / **`0.9875`** | — | `0.9931` / `0.9927` |
| **ProofWriter-3B (NL) · `Triad-CTCA v3`** | `56,383` | `0.7627` (`NatLang 0.8672`) | `0.6105` | — | `0.8074` (`ECE 0.0291`) |
| ProofWriter-3B (NL) · `StepJEPA (EndOnly)` / `Looped-TF` | `61,259` | **`0.9696`** / `0.9582` | `0.9342` / **`0.9446`** | — | `0.9944` / `0.9835` |

### 5.2 Official `BoardgameQA` (NeurIPS 2023) Defeasible Reasoning (3 seeds)

| Model | Params | `Main-D2` | `OOD-D3` | `OOD-D4` | `DiffConflict` | `ManyDistract` | `ECE` (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Triad-CTCA v3` (w/o POVM-head coupling, detached)** | `81,055` | `0.7809` | `0.7133` | `0.6419` *(+3.72% priority)* | `0.7276` | `0.7429` | `0.0738` |
| `Triad-CTCA v3` (w/o Defeasible Priority) | `81,055` | `0.7686` | `0.6991` | `0.6047` | `0.7914` | `0.7543` | `0.0623` |
| `StepJEPA-style (EndOnly / OracleSteps)` | `116,622` | `0.7905 / 0.8162` | `0.7400 / 0.7552` | `0.7210 / 0.7057` | `0.8171 / 0.8200` | `0.7810 / 0.8000` | `0.0580 / 0.0608` |
| `JEPA-Reasoner-style` | `116,622` | `0.7600` | `0.7257` | `0.7162` | `0.7429` | `0.7705` | `0.0558` |
| `Looped-TF` (ICLR 2025) / `EBT-style` (2025) | `116,622` | **`0.8257`** / `0.8086` | `0.7562` / **`0.7610`** | `0.7305` / **`0.7343`** | `0.8010` / `0.7895` | **`0.8124`** / `0.7743` | **`0.0501`** / `0.0660` |
| `BiGRU+Attn` (Pure NL baseline) | `186,757` | `0.4105` | `0.3705` | `0.3667` | `0.3933` | `0.3409` | `0.3138` |

*(On `BoardgameQA`, detached dual-layer POVM suppresses resolved-conflict divergence by **`11×–142×`** relative to raw pre-override conflict.)*

### 5.3 Strict Zero-Leakage All-Entity KG Benchmarks (`FB15k-237` All-14,541, `UMLS`, `Kinship`, 3 seeds)

All models are evaluated with **strict zero-leakage full-entity bidirectional Filtered MRR** (0-parameter degree baseline verified at `0.0349` on all 14,541 `FB15k-237` entities; low-shot regime: `960` bidirectional queries/epoch):

| Model (3 seeds, from scratch) | `UMLS` MRR (135) | `Kinship` MRR (104) | **`FB15k-237` All-14,541 MRR** (Low-Shot) | `FB15k-237` H@1 / H@10 |
|---|---:|---:|---:|---:|
| **`Triad-CTCA v3 (PMI_+ RelGraph + Unif Rho)`** | `0.8244 ± 0.0131` | **`0.7892 ± 0.0138`** | **`0.2010 ± 0.0120`** | **`0.1319 / 0.3328`** |
| `Triad-CTCA v3 (PMI_+ RelGraph + Kirchhoff)` | **`0.8741 ± 0.0023`** | `0.7582 ± 0.0478` | `0.0760 ± 0.0177` *(hub over-damping)* | `0.0222 / 0.1758` |
| *[Abl] `w/o PMI_+ RelGraph`* | `0.8071 ± 0.0112` | `0.6142 ± 0.1161` | `0.0344 ± 0.0049` | `0.0103 / 0.0825` |
| `ULTRA-style` (ICLR 2024) | **`0.9617 ± 0.0046`** | `0.3875 ± 0.1338` | `0.1834 ± 0.0147` | `0.1156 / 0.3000` |
| `NBFNet` (NeurIPS 2021) | `0.9122 ± 0.0037` | **`0.8678 ± 0.0035`** | `0.0266 ± 0.0007` | `0.0122 / 0.0456` |
| `A*Net-style` (NeurIPS 2023) | `0.8891 ± 0.0138` | `0.8638 ± 0.0013` | `0.0207 ± 0.0054` | `0.0083 / 0.0386` |
| `AdaProp-style` (KDD 2023) | `0.6552 ± 0.0407` | `0.3099 ± 0.0727` | `0.0237 ± 0.0071` | `0.0131 / 0.0430` |

### 5.4 Deep Recurrent Learning Phase Diagram ($T=12, 20, 50$), Continual I5 Memory & `CUDA Graph`

| Learning Engine (3 seeds, `CLUTRR`) | `Clean-OOD (T=12)` | `Noisy-15% (T=20)` | `Noisy-30% (T=20)` | `T=20` s/ep | **`T=50` Acc / s/ep / VRAM** | Status |
|---|---:|---:|---:|---:|---:|---|
| **`CUDA-Graph + GMRES-IFT(K=8)`** | **`0.3526 ± 0.0640`** | `0.3767 ± 0.0429` | `0.3467 ± 0.0143` | `2.84s` | `0.3700 / 3.73s / 378MB` | **Retained** |
| **`RR-IFT Safe (p=0.12)`** | `0.2778 ± 0.0385` | `0.3783 ± 0.0470` | **`0.3517 ± 0.0205`** | `2.99s` | — | **Retained** |
| **`μPC-Triad (local 1/√T)`** | `0.2426 ± 0.0358` | **`0.3900 ± 0.0495`** | `0.3317 ± 0.0340` | **`1.11s`** | **`0.4050 / 1.81s / 366MB`** | **Retained (10.19× faster)** |
| `Full BPTT` (reference) | `0.3190 ± 0.0861` | `0.3750 ± 0.0286` | `0.3383 ± 0.0225` | `7.18s` | `0.3600 / 18.44s / 2256MB` | Reference |
| `Warm/Asym/Schur-ModHybrid`, `DualProp` | `0.2300–0.2500` | `0.3383–0.3600` | `0.3133–0.3217` | `1.71–2.03s` | `0.3500–0.3550` | **Demoted** |

- **Continual I5 Zero-Forgetting Writeback**: `v3 MLP_key + SIGReg` achieves **`64/64` (100%) orthogonal valid writes (`min_sin = 0.0524`, `0/288` flips, $\operatorname{TV} = 0.000000$)** vs. linear `W_key` collapsing at `25/64`. On full `WN18RR` (`40,943` entities / `86,835` facts), `Convex-HARM` achieves `1.0000` 2-hop retrieval (`99.999%` exact zero gating, `3.12×` faster than `Sparse Modern Hopfield`).
- **Epistemic Calibration & Hardware Speedup**: Zero-supervision `UnkAUROC = 0.9646`, `ContraAUROC = 0.9962`; static-bucketed `CUDA Graph` achieves **`6.41× (T=12)` to `9.57× (T=32)`** (`12.35×` on batched `v2`, `max_diff ≤ 4.41e-06`).

### 5.5 Honest Limitations and Next-Generation Roadmap

We explicitly document five open limitations that define our next-generation research agenda:
1. **Scalar 2-State Bandwidth Bottleneck on Explicitly Supervised Hypergraphs**: When given identical parsed hypergraphs and explicit 3-way `(True, False, Unknown)` labels (`ProofWriter-3A/3B`, `BoardgameQA`), 52–56D unconstrained continuous models (`Looped-TF`, `StepJEPA`, `EBT`) surpass 1-bit scalar `q_i ∈ [0,1]` `Triad-CTCA v3` in raw accuracy. Upgrading node beliefs to **multi-channel calibrated vector fibers** while retaining zero-leakage and defeasible guarantees is our top next-generation priority.
2. **Power-Law Hub Over-Damping**: Kirchhoff effective resistance improves uniform dense graphs (`UMLS +4.97%`) but over-damps hubs on scale-free graphs (`FB15k-237`), requiring degree-annealed or hybrid forest weighting.
3. **Low-Shot vs. Full-Scale `FB15k-237` Compute Budget**: Our strict full-14,541-entity benchmark (`0.2010` vs. `ULTRA 0.1834`) evaluates the low-shot cross-relation regime (`960` queries/epoch on a single 6 GB GPU); full 272K-query training runs remain to be scaled on larger hardware.
4. **Parameter-Matched Scaling & Calibration Floor**: In `CLUTRR-1A`, larger `~120K`-parameter `StepJEPA`/`JEPA-Reasoner` ablations and enforcing $T_0 \ge 1.0$ on saturated validation splits will further tighten publication-grade comparisons.
5. **Pretrained Perception Interface**: All experiments herein are strictly from scratch; interfacing `Triad-CTCA` as a plug-in bidirectional reasoning and zero-forgetting memory core behind lightweight pretrained encoders is left for future work.

---

## 6. Author Information, Version History, and References

- **Author:** Yu-Hao Wu (`National Tsing Hua University, Hsinchu, Taiwan`, ORCID: [0009-0006-7049-3295](https://orcid.org/0009-0006-7049-3295))
- **Version:** `v1.0.0` (2026-12-16) — Initial public Research Design & Preliminary Results release archived via GitHub + Zenodo DOI. Future architectural generations will be released as versioned GitHub Releases preserving full version history and persistent DOIs under the same Zenodo Concept DOI.

### Selected References

1. Y. LeCun, *A Path Towards Autonomous Machine Intelligence*, OpenReview `BZ5a1r-kVsf`, 2022.
2. B. K. Liu, Z. P. Chen, D. P. Woodruff, *JEPA-Reasoner: Decoupling Latent Reasoning from Token Generation*, arXiv:2512.19171, 2025.
3. A. Elshabrawy, M. Utiyama, A. F. Aji, *StepJEPA: Step-Level Joint-Embedding Prediction as a Paradigm for Adaptive Latent Reasoning in Language Models*, arXiv:2611.40377, 2026.
4. H. Resani, J. Q. Shi, *Inside-JEPA: From Prediction to Relational Grounding in Latent World Models*, arXiv:2610.31194, 2026.
5. R. Balestriero, Y. LeCun, *LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics*, arXiv:2511.08544, 2025.
6. J. Sun, Y. Feng, H. Zhao et al., *SADL: On the Demand-Supply Geometry of Representation Collapse*, arXiv:2611.21596, 2026.
7. M. Galkin, X. Yuan, H. Mostafa, J. Tang, Z. Zhu, *Towards Foundation Models for Knowledge Graph Reasoning (ULTRA)*, ICLR 2024.
8. Z. Zhu, X. Yuan, M. Galkin, S. Xhonneux, M. Zhang, M. Gazeau, J. Tang, *A\*Net: A Scalable Path-Based Reasoning Approach for Knowledge Graphs*, NeurIPS 2023.
9. Y. Zhang, Z. Zhou, Q. Yao, X. Chu, B. Han, *AdaProp: Learning Adaptive Propagation for Graph Neural Network Based Knowledge Graph Reasoning*, KDD 2023.
10. Z. Zhu, Z. Zhang, L.-P. Xhonneux, J. Tang, *Neural Bellman-Ford Networks: A General Graph Neural Network Framework for Link Prediction*, NeurIPS 2021.
11. J. Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach*, NeurIPS 2025.
12. Y. Fan et al., *Looped Transformers for Length Generalization*, ICLR 2025.
13. A. Gladstone et al., *Energy-Based Transformers are Scalable Learners and Thinkers*, arXiv:2507.02092, 2025.
14. J. Y.-C. Hu et al., *On Sparse Modern Hopfield Model* (NeurIPS 2023) & *Outlier-Efficient Hopfield Layers (OutEffHop)* (ICLR 2024).
15. M. Kazemi, Q. Yuan, D. Bhatia, N. Kim, X. Xu, V. Imbrasaite, D. Ramachandran, *BoardgameQA: A Dataset for Natural Language Reasoning with Contradictory Information*, NeurIPS 2023.
16. O. Tafjord, B. Dalvi, P. Clark, *ProofWriter: Generating Implications, Proofs, and Abductive Statements over Natural Language*, ACL Findings 2021.
17. K. Sinha, S. Sodhani, J. Dong, J. Pineau, W. L. Hamilton, *CLUTRR: A Diagnostic Benchmark for Inductive Reasoning from Text*, EMNLP 2019.
18. M. J. Wainwright, T. S. Jaakkola, A. S. Willsky, *A New Class of Upper Bounds on the Log Partition Function (Tree-Reweighted Message Passing)*, IEEE Trans. Inf. Theory 2005.
19. B. Scellier, Y. Bengio, *Equilibrium Propagation: Bridging the Gap Between Energy-Based Models and Backpropagation*, Frontiers in Computational Neuroscience 2017.
20. R. Bergen, T. O'Donnell, D. Bahdanau, *Systematic Generalization with Edge Transformers*, NeurIPS 2021.
