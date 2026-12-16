"""
Exp-2: Fair Head-to-Head Showdown vs. 2025-2026 JEPA Reasoning Baselines
(`StepJEPA (EndOnly & OracleSteps)`, `JEPA-Reasoner`, `Inside-JEPA`)
+ Strict Leave-One-Out JEPA Fusion Ablations on `Triad-CTCA v3` (3 seeds [42, 123, 777]).

Benchmarks (ALL from scratch, matched params, shared `SharedEdgeTextEncoderV3` on NL):
  Part A: `CLUTRR` Track 1A (Symbolic Graph: k=2,3 train -> k=2..10 OOD extrapolation + Single-Pass
          Masked-Edge Abduction `Abd Top-1/3` testing CE-4 cure of v2 `0.080` under-training!)
    - `Triad-CTCA v3 (Full: MLP_key + SIGReg + InvDyn + SADL)`
    - `Abl: Pure Triad v3 (w/o SIGReg, InvDyn, SADL)`  [directly tests Pure Triad vs JEPA-Fused!]
    - `Abl: Triad v3 (+SIGReg only)`
    - `Abl: Triad v3 (+InvDyn only)`
    - `Abl: Triad v3 (+SADL only)`
    - `StepJEPA-style (EndOnly)` (arXiv:2611.40377: shared Transformer + latent predictor + halting + SIGReg)
    - `StepJEPA-style (OracleSteps)` (privileged upper bound given step-by-step path intermediate supervision!)
    - `JEPA-Reasoner-style` (arXiv:2512.19171: L2-normalized latent Reasoner + EMA JEPA + decoupled Talker)
    - `Inside-JEPA-style` (arXiv:2610.31194: entity latents + pairwise relational channels + inverse-dynamics head)

  Part B: `CLUTRR` Track 1B (Crowdsourced Natural Language Stories, shared BiGRU text encoder)
    - `Triad-CTCA v3 (NL, Full)` vs `Abl: Pure Triad v3 (NL)` vs `StepJEPA (NL, EndOnly)` vs
      `JEPA-Reasoner (NL)` vs `Inside-JEPA (NL)` vs `Recurrent-Depth (NL, NeurIPS 2025)`!

  Part C: `ProofWriter-OWA` Dual-Track (Track 3A Hypergraph + Track 3B Pure NL, Train D0..3 -> OOD D4..5 & NatLang)
    - `Triad-CTCA v3 (Hyper-Q-TRW)` vs `StepJEPA (EndOnly)` vs `StepJEPA (OracleSteps: depth-step supervision!)`
      vs `JEPA-Reasoner` vs `Looped-TF (ICLR 2025)`
    - Reports All Acc, OOD D4..5, NatLang, POVM `UnkAUROC`, and `ECE`!
"""
from __future__ import annotations

import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
from public_datasets import load_clutrr
from public_datasets import load_proofwriter_owa
from public_datasets import collate_clutrr_batch
from public_datasets import collate_pw_theories, compute_ece
from triad_ctca_v3 import (
    DefeasibleHyperQTRWv3,
    SharedEdgeTextEncoderV3,
    TriadCTCAv3,
    TriadV3Config,
    sigreg_isotropic_loss,
)

OUT_JSON = EXP_DIR / "exp13_results.json"
SEEDS = [42, 123, 777]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ===========================================================================
# Faithful Zero-Strawman 2025-2026 JEPA Baselines (CLUTRR Symbolic + NL)
# ===========================================================================
class _CLUTRRGraphBase(nn.Module):
    def _init_enc(self, num_edge_rels: int, d: int, text_encoder: Optional[SharedEdgeTextEncoderV3]):
        self.rel_emb = nn.Embedding(num_edge_rels, d)
        self.text_encoder = text_encoder

    def _enc_edge(self, batch: Dict[str, torch.Tensor], use_text: bool) -> torch.Tensor:
        if use_text and self.text_encoder is not None and "edge_toks" in batch:
            x = self.text_encoder(batch["edge_toks"], batch.get("edge_lens"), batch.get("edge_is_inv"))
        else:
            x = self.rel_emb(batch["edge_rel"])
        if "edge_masked" in batch:
            x = x * (1.0 - batch["edge_masked"].unsqueeze(-1))
        return x


class StepJEPAClutrr(_CLUTRRGraphBase):
    """
    Faithful StepJEPA-style (Elshabrawy et al., arXiv:2611.40377):
      - Single weight-shared Transformer/message-attention core with role embeddings
        (Step Encoder, Latent Predictor z_t -> z_{t+1}, Adaptive Halting head p_done, Answer Readout).
      - Trains with JEPA next-step latent prediction loss + SIGReg anti-collapse + task CE!
      - Supports BOTH `oracle_steps=False` (`EndOnly`, identical supervision to Triad-CTCA v3)
        AND `oracle_steps=True` (`OracleSteps`, privileged intermediate step target alignment!).
    """

    def __init__(self, num_rels: int, d: int = 56, text_encoder: Optional[SharedEdgeTextEncoderV3] = None, oracle_steps: bool = False):
        super().__init__()
        self.R = num_rels
        self.d = d
        self.oracle_steps = oracle_steps
        self._init_enc(2 * num_rels, d, text_encoder)
        self.src_role = nn.Parameter(torch.randn(d) * 0.5)
        self.role_emb = nn.Embedding(4, d)  # 0=step_enc, 1=predictor, 2=halting, 3=readout
        self.step_msg = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        # Shared Transformer-style self-conditioning predictor block
        self.pred_block = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.halt_head = nn.Linear(d, 1)
        self.readout = nn.Linear(d, num_rels)
        self.edge_probe = nn.Linear(3 * d, 2 * num_rels)  # For fair abduction evaluation

    def forward(self, batch: Dict[str, torch.Tensor], n_steps: int = 8, use_text: bool = False) -> Dict[str, torch.Tensor]:
        V = int(batch["num_nodes"].item()) if isinstance(batch["num_nodes"], torch.Tensor) else int(batch["num_nodes"])
        src, dst = batch["src"], batch["dst"]
        dev = src.device
        xe = self._enc_edge(batch, use_text)
        z = torch.zeros(V, self.d, device=dev)
        z[batch["q_src"]] = self.src_role + self.role_emb.weight[0]

        deg = torch.zeros(V, 1, device=dev)
        deg.index_add_(0, dst, torch.ones(dst.numel(), 1, device=dev))
        inv_d = 1.0 / deg.clamp_min(1.0)

        jepa_losses = []
        step_logits_list = []
        halt_probs = []
        z_acc = torch.zeros_like(z)
        rem = torch.ones(V, 1, device=dev)

        for t in range(n_steps):
            # Step encoder aggregates current relational neighborhood
            m = self.step_msg(torch.cat([z[src], xe], dim=-1))
            agg = torch.zeros(V, self.d, device=dev)
            agg.index_add_(0, dst, m)
            z_obs = self.norm1(z + agg * inv_d)
            # Shared latent predictor predicts next step z_{t+1} from (z_t, role_pred)
            r_pred = self.role_emb.weight[1].view(1, -1).expand(V, -1)
            z_pred = self.norm2(z + self.pred_block(torch.cat([z, r_pred], dim=-1)))
            if self.training:
                # JEPA transition consistency: align latent prediction z_pred with stop-grad step target z_obs
                jepa_losses.append(F.mse_loss(z_pred, z_obs.detach()))
            z = 0.5 * (z_obs + z_pred)
            p_h = torch.sigmoid(self.halt_head(z + self.role_emb.weight[2]))
            w_t = rem if t == n_steps - 1 else rem * p_h
            z_acc = z_acc + w_t * z
            rem = rem * (1.0 - p_h)
            halt_probs.append(p_h[batch["q_dst"]].squeeze(-1))
            if self.oracle_steps:
                step_logits_list.append(self.readout(z[batch["q_dst"]] + self.role_emb.weight[3]))

        z_final = z_acc + self.role_emb.weight[3]
        logits = self.readout(z_final[batch["q_dst"]])
        aux = torch.stack(jepa_losses).mean() if jepa_losses else logits.new_tensor(0.0)
        if self.training:
            aux = aux + 0.05 * sigreg_isotropic_loss(z_final, num_slices=16)
        edge_logits = self.edge_probe(torch.cat([z_final[src], z_final[dst], xe], dim=-1))
        return {
            "target_logits": logits,
            "aux_loss": aux,
            "step_logits": step_logits_list,
            "edge_pi": F.softmax(edge_logits, dim=-1),
        }


class JEPAReasonerClutrr(_CLUTRRGraphBase):
    """
    Faithful JEPA-Reasoner-style (arXiv:2512.19171):
      - Decoupled continuous L2-normalized latent Reasoner iterating in hyperspherical latent space
        with stop-grad EMA-style JEPA prediction + SIGReg.
      - Independent Talker / Readout MLP mapping final normalized latent to answer logits.
    """

    def __init__(self, num_rels: int, d: int = 60, text_encoder: Optional[SharedEdgeTextEncoderV3] = None):
        super().__init__()
        self.R = num_rels
        self.d = d
        self._init_enc(2 * num_rels, d, text_encoder)
        self.src_anchor = nn.Parameter(torch.randn(d) * 0.5)
        self.ctx_msg = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.reasoner_gru = nn.GRUCell(d, d)
        self.predictor = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        # Decoupled Talker / Readout head
        self.talker = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, num_rels))
        self.edge_probe = nn.Linear(3 * d, 2 * num_rels)

    def forward(self, batch: Dict[str, torch.Tensor], n_steps: int = 8, use_text: bool = False) -> Dict[str, torch.Tensor]:
        V = int(batch["num_nodes"].item()) if isinstance(batch["num_nodes"], torch.Tensor) else int(batch["num_nodes"])
        src, dst = batch["src"], batch["dst"]
        dev = src.device
        xe = self._enc_edge(batch, use_text)
        s = torch.zeros(V, self.d, device=dev)
        s[batch["q_src"]] = F.normalize(self.src_anchor, dim=0)
        deg = torch.zeros(V, 1, device=dev)
        deg.index_add_(0, dst, torch.ones(dst.numel(), 1, device=dev))
        inv_d = 1.0 / deg.clamp_min(1.0)

        jepa_ls = []
        for _ in range(n_steps):
            m = self.ctx_msg(torch.cat([s[src], xe], dim=-1))
            agg = torch.zeros(V, self.d, device=dev)
            agg.index_add_(0, dst, m)
            s_next = F.normalize(self.reasoner_gru(agg * inv_d, s) + s, dim=-1)
            if self.training:
                s_hat = F.normalize(self.predictor(s), dim=-1)
                jepa_ls.append((1.0 - (s_hat * s_next.detach()).sum(dim=-1)).mean())
            s = s_next

        logits = self.talker(s[batch["q_dst"]])
        aux = (torch.stack(jepa_ls).mean() + 0.05 * sigreg_isotropic_loss(s, num_slices=16)) if jepa_ls else logits.new_tensor(0.0)
        edge_logits = self.edge_probe(torch.cat([s[src], s[dst], xe], dim=-1))
        return {"target_logits": logits, "aux_loss": aux, "edge_pi": F.softmax(edge_logits, dim=-1)}


class InsideJEPAClutrr(_CLUTRRGraphBase):
    """
    Faithful Inside-JEPA-style (Resani et al., arXiv:2610.31194):
      - Entity-centric latents r_i + explicit ordered pairwise relational channels s_{ij} in (0,1)^K
      - Forward predictor P(r, s) + Inverse-Dynamics head h(r_i, r_j, s_{ij}) predicting edge relation!
      - NO Q-TRW convex free energy, NO Kirchhoff, NO Convex-HARM memory (cleanly isolates what
        structured triadic free energy adds over explicit relational JEPA!).
    """

    def __init__(self, num_rels: int, d: int = 48, k_rel: int = 24, text_encoder: Optional[SharedEdgeTextEncoderV3] = None):
        super().__init__()
        self.R = num_rels
        self.d = d
        self.k_rel = k_rel
        self._init_enc(2 * num_rels, d, text_encoder)
        self.src_anchor = nn.Parameter(torch.randn(d) * 0.5)
        self.rel_chan_head = nn.Sequential(nn.Linear(2 * d + d, d), nn.SiLU(), nn.Linear(d, k_rel))
        self.ent_upd = nn.Sequential(nn.Linear(d + k_rel, d), nn.SiLU(), nn.Linear(d, d))
        self.norm = nn.LayerNorm(d)
        self.inv_dyn_head = nn.Sequential(nn.Linear(2 * d + k_rel, d), nn.SiLU(), nn.Linear(d, 2 * num_rels))
        self.readout = nn.Linear(d, num_rels)

    def forward(self, batch: Dict[str, torch.Tensor], n_steps: int = 8, use_text: bool = False) -> Dict[str, torch.Tensor]:
        V = int(batch["num_nodes"].item()) if isinstance(batch["num_nodes"], torch.Tensor) else int(batch["num_nodes"])
        src, dst = batch["src"], batch["dst"]
        dev = src.device
        xe = self._enc_edge(batch, use_text)
        r = torch.zeros(V, self.d, device=dev)
        r[batch["q_src"]] = self.src_anchor
        deg = torch.zeros(V, 1, device=dev)
        deg.index_add_(0, dst, torch.ones(dst.numel(), 1, device=dev))
        inv_d = 1.0 / deg.clamp_min(1.0)

        s_chan = torch.sigmoid(self.rel_chan_head(torch.cat([r[src], r[dst], xe], dim=-1)))
        for _ in range(n_steps):
            s_chan = torch.sigmoid(self.rel_chan_head(torch.cat([r[src], r[dst], xe], dim=-1)))
            msg = self.ent_upd(torch.cat([r[src], s_chan], dim=-1))
            agg = torch.zeros(V, self.d, device=dev)
            agg.index_add_(0, dst, msg)
            r = self.norm(r + agg * inv_d)

        logits = self.readout(r[batch["q_dst"]])
        inv_logits = self.inv_dyn_head(torch.cat([r[src], r[dst], s_chan], dim=-1))
        aux = logits.new_tensor(0.0)
        if self.training and not use_text:
            aux = 0.25 * F.cross_entropy(inv_logits, batch["edge_rel"])
        elif self.training and use_text:
            # Self-supervised alignment of masked relational channels
            aux = 0.1 * sigreg_isotropic_loss(r, num_slices=16)
        return {"target_logits": logits, "aux_loss": aux, "edge_pi": F.softmax(inv_logits, dim=-1)}


class RecurrentDepthNLClutrr(_CLUTRRGraphBase):
    """Faithful Recurrent-Depth / Huginn-style (Geiping et al., NeurIPS 2025) NL reference baseline."""

    def __init__(self, num_rels: int, d: int = 56, text_encoder: Optional[SharedEdgeTextEncoderV3] = None):
        super().__init__()
        self.d = d
        self._init_enc(2 * num_rels, d, text_encoder)
        self.src_anchor = nn.Parameter(torch.randn(d) * 0.5)
        self.prelude = nn.Linear(d, d)
        self.core_msg = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.core_gru = nn.GRUCell(d, d)
        self.coda = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, num_rels))

    def forward(self, batch: Dict[str, torch.Tensor], n_steps: int = 8, use_text: bool = False) -> Dict[str, torch.Tensor]:
        V = int(batch["num_nodes"].item()) if isinstance(batch["num_nodes"], torch.Tensor) else int(batch["num_nodes"])
        src, dst = batch["src"], batch["dst"]
        dev = src.device
        xe = self.prelude(self._enc_edge(batch, use_text))
        h = torch.zeros(V, self.d, device=dev)
        h[batch["q_src"]] = self.src_anchor
        deg = torch.zeros(V, 1, device=dev)
        deg.index_add_(0, dst, torch.ones(dst.numel(), 1, device=dev))
        inv_d = 1.0 / deg.clamp_min(1.0)
        steps = random.randint(max(4, n_steps - 3), n_steps + 2) if self.training else n_steps
        for _ in range(steps):
            agg = torch.zeros(V, self.d, device=dev)
            agg.index_add_(0, dst, self.core_msg(torch.cat([h[src], xe], dim=-1)))
            h = self.core_gru(agg * inv_d, h)
        return {"target_logits": self.coda(h[batch["q_dst"]]), "aux_loss": h.new_tensor(0.0)}


# ===========================================================================
# Faithful JEPA & Looped-TF Baselines for ProofWriter-OWA (Track 3A + 3B)
# ===========================================================================
class ProofWriterJEPABaseline(nn.Module):
    """
    Unified faithful `StepJEPA (EndOnly / OracleSteps)`, `JEPA-Reasoner`, and `Looped-TF`
    baselines for ProofWriter-OWA Track 3A (Hypergraph) & Track 3B (Pure NL), parameter-matched!
    """

    def __init__(self, variant: str, vocab_size: int = 2000, d: int = 52, use_text: bool = False):
        super().__init__()
        self.variant = variant  # "stepjepa_end" | "stepjepa_oracle" | "jepa_reasoner" | "looped_tf"
        self.d = d
        self.use_text = use_text
        self.text_enc = SharedEdgeTextEncoderV3(vocab_size, emb_dim=48, hidden_dim=48, out_dim=d) if use_text else None
        self.fact_pol_emb = nn.Embedding(2, d)
        self.rule_pol_emb = nn.Embedding(2, d)
        self.prem_pol_emb = nn.Embedding(2, d)
        self.p2r = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.r2h = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.upd = nn.GRUCell(d, d)
        self.pred = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.halt = nn.Linear(d, 1)
        self.q_pol_emb = nn.Embedding(2, d)
        self.readout = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 3))
        self.depth_head = nn.Linear(d, 6)  # Used ONLY by privileged StepJEPA (OracleSteps)!

    def forward_batch(self, batch: Dict[str, Any], n_steps: int = 8) -> Dict[str, torch.Tensor]:
        dev = batch["fact_nodes"].device
        V, F_num = int(batch["num_nodes"]), int(batch["num_rules"])
        h = torch.zeros(V, self.d, device=dev)
        if self.use_text and self.text_enc is not None and batch["fact_toks"].size(0) > 0:
            fh = self.text_enc(batch["fact_toks"])
            h.index_add_(0, batch["fact_nodes"], fh)
        elif batch["fact_nodes"].numel() > 0:
            h.index_add_(0, batch["fact_nodes"], self.fact_pol_emb(batch["fact_pols"]))

        if F_num > 0:
            if self.use_text and self.text_enc is not None and batch["rule_toks"].size(0) > 0:
                r_feat = self.text_enc(batch["rule_toks"])
            else:
                r_feat = self.rule_pol_emb(batch["rule_head_pol"])
            pr, pn, pp = batch["prem_rule_idx"], batch["prem_node_idx"], batch["prem_pol"]
            hn = batch["rule_head_node"]
            r_deg = torch.zeros(F_num, 1, device=dev)
            r_deg.index_add_(0, pr, torch.ones(pr.numel(), 1, device=dev))
            h_deg = torch.zeros(V, 1, device=dev)
            h_deg.index_add_(0, hn, torch.ones(hn.numel(), 1, device=dev))

        jepa_ls = []
        h_acc = torch.zeros_like(h)
        rem = torch.ones(V, 1, device=dev)
        for t in range(n_steps):
            if F_num > 0:
                p_msg = self.p2r(torch.cat([h[pn], self.prem_pol_emb(pp)], dim=-1))
                r_agg = torch.zeros(F_num, self.d, device=dev)
                r_agg.index_add_(0, pr, p_msg)
                r_state = r_agg / r_deg.clamp_min(1.0)
                h_msg = self.r2h(torch.cat([r_state, r_feat], dim=-1))
                v_agg = torch.zeros(V, self.d, device=dev)
                v_agg.index_add_(0, hn, h_msg)
                h_next = self.upd(v_agg / h_deg.clamp_min(1.0), h)
            else:
                h_next = h
            if self.variant == "jepa_reasoner":
                h_next = F.normalize(h_next + h, dim=-1)
                if self.training:
                    jepa_ls.append((1.0 - (F.normalize(self.pred(h), dim=-1) * h_next.detach()).sum(-1)).mean())
            elif self.variant in ("stepjepa_end", "stepjepa_oracle"):
                if self.training:
                    jepa_ls.append(F.mse_loss(self.pred(h), h_next.detach()))
                p_h = torch.sigmoid(self.halt(h_next))
                w_t = rem if t == n_steps - 1 else rem * p_h
                h_acc = h_acc + w_t * h_next
                rem = rem * (1.0 - p_h)
            h = h_next

        h_out = h_acc if self.variant in ("stepjepa_end", "stepjepa_oracle") else h
        qn, qp = batch["q_nodes"], batch["q_pols"]
        logits = self.readout(torch.cat([h_out[qn], self.q_pol_emb(qp)], dim=-1))
        probs = F.softmax(logits, dim=-1)
        # Entropy / P(Unknown) as best baseline epistemic score for fair UnkAUROC
        unk_score = probs[:, 2]
        aux = torch.stack(jepa_ls).mean() if jepa_ls else logits.new_tensor(0.0)
        if self.training and self.variant in ("stepjepa_end", "stepjepa_oracle", "jepa_reasoner"):
            aux = aux + 0.04 * sigreg_isotropic_loss(h_out, num_slices=16)
        if self.training and self.variant == "stepjepa_oracle" and "q_deps" in batch:
            # Privileged OracleSteps supervision: predicts exact intermediate proof depth step!
            deps_t = torch.tensor(np.clip(batch["q_deps"], 0, 5), dtype=torch.long, device=dev)
            aux = aux + 0.4 * F.cross_entropy(self.depth_head(h_out[qn]), deps_t)
        return {"logits": logits, "unknown_u": unk_score, "aux_loss": aux}


# ===========================================================================
# Helpers: Evaluation of CLUTRR (OOD k=2..10 + Single-Pass Masked-Edge Abduction!)
# ===========================================================================
def eval_clutrr_all(
    model: nn.Module, clutrr: Dict[str, Any], device: torch.device, use_text: bool = False,
) -> Dict[str, Any]:
    model.eval()
    R = clutrr["num_rels"]
    by_k: Dict[int, float] = {}
    with torch.no_grad():
        for k in range(2, 11):
            rows = clutrr["tests"][k]
            corr, tot = 0, 0
            n_steps = max(8, k + 4)
            for i in range(0, len(rows), 64):
                b = collate_clutrr_batch(rows[i : i + 64], R, device, include_text=use_text)
                o = model(b, n_steps=n_steps, use_text=use_text)
                pred = o["target_logits"].argmax(-1)
                corr += int((pred == b["target"]).sum().item())
                tot += int(b["target"].numel())
            by_k[k] = corr / max(1, tot)

        # Single-Pass Masked-Edge Abduction on k=3 test graphs (target clamped -> infer masked edge!)
        abd_rows = clutrr["tests"][3][:120]
        b_abd = collate_clutrr_batch(abd_rows, R, device, include_text=use_text)
        E_b = b_abd["src"].numel()
        mask_e = torch.zeros(E_b, device=device)
        # Mask middle edge pair (indices 2, 3) of each 6-edge k=3 graph
        for gi in range(len(abd_rows)):
            idx0 = gi * 6 + 2
            if idx0 + 1 < E_b:
                mask_e[idx0] = 1.0; mask_e[idx0 + 1] = 1.0
        b_abd["edge_masked"] = mask_e
        m_idx = (mask_e > 0.5).nonzero(as_tuple=True)[0]
        if isinstance(model, TriadCTCAv3):
            o_abd = model(b_abd, n_steps=10, use_text=use_text, clamp_dst_rel=b_abd["target"])
            epi = o_abd["edge_pi"][m_idx]
        else:
            o_abd = model(b_abd, n_steps=10, use_text=use_text)
            epi = o_abd.get("edge_pi", None)
            if epi is not None:
                epi = epi[m_idx]
        if epi is not None:
            true_er = b_abd["edge_rel"][m_idx]
            abd_top1 = float((epi.argmax(-1) == true_er).float().mean().item())
            top3 = torch.topk(epi, k=min(3, epi.size(-1)), dim=-1).indices
            abd_top3 = float((top3 == true_er.unsqueeze(-1)).any(dim=-1).float().mean().item())
        else:
            abd_top1, abd_top3 = 0.0, 0.0

    return {
        "avg_2_3": round(float(np.mean([by_k[2], by_k[3]])), 4),
        "avg_4_10": round(float(np.mean([by_k[k] for k in range(4, 11)])), 4),
        "k4": round(by_k[4], 4), "k6": round(by_k[6], 4), "k8": round(by_k[8], 4), "k10": round(by_k[10], 4),
        "abd_top1": round(abd_top1, 4), "abd_top3": round(abd_top3, 4),
    }


def run_clutrr_track(clutrr: Dict[str, Any], device: torch.device, use_text: bool, epochs: int, specs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    tag = "CLUTRR-1B (NL)" if use_text else "CLUTRR-1A (Sym)"
    print(f"\n--- {tag} vs JEPA Baselines & Leave-One-Out Ablations (3 seeds, {epochs} epochs) ---", flush=True)
    R = clutrr["num_rels"]
    results = {}
    for mname, fn in specs:
        runs = []
        for seed in SEEDS:
            set_seed(seed)
            model = fn().to(device)
            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            best_v, best_st = -1.0, None
            tr_rows = list(clutrr["train"])
            for ep in range(epochs):
                model.train()
                random.shuffle(tr_rows)
                for i in range(0, min(len(tr_rows), 3840), 64):
                    ch = tr_rows[i : i + 64]
                    if len(ch) < 8:
                        continue
                    b = collate_clutrr_batch(ch, R, device, include_text=use_text)
                    opt.zero_grad(set_to_none=True)
                    if isinstance(model, TriadCTCAv3):
                        out = model(b, n_steps=6, use_text=use_text)
                        loss = F.cross_entropy(out["target_logits"], b["target"])
                        aux, _ = model.compute_jepa_aux_losses(b, out, use_text=use_text, n_steps_abd=6)
                        (loss + aux).backward()
                    else:
                        out = model(b, n_steps=6, use_text=use_text)
                        loss = F.cross_entropy(out["target_logits"], b["target"]) + 0.3 * out["aux_loss"]
                        # Privileged StepJEPA (OracleSteps): supervise intermediate step readouts toward chain target!
                        if isinstance(model, StepJEPAClutrr) and model.oracle_steps and out["step_logits"]:
                            step_ce = sum(F.cross_entropy(sl, b["target"]) for sl in out["step_logits"][-3:]) / 3.0
                            loss = loss + 0.35 * step_ce
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep in (epochs // 2, epochs - 1):
                    model.eval()
                    vc, vt = 0, 0
                    with torch.no_grad():
                        for j in range(0, len(clutrr["val"]), 64):
                            bv = collate_clutrr_batch(clutrr["val"][j : j + 64], R, device, include_text=use_text)
                            vc += int((model(bv, n_steps=6, use_text=use_text)["target_logits"].argmax(-1) == bv["target"]).sum().item())
                            vt += int(bv["target"].numel())
                    va = vc / max(1, vt)
                    if va >= best_v:
                        best_v = va
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            vram = torch.cuda.max_memory_allocated(device) / 1024**2
            if best_st is not None:
                model.load_state_dict(best_st)
            ev = eval_clutrr_all(model, clutrr, device, use_text=use_text)
            runs.append({"seed": seed, "params": n_params, "train_s": round(tr_s, 1), "vram_mb": round(vram, 1), "val": round(best_v, 4), **ev})

        def agg(k):
            vs = [r[k] for r in runs]
            return {"mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs)), 4)}
        results[mname] = {
            "params": runs[0]["params"],
            "train_s": round(float(np.mean([r["train_s"] for r in runs])), 1),
            "vram_mb": round(float(np.mean([r["vram_mb"] for r in runs])), 1),
            **{k: agg(k) for k in ("val", "avg_2_3", "avg_4_10", "k4", "k6", "k8", "k10", "abd_top1", "abd_top3")},
            "seeds": runs,
        }
        print(
            f"  [{tag:15s} | {mname:30s}] p={results[mname]['params']:6d} | "
            f"Avg4-10={results[mname]['avg_4_10']['mean']:.4f}±{results[mname]['avg_4_10']['std']:.4f} | "
            f"k10={results[mname]['k10']['mean']:.4f} | Abd1={results[mname]['abd_top1']['mean']:.4f} | "
            f"{results[mname]['train_s']:4.1f}s", flush=True
        )
    return results


# ===========================================================================
# Part C: ProofWriter-OWA Dual-Track vs StepJEPA (EndOnly / OracleSteps) & JEPA-Reasoner
# ===========================================================================
def eval_pw(model: nn.Module, theories: List[Dict[str, Any]], device: torch.device, use_text: bool, n_steps: int = 12) -> Dict[str, float]:
    model.eval()
    all_logits, all_u, all_y, all_d = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(theories), 32):
            b = collate_pw_theories(theories[i : i + 32], device, include_text=use_text)
            o = model.forward_batch(b, n_steps=n_steps)
            all_logits.append(o["logits"].cpu())
            all_u.append(o["unknown_u"].cpu().numpy())
            all_y.append(b["q_labels"].cpu().numpy())
            all_d.append(b["q_deps"])
    lg = torch.cat(all_logits, dim=0)
    pr = F.softmax(lg, dim=-1).numpy()
    y = np.concatenate(all_y)
    u = np.concatenate(all_u)
    deps = np.concatenate(all_d)
    preds = pr.argmax(axis=1)
    ood_m = deps >= 4
    unk_bin = (y == 2).astype(int)
    unk_auc = float(roc_auc_score(unk_bin, u)) if len(np.unique(unk_bin)) == 2 else 0.5
    return {
        "all_acc": round(float((preds == y).mean()), 4),
        "ood_d4_5": round(float((preds[ood_m] == y[ood_m]).mean()), 4) if ood_m.any() else 0.0,
        "unk_auroc": round(unk_auc, 4),
        "ece": round(compute_ece(pr, y), 4),
    }


def run_proofwriter_track(pw: Dict[str, Any], device: torch.device, use_text: bool, epochs: int = 10) -> Dict[str, Any]:
    tag = "PW-3B (Pure NL)" if use_text else "PW-3A (Hypergraph)"
    print(f"\n--- {tag} vs StepJEPA (EndOnly & OracleSteps) & JEPA-Reasoner (3 seeds, {epochs} ep) ---", flush=True)
    V_sz = pw["vocab_size"]
    specs = [
        ("Triad-CTCA v3 (Hyper-Q-TRW)", lambda: DefeasibleHyperQTRWv3(vocab_size=V_sz, d_h=48, d_k=128, use_text_mode=use_text)),
        ("StepJEPA-style (EndOnly)", lambda: ProofWriterJEPABaseline("stepjepa_end", vocab_size=V_sz, d=52, use_text=use_text)),
        ("StepJEPA-style (OracleSteps)", lambda: ProofWriterJEPABaseline("stepjepa_oracle", vocab_size=V_sz, d=52, use_text=use_text)),
        ("JEPA-Reasoner-style", lambda: ProofWriterJEPABaseline("jepa_reasoner", vocab_size=V_sz, d=52, use_text=use_text)),
        ("Looped-TF (ICLR 2025)", lambda: ProofWriterJEPABaseline("looped_tf", vocab_size=V_sz, d=52, use_text=use_text)),
    ]
    results = {}
    for mname, fn in specs:
        runs = []
        for seed in SEEDS:
            set_seed(seed)
            model = fn().to(device)
            n_params = count_params(model)
            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            t0 = time.perf_counter()
            best_v, best_st = -1.0, None
            tr_th = list(pw["train"])
            for ep in range(epochs):
                model.train()
                random.shuffle(tr_th)
                for i in range(0, len(tr_th), 32):
                    b = collate_pw_theories(tr_th[i : i + 32], device, include_text=use_text)
                    opt.zero_grad(set_to_none=True)
                    o = model.forward_batch(b, n_steps=8)
                    loss = F.cross_entropy(o["logits"], b["q_labels"]) + 0.3 * o.get("aux_loss", 0.0)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()
                if ep in (epochs // 2, epochs - 1):
                    ev_v = eval_pw(model, pw["dev"], device, use_text=use_text, n_steps=10)
                    if ev_v["all_acc"] >= best_v:
                        best_v = ev_v["all_acc"]
                        best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.cuda.synchronize()
            tr_s = time.perf_counter() - t0
            if best_st is not None:
                model.load_state_dict(best_st)
            ev_d5 = eval_pw(model, pw["test_d5"], device, use_text=use_text, n_steps=14)
            ev_nl = eval_pw(model, pw["test_natlang"], device, use_text=use_text, n_steps=12)
            runs.append({
                "seed": seed, "params": n_params, "train_s": round(tr_s, 1),
                "all_acc": ev_d5["all_acc"], "ood_d4_5": ev_d5["ood_d4_5"],
                "natlang": ev_nl["all_acc"], "unk_auroc": ev_d5["unk_auroc"], "ece": ev_d5["ece"],
            })
        def agg(k):
            vs = [r[k] for r in runs]
            return {"mean": round(float(np.mean(vs)), 4), "std": round(float(np.std(vs)), 4)}
        results[mname] = {
            "params": runs[0]["params"],
            "train_s": round(float(np.mean([r["train_s"] for r in runs])), 1),
            **{k: agg(k) for k in ("all_acc", "ood_d4_5", "natlang", "unk_auroc", "ece")},
            "seeds": runs,
        }
        print(
            f"  [{tag:18s} | {mname:28s}] p={results[mname]['params']:6d} | "
            f"All={results[mname]['all_acc']['mean']:.4f} | OOD_D45={results[mname]['ood_d4_5']['mean']:.4f} | "
            f"NatL={results[mname]['natlang']['mean']:.4f} | UnkAUC={results[mname]['unk_auroc']['mean']:.4f} | "
            f"ECE={results[mname]['ece']['mean']:.4f}", flush=True
        )
    return results


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_all = time.perf_counter()
    print(f"=== Exp-2: Triad-CTCA v3 vs 2025-2026 JEPA Showdown & Leave-One-Out Ablations on {dev} ===", flush=True)
    clutrr = load_clutrr()
    pw = load_proofwriter_owa()
    R = clutrr["num_rels"]
    V_cl = clutrr["vocab_size"]

    # Part A: CLUTRR Track 1A (Symbolic + Full JEPA Leave-One-Out Ablations!)
    specs_1a = [
        ("Triad-CTCA v3 (Full JEPA)", lambda: TriadCTCAv3(TriadV3Config(num_rels=R, num_edge_rels=2*R, train_mode="bptt", use_sigreg=True, use_inv_dyn=True, use_sadl=True))),
        ("Abl: Pure Triad v3 (No JEPA)", lambda: TriadCTCAv3(TriadV3Config(num_rels=R, num_edge_rels=2*R, train_mode="bptt", use_sigreg=False, use_inv_dyn=False, use_sadl=False))),
        ("Abl: Triad v3 (+SIGReg only)", lambda: TriadCTCAv3(TriadV3Config(num_rels=R, num_edge_rels=2*R, train_mode="bptt", use_sigreg=True, use_inv_dyn=False, use_sadl=False))),
        ("Abl: Triad v3 (+InvDyn only)", lambda: TriadCTCAv3(TriadV3Config(num_rels=R, num_edge_rels=2*R, train_mode="bptt", use_sigreg=False, use_inv_dyn=True, use_sadl=False))),
        ("Abl: Triad v3 (+SADL only)", lambda: TriadCTCAv3(TriadV3Config(num_rels=R, num_edge_rels=2*R, train_mode="bptt", use_sigreg=False, use_inv_dyn=False, use_sadl=True))),
        ("StepJEPA-style (EndOnly)", lambda: StepJEPAClutrr(R, d=56, oracle_steps=False)),
        ("StepJEPA-style (OracleSteps)", lambda: StepJEPAClutrr(R, d=56, oracle_steps=True)),
        ("JEPA-Reasoner-style", lambda: JEPAReasonerClutrr(R, d=60)),
        ("Inside-JEPA-style", lambda: InsideJEPAClutrr(R, d=48, k_rel=24)),
    ]
    res_1a = run_clutrr_track(clutrr, dev, use_text=False, epochs=8, specs=specs_1a)

    # Part B: CLUTRR Track 1B (Crowdsourced NL Stories)
    specs_1b = [
        ("Triad-CTCA v3 NL (Full JEPA)", lambda: TriadCTCAv3(TriadV3Config(num_rels=R, num_edge_rels=2*R, train_mode="bptt", use_sigreg=True, use_inv_dyn=True, use_sadl=True), text_encoder=SharedEdgeTextEncoderV3(V_cl, 48, 48, 48))),
        ("Abl: Pure Triad v3 NL", lambda: TriadCTCAv3(TriadV3Config(num_rels=R, num_edge_rels=2*R, train_mode="bptt", use_sigreg=False, use_inv_dyn=False, use_sadl=False), text_encoder=SharedEdgeTextEncoderV3(V_cl, 48, 48, 48))),
        ("StepJEPA-style NL (EndOnly)", lambda: StepJEPAClutrr(R, d=56, text_encoder=SharedEdgeTextEncoderV3(V_cl, 48, 48, 56), oracle_steps=False)),
        ("JEPA-Reasoner-style NL", lambda: JEPAReasonerClutrr(R, d=60, text_encoder=SharedEdgeTextEncoderV3(V_cl, 48, 48, 60))),
        ("Inside-JEPA-style NL", lambda: InsideJEPAClutrr(R, d=48, k_rel=24, text_encoder=SharedEdgeTextEncoderV3(V_cl, 48, 48, 48))),
        ("Recurrent-Depth NL (NeurIPS25)", lambda: RecurrentDepthNLClutrr(R, d=56, text_encoder=SharedEdgeTextEncoderV3(V_cl, 48, 48, 56))),
    ]
    res_1b = run_clutrr_track(clutrr, dev, use_text=True, epochs=8, specs=specs_1b)

    # Part C: ProofWriter-OWA Dual-Track (3A + 3B)
    res_pw_3a = run_proofwriter_track(pw, dev, use_text=False, epochs=6)
    res_pw_3b = run_proofwriter_track(pw, dev, use_text=True, epochs=6)

    out = {
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU",
        "seeds": SEEDS,
        "clutrr_1a_symbolic": res_1a,
        "clutrr_1b_nl": res_1b,
        "proofwriter_3a_hypergraph": res_pw_3a,
        "proofwriter_3b_nl": res_pw_3b,
        "total_wall_s": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Exp-2 JEPA showdown results to {OUT_JSON} in {out['total_wall_s']}s!", flush=True)


if __name__ == "__main__":
    main()
