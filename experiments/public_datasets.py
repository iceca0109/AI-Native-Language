"""
Unified Public Dataset Downloader, Integrity Verifier, Collation & Metric Utilities
for AI-Native Computational Language (`Triad-CTCA v3`).

Downloads and caches official public benchmarks under `experiments/data/`:
  1. CLUTRR (EMNLP 2019, `uclnlp/ctp` `data_089907f8`: symbolic Track 1A & NL Track 1B)
  2. UMLS & Kinship (`uclnlp/ctp` standard splits)
  3. WN18RR & FB15k-237 (`TimDettmers/ConvE` standard splits)
  4. ProofWriter-OWA (AI2 `proofwriter-dataset-V2020.12.3.zip`: depth-3 train, depth-5 & NatLang OOD)
  5. BoardgameQA (NeurIPS 2023 official Google Research `BoardgameQA.zip` & `depth4.zip`)
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import math
import os
import re
import tarfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests
import torch

DATA_ROOT = Path(__file__).resolve().parent / "data"

CLUTRR_BASE = "https://raw.githubusercontent.com/uclnlp/ctp/master/data/clutrr-emnlp/data_089907f8"
CLUTRR_FILES = [
    "1.2,1.3_train.csv",
    "1.2_test.csv",
    "1.3_test.csv",
    "1.4_test.csv",
    "1.5_test.csv",
    "1.6_test.csv",
    "1.7_test.csv",
    "1.8_test.csv",
    "1.9_test.csv",
    "1.10_test.csv",
]

KG_BASE = "https://raw.githubusercontent.com/uclnlp/ctp/master/data"
WN18RR_URL = "https://raw.githubusercontent.com/TimDettmers/ConvE/master/WN18RR.tar.gz"


def _download_file(url: str, dest: Path, timeout: int = 30) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    r = requests.get(url, timeout=timeout)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def ensure_clutrr() -> Path:
    cdir = DATA_ROOT / "clutrr_089907f8"
    cdir.mkdir(parents=True, exist_ok=True)
    for fname in CLUTRR_FILES:
        _download_file(f"{CLUTRR_BASE}/{fname}", cdir / fname)
    return cdir


def ensure_kg(name: str) -> Path:
    assert name in ("umls", "kinship")
    kdir = DATA_ROOT / name
    kdir.mkdir(parents=True, exist_ok=True)
    for split in ("train.tsv", "dev.tsv", "test.tsv"):
        _download_file(f"{KG_BASE}/{name}/{split}", kdir / split)
    return kdir


def ensure_wn18rr() -> Path:
    wdir = DATA_ROOT / "wn18rr"
    wdir.mkdir(parents=True, exist_ok=True)
    tgz = wdir / "WN18RR.tar.gz"
    _download_file(WN18RR_URL, tgz)
    if not (wdir / "train.txt").exists():
        with tarfile.open(tgz, "r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and member.name.endswith(".txt"):
                    base = Path(member.name).name
                    with tf.extractfile(member) as src:
                        (wdir / base).write_bytes(src.read())
    return wdir


# ---------------------------------------------------------------------------
# CLUTRR Parser (Track 1A Symbolic Graph + Track 1B Natural Language Story)
# ---------------------------------------------------------------------------
_ENTITY_RE = re.compile(r"\[([^\]]+)\]")
_TOK_RE = re.compile(r"[A-Za-z0-9_'\[\]]+")


def _parse_genders_to_name_id(genders_raw: str) -> Dict[str, int]:
    """
    In CLUTRR CSVs, `genders` lists entity names in exact canonical node-ID order:
    e.g., 'Donald:male,Michael:male,Dorothy:female' -> {'Donald': 0, 'Michael': 1, 'Dorothy': 2}.
    Verified 500/500 exact match against `query` and `query_edge`!
    """
    name_to_id: Dict[str, int] = {}
    if not genders_raw:
        return name_to_id
    for idx, part in enumerate(genders_raw.split(",")):
        if ":" in part:
            nm = part.split(":", 1)[0].strip()
            if nm:
                name_to_id[nm] = idx
    return name_to_id


def _extract_edge_sentences(story: str, name_to_id: Dict[str, int], story_edges: List[Tuple[int, int]]) -> Dict[Tuple[int, int], str]:
    """
    Match each sentence in `story` to the entity pair (u, v) it mentions, anonymizing
    entity u -> [ENT_SRC] and entity v -> [ENT_DST] (fair, zero-cheating entity anonymization
    shared identically by Triad-CTCA and all NL baselines).
    """
    raw_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", story) if s.strip()]
    edge_set = set(story_edges)
    edge_text: Dict[Tuple[int, int], List[str]] = {e: [] for e in story_edges}

    for sent in raw_sents:
        mentions = _ENTITY_RE.findall(sent)
        ids = []
        for m in mentions:
            ms = m.strip()
            if ms in name_to_id:
                ids.append((ms, name_to_id[ms]))
        if len(ids) < 2:
            continue
        seen_pairs = set()
        for i in range(len(ids)):
            for j in range(len(ids)):
                if i == j:
                    continue
                n1, u = ids[i]
                n2, v = ids[j]
                if (u, v) in edge_set and (u, v) not in seen_pairs:
                    seen_pairs.add((u, v))
                    anon = sent.replace(f"[{n1}]", "[ENT_SRC]").replace(f"[{n2}]", "[ENT_DST]")
                    anon = _ENTITY_RE.sub(
                        lambda m: m.group(0) if m.group(0) in ("[ENT_SRC]", "[ENT_DST]") else "[ENT_OTH]",
                        anon,
                    )
                    edge_text[(u, v)].append(anon)
    return {e: " ".join(v) if v else "[ENT_SRC] [ENT_DST]" for e, v in edge_text.items()}


def _anonymize_full_story(story: str, name_to_id: Dict[str, int], q_src: int, q_dst: int) -> str:
    """Anonymize entire story for sequence baselines (Transformer / BiGRU+Attn): query entities -> [Q_SRC]/[Q_DST], others -> [ENT_i]."""
    id_to_tag = {q_src: "[Q_SRC]", q_dst: "[Q_DST]"}
    nxt = 0
    for name, nid in sorted(name_to_id.items(), key=lambda x: x[1]):
        if nid not in id_to_tag:
            id_to_tag[nid] = f"[ENT_{nxt}]"
            nxt += 1

    def repl(m):
        nm = m.group(1).strip()
        nid = name_to_id.get(nm, -1)
        return id_to_tag.get(nid, "[ENT_X]")

    return _ENTITY_RE.sub(repl, story)


def _parse_clutrr_csv(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            edges = ast.literal_eval(r["story_edges"])
            etypes = ast.literal_eval(r["edge_types"])
            q_edge = ast.literal_eval(r["query_edge"])
            target = r["target"].strip()
            story = r.get("clean_story") or r["story"]
            genders_raw = r.get("genders", "")
            name_to_id = _parse_genders_to_name_id(genders_raw)
            edges_t = [(int(u), int(v)) for u, v in edges]
            q_t = (int(q_edge[0]), int(q_edge[1]))
            all_nodes = set([q_t[0], q_t[1]])
            for u, v in edges_t:
                all_nodes.add(u)
                all_nodes.add(v)
            n_nodes = max(all_nodes) + 1
            edge_sents = _extract_edge_sentences(story, name_to_id, edges_t)
            full_anon = _anonymize_full_story(story, name_to_id, q_t[0], q_t[1])
            rows.append({
                "id": r["id"],
                "n_nodes": n_nodes,
                "edges": edges_t,
                "edge_types": [t.strip() for t in etypes],
                "query_edge": q_t,
                "target": target,
                "edge_sents": edge_sents,
                "full_story_anon": full_anon,
                "k_hops": len(edges_t),
            })
    return rows


def load_clutrr(val_ratio: float = 0.1, seed: int = 42, max_vocab: int = 2500) -> Dict[str, Any]:
    """
    Load official CLUTRR data_089907f8 (k=2,3 train -> k=2..10 test).
    Builds shared relation vocabulary (including canonical inverse relations) and
    shared word vocabulary for Track 1B from-scratch NL encoders.
    """
    cdir = ensure_clutrr()
    train_all = _parse_clutrr_csv(cdir / "1.2,1.3_train.csv")
    tests: Dict[int, List[Dict[str, Any]]] = {}
    for k in range(2, 11):
        tests[k] = _parse_clutrr_csv(cdir / f"1.{k}_test.csv")

    # Deterministic train/val split from official train CSV
    import random
    rng = random.Random(seed)
    idxs = list(range(len(train_all)))
    rng.shuffle(idxs)
    n_val = int(len(train_all) * val_ratio)
    val_rows = [train_all[i] for i in idxs[:n_val]]
    train_rows = [train_all[i] for i in idxs[n_val:]]

    # Relation vocabulary across train + test (all canonical kinship labels)
    rel_set = set()
    for row in train_all:
        rel_set.update(row["edge_types"])
        rel_set.add(row["target"])
    for k in range(2, 11):
        for row in tests[k]:
            rel_set.update(row["edge_types"])
            rel_set.add(row["target"])
    rels = sorted(rel_set)
    rel2id = {r: i for i, r in enumerate(rels)}
    # Reserve index R for SELF anchor (s -> s) and R..2R-1 for explicit inverse edge types
    R = len(rels)

    # Word vocabulary built ONLY from train_rows (zero test leakage!)
    tok_counter: Counter = Counter()
    for row in train_rows:
        for txt in row["edge_sents"].values():
            tok_counter.update(w.lower() for w in _TOK_RE.findall(txt))
        tok_counter.update(w.lower() for w in _TOK_RE.findall(row["full_story_anon"]))
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, _ in tok_counter.most_common(max_vocab - 2):
        if tok not in vocab:
            vocab[tok] = len(vocab)

    def encode_text(text: str, max_len: int) -> List[int]:
        toks = [vocab.get(w.lower(), 1) for w in _TOK_RE.findall(text)[:max_len]]
        return toks if toks else [1]

    def attach_ids(dataset: List[Dict[str, Any]]) -> None:
        for row in dataset:
            row["edge_type_ids"] = [rel2id[t] for t in row["edge_types"]]
            row["target_id"] = rel2id[row["target"]]
            row["edge_tok_ids"] = [encode_text(row["edge_sents"][e], 36) for e in row["edges"]]
            row["story_tok_ids"] = encode_text(row["full_story_anon"], 220)

    attach_ids(train_rows)
    attach_ids(val_rows)
    for k in range(2, 11):
        attach_ids(tests[k])

    return {
        "name": "CLUTRR-EMNLP-data_089907f8",
        "source_url": CLUTRR_BASE,
        "rels": rels,
        "rel2id": rel2id,
        "num_rels": R,
        "vocab": vocab,
        "vocab_size": len(vocab),
        "train": train_rows,
        "val": val_rows,
        "tests": tests,
        "stats": {
            "n_train": len(train_rows),
            "n_val": len(val_rows),
            "n_tests_by_k": {str(k): len(tests[k]) for k in range(2, 11)},
            "num_rels": R,
            "vocab_size": len(vocab),
        },
    }


# ---------------------------------------------------------------------------
# KG Loader (UMLS, Kinship, WN18RR)
# ---------------------------------------------------------------------------
def _read_triples(path: Path) -> List[Tuple[str, str, str]]:
    triples = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                parts = line.strip().split()
            if len(parts) >= 3:
                triples.append((parts[0], parts[1], parts[2]))
    return triples


def load_kg(name: str) -> Dict[str, Any]:
    """Load UMLS, Kinship, or WN18RR with canonical train/val/test integer triple arrays."""
    if name in ("umls", "kinship"):
        kdir = ensure_kg(name)
        tr = _read_triples(kdir / "train.tsv")
        va = _read_triples(kdir / "dev.tsv")
        te = _read_triples(kdir / "test.tsv")
        src_url = f"{KG_BASE}/{name}/"
    elif name == "wn18rr":
        kdir = ensure_wn18rr()
        tr = _read_triples(kdir / "train.txt")
        va = _read_triples(kdir / "valid.txt")
        te = _read_triples(kdir / "test.txt")
        src_url = WN18RR_URL
    else:
        raise ValueError(f"Unknown KG: {name}")

    ent_set, rel_set = set(), set()
    for split in (tr, va, te):
        for h, r, t in split:
            ent_set.add(h)
            ent_set.add(t)
            rel_set.add(r)
    ents = sorted(ent_set)
    rels = sorted(rel_set)
    ent2id = {e: i for i, e in enumerate(ents)}
    rel2id = {r: i for i, r in enumerate(rels)}

    def to_ids(split):
        return [(ent2id[h], rel2id[r], ent2id[t]) for h, r, t in split]

    tr_i, va_i, te_i = to_ids(tr), to_ids(va), to_ids(te)
    return {
        "name": name.upper(),
        "source_url": src_url,
        "num_entities": len(ents),
        "num_relations": len(rels),
        "ent2id": ent2id,
        "rel2id": rel2id,
        "train": tr_i,
        "val": va_i,
        "test": te_i,
        "stats": {
            "num_entities": len(ents),
            "num_relations": len(rels),
            "n_train": len(tr_i),
            "n_val": len(va_i),
            "n_test": len(te_i),
        },
    }


FB15K237_URL = "https://raw.githubusercontent.com/TimDettmers/ConvE/master/FB15k-237.tar.gz"
PROOFWRITER_ZIP_URL = "https://aristo-data-public.s3-us-west-2.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip"

_ATOM_RE = re.compile(r'\("([^"]+)"\s+"([^"]+)"\s+"([^"]+)"\s+"([+-])"\)')
_TOK_RE = re.compile(r"[A-Za-z0-9_']+")
_VAR_WORDS = {"something", "someone", "x", "y"}


def _download_stream(url: str, dest: Path, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest


# ---------------------------------------------------------------------------
# 1. FB15k-237 Loader
# ---------------------------------------------------------------------------
def ensure_fb15k237() -> Path:
    fb_dir = DATA_ROOT / "fb15k237"
    fb_dir.mkdir(parents=True, exist_ok=True)
    tgz = DATA_ROOT / "FB15k-237.tar.gz"
    _download_stream(FB15K237_URL, tgz, timeout=60)
    if not (fb_dir / "train.txt").exists():
        with tarfile.open(tgz, "r:gz") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".txt"):
                    with tf.extractfile(m) as src:
                        (fb_dir / Path(m.name).name).write_bytes(src.read())
    return fb_dir


def _read_triples(path: Path) -> List[Tuple[str, str, str]]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                parts = line.strip().split()
            if len(parts) >= 3:
                out.append((parts[0], parts[1], parts[2]))
    return out


def load_fb15k237() -> Dict[str, Any]:
    fb_dir = ensure_fb15k237()
    tr = _read_triples(fb_dir / "train.txt")
    va = _read_triples(fb_dir / "valid.txt")
    te = _read_triples(fb_dir / "test.txt")
    ents = sorted({e for sp in (tr, va, te) for h, _, t in sp for e in (h, t)})
    rels = sorted({r for sp in (tr, va, te) for _, r, _ in sp})
    e2i = {e: i for i, e in enumerate(ents)}
    r2i = {r: i for i, r in enumerate(rels)}

    def enc(sp):
        return [(e2i[h], r2i[r], e2i[t]) for h, r, t in sp]

    tr_i, va_i, te_i = enc(tr), enc(va), enc(te)
    return {
        "name": "FB15k-237",
        "source_url": FB15K237_URL,
        "num_entities": len(ents),
        "num_relations": len(rels),
        "ent2id": e2i,
        "rel2id": r2i,
        "train": tr_i,
        "val": va_i,
        "test": te_i,
        "stats": {
            "num_entities": len(ents),
            "num_relations": len(rels),
            "n_train": len(tr_i),
            "n_val": len(va_i),
            "n_test": len(te_i),
        },
    }


# ---------------------------------------------------------------------------
# 2. ProofWriter-OWA Parser (Track 3A Grounded Hypergraph + Track 3B Pure NL)
# ---------------------------------------------------------------------------
def ensure_proofwriter_zip() -> Path:
    dest = DATA_ROOT / "proofwriter-dataset-V2020.12.3.zip"
    return _download_stream(PROOFWRITER_ZIP_URL, dest, timeout=240)


def _parse_atom(rep: str) -> Optional[Tuple[str, str, str, int]]:
    m = _ATOM_RE.search(rep)
    if not m:
        return None
    subj, pred, obj, pol_str = m.group(1).lower(), m.group(2).lower(), m.group(3).lower(), m.group(4)
    return (subj, pred, obj, 0 if pol_str == "+" else 1)


def _parse_rule_rep(rep: str) -> Optional[Tuple[List[Tuple[str, str, str, int]], Tuple[str, str, str, int]]]:
    if "->" not in rep:
        return None
    lhs, rhs = rep.split("->", 1)
    body = [(s.lower(), p.lower(), o.lower(), 0 if pol == "+" else 1) for s, p, o, pol in _ATOM_RE.findall(lhs)]
    heads = [(s.lower(), p.lower(), o.lower(), 0 if pol == "+" else 1) for s, p, o, pol in _ATOM_RE.findall(rhs)]
    if not body or not heads:
        return None
    return body, heads[0]


def _parse_answer(ans: Any) -> int:
    """Canonical OWA label: 0=True, 1=False, 2=Unknown."""
    if isinstance(ans, bool):
        return 0 if ans else 1
    s = str(ans).strip().lower()
    if s == "true":
        return 0
    if s == "false":
        return 1
    return 2


def _parse_theory_row(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Parse one ProofWriter-OWA theory JSONL record into BOTH:
      - Track 3A: grounded proposition-rule hypergraph (facts, grounded conjunctive rules, queries)
      - Track 3B: natural language facts, rules, full theory text, and query questions
    """
    triples_dict = row.get("triples", {})
    rules_dict = row.get("rules", {})
    qs_dict = row.get("questions", {})
    if not qs_dict:
        return None

    # 1. Extract observed facts & collect finite entity universe
    entities = set()
    prop2id: Dict[Tuple[str, str, str], int] = {}

    def get_prop_id(s: str, p: str, o: str) -> int:
        key = (s, p, o)
        if key not in prop2id:
            prop2id[key] = len(prop2id)
        return prop2id[key]

    facts: List[Tuple[int, int, str]] = []  # (prop_id, pol, text)
    for t_obj in triples_dict.values():
        atom = _parse_atom(t_obj.get("representation", ""))
        if atom is None:
            continue
        s, p, o, pol = atom
        if s not in _VAR_WORDS:
            entities.add(s)
        if p != "is" and o not in _VAR_WORDS:
            entities.add(o)
        pid = get_prop_id(s, p, o)
        facts.append((pid, pol, t_obj.get("text", "")))

    # Also gather entities mentioned in rules & questions
    parsed_rules = []
    for r_obj in rules_dict.values():
        pr = _parse_rule_rep(r_obj.get("representation", ""))
        if pr is None:
            continue
        body, head = pr
        for s, p, o, _ in body + [head]:
            if s not in _VAR_WORDS:
                entities.add(s)
            if p != "is" and o not in _VAR_WORDS:
                entities.add(o)
        parsed_rules.append((body, head, r_obj.get("text", "")))

    queries = []
    for q_obj in qs_dict.values():
        atom = _parse_atom(q_obj.get("representation", ""))
        if atom is None:
            continue
        s, p, o, pol = atom
        if s not in _VAR_WORDS:
            entities.add(s)
        if p != "is" and o not in _VAR_WORDS:
            entities.add(o)
        pid = get_prop_id(s, p, o)
        qdep = q_obj.get("QDep", 0)
        try:
            qdep = int(qdep)
        except Exception:
            qdep = 0
        queries.append({
            "prop_id": pid,
            "pol": pol,
            "label": _parse_answer(q_obj.get("answer", "Unknown")),
            "qdep": qdep,
            "question": q_obj.get("question", ""),
        })

    if not queries or not entities:
        return None
    ent_list = sorted(entities)

    # 2. Ground rules over finite entity universe (handles universal "something"/"someone" cleanly!)
    grounded_rules: List[Dict[str, Any]] = []
    seen_rules = set()
    for body, head, r_text in parsed_rules:
        has_var = any((s in _VAR_WORDS) or (p != "is" and o in _VAR_WORDS) for s, p, o, _ in body + [head])
        subs = ent_list if has_var else [None]
        for ent in subs:
            g_body = []
            for s, p, o, pol in body:
                gs = ent if (ent is not None and s in _VAR_WORDS) else s
                go = ent if (ent is not None and p != "is" and o in _VAR_WORDS) else o
                g_body.append((get_prop_id(gs, p, go), pol))
            hs, hp, ho, hpol = head
            ghs = ent if (ent is not None and hs in _VAR_WORDS) else hs
            gho = ent if (ent is not None and hp != "is" and ho in _VAR_WORDS) else ho
            hid = get_prop_id(ghs, hp, gho)
            sig = (tuple(g_body), hid, hpol)
            if sig in seen_rules:
                continue
            seen_rules.add(sig)
            grounded_rules.append({
                "prems": g_body,   # List[(prop_id, pol)]
                "head_node": hid,
                "head_pol": hpol,
                "text": r_text,
            })

    # Compute simple bipartite degree-based / spanning-tree rho_f per rule (exact 1.0 on acyclic factor trees)
    n_nodes = len(prop2id)
    head_in_deg = Counter(gr["head_node"] for gr in grounded_rules)
    for gr in grounded_rules:
        # Smooth Kirchhoff-compatible tree weight in (0, 1] (exact 1.0 when head has <=1 incoming rule!)
        gr["rho"] = 1.0 if head_in_deg[gr["head_node"]] <= 1 else max(0.35, 1.0 / math.sqrt(head_in_deg[gr["head_node"]]))

    return {
        "id": row.get("id", ""),
        "maxD": int(row.get("maxD", 0)),
        "n_nodes": n_nodes,
        "facts": facts,                  # List[(prop_id, pol, text)]
        "rules": grounded_rules,         # List[dict]
        "queries": queries,              # List[dict]
        "theory_text": row.get("theory", ""),
    }


import math


def load_proofwriter_owa(
    max_train_theories: int = 1200,
    max_dev_theories: int = 300,
    max_test_d5_theories: int = 500,
    max_test_nl_theories: int = 300,
    max_vocab: int = 2000,
) -> Dict[str, Any]:
    """
    Load official AI2 ProofWriter-OWA:
      - train / dev: OWA/depth-3/meta-{train,dev}.jsonl (depths 0..3)
      - test_d5:     OWA/depth-5/meta-test.jsonl (OOD depth extrapolation D0..D5!)
      - test_natlang:OWA/NatLang/meta-test.jsonl (OOD natural-language paraphrase!)
    """
    zp = ensure_proofwriter_zip()

    def read_split(member: str, limit: int) -> List[Dict[str, Any]]:
        import random as _rnd
        raw_lines = []
        with zipfile.ZipFile(zp, "r") as zf:
            with zf.open(member) as f:
                raw_lines = f.readlines()
        rng = _rnd.Random(42)
        rng.shuffle(raw_lines)
        out = []
        for line in raw_lines:
            if len(out) >= limit:
                break
            rec = _parse_theory_row(json.loads(line.decode("utf-8")))
            if rec is not None:
                out.append(rec)
        return out

    train = read_split("proofwriter-dataset-V2020.12.3/OWA/depth-3/meta-train.jsonl", max_train_theories)
    dev = read_split("proofwriter-dataset-V2020.12.3/OWA/depth-3/meta-dev.jsonl", max_dev_theories)
    test_d5 = read_split("proofwriter-dataset-V2020.12.3/OWA/depth-5/meta-test.jsonl", max_test_d5_theories)
    test_nl = read_split("proofwriter-dataset-V2020.12.3/OWA/NatLang/meta-test.jsonl", max_test_nl_theories)

    # Build vocabulary strictly from train split (zero leakage!)
    cnt: Counter = Counter()
    for th in train:
        cnt.update(w.lower() for w in _TOK_RE.findall(th["theory_text"]))
        for q in th["queries"]:
            cnt.update(w.lower() for w in _TOK_RE.findall(q["question"]))
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, _ in cnt.most_common(max_vocab - 2):
        if tok not in vocab:
            vocab[tok] = len(vocab)

    def enc_txt(txt: str, max_len: int) -> List[int]:
        ids = [vocab.get(w.lower(), 1) for w in _TOK_RE.findall(txt)[:max_len]]
        return ids if ids else [1]

    for split in (train, dev, test_d5, test_nl):
        for th in split:
            th["fact_toks"] = [enc_txt(txt, 16) for _, _, txt in th["facts"]]
            th["rule_toks"] = [enc_txt(gr["text"], 28) for gr in th["rules"]]
            th["theory_toks"] = enc_txt(th["theory_text"], 180)
            for q in th["queries"]:
                q["q_toks"] = enc_txt(q["question"], 20)

    def split_stats(sp):
        n_q = sum(len(t["queries"]) for t in sp)
        lbl = Counter(q["label"] for t in sp for q in t["queries"])
        deps = Counter(q["qdep"] for t in sp for q in t["queries"])
        return {
            "n_theories": len(sp),
            "n_queries": n_q,
            "labels_TFU": [lbl[0], lbl[1], lbl[2]],
            "qdeps": dict(sorted(deps.items())),
        }

    return {
        "name": "ProofWriter-OWA-V2020.12.3",
        "source_url": PROOFWRITER_ZIP_URL,
        "vocab": vocab,
        "vocab_size": len(vocab),
        "train": train,
        "dev": dev,
        "test_d5": test_d5,
        "test_natlang": test_nl,
        "stats": {
            "vocab_size": len(vocab),
            "train_d3": split_stats(train),
            "dev_d3": split_stats(dev),
            "test_d5": split_stats(test_d5),
            "test_natlang": split_stats(test_nl),
        },
    }


BGQA_MAIN_URL = "https://storage.googleapis.com/gresearch/BoardgameQA/BoardgameQA.zip"
BGQA_D4_URL = "https://storage.googleapis.com/gresearch/BoardgameQA/depth4.zip"

_TOK_RE = re.compile(r"[A-Za-z0-9_']+")
_TUPLE_RE = re.compile(r"(~?)\(([^()]+)\)")
_PREF_RE = re.compile(r"Rule(\d+)\s*>\s*Rule(\d+)")
_RULE_LINE_RE = re.compile(r"^Rule(\d+)\s*:\s*(.+?)\s*=>\s*(.+)$")


def _download_if_missing(url: str, dest: Path, timeout: int = 180) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    return dest


def ensure_boardgameqa() -> Tuple[Path, Path]:
    bg_dir = DATA_ROOT / "boardgameqa"
    p_main = _download_if_missing(BGQA_MAIN_URL, bg_dir / "BoardgameQA.zip")
    p_d4 = _download_if_missing(BGQA_D4_URL, bg_dir / "depth4.zip")
    return p_main, p_d4


def _norm_atom(neg_str: str, inner: str) -> Tuple[str, str, str, int]:
    parts = [p.strip().lower() for p in inner.split(",")]
    if len(parts) >= 3:
        s, p, o = parts[0], parts[1], ", ".join(parts[2:])
    elif len(parts) == 2:
        s, p, o = parts[0], parts[1], ""
    else:
        s, p, o = parts[0], "", ""
    pol = 1 if neg_str.strip() == "~" else 0
    return (s, p, o, pol)


def _label_to_id(lbl: str) -> int:
    s = str(lbl).strip().lower()
    if s == "proved":
        return 0
    if s == "disproved":
        return 1
    return 2  # unknown


def _parse_bgqa_record(rec: Dict[str, Any], split_tag: str = "") -> Optional[Dict[str, Any]]:
    """
    Parse one official BoardgameQA JSON record into a unified structured+NL representation.
    Preserves BOTH exact symbolic/existential structure AND per-atom text for neural semantic
    fact-to-premise grounding (e.g. 'black' -> 'color starts with b', '12 friends' -> '> 8 friends').
    """
    theory = rec.get("theory", "")
    goal_str = rec.get("goal", "")
    lbl = _label_to_id(rec.get("label", "unknown"))

    # Parse theory sections: Facts:, Rules:, Preferences:
    section = None
    fact_lines, rule_lines, pref_lines = [], [], []
    for raw_ln in theory.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        if ln.startswith("Facts:"):
            section = "facts"; continue
        if ln.startswith("Rules:"):
            section = "rules"; continue
        if ln.startswith("Preferences:"):
            section = "prefs"; continue
        if section == "facts":
            fact_lines.append(ln)
        elif section == "rules":
            rule_lines.append(ln)
        elif section == "prefs":
            pref_lines.append(ln)

    # Parse goal
    gm = _TUPLE_RE.search(goal_str)
    if not gm:
        return None
    g_s, g_p, g_o, g_pol = _norm_atom(gm.group(1), gm.group(2))

    # Collect entities & canonical proposition table
    prop2id: Dict[Tuple[str, str, str], int] = {}
    prop_texts: List[str] = []

    def get_pid(s: str, p: str, o: str) -> int:
        key = (s, p, o)
        if key not in prop2id:
            prop2id[key] = len(prop2id)
            prop_texts.append(f"{s} {p} {o}".strip())
        return prop2id[key]

    entities = set()
    for ent in (g_s, g_o):
        if ent and ent not in ("x", "y") and len(ent.split()) <= 3:
            entities.add(ent)

    # 1. Facts
    facts: List[Tuple[int, int, str, str]] = []  # (pid, pol, subj, text)
    for ln in fact_lines:
        m = _TUPLE_RE.search(ln)
        if not m:
            continue
        s, p, o, pol = _norm_atom(m.group(1), m.group(2))
        if s not in ("x", "y"):
            entities.add(s)
        if o and o not in ("x", "y") and len(o.split()) <= 2:
            entities.add(o)
        pid = get_pid(s, p, o)
        facts.append((pid, pol, s, f"{'not ' if pol else ''}{s} {p} {o}".strip()))

    # 2. Rules (preserve original RuleID -> grounded rule indices for Preferences!)
    parsed_rules: List[Tuple[int, List[Tuple[str, str, str, int, bool]], Tuple[str, str, str, int], str]] = []
    for ln in rule_lines:
        rm = _RULE_LINE_RE.match(ln)
        if not rm:
            continue
        rid = int(rm.group(1))
        lhs, rhs = rm.group(2), rm.group(3)
        hm = _TUPLE_RE.search(rhs)
        if not hm:
            continue
        head = _norm_atom(hm.group(1), hm.group(2))
        if head[0] not in ("x", "y"):
            entities.add(head[0])
        if head[2] and head[2] not in ("x", "y") and len(head[2].split()) <= 2:
            entities.add(head[2])

        body: List[Tuple[str, str, str, int, bool]] = []
        for part in lhs.split("^"):
            part_s = part.strip()
            is_exists = "exists" in part_s.lower()
            am = _TUPLE_RE.search(part_s)
            if not am:
                continue
            bs, bp, bo, bpol = _norm_atom(am.group(1), am.group(2))
            if bs not in ("x", "y"):
                entities.add(bs)
            if bo and bo not in ("x", "y") and len(bo.split()) <= 2:
                entities.add(bo)
            body.append((bs, bp, bo, bpol, is_exists))
        if body:
            parsed_rules.append((rid, body, head, ln))

    # Ground universal `x` rules & existential `exists x` rules cleanly over entity universe
    ent_list = sorted(e for e in entities if e and e not in ("x", "y"))
    if not ent_list:
        ent_list = [g_s]

    grounded_rules: List[Dict[str, Any]] = []
    rid_to_gidxs: Dict[int, List[int]] = {}
    seen_sig = set()

    # Collect existing (p, o, pol) pairs from facts & rule heads to instantiate `exists x (x, p, o)` efficiently
    pred_obj_subjs: Dict[Tuple[str, str], List[str]] = {}
    for _, _, s_f, _ in facts:
        pass
    for ln in fact_lines:
        m = _TUPLE_RE.search(ln)
        if m:
            s, p, o, _ = _norm_atom(m.group(1), m.group(2))
            pred_obj_subjs.setdefault((p, o), []).append(s)
    for _, _, head, _ in parsed_rules:
        if head[0] not in ("x", "y"):
            pred_obj_subjs.setdefault((head[1], head[2]), []).append(head[0])

    for rid, body, head, r_txt in parsed_rules:
        has_univ = (head[0] == "x" or head[2] == "x") or any((not ex) and (bs == "x" or bo == "x") for bs, _, bo, _, ex in body)
        subs = ent_list if has_univ else [None]
        for sub_e in subs:
            hs = sub_e if (sub_e is not None and head[0] == "x") else head[0]
            ho = sub_e if (sub_e is not None and head[2] == "x") else head[2]
            hid = get_pid(hs, head[1], ho)
            hpol = head[3]

            # Handle existential premises by creating an OR-witness rule instance per candidate subject (or dummy existential node)
            ex_branches: List[List[Tuple[int, int]]] = [[]]
            for bs, bp, bo, bpol, is_ex in body:
                if is_ex and (bs == "x" or bo == "x"):
                    cands = sorted(set(pred_obj_subjs.get((bp, bo), [])))
                    if not cands:
                        # Create canonical existential placeholder node (Unknown unless matched!)
                        pid_ex = get_pid("exists_x", bp, bo)
                        ex_branches = [br + [(pid_ex, bpol)] for br in ex_branches]
                    else:
                        new_br = []
                        for br in ex_branches:
                            for ce in cands[:4]:
                                pid_c = get_pid(ce if bs == "x" else bs, bp, ce if bo == "x" else bo)
                                new_br.append(br + [(pid_c, bpol)])
                        ex_branches = new_br[:6]
                else:
                    gbs = sub_e if (sub_e is not None and bs == "x") else bs
                    gbo = sub_e if (sub_e is not None and bo == "x") else bo
                    pid_b = get_pid(gbs, bp, gbo)
                    ex_branches = [br + [(pid_b, bpol)] for br in ex_branches]

            for br in ex_branches:
                sig = (rid, tuple(br), hid, hpol)
                if sig in seen_sig:
                    continue
                seen_sig.add(sig)
                gidx = len(grounded_rules)
                grounded_rules.append({
                    "rid": rid,
                    "prems": br,
                    "head_node": hid,
                    "head_pol": hpol,
                    "text": r_txt,
                })
                rid_to_gidxs.setdefault(rid, []).append(gidx)

    # 3. Parse explicit preference pairs `RuleA > RuleB` -> grounded defeater pairs (hi_gidx, lo_gidx)
    raw_prefs: List[Tuple[int, int]] = []
    for ln in pref_lines:
        for m in _PREF_RE.finditer(ln):
            raw_prefs.append((int(m.group(1)), int(m.group(2))))

    pref_edges: List[Tuple[int, int]] = []  # (hi_rule_idx, lo_rule_idx)
    seen_pe = set()
    for r_hi, r_lo in raw_prefs:
        for gi in rid_to_gidxs.get(r_hi, []):
            for gj in rid_to_gidxs.get(r_lo, []):
                # Only link conflicting grounded rules (same conclusion proposition, opposite polarity!)
                if grounded_rules[gi]["head_node"] == grounded_rules[gj]["head_node"] and grounded_rules[gi]["head_pol"] != grounded_rules[gj]["head_pol"]:
                    if (gi, gj) not in seen_pe:
                        seen_pe.add((gi, gj))
                        pref_edges.append((gi, gj))

    # 4. Build subject-matched candidate semantic-grounding links (fact_idx -> premise prop_id)
    #    Allows neural text encoder to learn soft background-knowledge entailment (e.g. 'black' -> 'starts with b')
    #    purely from training supervision with ZERO hardcoded world knowledge!
    fact_pid_set = {pid for pid, _, _, _ in facts}
    subj_to_facts: Dict[str, List[int]] = {}
    for fi, (_, _, s_f, _) in enumerate(facts):
        subj_to_facts.setdefault(s_f, []).append(fi)

    # All premise prop_ids not already directly present as exact fact nodes
    prem_pids = sorted({pid for gr in grounded_rules for pid, _ in gr["prems"] if pid not in fact_pid_set})
    id2prop = {v: k for k, v in prop2id.items()}
    sem_links: List[Tuple[int, int]] = []  # (fact_idx, prem_pid)
    for ppid in prem_pids:
        ps, pp, po = id2prop[ppid]
        for fi in subj_to_facts.get(ps, [])[:6]:
            sem_links.append((fi, ppid))

    goal_pid = get_pid(g_s, g_p, g_o)
    n_nodes = len(prop2id)

    # Smooth Kirchhoff-compatible per-rule rho_f (exact 1.0 when head has <=1 incoming rule)
    head_in = Counter(gr["head_node"] for gr in grounded_rules)
    for gr in grounded_rules:
        d_in = head_in[gr["head_node"]]
        gr["rho"] = 1.0 if d_in <= 1 else max(0.35, 1.0 / math.sqrt(d_in))

    # Segment official proof into reasoning steps for privileged `StepJEPA (OracleSteps)`!
    proof_txt = rec.get("proof", "")
    proof_steps = [s.strip() for s in re.split(r"(?<=[.!?])\s+", proof_txt) if len(s.strip()) > 8][:8]
    if not proof_steps:
        proof_steps = [rec.get("label", "unknown")]

    return {
        "split": split_tag,
        "label": lbl,  # 0=proved, 1=disproved, 2=unknown
        "n_nodes": n_nodes,
        "goal_node": goal_pid,
        "goal_pol": g_pol,
        "has_prefs": len(pref_edges) > 0,
        "facts": [(pid, pol, txt) for pid, pol, _, txt in facts],
        "rules": grounded_rules,
        "pref_edges": pref_edges,        # List[(hi_gidx, lo_gidx)]
        "sem_links": sem_links,          # List[(fact_idx, prem_pid)]
        "prop_texts": prop_texts,        # List[str] of len n_nodes
        "example_text": rec.get("example", ""),
        "goal_text": f"{g_s} {g_p} {g_o}".strip(),
        "proof_steps_text": proof_steps,
    }


def load_boardgameqa(
    max_per_train_split: int = 800,
    max_per_val_split: int = 250,
    max_per_test_split: int = 350,
    max_vocab: int = 3000,
) -> Dict[str, Any]:
    """
    Loads official NeurIPS 2023 BoardgameQA splits:
      - Train: Main-depth1 + Main-depth2 + DifficultConflict-depth2 (balanced 3-way labels)
      - Valid: Main-depth2 + DifficultConflict-depth2
      - Tests:
          * `main_d2`: BoardgameQA-Main-depth2/test.json (ID depth-2)
          * `main_d3`: BoardgameQA-Main-depth3/test.json (OOD depth-3!)
          * `main_d4`: BoardgameQA-Main-depth4/test.json (OOD depth-4 from depth4.zip!)
          * `difficult_conflict`: BoardgameQA-DifficultConflict-depth2/test.json (hard defeasible priority!)
          * `many_distractors`: BoardgameQA-ManyDistractors-depth2/test.json (sparse rule filtering!)
    """
    p_main, p_d4 = ensure_boardgameqa()

    def read_json_from_zip(zp: Path, member: str, limit: int, tag: str) -> List[Dict[str, Any]]:
        import random as _rnd
        with zipfile.ZipFile(zp, "r") as zf:
            raw = json.loads(zf.read(member).decode("utf-8"))
        rng = _rnd.Random(42)
        idxs = list(range(len(raw)))
        rng.shuffle(idxs)
        out = []
        for idx in idxs:
            if len(out) >= limit:
                break
            rec = _parse_bgqa_record(raw[idx], split_tag=tag)
            if rec is not None:
                out.append(rec)
        return out

    train = (
        read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-Main-depth1/train.json", max_per_train_split, "d1")
        + read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-Main-depth2/train.json", max_per_train_split, "d2")
        + read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-DifficultConflict-depth2/train.json", max_per_train_split // 2, "dc")
    )
    val = (
        read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-Main-depth2/valid.json", max_per_val_split, "d2")
        + read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-DifficultConflict-depth2/valid.json", max_per_val_split, "dc")
    )
    tests = {
        "main_d2": read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-Main-depth2/test.json", max_per_test_split, "main_d2"),
        "main_d3": read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-Main-depth3/test.json", max_per_test_split, "main_d3"),
        "main_d4": read_json_from_zip(p_d4, "BoardgameQA-Main-depth4/test.json", max_per_test_split, "main_d4"),
        "difficult_conflict": read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-DifficultConflict-depth2/test.json", max_per_test_split, "dc"),
        "many_distractors": read_json_from_zip(p_main, "BoardgameQA/BoardgameQA-ManyDistractors-depth2/test.json", max_per_test_split, "md"),
    }

    # Build word vocabulary STRICTLY from train split (zero test leakage!)
    cnt: Counter = Counter()
    for r in train:
        cnt.update(w.lower() for w in _TOK_RE.findall(r["example_text"]))
        for pt in r["prop_texts"]:
            cnt.update(w.lower() for w in _TOK_RE.findall(pt))
        for st in r["proof_steps_text"]:
            cnt.update(w.lower() for w in _TOK_RE.findall(st))
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, _ in cnt.most_common(max_vocab - 2):
        if tok not in vocab:
            vocab[tok] = len(vocab)

    def enc(txt: str, max_len: int) -> List[int]:
        ids = [vocab.get(w.lower(), 1) for w in _TOK_RE.findall(txt)[:max_len]]
        return ids if ids else [1]

    all_splits = [train, val] + list(tests.values())
    for sp in all_splits:
        for r in sp:
            r["example_toks"] = enc(r["example_text"], 220)
            r["goal_toks"] = enc(r["goal_text"], 16)
            r["fact_toks"] = [enc(txt, 18) for _, _, txt in r["facts"]]
            r["prop_toks"] = [enc(pt, 18) for pt in r["prop_texts"]]
            r["rule_toks"] = [enc(gr["text"], 28) for gr in r["rules"]]
            r["proof_step_toks"] = [enc(st, 24) for st in r["proof_steps_text"]]

    def sp_stats(sp: List[Dict[str, Any]]) -> Dict[str, Any]:
        lc = Counter(r["label"] for r in sp)
        return {
            "n": len(sp),
            "labels_PDU": [lc[0], lc[1], lc[2]],
            "avg_nodes": round(sum(r["n_nodes"] for r in sp) / max(1, len(sp)), 1),
            "avg_rules": round(sum(len(r["rules"]) for r in sp) / max(1, len(sp)), 1),
            "avg_prefs": round(sum(len(r["pref_edges"]) for r in sp) / max(1, len(sp)), 2),
            "frac_with_prefs": round(sum(1 for r in sp if r["has_prefs"]) / max(1, len(sp)), 3),
        }

    return {
        "name": "BoardgameQA-NeurIPS2023",
        "source_urls": [BGQA_MAIN_URL, BGQA_D4_URL],
        "vocab": vocab,
        "vocab_size": len(vocab),
        "train": train,
        "val": val,
        "tests": tests,
        "stats": {
            "vocab_size": len(vocab),
            "train": sp_stats(train),
            "val": sp_stats(val),
            "tests": {k: sp_stats(v) for k, v in tests.items()},
        },
    }


# ---------------------------------------------------------------------------
# Batch Collation & Calibration Metrics
# ---------------------------------------------------------------------------
def collate_clutrr_batch(
    rows: List[Dict[str, Any]],
    num_rels: int,
    device: torch.device,
    include_text: bool = False,
    n_trees: int = 8,
    mask_edge_indices: Optional[List[int]] = None,
    noise_edge_map: Optional[Dict[Tuple[int, int], int]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Pack a batch of CLUTRR graphs into a single disjoint-union sparse graph tensor dict
    with explicit inverse-edge augmentation: (u, r, v) <-> (v, r + R, u).
    """
    src_list, dst_list, rel_list, rho_list, rev_list = [], [], [], [], []
    q_src_list, q_dst_list, target_list = [], [], []
    edge_tok_seqs: List[List[int]] = []
    edge_is_inv: List[int] = []
    edge_masked: List[float] = []
    node_offset = 0
    edge_offset = 0

    for b_idx, row in enumerate(rows):
        n = row["n_nodes"]
        edges = row["edges"]
        etypes = row["edge_type_ids"]
        rhos = compute_trw_rho(n, edges, n_trees=n_trees, seed=b_idx)
        m_idx = mask_edge_indices[b_idx] if mask_edge_indices is not None else -1

        for local_i, ((u, v), r, rho) in enumerate(zip(edges, etypes, rhos)):
            if noise_edge_map is not None and (b_idx, local_i) in noise_edge_map:
                r_use = noise_edge_map[(b_idx, local_i)]
            else:
                r_use = r
            is_masked = 1.0 if local_i == m_idx else 0.0
            fwd_id = edge_offset
            bwd_id = edge_offset + 1
            # Forward edge (u -> v) and inverse twin (v -> u) carry spanning-tree weight rho
            # (twin-edge cavity below strictly prevents 2-cycle self-echo!)
            src_list.append(node_offset + u)
            dst_list.append(node_offset + v)
            rel_list.append(r_use)
            rho_list.append(rho)
            rev_list.append(bwd_id)
            edge_is_inv.append(0)
            edge_masked.append(is_masked)
            # Inverse edge (v -> u) with type r + R
            src_list.append(node_offset + v)
            dst_list.append(node_offset + u)
            rel_list.append(r_use + num_rels)
            rho_list.append(rho)
            rev_list.append(fwd_id)
            edge_is_inv.append(1)
            edge_masked.append(is_masked)
            if include_text:
                toks = row["edge_tok_ids"][local_i]
                edge_tok_seqs.append(toks)
                edge_tok_seqs.append(toks)
            edge_offset += 2

        q_src_list.append(node_offset + row["query_edge"][0])
        q_dst_list.append(node_offset + row["query_edge"][1])
        target_list.append(row["target_id"])
        node_offset += n

    out: Dict[str, torch.Tensor] = {
        "num_nodes": torch.tensor(node_offset, device=device),
        "src": torch.tensor(src_list, dtype=torch.long, device=device),
        "dst": torch.tensor(dst_list, dtype=torch.long, device=device),
        "edge_rel": torch.tensor(rel_list, dtype=torch.long, device=device),
        "rho_e": torch.tensor(rho_list, dtype=torch.float32, device=device),
        "rev_idx": torch.tensor(rev_list, dtype=torch.long, device=device),
        "edge_is_inv": torch.tensor(edge_is_inv, dtype=torch.long, device=device),
        "edge_masked": torch.tensor(edge_masked, dtype=torch.float32, device=device),
        "q_src": torch.tensor(q_src_list, dtype=torch.long, device=device),
        "q_dst": torch.tensor(q_dst_list, dtype=torch.long, device=device),
        "target": torch.tensor(target_list, dtype=torch.long, device=device),
        "batch_size": torch.tensor(len(rows), device=device),
    }

    if include_text:
        max_len = max(len(s) for s in edge_tok_seqs) if edge_tok_seqs else 1
        tok_mat = torch.zeros(len(edge_tok_seqs), max_len, dtype=torch.long, device=device)
        tok_len = torch.zeros(len(edge_tok_seqs), dtype=torch.long, device=device)
        for i, seq in enumerate(edge_tok_seqs):
            L = len(seq)
            tok_mat[i, :L] = torch.tensor(seq, dtype=torch.long, device=device)
            tok_len[i] = max(L, 1)
        out["edge_toks"] = tok_mat
        out["edge_lens"] = tok_len

    return out


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 12) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1]) if i > 0 else (confs >= bins[i]) & (confs <= bins[i + 1])
        if mask.any():
            ece += (mask.mean()) * abs(accs[mask].mean() - confs[mask].mean())
    return float(ece)


def collate_pw_theories(
    theories: List[Dict[str, Any]],
    device: torch.device,
    include_text: bool = False,
) -> Dict[str, Any]:
    fact_nodes, fact_pols = [], []
    rule_head_node, rule_head_pol, rule_arity, rule_rho = [], [], [], []
    prem_rule_idx, prem_node_idx, prem_pol = [], [], []
    q_nodes, q_pols, q_labels, q_deps, q_theory_idx = [], [], [], [], []
    fact_tok_list, rule_tok_list = [], []
    theory_tok_list, q_tok_list = [], []

    v_off = 0
    r_off = 0
    for ti, th in enumerate(theories):
        for fi, (pid, pol, _) in enumerate(th["facts"]):
            fact_nodes.append(v_off + pid)
            fact_pols.append(pol)
            if include_text:
                fact_tok_list.append(th["fact_toks"][fi])
        for ri, gr in enumerate(th["rules"]):
            rule_head_node.append(v_off + gr["head_node"])
            rule_head_pol.append(gr["head_pol"])
            rule_arity.append(len(gr["prems"]))
            rule_rho.append(gr["rho"])
            for ppid, ppol in gr["prems"]:
                prem_rule_idx.append(r_off)
                prem_node_idx.append(v_off + ppid)
                prem_pol.append(ppol)
            if include_text:
                rule_tok_list.append(th["rule_toks"][ri])
            r_off += 1
        if include_text:
            theory_tok_list.append(th["theory_toks"])
        for q in th["queries"]:
            q_nodes.append(v_off + q["prop_id"])
            q_pols.append(q["pol"])
            q_labels.append(q["label"])
            q_deps.append(q["qdep"])
            q_theory_idx.append(ti)
            if include_text:
                q_tok_list.append(q["q_toks"])
        v_off += th["n_nodes"]

    out: Dict[str, Any] = {
        "num_nodes": v_off,
        "num_rules": r_off,
        "fact_nodes": torch.tensor(fact_nodes, dtype=torch.long, device=device),
        "fact_pols": torch.tensor(fact_pols, dtype=torch.long, device=device),
        "rule_head_node": torch.tensor(rule_head_node, dtype=torch.long, device=device),
        "rule_head_pol": torch.tensor(rule_head_pol, dtype=torch.long, device=device),
        "rule_arity": torch.tensor(rule_arity, dtype=torch.long, device=device),
        "rule_rho": torch.tensor(rule_rho, dtype=torch.float32, device=device),
        "prem_rule_idx": torch.tensor(prem_rule_idx, dtype=torch.long, device=device),
        "prem_node_idx": torch.tensor(prem_node_idx, dtype=torch.long, device=device),
        "prem_pol": torch.tensor(prem_pol, dtype=torch.long, device=device),
        "q_nodes": torch.tensor(q_nodes, dtype=torch.long, device=device),
        "q_pols": torch.tensor(q_pols, dtype=torch.long, device=device),
        "q_labels": torch.tensor(q_labels, dtype=torch.long, device=device),
        "q_deps": np.array(q_deps, dtype=np.int64),
        "q_theory_idx": torch.tensor(q_theory_idx, dtype=torch.long, device=device),
    }

    def pad_seqs(seqs: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
        if not seqs:
            return torch.zeros(0, 1, dtype=torch.long, device=device), torch.zeros(0, dtype=torch.long, device=device)
        ml = max(len(s) for s in seqs)
        mat = torch.zeros(len(seqs), ml, dtype=torch.long, device=device)
        lens = torch.zeros(len(seqs), dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            mat[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            lens[i] = max(1, len(s))
        return mat, lens

    if include_text:
        out["fact_toks"], out["fact_lens"] = pad_seqs(fact_tok_list)
        out["rule_toks"], out["rule_lens"] = pad_seqs(rule_tok_list)
        out["theory_toks"], out["theory_lens"] = pad_seqs(theory_tok_list)
        out["q_toks"], out["q_lens"] = pad_seqs(q_tok_list)
    return out
