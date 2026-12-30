"""Expert demo: RAG vs FT vs Long-Context matrix, layout/semantic/parent-child chunkers, MRL, HNSW ANN, RRF & Cross-Encoder rerank."""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_enterprise_manuals, load_golden_qa, load_knowledge_docs, save_output_json


def decide_rag_vs_ft_vs_long_context(
    *,
    knowledge_changes_daily: bool,
    needs_strict_citations: bool,
    needs_style_or_format_adaptation: bool,
    corpus_tokens: int,
) -> dict[str, Any]:
    """Decision matrix comparing RAG vs Fine-Tuning vs Long-Context."""
    scores = {
        "rag": 0,
        "fine_tuning": 0,
        "long_context": 0,
    }
    if knowledge_changes_daily:
        scores["rag"] += 3
        scores["long_context"] += 1
    if needs_strict_citations:
        scores["rag"] += 3
        scores["long_context"] += 2
    if needs_style_or_format_adaptation:
        scores["fine_tuning"] += 3
    if corpus_tokens <= 100_000:
        scores["long_context"] += 2
    else:
        scores["rag"] += 3

    recommended = max(scores.items(), key=lambda x: x[1])[0]
    return {
        "recommended": recommended,
        "scores": scores,
        "matrix": [
            {"approach": "RAG", "freshness": "high", "citations": "strong", "cost_at_scale": "low"},
            {"approach": "Fine-Tuning", "freshness": "low", "citations": "weak", "cost_at_scale": "medium"},
            {"approach": "Long-Context", "freshness": "medium", "citations": "medium", "cost_at_scale": "high"},
        ],
    }


def table_header_preserving_chunker(md: str, max_rows_per_chunk: int = 2) -> list[str]:
    """Split markdown tables while repeating the header + separator row in every chunk."""
    lines = md.splitlines()
    chunks: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].startswith("|") and i + 1 < len(lines) and "| :---" in lines[i + 1]:
            header = [lines[i], lines[i + 1]]
            i += 2
            rows: list[str] = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append(lines[i])
                i += 1
            for start in range(0, len(rows), max_rows_per_chunk):
                chunks.append("\n".join(header + rows[start : start + max_rows_per_chunk]))
        else:
            i += 1
    return chunks


def semantic_chunker(text: str, sim_threshold: float = 0.2) -> list[str]:
    """Split sentences when token Jaccard similarity drops below threshold."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?다])\s+", text.strip()) if s.strip()]
    if not sents:
        return []
    chunks = [[sents[0]]]
    for prev, curr in zip(sents, sents[1:]):
        a = set(re.findall(r"[0-9a-zA-Z가-힣]+", prev.lower()))
        b = set(re.findall(r"[0-9a-zA-Z가-힣]+", curr.lower()))
        jacc = len(a & b) / max(len(a | b), 1)
        if jacc < sim_threshold:
            chunks.append([curr])
        else:
            chunks[-1].append(curr)
    return [" ".join(c) for c in chunks]


def parent_child_chunker(text: str, child_size: int = 120, parent_size: int = 360) -> list[dict[str, str]]:
    """Create small child chunks linked to larger parent windows."""
    out: list[dict[str, str]] = []
    for p_idx, p_start in enumerate(range(0, len(text), parent_size)):
        parent = text[p_start : p_start + parent_size]
        for c_idx, c_start in enumerate(range(0, len(parent), child_size)):
            out.append(
                {
                    "parent_id": f"p{p_idx}",
                    "child_id": f"p{p_idx}_c{c_idx}",
                    "child_text": parent[c_start : c_start + child_size],
                    "parent_text": parent,
                }
            )
    return out


class MiniHNSW:
    """Minimal layered HNSW-style navigable small-world graph for offline cosine ANN search."""

    def __init__(self, vectors: np.ndarray, m: int = 6, seed: int = 42) -> None:
        self.vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        self.n = len(vectors)
        self.m = min(m, max(self.n - 1, 1))
        rng = np.random.default_rng(seed)
        self.layers: list[dict[int, list[int]]] = [{}, {}]
        # Layer 0: full graph with top-m nearest neighbors per node
        sims = self.vectors @ self.vectors.T
        for i in range(self.n):
            order = np.argsort(-sims[i])
            nbrs = [int(j) for j in order if j != i][: self.m]
            self.layers[0][i] = nbrs
        # Layer 1: sparse express graph (every ~4th node)
        upper_nodes = sorted(set([0] + [int(x) for x in rng.choice(self.n, size=max(self.n // 4, 2), replace=False)]))
        for i in upper_nodes:
            ranked = sorted((j for j in upper_nodes if j != i), key=lambda j: -float(sims[i, j]))
            self.layers[1][i] = ranked[: max(self.m // 2, 2)]
        self.entry_point = upper_nodes[0]

    def search(self, query: np.ndarray, top_k: int = 3, ef: int = 12) -> list[tuple[int, float]]:
        q = query / max(float(np.linalg.norm(query)), 1e-9)
        # Greedy descent on upper express layer
        curr = self.entry_point
        curr_sim = float(self.vectors[curr] @ q)
        improved = True
        while improved:
            improved = False
            for nxt in self.layers[1].get(curr, []):
                s = float(self.vectors[nxt] @ q)
                if s > curr_sim:
                    curr, curr_sim, improved = nxt, s, True

        # Beam search on base layer 0
        visited = {curr}
        candidates = [(curr_sim, curr)]
        for _ in range(ef):
            candidates.sort(key=lambda x: -x[0])
            expanded = False
            for _, node in list(candidates[:4]):
                for nxt in self.layers[0].get(node, []):
                    if nxt in visited:
                        continue
                    visited.add(nxt)
                    candidates.append((float(self.vectors[nxt] @ q), nxt))
                    expanded = True
            if not expanded:
                break
        candidates.sort(key=lambda x: -x[0])
        return [(idx, round(sim, 4)) for sim, idx in candidates[:top_k]]


def _tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^0-9a-zA-Z가-힣-]+", text.lower()) if t]


def _embed_hash(text: str, dim: int = 64) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in _tokenize(text):
        h = hash(tok)
        idx = abs(h) % dim
        vec[idx] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def _bm25_rank(query: str, docs: list[dict[str, Any]]) -> list[str]:
    q_toks = _tokenize(query)
    scored: list[tuple[str, float]] = []
    for d in docs:
        tf = Counter(_tokenize(d["title"] + " " + d["text"]))
        s = sum(tf[t] for t in q_toks)
        scored.append((d["doc_id"], float(s)))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [did for did, _ in scored]


def _cross_encoder_rerank(query: str, candidates: list[dict[str, Any]]) -> list[str]:
    q_set = set(_tokenize(query))
    scored = []
    for d in candidates:
        title_toks = set(_tokenize(d["title"]))
        body_toks = set(_tokenize(d["text"]))
        score = 2.0 * len(q_set & title_toks) + 1.0 * len(q_set & body_toks)
        scored.append((d["doc_id"], score))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [did for did, _ in scored]


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    manual = load_enterprise_manuals()
    docs = [d for d in load_knowledge_docs() if not d["is_poisoned"] and "employee" in d["allowed_roles"]]
    qa = load_golden_qa()

    with measure_latency("ch03_hybrid_hnsw") as timer:
        decision = decide_rag_vs_ft_vs_long_context(
            knowledge_changes_daily=True,
            needs_strict_citations=True,
            needs_style_or_format_adaptation=False,
            corpus_tokens=500_000,
        )
        table_chunks = table_header_preserving_chunker(manual, max_rows_per_chunk=2)
        all_headers_ok = all(("| :---" in c and c.startswith("|")) for c in table_chunks)
        sem_chunks = semantic_chunker(manual.replace("\n", " "), sim_threshold=0.15)
        pc_chunks = parent_child_chunker(manual, child_size=120, parent_size=360)

        # Matryoshka dimension slicing check (64 -> 32 -> 16)
        full_mat = np.stack([_embed_hash(d["title"] + " " + d["text"], dim=64) for d in docs])
        mrl_32 = full_mat[:, :32]
        mrl_32 = mrl_32 / np.maximum(np.linalg.norm(mrl_32, axis=1, keepdims=True), 1e-9)

        # HNSW ANN search vs brute-force exact recall
        hnsw = MiniHNSW(full_mat, m=5, seed=42)
        q_vec = _embed_hash("HNSW 계층 그래프 근사 탐색", dim=64)
        ann_res = hnsw.search(q_vec, top_k=3)
        exact_top = [int(i) for i in np.argsort(-(full_mat @ q_vec))[:3]]
        hnsw_top_ids = [idx for idx, _ in ann_res]
        hnsw_recall_at_3 = len(set(hnsw_top_ids) & set(exact_top)) / 3.0

        # Evaluate BM25 vs RRF vs Cross-Encoder rerank on golden QA
        r1_bm25 = 0
        r1_rerank = 0
        r3_rerank = 0
        for q in qa["queries"]:
            rel = set(q["relevant"])
            bm_rank = _bm25_rank(q["query"], docs)
            if bm_rank[0] in rel:
                r1_bm25 += 1
            qv = _embed_hash(q["query"], dim=64)
            dense_idx = np.argsort(-(full_mat @ qv))
            de_rank = [docs[int(i)]["doc_id"] for i in dense_idx]
            rrf_scores: dict[str, float] = {}
            for ranking in (bm_rank, de_rank):
                for r, did in enumerate(ranking, start=1):
                    rrf_scores[did] = rrf_scores.get(did, 0.0) + 1.0 / (60 + r)
            top_cand_ids = [d for d, _ in sorted(rrf_scores.items(), key=lambda x: -x[1])[:6]]
            cand_map = {d["doc_id"]: d for d in docs}
            reranked = _cross_encoder_rerank(q["query"], [cand_map[cid] for cid in top_cand_ids])
            if reranked[0] in rel:
                r1_rerank += 1
            if any(did in rel for did in reranked[:3]):
                r3_rerank += 1

    n = len(qa["queries"])
    result = {
        "decision_matrix": decision,
        "table_chunk_count": len(table_chunks),
        "all_table_headers_preserved": all_headers_ok,
        "semantic_chunk_count": len(sem_chunks),
        "parent_child_chunk_count": len(pc_chunks),
        "mrl_shapes": {"full": list(full_mat.shape), "sliced_32": list(mrl_32.shape)},
        "hnsw_recall_at_3": round(hnsw_recall_at_3, 4),
        "hnsw_top3_docs": [docs[idx]["doc_id"] for idx in hnsw_top_ids],
        "recall_at_1_bm25": round(r1_bm25 / n, 4),
        "recall_at_1_rerank": round(r1_rerank / n, 4),
        "recall_at_3_rerank": round(r3_rerank / n, 4),
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch03_hybrid_hnsw.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch03_expert", run_expert())
