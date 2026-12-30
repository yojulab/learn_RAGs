"""Expert: Layout/Parent-Child Chunking, Matryoshka Pre-Filter Index, RRF & Cross-Encoder Rerank."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from shared.env_config import print_report, seed_everything


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    parent_id: str
    text: str
    metadata: dict[str, str]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9가-힣%]+", text.lower())


def layout_aware_parent_child_chunk(doc_id: str, md_text: str, category: str) -> list[Chunk]:
    lines = [ln.strip() for ln in md_text.splitlines() if ln.strip()]
    chunks: list[Chunk] = []
    table_header: list[str] = []
    idx = 0
    for ln in lines:
        if ln.startswith("|") and "---" not in ln:
            if not table_header:
                table_header = [ln]
                continue
            row_text = f"{table_header[0]}\n{ln}"
            chunks.append(Chunk(f"{doc_id}_c{idx}", doc_id, row_text, {"category": category, "type": "table_row"}))
            idx += 1
        elif ln.startswith("|") and "---" in ln:
            continue
        else:
            table_header = []
            # Semantic sentence boundary split
            for sent in re.split(r"(?<=[.!?])\s+", ln):
                if sent:
                    chunks.append(Chunk(f"{doc_id}_c{idx}", doc_id, sent, {"category": category, "type": "text"}))
                    idx += 1
    return chunks


def hash_embed(text: str, dim: int = 64) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in tokenize(text):
        h = hash(tok) % dim
        vec[h] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 1e-12 else vec


class MatryoshkaVectorIndex:
    """Supports dimension slicing (shortlist_dim -> full_dim) + metadata pre-filtering."""

    def __init__(self, chunks: list[Chunk], full_dim: int = 64, shortlist_dim: int = 16) -> None:
        self.chunks = chunks
        self.full_dim = full_dim
        self.shortlist_dim = shortlist_dim
        # Deterministic projection via seeded random orthogonal-ish matrix
        rng = np.random.default_rng(42)
        self.vocab_proj: dict[str, np.ndarray] = {}
        self.rng = rng
        self.vectors = np.stack([self.encode(c.text) for c in chunks], axis=0)

    def encode(self, text: str) -> np.ndarray:
        vec = np.zeros(self.full_dim, dtype=np.float32)
        for tok in tokenize(text):
            if tok not in self.vocab_proj:
                v = self.rng.normal(size=(self.full_dim,)).astype(np.float32)
                self.vocab_proj[tok] = v / (np.linalg.norm(v) + 1e-12)
            vec += self.vocab_proj[tok]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 1e-12 else vec

    def search(self, query: str, top_k: int = 4, filter_category: str | None = None) -> list[str]:
        q_full = self.encode(query)
        q_short = q_full[: self.shortlist_dim]
        q_short = q_short / (np.linalg.norm(q_short) + 1e-12)

        allowed = [
            i for i, c in enumerate(self.chunks)
            if filter_category is None or c.metadata.get("category") == filter_category
        ]
        if not allowed:
            return []
        short_mat = self.vectors[allowed, : self.shortlist_dim]
        short_mat = short_mat / (np.linalg.norm(short_mat, axis=1, keepdims=True) + 1e-12)
        short_scores = short_mat @ q_short
        shortlist_local = np.argsort(-short_scores)[: max(top_k * 2, 4)]
        shortlist_idx = [allowed[i] for i in shortlist_local]

        full_scores = self.vectors[shortlist_idx] @ q_full
        final_order = np.argsort(-full_scores)[:top_k]
        return [self.chunks[shortlist_idx[i]].chunk_id for i in final_order]


def bm25_rank(chunks: list[Chunk], query: str, top_k: int = 4) -> list[str]:
    docs_tok = [tokenize(c.text) for c in chunks]
    tfs = [Counter(t) for t in docs_tok]
    df = Counter(term for tf in tfs for term in tf)
    n = len(chunks)
    avgdl = sum(len(t) for t in docs_tok) / max(n, 1)
    q_terms = tokenize(query)
    scored: list[tuple[str, float]] = []
    for c, toks, tf in zip(chunks, docs_tok, tfs):
        s = 0.0
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log((n - df[qt] + 0.5) / (df[qt] + 0.5) + 1.0)
            s += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * len(toks) / max(avgdl, 1e-9)))
        scored.append((c.chunk_id, s))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [cid for cid, _ in scored[:top_k]]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] += 1.0 / (k + rank)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))]


def cross_encoder_rerank(query: str, candidate_ids: list[str], chunk_map: dict[str, Chunk], top_k: int = 3) -> list[tuple[str, float]]:
    q_set = set(tokenize(query))
    results: list[tuple[str, float]] = []
    for cid in candidate_ids:
        text = chunk_map[cid].text
        d_set = set(tokenize(text))
        overlap = len(q_set & d_set) / max(len(q_set), 1)
        exact_phrase = 0.25 if query.lower() in text.lower() else 0.0
        header_bonus = 0.15 if chunk_map[cid].metadata.get("type") == "table_row" and "수수료율" in text else 0.0
        score = round(overlap + exact_phrase + header_bonus, 4)
        results.append((cid, score))
    results.sort(key=lambda x: (-x[1], x[0]))
    return results[:top_k]


def recall_at_k(ranked: list[str], relevant: set[str], k: int = 3) -> float:
    return round(len(set(ranked[:k]) & relevant) / max(len(relevant), 1), 4)


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    billing_md = (
        "| 구독 유형 | 환불 기간 | 수수료율 |\n"
        "| --- | --- | --- |\n"
        "| 정기 구독 | 14일 이내 | 10% |\n"
        "| 장기 약정 | 30일 이내 | 20% |\n"
        "디지털 콘텐츠 열람 후에는 환불이 불가합니다."
    )
    rag_md = "Hybrid RAG combines sparse BM25 lexical search with dense embeddings and RRF fusion. Cross-encoder reranking boosts top-k precision."
    sec_md = "Enterprise RBAC policy isolates tenant vectors using pre-filtering before similarity search."

    chunks = (
        layout_aware_parent_child_chunk("billing", billing_md, "policy")
        + layout_aware_parent_child_chunk("rag", rag_md, "tech")
        + layout_aware_parent_child_chunk("sec", sec_md, "security")
    )
    chunk_map = {c.chunk_id: c for c in chunks}
    table_chunks = [c for c in chunks if c.metadata["type"] == "table_row"]
    all_headers_preserved = all("수수료율" in c.text for c in table_chunks)

    vindex = MatryoshkaVectorIndex(chunks, full_dim=64, shortlist_dim=16)
    query = "정기 구독 환불 수수료율 14일"
    relevant = {"billing_c0"}

    bm25_top = bm25_rank(chunks, query, top_k=4)
    dense_prefilter_top = vindex.search(query, top_k=4, filter_category="policy")
    fused = rrf_fuse([bm25_top, dense_prefilter_top], k=60)
    reranked = cross_encoder_rerank(query, fused, chunk_map, top_k=3)
    reranked_ids = [cid for cid, _ in reranked]

    return {
        "chapter": "ch03_expert",
        "total_chunks": len(chunks),
        "all_table_headers_preserved": all_headers_preserved,
        "bm25_top4": bm25_top,
        "dense_prefilter_top4": dense_prefilter_top,
        "rrf_fused_top4": fused[:4],
        "reranked_top3": reranked,
        "recall_at_1_bm25": recall_at_k(bm25_top, relevant, k=1),
        "recall_at_1_rerank": recall_at_k(reranked_ids, relevant, k=1),
        "recall_at_3_rerank": recall_at_k(reranked_ids, relevant, k=3),
    }


if __name__ == "__main__":
    print_report("Ch03 Expert - Layout Chunk, Matryoshka, RRF & Rerank", run_expert())
