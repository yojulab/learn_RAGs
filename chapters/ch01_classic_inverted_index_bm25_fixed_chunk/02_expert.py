"""Expert: Okapi BM25, Boolean Engine, Fixed Chunk Table-Split Demo, and Exact k-NN."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from shared.env_config import measure_latency, print_report, seed_everything

MARKDOWN_CLAUSE_DOC = (
    "# 제3조 환불 규정\n"
    "| 구분 | 기간 | 수수료율 |\n"
    "| --- | --- | --- |\n"
    "| 일반 결제 | 7일 이내 | 0% |\n"
    "| 정기 구독 | 14일 이내 | 10% |\n"
    "| 장기 약정 | 30일 이내 | 20% |\n"
    "단, 디지털 콘텐츠 열람 시 환불이 제한됩니다."
)


class BM25Config(BaseModel):
    k1: float = Field(default=1.5, ge=0.0, le=3.0)
    b: float = Field(default=0.75, ge=0.0, le=1.0)


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9가-힣%]+", text.lower())


class ClassicSearchEngine:
    def __init__(self, docs: list[Document], config: BM25Config | None = None) -> None:
        self.docs = docs
        self.cfg = config or BM25Config()
        self.doc_tokens: dict[str, list[str]] = {d.doc_id: tokenize(d.text) for d in docs}
        self.term_freqs: dict[str, Counter[str]] = {k: Counter(v) for k, v in self.doc_tokens.items()}
        self.inverted: dict[str, set[str]] = defaultdict(set)
        self.df: Counter[str] = Counter()
        for doc_id, tf in self.term_freqs.items():
            for term in tf:
                self.inverted[term].add(doc_id)
                self.df[term] += 1
        self.num_docs = max(len(docs), 1)
        self.avgdl = sum(len(v) for v in self.doc_tokens.values()) / self.num_docs

    def boolean_search(self, must: list[str], should: list[str] | None = None, must_not: list[str] | None = None) -> list[str]:
        if must:
            res = set.intersection(*(self.inverted.get(t.lower(), set()) for t in must))
        elif should:
            res = set.union(*(self.inverted.get(t.lower(), set()) for t in should))
        else:
            res = {d.doc_id for d in self.docs}
        if should and must:
            res = res.intersection(set.union(*(self.inverted.get(t.lower(), set()) for t in should)))
        for neg in must_not or []:
            res -= self.inverted.get(neg.lower(), set())
        return sorted(res)

    def bm25_search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        q_terms = tokenize(query)
        scores: list[tuple[str, float]] = []
        for doc in self.docs:
            tf_map = self.term_freqs[doc.doc_id]
            dl = len(self.doc_tokens[doc.doc_id])
            score = 0.0
            for term in q_terms:
                f = tf_map.get(term, 0)
                if f == 0:
                    continue
                df = self.df.get(term, 0)
                idf = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = f + self.cfg.k1 * (1.0 - self.cfg.b + self.cfg.b * (dl / max(self.avgdl, 1e-9)))
                score += idf * ((f * (self.cfg.k1 + 1.0)) / denom)
            scores.append((doc.doc_id, round(score, 4)))
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


def analyze_fixed_chunk_table_splits(text: str, chunk_size: int = 45) -> dict[str, Any]:
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]
    broken_table_rows = sum(1 for c in chunks if "|" in c and c.count("|") < 4)
    header_present = [("| 구분 |" in c) for c in chunks]
    data_without_header = sum(1 for i, c in enumerate(chunks) if "수수료율" not in c and "%" in c and not header_present[i])
    return {
        "chunk_size": chunk_size,
        "chunk_count": len(chunks),
        "broken_table_chunks": broken_table_rows,
        "data_rows_missing_header": data_without_header,
        "table_split_detected": data_without_header > 0,
    }


def exact_knn_bruteforce(query_vec: np.ndarray, matrix: np.ndarray, doc_ids: list[str], top_k: int = 3) -> list[tuple[str, float]]:
    q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-12)
    m_norm = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
    sims = m_norm @ q_norm
    order = np.argsort(-sims)[:top_k]
    return [(doc_ids[i], round(float(sims[i]), 4)) for i in order]


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    docs = [
        Document("d1", "Okapi BM25 scores term frequency saturation and document length normalization."),
        Document("d2", "Inverted index enables fast boolean AND OR NOT lexical retrieval."),
        Document("d3", "Fixed chunking breaks markdown table headers from numeric rows."),
        Document("d4", "Exact k-NN performs brute force cosine scan over every dense vector."),
        Document("d5", "BM25 BM25 sparse search baseline for hybrid RAG ranking."),
    ]
    engine = ClassicSearchEngine(docs, BM25Config(k1=1.5, b=0.75))
    timings: dict[str, float] = {}

    with measure_latency("bm25_ms", timings):
        bm25_top = engine.bm25_search("BM25 length normalization", top_k=3)

    bool_res = engine.boolean_search(must=["bm25"], must_not=["inverted"])
    split_report = analyze_fixed_chunk_table_splits(MARKDOWN_CLAUSE_DOC, chunk_size=45)

    rng = np.random.default_rng(42)
    corpus_vecs = rng.normal(size=(500, 64)).astype(np.float32)
    doc_ids = [f"vec_{i:03d}" for i in range(500)]
    q_vec = corpus_vecs[7] + rng.normal(scale=0.05, size=(64,)).astype(np.float32)
    with measure_latency("exact_knn_ms", timings):
        knn_top = exact_knn_bruteforce(q_vec, corpus_vecs, doc_ids, top_k=3)

    return {
        "chapter": "ch01_expert",
        "bm25_top3": bm25_top,
        "boolean_bm25_not_inverted": bool_res,
        "fixed_chunk_table_analysis": split_report,
        "exact_knn_top3": knn_top,
        "exact_knn_top1_is_target": knn_top[0][0] == "vec_007",
        "timings_ms": timings,
    }


if __name__ == "__main__":
    print_report("Ch01 Expert - BM25, Table Split & Exact k-NN", run_expert())
