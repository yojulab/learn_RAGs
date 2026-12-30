"""Expert: Stopword/Synonym Expansion, IR Metrics (P/R/MRR/NDCG), Batch Re-index & ACL."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from shared.env_config import print_report, seed_everything

STOPWORDS = {"the", "a", "an", "is", "are", "of", "for", "to", "in", "and"}
SYNONYMS = {
    "rag": ["retrieval", "augmented"],
    "llm": ["language", "model"],
    "auth": ["acl", "rbac", "permission"],
}


@dataclass(frozen=True)
class IndexedDoc:
    doc_id: str
    directory: str
    text: str


def expand_query(query: str) -> list[str]:
    tokens = [t for t in re.findall(r"[a-z0-9_]+", query.lower()) if t not in STOPWORDS]
    expanded = list(tokens)
    for t in tokens:
        expanded.extend(SYNONYMS.get(t, []))
    return sorted(set(expanded))


def min_max(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    lo, hi = min(scores.values()), max(scores.values())
    if hi - lo < 1e-12:
        return {k: 0.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def evaluate_ir(ranked: list[str], relevance: dict[str, float], k: int = 3) -> dict[str, float]:
    top_k = ranked[:k]
    rel_set = {d for d, grade in relevance.items() if grade > 0}
    hits = sum(1 for d in top_k if d in rel_set)
    p_at_k = hits / max(k, 1)
    r_at_k = hits / max(len(rel_set), 1)
    mrr = 0.0
    for idx, doc_id in enumerate(ranked, start=1):
        if doc_id in rel_set:
            mrr = 1.0 / idx
            break
    dcg = sum((2.0 ** relevance.get(d, 0.0) - 1.0) / math.log2(i + 2.0) for i, d in enumerate(top_k))
    ideal_grades = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2.0 ** g - 1.0) / math.log2(i + 2.0) for i, g in enumerate(ideal_grades))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {
        f"precision@{k}": round(p_at_k, 4),
        f"recall@{k}": round(r_at_k, 4),
        "mrr": round(mrr, 4),
        f"ndcg@{k}": round(ndcg, 4),
    }


def batch_reindex_with_acl(docs: list[IndexedDoc], allowed_dirs: set[str]) -> tuple[dict[str, set[str]], int, int]:
    full_index: dict[str, set[str]] = {}
    blocked = 0
    for doc in docs:
        if doc.directory not in allowed_dirs:
            blocked += 1
        tokens = set(re.findall(r"[a-z0-9_]+", doc.text.lower())) - STOPWORDS
        full_index[doc.doc_id] = tokens
    return full_index, len(docs), blocked


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    docs = [
        IndexedDoc("doc_pub_1", "/public/rag", "Retrieval augmented generation with dense vectors"),
        IndexedDoc("doc_pub_2", "/public/ir", "Lexical BM25 scoring and inverted index"),
        IndexedDoc("doc_pub_3", "/public/rag", "Language model grounding and citation checks"),
        IndexedDoc("doc_sec_1", "/secret/hr", "Executive compensation ACL permission policy"),
    ]
    allowed_dirs = {"/public/rag", "/public/ir"}
    full_index, reindexed_count, blocked_preview = batch_reindex_with_acl(docs, allowed_dirs)

    q_terms = expand_query("What is the RAG auth policy?")
    sparse_scores = {
        doc.doc_id: float(len(full_index[doc.doc_id].intersection(q_terms)))
        for doc in docs
    }
    dense_scores = {"doc_pub_1": 0.91, "doc_pub_2": 0.42, "doc_pub_3": 0.76, "doc_sec_1": 0.85}

    ns, nd = min_max(sparse_scores), min_max(dense_scores)
    alpha = 0.4
    raw_fused = sorted(
        ((d.doc_id, round(alpha * ns[d.doc_id] + (1 - alpha) * nd[d.doc_id], 4)) for d in docs),
        key=lambda x: (-x[1], x[0]),
    )
    # Apply directory ACL filter
    dir_map = {d.doc_id: d.directory for d in docs}
    acl_ranked = [doc_id for doc_id, _ in raw_fused if dir_map[doc_id] in allowed_dirs]

    relevance = {"doc_pub_1": 2.0, "doc_pub_3": 1.0}
    metrics = evaluate_ir(acl_ranked, relevance, k=3)
    return {
        "chapter": "ch02_expert",
        "expanded_terms": q_terms,
        "reindexed_docs": reindexed_count,
        "restricted_docs_detected": blocked_preview,
        "raw_ranked_ids": [d for d, _ in raw_fused],
        "acl_filtered_ranked_ids": acl_ranked,
        "acl_leak_detected": any(dir_map[d] not in allowed_dirs for d in acl_ranked),
        "metrics": metrics,
    }


if __name__ == "__main__":
    print_report("Ch02 Expert - Fusion, IR Metrics & ACL", run_expert())
