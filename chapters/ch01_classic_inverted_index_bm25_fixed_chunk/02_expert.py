"""Expert demo: Okapi BM25, Boolean search, fixed-chunk table split & Exact k-NN."""

from __future__ import annotations

import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_enterprise_manuals, load_knowledge_docs, save_output_json


def tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^0-9a-zA-Z가-힣-]+", text.lower()) if t]


class OkapiBM25:
    """From-scratch Okapi BM25 scorer."""

    def __init__(self, docs: dict[str, str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self.doc_tokens = {did: tokenize(txt) for did, txt in docs.items()}
        self.doc_tf = {did: Counter(toks) for did, toks in self.doc_tokens.items()}
        self.doc_len = {did: len(toks) for did, toks in self.doc_tokens.items()}
        self.avgdl = sum(self.doc_len.values()) / max(len(docs), 1)
        self.df: Counter[str] = Counter()
        for tf in self.doc_tf.values():
            for term in tf:
                self.df[term] += 1
        self.n_docs = len(docs)

    def idf(self, term: str) -> float:
        n_q = self.df.get(term, 0)
        return math.log(((self.n_docs - n_q + 0.5) / (n_q + 0.5)) + 1.0)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        q_toks = tokenize(query)
        scores: list[tuple[str, float]] = []
        for did, tf in self.doc_tf.items():
            dl = self.doc_len[did]
            score = 0.0
            for t in q_toks:
                f = tf.get(t, 0)
                if f == 0:
                    continue
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-9))
                score += self.idf(t) * (f * (self.k1 + 1.0)) / denom
            scores.append((did, round(score, 4)))
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]


def analyze_fixed_chunk_table_split(manual_md: str, chunk_size: int = 160) -> dict[str, Any]:
    """Show how fixed-length chunking splits markdown table headers from data rows."""
    chunks = [manual_md[i : i + chunk_size] for i in range(0, len(manual_md), chunk_size)]
    header_chunks = [i for i, c in enumerate(chunks) if "| 모델명 |" in c]
    data_only_chunks = [
        i for i, c in enumerate(chunks) if ("| bge-m3 |" in c or "| colqwen2-mv |" in c) and "| 모델명 |" not in c
    ]
    return {
        "chunk_size": chunk_size,
        "total_chunks": len(chunks),
        "header_chunks": header_chunks,
        "orphaned_data_chunks": data_only_chunks,
        "table_split_detected": len(data_only_chunks) > 0,
    }


def exact_knn_demo(seed: int = 42, n_items: int = 128, dim: int = 32) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n_items, dim))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    target_idx = 17
    query = matrix[target_idx] + rng.normal(scale=0.05, size=dim)
    query /= np.linalg.norm(query)
    sims = matrix @ query
    top1 = int(np.argmax(sims))
    return {
        "n_items": n_items,
        "dim": dim,
        "target_idx": target_idx,
        "top1_idx": top1,
        "top1_sim": round(float(sims[top1]), 4),
        "exact_knn_top1_is_target": top1 == target_idx,
    }


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    raw_docs = [r for r in load_knowledge_docs() if not r["is_poisoned"]]
    docs = {r["doc_id"]: r["text"] for r in raw_docs}
    manual_md = load_enterprise_manuals()

    with measure_latency("ch01_bm25") as timer:
        inv: dict[str, set[str]] = defaultdict(set)
        for did, txt in docs.items():
            for t in tokenize(txt):
                inv[t].add(did)

        bm25 = OkapiBM25(docs)
        top3 = bm25.search("bm25 okapi 용어 빈도 포화 길이 정규화", top_k=3)
        bool_res = sorted(inv.get("bm25", set()) - inv.get("dense", set()))
        table_analysis = analyze_fixed_chunk_table_split(manual_md, chunk_size=160)
        knn_res = exact_knn_demo()

    result = {
        "corpus_size": len(docs),
        "bm25_top3": top3,
        "boolean_bm25_not_dense": bool_res,
        "fixed_chunk_table_analysis": table_analysis,
        "exact_knn": knn_res,
        "exact_knn_top1_is_target": knn_res["exact_knn_top1_is_target"],
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch01_bm25_report.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch01_expert", run_expert())
