"""Beginner demo: Reciprocal Rank Fusion (RRF) of BM25 and Dense rankings."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_knowledge_docs


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(((d, round(s, 5)) for d, s in scores.items()), key=lambda x: (-x[1], x[0]))


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    docs = [d["doc_id"] for d in load_knowledge_docs() if not d["is_poisoned"]][:5]
    bm25_rank = ["d1", "d3", "d2", "d4", "d5"]
    dense_rank = ["d3", "d5", "d1", "d4", "d2"]
    fused = rrf_fuse([bm25_rank, dense_rank], k=60)
    return {
        "candidate_docs": docs,
        "rrf_fused": fused,
        "top1_doc": fused[0][0],
    }


if __name__ == "__main__":
    print_report("ch03_beginner", run_beginner())
