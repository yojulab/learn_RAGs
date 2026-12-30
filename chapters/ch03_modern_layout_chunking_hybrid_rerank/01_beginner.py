"""Beginner: Minimal Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from shared.env_config import print_report, seed_everything


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return sorted(((d, round(s, 6)) for d, s in scores.items()), key=lambda x: (-x[1], x[0]))


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    bm25_rank = ["d3", "d1", "d4", "d2"]
    dense_rank = ["d2", "d1", "d3", "d5"]
    fused = rrf_fuse([bm25_rank, dense_rank], k=60)
    return {
        "chapter": "ch03_beginner",
        "bm25_rank": bm25_rank,
        "dense_rank": dense_rank,
        "rrf_fused": fused,
        "top1_doc": fused[0][0],
    }


if __name__ == "__main__":
    print_report("Ch03 Beginner - RRF Hybrid Fusion", run_beginner())
