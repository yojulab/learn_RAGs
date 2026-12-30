"""Beginner demo: Multi-Query expansion & [doc_id] citation verification."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything


def generate_multi_queries(query: str) -> list[str]:
    return [
        query,
        f"{query} 개념 및 원리",
        f"{query} 실무 적용 사례",
    ]


def verify_citations(answer: str, valid_doc_ids: set[str]) -> dict[str, Any]:
    cited = re.findall(r"\[([a-zA-Z0-9_]+)\]", answer)
    hallucinated = [c for c in cited if c not in valid_doc_ids]
    return {
        "cited_ids": cited,
        "hallucinated_ids": hallucinated,
        "is_valid": len(hallucinated) == 0,
    }


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    mq = generate_multi_queries("RAG 하이브리드 검색")
    check = verify_citations("RRF 결합을 권장합니다 [d3]. 추가 정보는 [doc_999] 참조.", {"d1", "d2", "d3"})
    return {
        "multi_queries": mq,
        "citation_check": check,
    }


if __name__ == "__main__":
    print_report("ch04_beginner", run_beginner())
