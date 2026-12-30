"""Beginner: Multi-Query Transformation and Citation Hallucination Checker."""

from __future__ import annotations

import re
from typing import Any

from shared.env_config import print_report, seed_everything


def generate_multi_queries(query: str) -> list[str]:
    clean = query.strip()
    return [
        clean,
        f"Overview and definition of {clean}",
        f"Best practices and risks regarding {clean}",
    ]


def verify_citations(answer: str, valid_doc_ids: set[str]) -> dict[str, Any]:
    cited = re.findall(r"\[([a-zA-Z0-9_-]+)\]", answer)
    hallucinated = [c for c in cited if c not in valid_doc_ids]
    return {
        "cited_ids": cited,
        "hallucinated_ids": hallucinated,
        "is_valid": len(hallucinated) == 0,
    }


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    queries = generate_multi_queries("RAG citation grounding")
    answer = "Grounded answers cite sources [doc_1] and avoid fabricated refs [doc_999]."
    check = verify_citations(answer, {"doc_1", "doc_2"})
    return {
        "chapter": "ch04_beginner",
        "multi_queries": queries,
        "citation_check": check,
    }


if __name__ == "__main__":
    print_report("Ch04 Beginner - Multi-Query & Citation Check", run_beginner())
