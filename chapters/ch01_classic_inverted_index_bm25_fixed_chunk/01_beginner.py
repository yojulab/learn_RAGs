"""Beginner demo: Inverted index, Boolean search, and fixed-length chunking."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_enterprise_manuals, load_knowledge_docs


def build_inverted_index(docs: dict[str, str]) -> dict[str, set[str]]:
    idx: dict[str, set[str]] = defaultdict(set)
    for doc_id, text in docs.items():
        for token in text.lower().split():
            idx[token].add(doc_id)
    return dict(idx)


def fixed_chunk(text: str, size: int = 80) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    rows = [r for r in load_knowledge_docs() if not r["is_poisoned"]][:5]
    docs = {r["doc_id"]: r["text"] for r in rows}
    idx = build_inverted_index(docs)
    and_bm25_search = sorted(idx.get("bm25", set()) & idx.get("rrf", set()))
    not_rag_vector = sorted(idx.get("bm25", set()) - idx.get("dense", set()))

    manual = load_enterprise_manuals()
    chunks = fixed_chunk(manual, size=120)
    return {
        "doc_count": len(docs),
        "and_query_bm25_rrf": and_bm25_search,
        "not_query_bm25_minus_dense": not_rag_vector,
        "fixed_chunk_count": len(chunks),
    }


if __name__ == "__main__":
    print_report("ch01_beginner", run_beginner())
