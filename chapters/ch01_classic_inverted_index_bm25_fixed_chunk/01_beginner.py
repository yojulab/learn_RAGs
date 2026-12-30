"""Beginner: Minimal Inverted Index, Boolean Query, and Fixed-Length Chunking."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from shared.env_config import print_report, seed_everything

SAMPLE_DOCS = {
    "d1": "RAG pipeline uses inverted index and BM25 lexical scoring.",
    "d2": "Vector search uses dense embeddings and cosine similarity.",
    "d3": "Hybrid RAG combines BM25 sparse search with dense vector search.",
    "d4": "Security policy requires RBAC filtering before LLM generation.",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def build_inverted_index(docs: dict[str, str]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for doc_id, text in docs.items():
        for token in tokenize(text):
            index[token].add(doc_id)
    return dict(index)


def boolean_query(index: dict[str, set[str]], must: list[str], exclude: list[str] | None = None) -> list[str]:
    sets = [index.get(t.lower(), set()) for t in must]
    result = set.intersection(*sets) if sets else set()
    for term in exclude or []:
        result -= index.get(term.lower(), set())
    return sorted(result)


def fixed_chunk(text: str, size: int = 32) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    index = build_inverted_index(SAMPLE_DOCS)
    and_hits = boolean_query(index, must=["bm25", "search"])
    not_hits = boolean_query(index, must=["rag"], exclude=["vector"])
    chunks = fixed_chunk(SAMPLE_DOCS["d3"], size=28)
    return {
        "chapter": "ch01_beginner",
        "vocab_size": len(index),
        "and_query_bm25_search": and_hits,
        "not_query_rag_minus_vector": not_hits,
        "fixed_chunk_count": len(chunks),
        "chunks": chunks,
    }


if __name__ == "__main__":
    print_report("Ch01 Beginner - Inverted Index & Fixed Chunking", run_beginner())
