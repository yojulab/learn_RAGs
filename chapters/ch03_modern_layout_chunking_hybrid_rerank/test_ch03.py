"""Tests for Ch03: Decision Matrix, Layout Chunking, MRL, HNSW, RRF & Reranking."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ch03_beginner():
    mod = _load("rag_ch03_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["top1_doc"] == "d3"
    assert len(res["rrf_fused"]) == 5


def test_ch03_expert():
    mod = _load("rag_ch03_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["decision_matrix"]["recommended"] == "rag"
    assert res["all_table_headers_preserved"] is True
    assert res["table_chunk_count"] >= 4
    assert res["hnsw_recall_at_3"] >= 0.66
    assert res["recall_at_3_rerank"] == 1.0
    assert res["recall_at_1_rerank"] >= res["recall_at_1_bm25"]
    assert (REPO_ROOT / "data/outputs/ch03_hybrid_hnsw.json").is_file()
