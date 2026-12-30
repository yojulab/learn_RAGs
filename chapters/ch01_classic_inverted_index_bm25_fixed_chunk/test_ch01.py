"""Tests for Ch01: Inverted Index, BM25, Fixed Chunking, Exact k-NN."""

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


def test_ch01_beginner():
    mod = _load("rag_ch01_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["and_query_bm25_rrf"] == ["d3"]
    assert "d1" in res["not_query_bm25_minus_dense"]
    assert "d3" not in res["not_query_bm25_minus_dense"]
    assert res["fixed_chunk_count"] >= 2


def test_ch01_expert():
    mod = _load("rag_ch01_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["corpus_size"] == 12
    assert res["bm25_top3"][0][0] == "d1"
    assert "d1" in res["boolean_bm25_not_dense"]
    assert "d5" in res["boolean_bm25_not_dense"]
    assert "d3" not in res["boolean_bm25_not_dense"]
    assert res["fixed_chunk_table_analysis"]["table_split_detected"] is True
    assert res["exact_knn_top1_is_target"] is True
    assert (REPO_ROOT / "data/outputs/ch01_bm25_report.json").is_file()
