"""Tests for Ch02: Weighted Sum, Synonym Expansion, IR Metrics, ACL."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_ch02_beginner():
    mod = _load("rag_ch02_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert res["precision_at_2"] >= 0.5
    assert len(res["fused_ranking"]) == 4


def test_ch02_expert():
    mod = _load("rag_ch02_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["acl_leak_detected"] is False
    assert "doc_sec_1" not in res["acl_filtered_ranked_ids"]
    metrics = res["metrics"]
    assert 0.0 <= metrics["mrr"] <= 1.0
    assert 0.0 <= metrics["ndcg@3"] <= 1.0
    assert metrics["ndcg@3"] > 0.7
