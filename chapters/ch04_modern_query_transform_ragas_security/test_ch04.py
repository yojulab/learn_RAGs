"""Tests for Ch04: Query Transform, Citations, RAG Triad, Incremental Index & Security."""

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


def test_ch04_beginner():
    mod = _load("rag_ch04_beg", "01_beginner.py")
    res = mod.run_beginner()
    assert len(res["multi_queries"]) == 3
    assert res["citation_check"]["is_valid"] is False
    assert res["citation_check"]["hallucinated_ids"] == ["doc_999"]


def test_ch04_expert():
    mod = _load("rag_ch04_exp", "02_expert.py")
    res = mod.run_expert()
    assert res["corpus_total"] == 14
    assert res["rbac_admin_doc_blocked"] is True
    assert res["injections_sanitized"] >= 2
    assert res["citation_report"]["valid"] is True
    assert res["sync_first_run"]["updated"] == 3
    assert res["sync_second_run"]["skipped"] == 3
    assert res["semantic_cache_hit_before"] is False
    assert res["semantic_cache_hit_after"] is True
    assert res["rag_triad"]["context_precision"] == 1.0
    assert (REPO_ROOT / "data/outputs/ch04_rag_eval.json").is_file()
