"""Beginner demo: Min-Max linear fusion & Precision@k."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import print_report, seed_everything
from shared.lecture_data import load_golden_qa


def min_max_norm(scores: dict[str, float]) -> dict[str, float]:
    vals = list(scores.values())
    lo, hi = min(vals), max(vals)
    span = max(hi - lo, 1e-9)
    return {k: (v - lo) / span for k, v in scores.items()}


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    qa = load_golden_qa()
    sparse = {"d1": 4.2, "d2": 1.1, "d3": 2.9, "d5": 0.4}
    dense = {"d1": 0.72, "d2": 0.30, "d3": 0.88, "d5": 0.55}
    ns, nd = min_max_norm(sparse), min_max_norm(dense)
    fused = sorted(
        [(did, round(0.4 * ns[did] + 0.6 * nd[did], 4)) for did in sparse],
        key=lambda x: -x[1],
    )
    rel = {"d1", "d3"}
    top2 = [did for did, _ in fused[:2]]
    p_at_2 = sum(1 for d in top2 if d in rel) / 2.0
    return {
        "golden_queries": len(qa["queries"]),
        "fused_ranking": fused,
        "precision_at_2": p_at_2,
    }


if __name__ == "__main__":
    print_report("ch02_beginner", run_beginner())
