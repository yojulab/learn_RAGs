"""Beginner: Min-Max Normalized Weighted Sum and Precision@k."""

from __future__ import annotations

from typing import Any

from shared.env_config import print_report, seed_everything


def min_max_normalize(scores: dict[str, float]) -> dict[str, float]:
    vals = list(scores.values())
    if not vals:
        return {}
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return {k: 0.0 for k in scores}
    return {k: (v - lo) / (hi - lo) for k, v in scores.items()}


def weighted_fusion(sparse: dict[str, float], dense: dict[str, float], alpha: float = 0.5) -> list[tuple[str, float]]:
    ns = min_max_normalize(sparse)
    nd = min_max_normalize(dense)
    keys = set(ns) | set(nd)
    combined = [(k, round(alpha * ns.get(k, 0.0) + (1.0 - alpha) * nd.get(k, 0.0), 4)) for k in keys]
    combined.sort(key=lambda x: (-x[1], x[0]))
    return combined


def precision_at_k(ranked_ids: list[str], relevant: set[str], k: int = 3) -> float:
    top = ranked_ids[:k]
    return sum(1 for d in top if d in relevant) / max(k, 1)


def run_beginner() -> dict[str, Any]:
    seed_everything(42)
    sparse = {"d1": 8.4, "d2": 1.2, "d3": 5.0, "d4": 0.4}
    dense = {"d1": 0.62, "d2": 0.88, "d3": 0.81, "d4": 0.35}
    fused = weighted_fusion(sparse, dense, alpha=0.5)
    relevant = {"d1", "d3"}
    p_at_2 = precision_at_k([d for d, _ in fused], relevant, k=2)
    return {
        "chapter": "ch02_beginner",
        "fused_ranking": fused,
        "precision_at_2": round(p_at_2, 4),
    }


if __name__ == "__main__":
    print_report("Ch02 Beginner - Weighted Sum & Precision@k", run_beginner())
