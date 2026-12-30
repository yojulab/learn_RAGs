"""Expert demo: Golden QA weighted fusion, synonym expansion, IR metrics, ACL & manual/FAQ dedup consistency."""

from __future__ import annotations

import math
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_golden_qa, load_knowledge_docs, save_output_json


def tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"[^0-9a-zA-Z가-힣-]+", text.lower()) if t]


def expand_synonyms(query: str, synonym_map: dict[str, list[str]]) -> list[str]:
    toks = tokenize(query)
    expanded = list(toks)
    for t in toks:
        for syn in synonym_map.get(t, []):
            if syn not in expanded:
                expanded.append(syn)
    return expanded


def precision_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    return sum(1 for d in ranked[:k] if d in rel) / max(k, 1)


def recall_at_k(ranked: list[str], rel: set[str], k: int) -> float:
    if not rel:
        return 0.0
    return sum(1 for d in ranked[:k] if d in rel) / len(rel)


def mrr_score(ranked: list[str], rel: set[str]) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in rel:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], graded: dict[str, int], k: int) -> float:
    dcg = sum(graded.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(graded.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / max(idcg, 1e-9)


def deduplicate_and_check_consistency(docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Deduplicate manual vs FAQ docs by canonical_key and flag conflicting numeric claims (e.g. 7일 vs 14일)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in docs:
        grouped[d.get("canonical_key", d["doc_id"])].append(d)

    kept_docs: list[str] = []
    deduped_ids: list[str] = []
    conflicts: list[dict[str, Any]] = []

    for ckey, items in grouped.items():
        items_sorted = sorted(items, key=lambda x: (x["category"] == "manual", float(x["version"])), reverse=True)
        ssot = items_sorted[0]
        kept_docs.append(ssot["doc_id"])
        for other in items_sorted[1:]:
            deduped_ids.append(other["doc_id"])
            ssot_days = set(re.findall(r"\d+일", ssot["text"]))
            other_days = set(re.findall(r"\d+일", other["text"]))
            if ssot_days and other_days and ssot_days != other_days:
                conflicts.append(
                    {
                        "canonical_key": ckey,
                        "ssot_doc": ssot["doc_id"],
                        "ssot_claim": sorted(ssot_days),
                        "conflict_doc": other["doc_id"],
                        "conflict_claim": sorted(other_days),
                    }
                )
    return {
        "input_docs": len(docs),
        "kept_ssot_docs": len(kept_docs),
        "deduped_ids": sorted(deduped_ids),
        "consistency_conflicts": conflicts,
        "conflict_detected": len(conflicts) > 0,
    }


def _weighted_rank(query: str, docs: list[dict[str, Any]], syn_map: dict[str, list[str]]) -> list[str]:
    q_exp = set(expand_synonyms(query, syn_map))
    q_raw = set(tokenize(query))
    scored: list[tuple[str, float]] = []
    for d in docs:
        d_toks = set(tokenize(d["title"] + " " + d["text"]))
        raw_hits = len(q_raw & d_toks) / max(len(q_raw), 1)
        exp_hits = len(q_exp & d_toks) / max(len(q_exp), 1)
        score = 0.65 * raw_hits + 0.35 * exp_hits
        scored.append((d["doc_id"], score))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return [did for did, _ in scored]


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    docs = [d for d in load_knowledge_docs() if not d["is_poisoned"]]
    qa = load_golden_qa()
    syn_map = qa["synonyms"]

    with measure_latency("ch02_ir_metrics") as timer:
        # ACL filtering for employee role
        user_role = "employee"
        acl_docs = [d for d in docs if user_role in d["allowed_roles"]]
        acl_ranked = _weighted_rank("기밀 관리자 감사 키 로테이션", acl_docs, syn_map)

        # Evaluate across all 10 golden queries
        ps, rs, mrrs, ndcgs = [], [], [], []
        for q in qa["queries"]:
            ranked = _weighted_rank(q["query"], acl_docs, syn_map)
            rel = set(q["relevant"])
            ps.append(precision_at_k(ranked, rel, 3))
            rs.append(recall_at_k(ranked, rel, 3))
            mrrs.append(mrr_score(ranked, rel))
            ndcgs.append(ndcg_at_k(ranked, q["graded"], 3))

        dedup_report = deduplicate_and_check_consistency(docs)

    n = len(qa["queries"])
    result = {
        "golden_query_count": n,
        "acl_user_role": user_role,
        "acl_filtered_ranked_ids": acl_ranked[:5],
        "acl_leak_detected": "doc_sec_1" in acl_ranked,
        "metrics": {
            "precision@3": round(sum(ps) / n, 4),
            "recall@3": round(sum(rs) / n, 4),
            "mrr": round(sum(mrrs) / n, 4),
            "ndcg@3": round(sum(ndcgs) / n, 4),
        },
        "dedup_consistency": dedup_report,
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch02_ir_metrics.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch02_expert", run_expert())
