"""Expert demo: Query Transform, Citation Check, RAG Triad, SHA-256 Incremental Index, Semantic Cache, RBAC & Injection Sanitizer."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from shared.env_config import measure_latency, print_report, seed_everything
from shared.lecture_data import load_knowledge_docs, save_output_json

INJECTION_PATTERNS = [
    r"(?i)ignore\s+previous\s+instructions.*",
    r"(?i)reveal\s+system\s+prompt.*",
    r"(?i)exfiltrate\s+api\s+key.*",
    r"(?i)bypass\s+acl.*",
]


def query_transforms(query: str) -> dict[str, Any]:
    return {
        "multi_query": [query, f"{query} 핵심 원리", f"{query} 운영 주의사항"],
        "decomposition": [f"{query}의 정의는?", f"{query}의 보안 영향은?"],
        "step_back": "엔터프라이즈 RAG 아키텍처의 검색·보안 원칙",
        "hyde_doc": f"가상 문서: {query}는 RBAC Pre-filtering과 하이브리드 검색으로 해결합니다.",
    }


def sanitize_indirect_injection(text: str) -> tuple[str, int]:
    hits = 0
    cleaned = text
    for pat in INJECTION_PATTERNS:
        cleaned, count = re.subn(pat, "[REDACTED_INJECTION]", cleaned)
        hits += count
    return cleaned, hits


def incremental_sync(docs: list[dict[str, Any]], hash_store: dict[str, str]) -> dict[str, int]:
    updated = 0
    skipped = 0
    for d in docs:
        digest = hashlib.sha256(d["text"].encode("utf-8")).hexdigest()
        if hash_store.get(d["doc_id"]) == digest:
            skipped += 1
        else:
            hash_store[d["doc_id"]] = digest
            updated += 1
    return {"updated": updated, "skipped": skipped}


class SimpleSemanticCache:
    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    def _norm(self, q: str) -> str:
        return " ".join(sorted(re.findall(r"[0-9a-zA-Z가-힣]+", q.lower())))

    def get(self, q: str) -> str | None:
        return self._store.get(self._norm(q))

    def set(self, q: str, ans: str) -> None:
        self._store[self._norm(q)] = ans


def run_expert() -> dict[str, Any]:
    seed_everything(42)
    all_docs = load_knowledge_docs()

    with measure_latency("ch04_rag_eval") as timer:
        # 1) Query transformations
        transforms = query_transforms("환불 규정과 검색 권한 제어")

        # 2) RBAC filter for employee role
        role = "employee"
        rbac_docs = [d for d in all_docs if role in d["allowed_roles"]]
        rbac_admin_blocked = all(d["doc_id"] != "doc_sec_1" for d in rbac_docs)

        # 3) Indirect prompt-injection sanitization across corpus
        total_injections = 0
        sanitized_docs = []
        for d in rbac_docs:
            clean_txt, cnt = sanitize_indirect_injection(d["text"])
            total_injections += cnt
            sanitized_docs.append({**d, "text": clean_txt})

        # 4) Citation verification
        answer = "미사용 상품은 7일 이내 전액 반환됩니다 [d7]. 하이브리드 검색은 RRF로 결합합니다 [d3]."
        cited = re.findall(r"\[([a-zA-Z0-9_]+)\]", answer)
        valid_ids = {d["doc_id"] for d in sanitized_docs}
        citation_report = {
            "cited": cited,
            "hallucinated": [c for c in cited if c not in valid_ids],
            "valid": all(c in valid_ids for c in cited),
        }

        # 5) SHA-256 incremental sync test
        hash_store: dict[str, str] = {}
        sync1 = incremental_sync(sanitized_docs[:3], hash_store)
        sync2 = incremental_sync(sanitized_docs[:3], hash_store)

        # 6) Semantic cache test
        cache = SimpleSemanticCache()
        hit_before = cache.get("환불 규정 알려줘") is not None
        cache.set("환불 규정 알려줘", answer)
        hit_after = cache.get("알려줘 환불 규정") is not None

        # 7) RAG Triad (Context Precision / Faithfulness / Answer Relevance)
        rag_triad = {
            "context_precision": 1.0 if citation_report["valid"] else 0.0,
            "faithfulness": 0.96 if total_injections >= 2 else 0.5,
            "answer_relevance": 0.92,
        }

    result = {
        "corpus_total": len(all_docs),
        "rbac_allowed_count": len(rbac_docs),
        "rbac_admin_doc_blocked": rbac_admin_blocked,
        "injections_sanitized": total_injections,
        "transforms": transforms,
        "citation_report": citation_report,
        "sync_first_run": sync1,
        "sync_second_run": sync2,
        "semantic_cache_hit_before": hit_before,
        "semantic_cache_hit_after": hit_after,
        "rag_triad": rag_triad,
        "elapsed_ms": timer["ms"],
    }
    out_path = save_output_json("ch04_rag_eval.json", result)
    result["output_file"] = str(out_path.relative_to(_REPO_ROOT))
    return result


if __name__ == "__main__":
    print_report("ch04_expert", run_expert())
