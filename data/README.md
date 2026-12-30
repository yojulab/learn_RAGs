# `data/` — `learn_RAGs` 오프라인 실습 데이터셋

모든 파일은 `python3 -m shared.lecture_data` 로 결정론적으로 생성/검증됩니다 (`seed=42`).

| 경로 | 용도 | Git 추적 |
| :--- | :--- | :--- |
| `corpus/enterprise_manuals.md` | 표·조항 포함 마크다운 매뉴얼 (ch01/ch03) | 추적 |
| `corpus/knowledge_docs.jsonl` | 정상 RBAC 문서 12건 + 간접 프롬프트 인젝션 오염 문서 2건 (ch01~ch04) | 추적 |
| `eval/rag_golden_qa.json` | 10건 골든 QA 평가셋 + 동의어 사전 (ch02/ch03/ch04) | 추적 |
| `outputs/` | 챕터 실행 산출물 (`ch01_bm25_report.json` ~ `ch04_rag_eval.json`) | `.gitignore` |
