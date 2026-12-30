# `learn_RAGs` Docker 빠른 시작 가이드

## 1. 기본 실습 환경 기동 (`app` 프로필 — 오프라인 즉시 실행)
```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app python -m shared.lecture_data
./run.sh exec app pytest -v
```

## 2. 데이터셋 및 산출물
- 커밋된 오프라인 데이터: `data/corpus/enterprise_manuals.md`, `data/corpus/knowledge_docs.jsonl`, `data/eval/rag_golden_qa.json`
- 실행 산출물(Git 무시): `data/outputs/` (`ch01_bm25_report.json` ~ `ch04_rag_eval.json`)

## 3. 선택형 외부 서비스 프로필
- PostgreSQL + Apache AGE: `./run.sh --profile postgres up -d`
- Ollama: `./run.sh --profile ollama up -d`
- Langfuse (with Postgres): `./run.sh --profile langfuse up -d`
- 전체 기동: `./run.sh --profile all up -d`

## 4. 레거시 `devs` 컨테이너
기존 `dockers/Dockerfile` 기반 개발 컨테이너는 `legacy` 프로필로 보존되어 있습니다.
```bash
./run.sh --profile legacy up -d
```

## 5. 트러블슈팅
- `.env.docker` 누락 시 `dockers/.env.docker` 파일 존재 여부를 확인하세요.
- 각 챕터 스크립트에 `_REPO_ROOT` `sys.path` 부트스트랩이 포함되어 있어 `env -u PYTHONPATH` 상태에서도 실행됩니다.
