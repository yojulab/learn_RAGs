# `learn_RAGs` Docker 빠른 시작 가이드

## 1. 기본 실습 환경 기동 (`app` 프로필 — 오프라인 즉시 실행)
```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app pytest -v
```

## 2. 선택형 외부 서비스 프로필
- PostgreSQL + Apache AGE: `./run.sh --profile postgres up -d`
- Ollama: `./run.sh --profile ollama up -d`
- Langfuse (with Postgres): `./run.sh --profile langfuse up -d`
- 전체 기동: `./run.sh --profile all up -d`

## 3. 레거시 `devs` 컨테이너
기존 `dockers/Dockerfile` 기반 개발 컨테이너는 `legacy` 프로필로 보존되어 있습니다.
```bash
./run.sh --profile legacy up -d
```

## 4. 트러블슈팅
- `.env.docker` 누락 시 `dockers/.env.docker` 파일 존재 여부를 확인하세요.
- `run.sh` 실행 권한 오류 시 `chmod +x dockers/run.sh`를 실행하세요.
- 포트 충돌(`5432`, `3000`, `11434`) 시 `.env.docker`의 포트를 변경하세요.
- 외부 DB/API 키가 없어도 `LECTURE_OFFLINE_FALLBACK=true` 기본값으로 모든 `chapters/` 실습과 `pytest`가 통과합니다.
