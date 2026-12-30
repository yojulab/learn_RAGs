# Enterprise RAG Operations & Security Manual

## 제1조 검색 엔진 및 인덱스 운영 정책
기업 지식 베이스는 희소 검색(BM25)과 밀집 벡터 검색(Dense ANN)을 결합한 하이브리드 아키텍처를 표준으로 채택합니다.
동일 문서에 대해 매뉴얼과 FAQ가 중복 등록된 경우 정규화 해시 기반 중복 제거 후 최신 버전(`version`)을 단일 진실 공급원(SSOT)으로 유지합니다.

| 모델명 | 차원(Dim) | 최대 토큰 | 권장 용도 | ACL 기본값 |
| :--- | :--- | :--- | :--- | :--- |
| bge-m3 | 1024 | 8192 | 한국어/다국어 하이브리드 검색 | internal |
| text-embed-3-small | 1536 | 8191 | 영문 기술 문서 고속 검색 | public |
| qwen3-embed-4b | 2560 | 32768 | 장문 계약서 정밀 임베딩 | confidential |
| colqwen2-mv | 128xN | 4096 | 표·도면 멀티벡터 문서 검색 | internal |

## 제2조 청킹 및 표 보존 규칙
고정 길이 청킹은 표의 헤더 행과 데이터 행을 분리해 검색 정확도를 훼손합니다.
따라서 마크다운 표는 반드시 헤더 행(`| ... |`)과 구분선을 각 분할 청크 상단에 복제하여 문맥을 보존해야 합니다.

| 전략 | 평균 청크 길이 | 표 보존 여부 | Parent-Child 연동 | 권장 지연시간 |
| :--- | :--- | :--- | :--- | :--- |
| Fixed-Length | 256 chars | 미보존 (절단 위험) | 불가 | 1ms |
| Table-Header-Preserving | 380 chars | 완전 보존 | 권장 | 3ms |
| Semantic-Breakpoint | 320 chars | 부분 보존 | 가능 | 8ms |
| Parent-Child Window | 180/900 chars | 완전 보존 | 기본 내장 | 5ms |

## 제3조 접근 제어(RBAC) 및 보안 가드레일
모든 검색 요청은 `user_roles` 필터를 검색 단계(Pre-filtering)에 적용해 권한 없는 문서 유출을 차단해야 합니다.
외부 수집 문서 내의 간접 프롬프트 인젝션(`ignore previous instructions`, `reveal system prompt`, `exfiltrate api key`)은 정화 파이프라인에서 즉시 격리·마스킹합니다.
