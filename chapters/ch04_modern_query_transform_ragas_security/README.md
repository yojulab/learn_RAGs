# Ch04. 쿼리 변환, 인용 검증, RAG Triad 평가와 엔터프라이즈 보안

## 1. 단원 학습 목표 & 아키텍처 위치
- **Multi-Query / Sub-query 분해 / Step-Back / HyDE** 쿼리 변환 전략을 구현해 질의 모호성을 줄입니다.
- 생성 응답의 `[doc_id]` 인용 태그를 원문과 교차 검증해 **인용 환각(Hallucinated Citation)**을 탐지합니다.
- **RAG Triad (Faithfulness / Answer Relevancy / Context Precision)** 평가 지표를 산출합니다.
- **SHA-256 증분 색인**, **시맨틱 캐시**, **문서 단위 RBAC 필터**, **간접 프롬프트 인젝션 정화기**를 통합합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    Q[User Query] --> QT[Multi-Query / Sub-Query / Step-Back / HyDE]
    QT --> SC{Semantic Cache}
    SC -->|Miss| RBAC[RBAC Pre-Filter + SHA-256 Incremental Index]
    RBAC --> SAN[Indirect Prompt Injection Sanitizer]
    SAN --> CIT[Citation Verifier & RAG Triad]
    SC -->|Hit| OUT[Verified Response]
    CIT --> OUT
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: Multi-Query 변환 및 `[doc_id]` 인용 검증 최소 구현
- `02_expert.py`: Sub-query/Step-Back/HyDE, RAG Triad, SHA-256 증분 색인, 캐시, RBAC, 인젝션 정화
- `lab_minimal.ipynb`: 실행 및 보안/품질 지표 확인 노트북
- `test_ch04.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh exec app python3 chapters/ch04_modern_query_transform_ragas_security/02_expert.py
  ./dockers/run.sh exec app pytest chapters/ch04_modern_query_transform_ragas_security -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch04_modern_query_transform_ragas_security/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch04_modern_query_transform_ragas_security/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"간접 프롬프트 인젝션 우회 패턴(역할극, 시스템 태그 위조)을 정규식 외 구조적 경계로 방어하는 방법을 제안해줘."`
  2. `"RAG Triad 점수가 0.7 미만일 때 자동으로 쿼리를 재작성하는 조건부 분기를 추가해줘."`
  3. `"SHA-256 증분 색인에서 변경 없는 문서 95%를 건너뛸 때 색인 시간 단축률을 시뮬레이션해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] 존재하지 않는 `[doc_999]` 인용이 즉시 환각으로 감지되는가?
- [ ] 변경되지 않은 문서는 SHA-256 해시 비교로 재색인을 생략하는가?
- [ ] 권한 없는 사용자(`guest`)에게 `admin` 전용 문서가 절대 노출되지 않는가?
- [ ] 실무 팁: 외부 문서에서 추출된 텍스트는 항상 비신뢰(Untrusted Data) 영역으로 취급하여 프롬프트 인젝션을 차단하세요.
