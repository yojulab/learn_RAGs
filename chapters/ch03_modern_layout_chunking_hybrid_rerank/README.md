# Ch03. 레이아웃/시맨틱/Parent-Child 청킹, Matryoshka, RRF 하이브리드 & 리랭킹

## 1. 단원 학습 목표 & 아키텍처 위치
- 마크다운 표 헤더를 모든 하위 청크에 보존하는 **Layout-Aware Chunker**와 문장 경계 기반 **Semantic / Parent-Child 청킹**을 구현합니다.
- **Matryoshka 임베딩 차원 슬라이싱**(예: 64D → 16D 고속 1차 스캔 + 64D 재정렬)과 **메타데이터 Pre-Filter** 벡터 인덱스를 다룹니다.
- **BM25 + Dense RRF (Reciprocal Rank Fusion)** 하이브리드 검색과 **Cross-Encoder 리랭커**(모사 토큰-문맥 상호작용 스코어러)의 `Recall@k` 향상 효과를 정량 비교합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    D[Markdown Docs & Tables] --> LC[Layout-Aware + Parent-Child Chunker]
    LC --> BM[BM25 Sparse Retriever]
    LC --> DV[Matryoshka + Pre-Filter Dense Index]
    BM --> RRF[RRF Hybrid Fusion]
    DV --> RRF
    RRF --> CE[Cross-Encoder Reranker]
    CE --> OUT[Top-K Precision / Recall@k Report]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: RRF(Reciprocal Rank Fusion) 최소 구현 (`run_beginner()`)
- `02_expert.py`: Layout/Parent-Child 청커, Matryoshka 벡터 인덱스, BM25+Dense RRF & Cross-Encoder 리랭킹 (`run_expert()`)
- `lab_minimal.ipynb`: 실행 및 `Recall@k` 향상 비교 노트북
- `test_ch03.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh exec app python3 chapters/ch03_modern_layout_chunking_hybrid_rerank/02_expert.py
  ./dockers/run.sh exec app pytest chapters/ch03_modern_layout_chunking_hybrid_rerank -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch03_modern_layout_chunking_hybrid_rerank/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch03_modern_layout_chunking_hybrid_rerank/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"RRF 상수 k=60을 10, 30, 100으로 변경했을 때 상위 순위 변동을 분석해줘."`
  2. `"Matryoshka 16D→64D 2단계 검색이 전체 64D 전수 검색 대비 절감하는 연산량(FLOPs)을 계산해줘."`
  3. `"Parent-Child 청킹에서 Child로 검색하고 Parent 문맥을 반환하도록 확장해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] 표 청크의 모든 데이터 행이 컬럼 헤더를 포함하고 있는가?
- [ ] 메타데이터 Pre-Filter(`tenant`/`category`)가 검색 단계 이전에 정확히 적용되는가?
- [ ] Hybrid RRF + Rerank의 `Recall@3` 또는 `MRR`이 단일 BM25 대비 동등 이상 향상되는가?
- [ ] 실무 팁: 선형 가중합 대신 RRF를 사용하면 점수 스케일 드리프트 문제를 근본적으로 줄일 수 있습니다.
