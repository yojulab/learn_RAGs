# Ch02. Min-Max 선형 가중합, 사전 확장과 IR 평가 지표

## 1. 단원 학습 목표 & 아키텍처 위치
- 서로 스케일이 다른 검색 점수(BM25 vs Dense Cosine)를 **Min-Max 정규화** 후 선형 가중합으로 결합하는 방법을 익힙니다.
- 불용어(Stopword) 제거와 도메인 동의어(Synonym) 사전 확장이 재현율에 미치는 영향을 확인합니다.
- 정보 검색 표준 지표 **Precision@k, Recall@k, MRR, NDCG@k**를 직접 구현해 검색기를 정량 평가합니다.
- 전체 배치 재색인(Full Batch Re-indexing)과 디렉터리 ACL 접근 제어 필터를 점검합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    Q[Query] --> SW[Stopword Filter & Synonym Expansion]
    SW --> S1[Sparse Scores]
    SW --> S2[Dense Scores]
    S1 --> MM[Min-Max Weighted Sum]
    S2 --> MM
    MM --> ACL[Directory ACL Filter]
    ACL --> EV[Precision@k / Recall@k / MRR / NDCG@k]
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: Min-Max 정규화 가중합 및 Precision@k 최소 구현
- `02_expert.py`: 동의어 확장, IR 4대 지표(P@k/R@k/MRR/NDCG@k), 배치 재색인 vs ACL 검증
- `lab_minimal.ipynb`: 실행 및 지표 비교 노트북
- `test_ch02.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh exec app python3 chapters/ch02_classic_weighted_sum_ir_metrics/02_expert.py
  ./dockers/run.sh exec app pytest chapters/ch02_classic_weighted_sum_ir_metrics -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch02_classic_weighted_sum_ir_metrics/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch02_classic_weighted_sum_ir_metrics/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"alpha 가중치를 0.0~1.0으로 스윕할 때 NDCG@3이 최대가 되는 지점을 찾아줘."`
  2. `"Min-Max 정규화가 이상치 점수 1건에 취약한 이유를 Z-score 및 RRF와 비교해줘."`
  3. `"비권한 디렉터리 ACL 문서가 상위 결과에 섞이지 않도록 회귀 테스트를 추가해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] 모든 점수가 동일한 값일 때 Zero-Division 없이 0.0으로 안전 처리되는가?
- [ ] MRR 및 NDCG@k 값이 `[0.0, 1.0]` 범위를 유지하는가?
- [ ] ACL 미허가 디렉터리 문서가 결과에서 100% 차단되는가?
- [ ] 실무 팁: 선형 가중합은 점수 분포 변화에 민감하므로 Ch03의 RRF(순위 기반 융합)와 반드시 비교하세요.
