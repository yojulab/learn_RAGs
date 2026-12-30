# Ch01. 역색인, Okapi BM25, 고정 길이 청킹과 Brute-Force k-NN

## 1. 단원 학습 목표 & 아키텍처 위치
- 역색인(Inverted Index)과 Boolean 질의(`AND` / `OR` / `NOT`) 엔진의 원리를 이해합니다.
- 단어 빈도 포화($k_1$)와 문서 길이 정규화($b$)를 반영한 **Okapi BM25** 점수 산식을 직접 구현합니다.
- 고정 길이 청킹(Fixed-length Chunking)이 마크다운 표(Table) 및 조항 구조를 훼손하는 한계를 정량적으로 확인합니다.
- Brute-force Exact k-NN 전수 스캔으로 벡터 유사도 검색의 기준선(Baseline) 지연시간과 결과를 측정합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)
```mermaid
flowchart LR
    D[Raw Documents + Table] --> FC[Fixed-Length Chunker]
    FC --> IDX[Inverted Index + Boolean AND/OR/NOT]
    FC --> BM[Okapi BM25 Scorer]
    FC --> KNN[Exact k-NN Brute-Force]
    IDX --> R[Baseline Retrieval Report]
    BM --> R
    KNN --> R
```

## 3. 디렉터리 및 소스 파일 구조
- `__init__.py`: 패키지 초기화
- `01_beginner.py`: 역색인, Boolean 검색, 고정 청킹 최소 구현 (`run_beginner()`)
- `02_expert.py`: Okapi BM25, 표 절단 진단, Exact k-NN 전수 스캔 비교 (`run_expert()`)
- `lab_minimal.ipynb`: Beginner/Expert 실행 결과 비교 노트북
- `test_ch01.py`: `pytest` 자동 검증 스크립트

## 4. 실습 방식 & 실행 명령어
- **Docker 실행**:
  ```bash
  ./dockers/run.sh exec app python3 chapters/ch01_classic_inverted_index_bm25_fixed_chunk/02_expert.py
  ./dockers/run.sh exec app pytest chapters/ch01_classic_inverted_index_bm25_fixed_chunk -v
  ```
- **로컬 실행**:
  ```bash
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch01_classic_inverted_index_bm25_fixed_chunk/01_beginner.py
  PYTHONPATH=. /tmp/lecture_venv/bin/python chapters/ch01_classic_inverted_index_bm25_fixed_chunk/02_expert.py
  ```
- **AI CLI 프롬프트 3선**:
  1. `"BM25의 k1=1.5, b=0.75 파라미터가 긴 문서와 짧은 문서 순위에 미치는 영향을 실험 코드로 비교해줘."`
  2. `"fixed_chunk_size를 40, 80, 120자로 바꿀 때 마크다운 표 헤더가 절단되는 비율을 표로 정리해줘."`
  3. `"Exact k-NN의 코사인 유사도 계산을 numpy 행렬 연산으로 벡터화하고 속도를 비교해줘."`

## 5. 핵심 체크리스트 & 실무 팁
- [ ] 역색인 `AND/OR/NOT` 결과 집합이 기대 문서 ID와 정확히 일치하는가?
- [ ] BM25가 단순 TF보다 반복 단어 패널티 및 길이 정규화를 올바르게 적용하는가?
- [ ] 고정 길이 청킹에서 표 헤더와 데이터 행이 분리되는 현상(`table_splits > 0`)을 확인했는가?
- [ ] 실무 팁: Classic BM25는 정확한 코드·고유명사·약관 번호 매칭에서 여전히 강력한 기준선(Baseline)입니다.
