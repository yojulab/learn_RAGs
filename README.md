# `learn_RAGs` — Part 3-2. Vector & Modular RAG 실습 저장소

외부 유료 API 키, GPU, 실행 중인 DB 데몬 없이 **100% 오프라인**으로 동작하는 Classic IR(역색인·BM25·선형 가중합·IR 평가 지표)부터 Modern Modular RAG(레이아웃/시맨틱/Parent-Child 청킹, Matryoshka 벡터 인덱스, BM25+Dense RRF 하이브리드, 리랭킹, 쿼리 변환, RAG Triad 평가, RBAC & 프롬프트 인젝션 방어)까지의 단계별 커리큘럼입니다.

## 아키텍처 개요

```mermaid
flowchart LR
    A[Raw Docs / Tables] --> B[Ch01: Inverted Index & BM25]
    B --> C[Ch02: Linear Fusion & IR Metrics]
    C --> D[Ch03: Layout/Semantic Chunk + Hybrid RRF + Rerank]
    D --> E[Ch04: Query Transform + RAG Triad + Security]
```

## Docker 3단계 빠른 시작

```bash
cd dockers
./run.sh --profile app up -d --build
./run.sh exec app python -m shared.lecture_data
./run.sh exec app pytest -v
```

로컬 가상환경 실행 (`PYTHONPATH` 불필요):
```bash
/tmp/lecture_venv/bin/python -m shared.lecture_data
env -u PYTHONPATH /tmp/lecture_venv/bin/python chapters/ch03_modern_layout_chunking_hybrid_rerank/02_expert.py
/tmp/lecture_venv/bin/pytest chapters -v
```

## 데이터셋 구조 (`data/`)

| 경로 | 용도 | Git 추적 |
| :--- | :--- | :--- |
| `data/corpus/enterprise_manuals.md` | 표·조항 포함 마크다운 매뉴얼 | 추적 |
| `data/corpus/knowledge_docs.jsonl` | 정상 RBAC 문서 12건 + 간접 인젝션 오염 문서 2건 | 추적 |
| `data/eval/rag_golden_qa.json` | 10건 골든 QA 평가셋 + 동의어 사전 | 추적 |
| `data/outputs/` | 챕터 실행 산출물 (`ch01_bm25_report.json` ~ `ch04_rag_eval.json`) | `.gitignore` |

## 실습 트랙 비교

| 트랙 | 파일 | 목적 | 특징 |
| :--- | :--- | :--- | :--- |
| 입문자용 (Beginner) | `01_beginner.py` | 핵심 개념 최소 동작 확인 | `sys.path` 부트스트랩 포함, 직접 실행 가능 |
| 실무형 (Expert) | `02_expert.py` | 프로덕션 검증·지표 비교 | 디스크 데이터 로드 및 `data/outputs/` 저장 |
| 최소 노트북 | `lab_minimal.ipynb` | 단계별 실행 및 결과 비교 | nbformat v4, 3~4셀 |
| 자동 검증 | `test_chXX.py` | 정량 불변량·회귀 검증 | `pytest` 오프라인 실행 |

## Lecture Chapters (`chapters/ch01~ch04`)

| 챕터 | 디렉터리 | 핵심 주제 | 산출물 |
| :--- | :--- | :--- | :--- |
| **Ch01** | `chapters/ch01_classic_inverted_index_bm25_fixed_chunk/` | 역색인 & Boolean 검색, Okapi BM25, 고정 길이 청킹 표 절단 시연, Exact k-NN | `data/outputs/ch01_bm25_report.json` |
| **Ch02** | `chapters/ch02_classic_weighted_sum_ir_metrics/` | 골든 QA 선형 가중합, 동의어 확장, P/R/MRR/NDCG@3, ACL & 매뉴얼/FAQ 중복 제거·일관성 점검 | `data/outputs/ch02_ir_metrics.json` |
| **Ch03** | `chapters/ch03_modern_layout_chunking_hybrid_rerank/` | RAG vs FT vs Long-Context 의사결정 매트릭스, 표 헤더 보존/Semantic/Parent-Child 청킹, MRL & HNSW ANN, RRF & 리랭킹 | `data/outputs/ch03_hybrid_hnsw.json` |
| **Ch04** | `chapters/ch04_modern_query_transform_ragas_security/` | Multi-Query/Decomp/Step-Back/HyDE, `[doc_id]` 인용 검증, RAG Triad, SHA-256 증분 색인·캐시·RBAC·인젝션 정화 | `data/outputs/ch04_rag_eval.json` |

---

## Legacy / Reference Archive

- Basic settings for connecting dev langGraph Studio for RAG langGraph
- Providing langGraph access via URI  

#### Main package
- python:3.11
- langGraph Studio

#### execute langGraphs
```
~$ cp .env_copy .env
~$ vi .env
OPENAI_API_KEY=<your api key>
~$ cd codes/langGraphs
~codes/langGraphs$ langgraph dev --port 8000 --host 127.0.0.1
```
@LangGraph Studio: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:8000

#### execute langChains
```
~$ cp .env_copy .env
~$ vi .env
OPENAI_API_KEY=<your api key>
GEMINI_API_KEY=<your gemini api key>
HF_TOKEN=<your huggingface token>
~$ cd codes/langChains

# Run Gemini RAG example
~codes/langChains$ python toyproject_gemini_rag.py

# Run SQL agent example
~codes/langChains$ python toyproject_agent_prompttomakeSQL.py

# For Jupyter notebook
~codes/langChains$ jupyter notebook toyproject_gemini_rag.ipynb
```

#### execute streamlit_io
```
~$ cp .env_copy .env
~$ vi .env
OPENAI_API_KEY=<your api key>
HUGGINGFACE_API_TOKEN=<your huggingface token>
~$ cd codes/streamlit_io

# Run OpenAI-based SQL agent Streamlit app
~codes/streamlit_io$ streamlit run app_agent_prompttomakeSQL_openAI.py

# Run HuggingFace-based SQL agent Streamlit app
~codes/streamlit_io$ streamlit run app_agent_prompttomakeSQL_HF.py
```
Access the Streamlit app in your browser at http://localhost:8501

# Codes Directory Overview

This directory contains various implementations and examples related to the LangChain framework, focusing on integrating language models with databases and other tools for enhanced data retrieval and analysis.

## Directory Structure

### 1. `langChains/`
This folder includes projects that utilize LangChain to interact with SQL databases and generative AI models.

- **`toyproject_agent_prompttomakeSQL.py`**: Demonstrates how to create a SQL agent using LangChain to process natural language queries and convert them into SQL commands. It connects to a SQLite database and showcases various SQL queries.
  
- **`toyproject_gemini_rag.py`**: Implements a RAG (Retrieval-Augmented Generation) approach using Google's Gemini model. It integrates web search and generative AI to answer user queries based on video content analysis.

### 2. `langGraphs/`
This folder contains examples of state graphs built with LangGraph, which facilitate complex workflows involving language models.

- **`example_graph.py`**: Defines a simple state graph with nodes for thinking and responding based on user input. It utilizes a language model to generate responses based on the conversation context.

- **`youtube_rag_graph.py`**: Implements a more complex RAG workflow that analyzes YouTube video content and conducts web research to provide comprehensive answers to user queries.

- **`langgraph.json`**: Configuration file that maps graph names to their respective Python files for easy execution.

### 3. `streamlit_io/`
This folder contains Streamlit applications that allow users to interact with databases using natural language queries.

- **`app_agent_prompttomakeSQL_HF.py`**: A Streamlit app that enables users to query the Chinook music database using natural language. It leverages Hugging Face models to interpret user queries and generate SQL commands.

- **`app_agent_prompttomakeSQL_openAI.py`**: Similar to the above but uses OpenAI's models for processing queries. It provides a user-friendly interface for database interaction.

- **`AI_prompt copy.txt`**: Contains notes and prompts related to the application's functionality and design.

## Usage Instructions

1. **Set Up Environment**: Ensure you have the necessary API keys and dependencies installed.
2. **Run Applications**: Use Streamlit to run the applications in the `streamlit_io` folder to interact with the databases.
3. **Explore Graphs**: Utilize the examples in `langGraphs` to understand how to build and execute state graphs with LangChain.

## Requirements

- Python 3.11+
- Required libraries: `langchain`, `streamlit`, `sqlite3`, `google.generativeai`, etc.
- API keys for OpenAI and Hugging Face (if applicable).

## Conclusion

This directory serves as a resource for exploring the integration of language models with databases and workflows, providing practical examples and applications for developers and data scientists.
