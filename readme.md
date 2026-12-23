# HyNaRAG : Hybrid vs Naive RAG

A lightweight Python project demonstrating the retrieval and answer quality differences between **Naive RAG** (dense vector search only) and **Hybrid RAG** (dense vector search + BM25 keyword search fused with Reciprocal Rank Fusion).

Built with **LangChain** and **OpenAI** models (`text-embedding-3-small` + `gpt-4o-mini`) over a shared engineering knowledge base.

---

## Why Hybrid RAG vs Naive RAG?

| Feature | Naive RAG | Hybrid RAG |
| :--- | :--- | :--- |
| **Retrieval Method** | Dense semantic search only (`InMemoryVectorStore`) | Dense semantic search + Sparse keyword search (`BM25Retriever`) |
| **Rank Fusion** | None | Reciprocal Rank Fusion (`EnsembleRetriever`) |
| **Best At** | Conceptual & paraphrased questions | Both conceptual questions **and** exact codes, flags, IDs, and SKUs |
| **Common Weakness** | Can miss or confuse exact tokens (e.g., `ERR-4018`, `CVE-2025-1842`, CLI flags) | Slightly more retrieval logic than dense-only |

---

## Tech Stack

- **Python** 3.9+
- **LangChain** (`langchain`, `langchain-core`, `langchain-community`, `langchain-openai`, `langchain-text-splitters`)
- **OpenAI** (`text-embedding-3-small` for embeddings, `gpt-4o-mini` for generation)
- **BM25** (`rank-bm25`)

---

## Project Structure

```text
HyNaRAG/
├── data/
│   ├── corpus.json          # Shared 12-document engineering knowledge base
│   └── eval_queries.json    # Benchmark queries (exact, mixed, semantic)
├── rag/
│   ├── __init__.py
│   ├── loader.py            # Loads and chunks corpus.json into LangChain Documents
│   ├── naive_rag.py         # Dense-only RAG pipeline
│   └── hybrid_rag.py        # Dense + BM25 + RRF RAG pipeline
├── cli.py                   # Side-by-side CLI comparison & benchmark runner
├── requirements.txt
└── .env                     # OpenAI API key (not committed)
```

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd HyNaRAG
```

### 2. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your OpenAI API key
Create a `.env` file in the project root:
```env
OPENAI_API_KEY=your-openai-api-key-here
```

---

## How to Run

### Compare Naive vs Hybrid on a single question
```bash
python3 cli.py -q "How do I fix ERR-4092?"
```

### Run the evaluation benchmark
Runs all labeled queries in `data/eval_queries.json` and reports **Hit@1** and **Recall@3** for both pipelines:
```bash
python3 cli.py --eval
```

### Interactive mode
Ask questions interactively and compare both pipelines side by side:
```bash
python3 cli.py
```
Type `exit` or `quit` to stop.

---

## Demo Prompts (Showing Where Hybrid Beats Naive)

Use these prompts to see how **Naive RAG** and **Hybrid RAG** behave differently:

### 1. Exact Error Codes & Security IDs (Hybrid wins)
```bash
python3 cli.py -q "ERR-4018"
python3 cli.py -q "CVE-2025-1842"
```
Dense embeddings capture broad topics (payments/security) rather than arbitrary numeric codes, whereas BM25 matches the exact identifier immediately.

### 2. Exact Config Variables & CLI Flags (Hybrid wins)
```bash
python3 cli.py -q "STRICT_SYMLINK_CHECK"
python3 cli.py -q "SETTLEMENT_WEBHOOK_TIMEOUT_MS"
python3 cli.py -q "--max-wal-senders=12"
```
Sub-word tokenization dilutes `UPPER_SNAKE_CASE` variables and CLI flags in dense vectors, while BM25 ranks the exact document at `#1`.

### 3. Near-Twin Document Names (Hybrid wins)
```bash
python3 cli.py -q "FF_CRIMSON_PARQUET"
```
The corpus contains two nearly identical feature-flag docs (`Project Cobalt` and `Project Crimson`). Hybrid RAG cleanly separates them using exact keyword matching.

### 4. Semantic / Paraphrased Query (Both perform well)
```bash
python3 cli.py -q "Our app pods are running out of database connections, how do we fix it?"
```
With no exact config names in the query, dense embeddings understand the intent — showing why Hybrid RAG combines *both* dense and sparse retrieval instead of relying on keywords alone.

---

## Dataset

- **`data/corpus.json`**: 12 concise engineering documents across overlapping categories (`payments`, `database`, `auth`, `security`, `deployment`).
- **`data/eval_queries.json`**: 6 labeled evaluation queries across `exact_keyword`, `mixed`, and `semantic` categories.

```
Type `exit` or `quit` to stop.

---

## Demo Prompts (Showing Where Hybrid Beats Naive)

Use these prompts to see how **Naive RAG** and **Hybrid RAG** behave differently:

### 1. Exact Error Codes & Security IDs (Hybrid wins)
```bash
python3 cli.py -q "ERR-4018"
python3 cli.py -q "CVE-2025-1842"
```
Dense embeddings capture broad topics (payments/security) rather than arbitrary numeric codes, whereas BM25 matches the exact identifier immediately.

### 2. Exact Config Variables & CLI Flags (Hybrid wins)
```bash
python3 cli.py -q "STRICT_SYMLINK_CHECK"
python3 cli.py -q "SETTLEMENT_WEBHOOK_TIMEOUT_MS"
python3 cli.py -q "--max-wal-senders=12"
```
Sub-word tokenization dilutes `UPPER_SNAKE_CASE` variables and CLI flags in dense vectors, while BM25 ranks the exact document at `#1`.

### 3. Near-Twin Document Names (Hybrid wins)
```bash
python3 cli.py -q "FF_CRIMSON_PARQUET"
```
The corpus contains two nearly identical feature-flag docs (`Project Cobalt` and `Project Crimson`). Hybrid RAG cleanly separates them using exact keyword matching.

### 4. Semantic / Paraphrased Query (Both perform well)
```bash
python3 cli.py -q "Our app pods are running out of database connections, how do we fix it?"
```
With no exact config names in the query, dense embeddings understand the intent — showing why Hybrid RAG combines *both* dense and sparse retrieval instead of relying on keywords alone.

---

## Dataset

- **`data/corpus.json`**: 12 concise engineering documents across overlapping categories (`payments`, `database`, `auth`, `security`, `deployment`).
- **`data/eval_queries.json`**: 6 labeled evaluation queries across `exact_keyword`, `mixed`, and `semantic` categories.
