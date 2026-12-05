# AI Engineering Playground

> **Hands-on AI Engineering Playground covering tokenization, embeddings, semantic search, chunking, and Retrieval-Augmented Generation (RAG).**

An interactive, full-stack educational lab built with **FastAPI**, **Streamlit**, **tiktoken**, **sentence-transformers (`all-MiniLM-L6-v2`)**, **NumPy**, **scikit-learn**, **PyPDF**, and **Matplotlib**. Every experiment performs real token encoding, vector math, similarity ranking, PDF/TXT chunking, and prompt assembly using real libraries and real computations.

> **Disclaimer:** This project is an **educational playground** using an in-memory vector store and single-process local state. It is **not production-ready** and does not claim production scalability, persistence, or security hardening.

---

## Complete AI Engineering Pipeline

Modern LLM applications follow a clear data pipeline from raw text to grounded answers:

```mermaid
flowchart LR
    U["User / Document Input"] --> T["1. Tokenization (tiktoken BPE)"]
    U --> D["4. Document Processing (TXT / PyPDF)"]
    D --> C["4. Chunking (Size + Overlap)"]
    T --> E["2. Dense Embeddings (all-MiniLM-L6-v2, 384D)"]
    C --> E
    E --> V["3. In-Memory Vector Store (NumPy + Cosine Similarity)"]
    Q["User Question"] --> QT["Tokenize Question"]
    QT --> QE["Embed Query (384D)"]
    QE --> V
    V --> K["Top-K Retrieved Chunks"]
    K --> P["5. Context + Prompt Construction"]
    P --> L["Optional LLM API (Env Var Key) or Prompt Preview"]
```

### How the Five Modules Connect
1. **Tokenization Explorer (`tiktoken`):** Converts raw strings into discrete BPE integer Token IDs, explains subword splitting, verifies lossless decoding, compares sentence token efficiency, and estimates illustrative API token costs.
2. **Embedding Explorer (`all-MiniLM-L6-v2`):** Maps sentences into `384`-dimensional unit-normalized dense vectors, computes pairwise and $N \times N$ cosine similarity matrices, and projects vectors into 2D using PCA.
3. **Semantic Search (`InMemoryVectorStore`):** Indexes an 18-document engineering knowledge base (plus custom ingested docs) and compares Top-K dense vector retrieval against TF-IDF lexical keyword search.
4. **Chunking Explorer (`PyPDF` + `tiktoken`):** Extracts text from `.txt`, `.md`, and `.pdf` files, splits documents into overlapping token windows with exact character/token boundaries, embeds chunks, and compares retrieval quality across chunk sizes.
5. **Mini RAG Application:** Chains all four components end-to-end (`Question → Tokenization → Query Embedding → Vector Search → Top-K Chunks → Context Construction → Prompt → Optional LLM Answer`). Works completely without an LLM API key by inspecting the retrieved context and final prompt.

---

## Project Structure

```text
ai-engineering-playground/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── backend/
│   ├── config.py                     # Pydantic Settings loaded from .env
│   ├── main.py                       # FastAPI app + /health + routers
│   ├── data/
│   │   └── knowledge_base.py         # 18 curated engineering & AI docs
│   ├── routers/
│   │   ├── chunking.py               # /api/chunking/{upload,split,compare}
│   │   ├── embeddings.py             # /api/embeddings/{analyze,pairwise}
│   │   ├── rag.py                    # /api/rag/{status,query}
│   │   ├── search.py                 # /api/search/{documents,ingest,reset,query}
│   │   └── tokenization.py           # /api/tokenization/{encodings,encode,decode,compare}
│   ├── schemas/                      # Pydantic request/response contracts
│   └── services/
│       ├── chunking_service.py       # Overlapping token chunking + size comparison
│       ├── document_service.py       # TXT/MD/PDF extraction via PyPDF
│       ├── embedding_service.py      # SentenceTransformer + NumPy + PCA + cosine similarity
│       ├── rag_service.py            # End-to-end RAG orchestration + optional LLM call
│       ├── retrieval_service.py      # KB lifecycle + semantic vs keyword search
│       ├── tokenization_service.py   # tiktoken BPE encode/decode/compare/cost
│       └── vector_store.py           # Reusable in-memory vector & TF-IDF index
├── frontend/
│   ├── api_client.py                 # httpx client communicating with FastAPI
│   ├── app.py                        # Streamlit entrypoint + module navigation
│   └── views/
│       ├── chunking.py               # Module 4 UI
│       ├── embeddings.py             # Module 2 UI
│       ├── mini_rag.py               # Module 5 UI
│       ├── semantic_search.py        # Module 3 UI
│       └── tokenization.py           # Module 1 UI
└── tests/
    ├── test_chunking.py
    ├── test_embeddings.py
    ├── test_rag.py
    ├── test_search.py
    └── test_tokenization.py
```

---

## Installation Instructions

### Prerequisites
- Python **3.12+**
- `pip` / `venv`
- Internet access on first run to download the `tiktoken` BPE tables and Hugging Face `all-MiniLM-L6-v2` model weights (cached locally afterward).

### Setup

```bash
git clone https://github.com/smondal8/ai-engineering-playground.git
cd ai-engineering-playground

python3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements.txt
```

### Environment Configuration (Optional LLM Integration)

Copy `.env.example` to `.env` if you want to customize settings or optionally enable LLM answer generation in **Module 5 (Mini RAG)**:

```bash
cp .env.example .env
```

Environment variables in `.env.example`:
- `BACKEND_URL=http://127.0.0.1:8000`
- `DEFAULT_TOKENIZER_ENCODING=cl100k_base`
- `LLM_API_KEY=` *(Leave blank to run Module 5 in Retrieval + Prompt Inspection mode without an API key)*
- `LLM_BASE_URL=https://api.openai.com/v1` *(Supports any OpenAI-compatible `/chat/completions` endpoint)*
- `LLM_MODEL=gpt-4o-mini`

> Security note: `LLM_API_KEY` is read strictly on the backend and is never returned in API responses, UI fields, or logs.

---

## Usage Instructions

Start the **FastAPI backend** in Terminal 1:

```bash
source .venv/bin/activate
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

Start the **Streamlit frontend** in Terminal 2:

```bash
source .venv/bin/activate
streamlit run frontend/app.py
```

Open:
- **Interactive Playground UI:** `http://localhost:8501`
- **FastAPI Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

---

## Screenshots & Module Walkthrough

Each module in the Streamlit sidebar includes live interactive controls, visual diagnostics, a **6-point engineering breakdown** (*internal mechanics, why required, input, output, removal impact, real-world usage*), and guided experiments:

1. **Module 1 — Tokenization Explorer:** Color-coded token pills with visible whitespace markers (`·`, `↵`), token ID table, UTF-8 byte lengths, round-trip decoder, side-by-side sentence comparator, and configurable illustrative cost estimator.
2. **Module 2 — Embedding Explorer:** Real `384`-D vector summaries (first 10 values & L2 norm), annotated Matplotlib cosine similarity matrix heatmap, 2D PCA scatter plot with explained variance, and pairwise cosine/dot/Euclidean calculator.
3. **Module 3 — Semantic Search:** Side-by-side comparison of **Semantic Search** (dense cosine similarity) vs. **Keyword Search** (TF-IDF lexical overlap) across 18+ engineering documents, plus live custom document ingestion.
4. **Module 4 — Chunking Explorer:** TXT/MD/PDF uploader (`PyPDF`), configurable token chunk size and overlap sliders, boundary & overlap-prefix inspector, token-count bar chart, and multi-chunk-size retrieval comparison.
5. **Module 5 — Mini RAG:** Step-by-step trace showing question tokens, query embedding preview, Top-K chunks with similarity scores, constructed context, exact system/user prompt with token count, and optional cited LLM answer.

*(To archive your own local UI captures, save PNGs under `docs/screenshots/`—ignored or committed as desired.)*

---

## Example Experiments

Try these experiments inside the UI to observe key LLM engineering behaviors firsthand:

1. **Tokenization — Leading Spaces & JSON Overhead (Module 1):**
   - Compare `"hello"`, `" hello"`, `"Hello"`, and `"HELLO"` to see how leading whitespace merges into tokens and why casing alters BPE merges.
   - Compare pretty-printed JSON vs. compact JSON to measure indentation token tax.
2. **Embeddings — Polysemy & Synonymy (Module 2):**
   - Compare `"I deposited my paycheck at the local bank before 5 PM."`, `"The financial institution accepted my check this afternoon."`, and `"Wildflowers grew along the muddy river bank after the rain."` to observe contextual disambiguation.
3. **Semantic vs. Keyword Search — Zero-Overlap Paraphrases (Module 3):**
   - Query `"How do I verify user logins without keeping session state in RAM?"` and observe Semantic Search ranking `[doc-01] Stateless Authentication with JWT` #1 even when `"JWT"` and `"Bearer"` are absent from the query.
4. **Chunking — Precision vs. Dilution (Module 4):**
   - Compare chunk sizes `40`, `100`, and `220` tokens on the built-in multi-topic runbook to see how smaller chunks keep embeddings focused while larger chunks dilute cosine similarity across mixed topics.
5. **Mini RAG — In-Scope Grounding vs. Out-of-Scope Rejection (Module 5):**
   - Ask `"How does JWT enable stateless authentication?"` vs. `"What is the best recipe for sourdough pizza dough?"`, and adjust `Min Score` (e.g., `0.30`) to filter out weak matches before prompt construction.

---

## Testing Instructions

Run the full unit and FastAPI integration test suite:

```bash
source .venv/bin/activate
pytest -v
```

What the test suite (`36` tests across 5 test modules) verifies:
- `tests/test_tokenization.py`: BPE encodings, round-trip encode/decode, split-word detection, cost math, empty/invalid inputs.
- `tests/test_embeddings.py`: `384`-D unit-norm vectors, semantic ordering, symmetric similarity matrices, 2D PCA coordinates, validation errors.
- `tests/test_search.py`: 18-document KB coverage, synonym retrieval, TF-IDF keyword search, live ingestion/reset, validation errors.
- `tests/test_chunking.py`: TXT and real PDF parsing via `PyPDF`, empty/corrupt/unsupported document rejection, overlap windowing, cross-size retrieval comparison.
- `tests/test_rag.py`: Complete RAG trace without `LLM_API_KEY`, custom document RAG mode, secret-leak prevention, optional LLM response handling, and error status codes.

---

## Learning Outcomes

- **Tokenization mechanics:** Understand why subword BPE splits rare words, identifiers, and digits, and how token counts govern context windows and API costs.
- **Vector geometry:** Distinguish arbitrary integer Token IDs from dense semantic sentence embeddings and understand why cosine similarity equals dot product on unit-normalized vectors.
- **Retrieval trade-offs:** Observe concretely where dense semantic retrieval outperforms lexical TF-IDF search—and where exact keywords still help.
- **Chunking engineering:** Measure how chunk size and overlap balance embedding precision against context completeness.
- **RAG architecture:** Demystify RAG as a deterministic pipeline connecting tokenization, embeddings, vector search, prompt engineering, and grounded LLM generation.

---

## Future Improvements

- Persist vector indexes in a dedicated vector database such as **pgvector** or **Qdrant** instead of in-memory NumPy arrays.
- Add **hybrid search** combining BM25 lexical scores with dense cosine similarity via Reciprocal Rank Fusion (RRF).
- Add a **cross-encoder reranker** stage between initial Top-K retrieval and prompt construction.
- Support streaming LLM responses (SSE) and automated RAG evaluation metrics (context precision, faithfulness).
