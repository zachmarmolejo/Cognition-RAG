# Cognition RAG

Cognition is a Retrieval-Augmented Generation (RAG) service built in Python. It indexes your own markdown documents into a ChromaDB vector store and answers questions using relevant context retrieved from that store, falling back to the OpenAI API when no local match is found.

## Architecture

```
 Browser (anse Web UI)
        |
        v
 FastAPI Middleware   (ChatAPI/Middleware/main.py)
        |
   +---------+
   |         |
   v         v
 RAG DB    OpenAI API
 (ChromaDB)  (fallback)
```

1. **Web UI** -- [anse](https://github.com/anse-app/anse), an open-source chat interface. Clone it separately (see Setup below).
2. **Middleware** -- A FastAPI server that receives chat-completion requests, queries the local vector store first, and falls back to the OpenAI API when no relevant context is found.
3. **RAG pipeline** -- Uses LangChain + ChromaDB + OpenAI embeddings to ingest markdown files and answer questions with source citations.

## Prerequisites

- Python 3.10+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- Node.js / pnpm (for the anse Web UI)

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/zachmarmolejo/Cognition-RAG.git
cd Cognition-RAG

# Create a virtualenv (recommended)
python3 -m venv .venv
source .venv/bin/activate

pip install -r RAG/Project/requirements.txt
pip install "unstructured[md]"
```

### 2. Configure environment variables

Create a `.env` file in the project root (or export the variables):

```bash
# Required
OPENAI_API_KEY=sk-...

# Optional -- all have sensible defaults
# CHROMA_PATH=RAG/Project/chroma
# DATA_PATH=RAG/Project/data/ingest
# CHUNK_SIZE=2000
# CHUNK_OVERLAP=100
# SIMILARITY_THRESHOLD=0.7
# K_RESULTS=5
# MODEL_NAME=gpt-4o-mini
# CORS_ORIGINS=http://localhost:3000,http://localhost:5173
```

### 3. Ingest your documents

Place markdown files in `RAG/Project/data/ingest/`, then build the vector store:

```bash
cd RAG/Project
python3 create_database.py
```

### 4. Start the middleware

```bash
cd ChatAPI/Middleware
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Start the Web UI

Clone the anse Web UI into `ChatAPI/WebUI/`:

```bash
cd ChatAPI/WebUI
git clone https://github.com/anse-app/anse.git
cd anse
pnpm install
pnpm run dev
```

Open `http://localhost:3000` and set the Base URL to `http://127.0.0.1:8000`.

## Running tests

```bash
pip install pytest
pytest
```

## Configuration reference

All parameters live in `RAG/Project/config.py` and are overridable via environment variables:

| Variable | Default | Description |
|---|---|---|
| `CHROMA_PATH` | `RAG/Project/chroma` | ChromaDB persist directory |
| `DATA_PATH` | `RAG/Project/data/ingest` | Source markdown directory |
| `CHUNK_SIZE` | `2000` | Text splitter chunk size |
| `CHUNK_OVERLAP` | `100` | Overlap between chunks |
| `SIMILARITY_THRESHOLD` | `0.7` | Minimum relevance score |
| `K_RESULTS` | `5` | Number of similar docs to retrieve |
| `MODEL_NAME` | `gpt-4o-mini` | OpenAI chat model |
| `CORS_ORIGINS` | `http://localhost:3000,http://localhost:5173` | Allowed CORS origins (comma-separated) |

## Credits

- Web UI: [anse](https://github.com/anse-app/anse)
- RAG tutorial base: [pixegami/langchain-rag-tutorial](https://github.com/pixegami/langchain-rag-tutorial)

## License

[MIT](LICENSE)
