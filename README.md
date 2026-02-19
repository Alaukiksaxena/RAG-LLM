# RAG-LLM

A retrieval-augmented generation (RAG) system for searching and querying internal documentation. Point it at a folder of Markdown or HTML files, and it gives you a natural-language search interface backed by vector similarity and an LLM.

The system is designed to be flexible about where the intelligence comes from. You can run everything locally (embeddings via sentence-transformers, LLM via llama.cpp) or use OpenAI's API, or mix and match. Switching between providers is a single environment variable change with no code modifications needed.


## How It Works

The pipeline has two stages:

**Ingestion** parses your wiki files (Markdown and HTML), splits them into overlapping chunks, generates vector embeddings for each chunk, and stores everything in a Qdrant vector database. Each chunk retains metadata about where it came from, so the system can link back to source documents.

**Search** takes a natural language question, embeds it using the same model that was used during ingestion, finds the most similar chunks in Qdrant, and passes those chunks as context to an LLM. The LLM synthesizes an answer with inline citations, and the response includes ranked source links so you can verify the information yourself.

The frontend is a single HTML page that talks to the FastAPI backend. Nothing fancy, just a search box and results.


## Project Structure

```
wiki-rag-mvp/
    backend/
        __init__.py
        config.py            # Central configuration, reads from .env
        local_models.py      # Hybrid model manager (local + OpenAI)
        main.py              # FastAPI application and search endpoints
        ingest_wiki.py       # Wiki parsing, chunking, and Qdrant ingestion
    frontend/
        index.html           # Search interface
    notebooks/
        01_hosting_rag.ipynb  # Experimentation notebook
    models/                   # Local model files go here (not tracked in git)
    .env                      # Your configuration (not tracked in git)
    pyproject.toml
    requirements.txt
```


## Prerequisites

You need Python 3.10 or newer and a running Qdrant instance.

**Qdrant** is the vector database. The simplest way to run it locally is through Docker:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

If you prefer, you can also run Qdrant natively or use their cloud offering. The application just needs to reach it on the configured host and port.


## Setup

Clone the repo and install dependencies. The project uses `uv` for dependency management, but pip works too:

```bash
# with uv
uv sync

# or with pip
pip install -r requirements.txt
```

Copy the example environment file and fill in your values:

```bash
cp .env.example .env
```

Open `.env` and configure it for your setup. The key decisions are where your wiki files live and whether you want to use local models or OpenAI. See the configuration section below for details.


## Configuration

All configuration is done through environment variables in the `.env` file.

**Wiki settings** tell the system where to find your documents and how to construct links back to them:

```
WIKI_PATH=/path/to/your/wiki/files
WIKI_BASE_URL=https://your-wiki-domain.com
```

`WIKI_PATH` should point to a directory containing `.md` and/or `.html` files. The system searches recursively, so subdirectories are fine.

**Model provider selection** controls whether embeddings and LLM inference happen locally or through OpenAI:

```
USE_LOCAL_EMBEDDINGS=true
USE_LOCAL_LLM=true
```

Set both to `false` if you just want to use OpenAI. Set both to `true` for a fully local setup. Or mix them, for example local embeddings with OpenAI for generation, which gives you fast cheap embeddings with a stronger language model.

**OpenAI settings** (only needed if using OpenAI for either embeddings or LLM):

```
OPENAI_API_KEY=your-key-here
```

**Local model settings** (only needed if using local models):

```
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
LLM_MODEL_PATH=models/Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf
```

The embedding model downloads automatically on first run (about 1.3 GB). The LLM needs to be downloaded manually, see below.

**Qdrant settings** default to localhost:6333 but can be pointed elsewhere:

```
QDRANT_HOST=localhost
QDRANT_PORT=6333
COLLECTION_NAME=wiki_docs
```


## Running Locally

This is the simplest setup. Everything runs on your own machine.

### Step 1: Download a local LLM (if using local inference)

If you set `USE_LOCAL_LLM=true`, you need a GGUF model file. The project is configured for Llama 3.1 8B by default:

```bash
mkdir -p models
huggingface-cli download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
    Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf \
    --local-dir models
```

This is a roughly 5 GB download. The Q5_K_M quantization is a good balance between quality and resource usage. If you have less RAM, look for Q4 variants instead.

If you are on an Apple Silicon Mac, the system uses Metal for GPU acceleration automatically. On other hardware, you may need to adjust the device settings in `local_models.py` (the embedding model defaults to `mps` for Metal, and llama.cpp uses GPU layers via `n_gpu_layers=-1`).

### Step 2: Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### Step 3: Ingest your documents

```bash
python -m backend.ingest_wiki
```

This reads all Markdown and HTML files from your configured `WIKI_PATH`, chunks them, generates embeddings, and uploads everything to Qdrant. Progress bars will show you how it is going. On a typical wiki with a few hundred pages, this takes a couple of minutes with local embeddings or about a minute with OpenAI.

### Step 4: Start the API server

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

### Step 5: Open the frontend

Open `frontend/index.html` in your browser. It connects to `http://localhost:8000` by default. Type a question and hit search.

You can also query the API directly:

```bash
curl -X POST http://localhost:8000/search \
    -H "Content-Type: application/json" \
    -d '{"query": "How do I set up the development environment?"}'
```


## Running on a Remote Server

If you want the RAG system running on a server so multiple people can access it, or because the server has more resources, the setup is essentially the same. A few things to keep in mind:

**SSH into your server** and follow the same setup steps above. Make sure Docker is available for Qdrant, or point the configuration at a Qdrant instance running elsewhere.

**Accessing the API from your local machine.** If the server is not directly exposed to the network, you can use SSH port forwarding:

```bash
ssh -L 8000:localhost:8000 user@your-server
```

This forwards your local port 8000 to the server's port 8000, so you can still open the frontend locally and it will talk to the remote API.

**If the server is accessible on the network**, update the `API_URL` in `frontend/index.html` to point to the server's address instead of `localhost`. You may also want to put a reverse proxy (nginx, caddy) in front of the FastAPI server for TLS and proper production hosting.

**Running as a background service.** For a persistent setup, consider running the API under a process manager:

```bash
# simple background approach
nohup uvicorn backend.main:app --host 0.0.0.0 --port 8000 &

# or with systemd, screen, tmux, etc.
```

**GPU considerations.** If the server does not have a Mac GPU (Metal), you will want to adjust the device configuration. For NVIDIA GPUs, the embedding model should use `cuda` instead of `mps` in `local_models.py`. For CPU-only servers, using OpenAI for both embeddings and LLM is the more practical choice.


## API Endpoints

`GET /` returns basic status and which model providers are currently active.

`GET /health` checks connectivity to Qdrant and returns collection info.

`POST /search` is the main endpoint. Send a JSON body with `query` (string) and optionally `top_k` (integer, default 15) to control how many chunks are retrieved. Returns a synthesized answer with citations and a ranked list of source documents.


## Switching Between Providers

One of the main design goals is that you can switch between local and cloud models without changing any code.

To go from local to OpenAI, just change the environment variables:

```
USE_LOCAL_EMBEDDINGS=false
USE_LOCAL_LLM=false
OPENAI_API_KEY=your-key-here
```

And restart the server. Going the other direction works the same way.

There is one important caveat: if you change the embedding provider, you need to re-run ingestion. The embeddings from `bge-large-en-v1.5` and OpenAI's `text-embedding-3-small` have different dimensions and live in different vector spaces, so they are not interchangeable. The system handles this automatically by detecting the embedding dimension when creating the Qdrant collection, but you do need to re-ingest.

The LLM provider can be switched freely without re-ingestion since it only affects the answer generation step.


## Notes and Limitations

The chunking strategy uses a fixed window of 600 words with 100 words of overlap. This works reasonably well for most wiki-style documentation but is not optimized for very short pages or extremely long single documents. Files are capped at 50 chunks to keep things manageable.

The reranking step in the search endpoint is fairly simple. It counts how many times each source was cited in the LLM's answer and promotes heavily-cited sources to the top of the list. This is a heuristic, not a learned reranker.

The frontend is intentionally minimal. It is a single static HTML file with no build step, no framework, no dependencies. If you want something more polished, it should be straightforward to replace it with whatever frontend stack you prefer since the API is just REST/JSON.

The wiki URL construction in `main.py` includes some path cleanup logic that was written for a specific wiki structure. You may need to adjust the `create_wiki_link` function in `ingest_wiki.py` and the URL normalization in the search endpoint to match your wiki's URL scheme.


## License

MIT
