# AI CPQ Assistant

FastAPI assistant for configuration and pricing questions.

`POST /ingest` takes a policy or rules document, chunks it, and stores embeddings in Postgres with pgvector. `POST /ask` retrieves the nearest chunks and answers from that context, returning the source title and a snippet with the answer. If nothing has been ingested, the request fails instead of answering from the model alone. The prompt tells the model to say what is missing when the retrieved context is not enough.

## Stack

Python, FastAPI, PostgreSQL, pgvector, OpenAI embeddings (`text-embedding-3-small`) and chat (`gpt-4o-mini` by default). `docker-compose.yml` starts `pgvector/pgvector:pg16` with database `cpq_ai`.

## Setup

```bash
docker compose up -d
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-your-key
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/cpq_ai
uvicorn main:app --reload
```

## API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| `POST` | `/ingest` | `title`, `content` | `document_id`, `chunks_indexed` |
| `POST` | `/ask` | `question`, optional `top_k` | `answer`, `sources` |
