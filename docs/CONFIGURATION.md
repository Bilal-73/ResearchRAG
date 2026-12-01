# Configuration

Both apps are configured only through environment files, which are **never committed**.

| App | Template (committed) | Your copy (git-ignored) | Read by |
|---|---|---|---|
| Backend | `backend/.env.example` | `backend/.env` | `backend/config/settings.py`. Nothing else reads `os.environ`. |
| Frontend | `frontend/.env.example` | `frontend/.env.local` | Vite, at **build time** (`import.meta.env`) |

A real environment variable always overrides the value in the file.

## Backend

**Required.** With the default providers (chat on Groq, embeddings on OpenRouter):

| Variable | Example | Notes |
|---|---|---|
| `GROQ_API_KEY` | `gsk_...` | Secret. Free at console.groq.com |
| `OPENROUTER_API_KEY` | `sk-or-...` | Secret. Free at openrouter.ai/keys. Used for embeddings and as the chat fallback |

**Providers.** Groq has no embeddings API, so chat and embeddings are chosen separately:

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDER` | `groq` | `groq`, `openrouter` or `azure` |
| `EMBEDDING_PROVIDER` | `openrouter` | `openrouter`, `local` (sentence-transformers on CPU, no rate limit) or `azure` |
| `GROQ_CHAT_MODEL` / `GROQ_FAST_MODEL` | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | The fast model handles intent, planning, rewrite, HyDE and grading |
| `GROQ_REASONING_EFFORT` | `low` | gpt-oss reasons before answering; `low` keeps that cheap |
| `LLM_REASONING_TOKEN_HEADROOM` | `512` | Added to each step's `max_tokens` so hidden reasoning can't starve the answer |
| `OPENROUTER_EMBEDDING_MODEL` | `nvidia/nemotron-3.5-embed-1b:free` | Changing it means re-ingesting (vectors from different models don't mix) |
| `OPENROUTER_FALLBACK_MODEL` / `LLM_FALLBACK_ENABLED` | `openrouter/free` / `true` | Answers on the same call when Groq fails or rate-limits |
| `AZURE_OPENAI_*` | unset | Only needed when a provider is `azure` |

Free-tier limits to plan around: Groq is limited per model (roughly 30 requests/min, 1K/day and 8K tokens/min for gpt-oss-120b). All OpenRouter `:free` models share one cap of 50 requests/day, or 1,000/day after a one-time $10 credit purchase.

**Everything else has a working default.** Grouped by purpose:

| Group | Variables | Defaults |
|---|---|---|
| Qdrant | `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION_NAME` | `http://localhost:6333`, empty, `arxiv_papers` |
| Corpus | `HF_DATASET_REPO`, `HF_DATASET_SUBDIR`, `OPEN_RAGBENCH_DIR`, `CORPUS_MANIFEST_PATH` | `vectara/open_ragbench`, `pdf/arxiv`, `data/open_ragbench`, `data/arxiv_manifest.json` |
| Ingestion | `CHUNK_MAX_TOKENS`, `CHUNK_OVERLAP_PARAGRAPHS`, `SKIP_REFERENCE_SECTIONS`, `CAPTION_FIGURES` | `400`, `1`, `true`, `false` |
| Vision model | `VLM_API_BASE`, `VLM_API_KEY`, `VLM_MODEL_NAME` | Ollama at `http://localhost:11434/v1`, used only with `CAPTION_FIGURES=true` |
| Retrieval | `RETRIEVAL_TOP_K`, `RERANK_TOP_K`, `RERANKER_MODEL` | `20`, `5`, `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Techniques | `ENABLE_QUERY_REWRITE`, `ENABLE_HYDE`, `ENABLE_RERANKER`, `ENABLE_PLANNER`, `MAX_SUB_QUESTIONS`, `ENABLE_CONTEXT_GRADING`, `ENABLE_GROUNDEDNESS_CHECK`, `MAX_RETRIEVAL_RETRIES` | all `true`; `3`; `1` |
| Memory | `MEMORY_MAX_TURNS`, `CHECKPOINT_BACKEND`, `CHECKPOINT_PATH`, `CLASSIFIER_MIN_CONFIDENCE` | `6`, `memory`, `data/state/checkpoints.sqlite`, `0.5` |
| Guardrails | `PII_REDACTION_ENABLED`, `PII_BACKEND`, `INJECTION_GUARD_ENABLED`, `SELF_HARM_GUARD_ENABLED`, `HAZARD_GUARD_ENABLED`, `REFERENCE_CHECK_ENABLED`, `MAX_INPUT_CHARS` | all `true`; `regex`; `1500` |
| Rate limits & resilience | `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_HOUR`, `GLOBAL_RATE_LIMIT_PER_MINUTE`, `LLM_MAX_RETRIES`, `LLM_MAX_CONCURRENCY`, `LLM_TIMEOUT_SECONDS` | `10`, `100`, `60`, `4`, `4`, `60` |
| Live scoring | `ENABLE_INFERENCE_SCORING` | `true`. This only allows a request to opt in with `"score": true`. It never scores every request. |
| HTTP | `API_KEYS`, `CORS_ORIGINS`, `TRUST_FORWARDED_FOR` | empty (**no auth**), `*`, `false` |
| Cache | `REDIS_URL`, `REDIS_CACHE_ENABLED` | `redis://localhost:6379/0`, `true` |
| Logging | `LOG_LEVEL` | `INFO` |

`backend/.env.example` documents each variable inline. `backend/config/settings.py` is the authoritative list.

Most technique toggles can also be overridden **per request** through `options` in `POST /v1/chat`, and
from the frontend's **Pipeline** menu. That makes A/B comparisons possible without a restart.

## Frontend

| Variable | Default | Notes |
|---|---|---|
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Where the backend listens |
| `VITE_API_KEY` | empty | Sent as `X-API-Key`. Needed only when the backend sets `API_KEYS`. |

> **`VITE_*` values are compiled into the JavaScript bundle.** Anyone who loads the built site can read
> `VITE_API_KEY`. Use it for local development keys only. A real deployment should put the API behind a
> server-side proxy that holds the key.

Restart `npm run dev` after changing `.env.local`.

## Production checklist

- [ ] `API_KEYS` set (comma-separated, long random values)
- [ ] `CORS_ORIGINS` set to the exact frontend origin, not `*`
- [ ] `TRUST_FORWARDED_FOR=true` **only** if a trusted reverse proxy sets `X-Forwarded-For`
- [ ] `CHECKPOINT_BACKEND=sqlite` (or a shared store) if you run more than one worker
- [ ] `QDRANT_API_KEY` set if Qdrant is reachable from outside the host
- [ ] Rate limits sized to your LLM provider's quota
- [ ] `/health` shows `auth: ok`
