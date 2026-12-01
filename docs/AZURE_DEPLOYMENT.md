# Deploying to Azure (Ubuntu walkthrough)

A short-lived, learning-sized deployment: run it for a day, explore it, then delete it.
LLM calls go to **free** Groq and OpenRouter APIs; Azure only hosts the containers.

```
                 Azure resource group: rg-research-rag
 ┌──────────────────────────────────────────────────────────────────────┐
 │  Container Registry (Basic)   ◄── az acr build (images built in Azure)│
 │                                                                       │
 │  Container Apps environment  (+ Log Analytics for logs)               │
 │   ┌──────────────────┐   ┌──────────────────────┐   ┌──────────────┐  │
 │   │ research-rag-web │──►│  research-rag-api    │──►│   qdrant     │  │
 │   │ nginx + React    │   │  FastAPI + LangGraph │   │ vector store │  │
 │   │ 0.25 vCPU        │   │  2 vCPU / 4 GiB      │   │ 0.5 vCPU     │  │
 │   └──────────────────┘   └──────────┬───────────┘   └──────▲───────┘  │
 └─────────────────────────────────────┼──────────────────────┼──────────┘
                                       ▼                      │
                     Groq (chat)  ·  OpenRouter (embeddings,  │ ingestion runs on
                                     chat fallback)           │ your laptop (step 2)
```

| Piece | What it teaches you |
|---|---|
| **Resource group** | Azure's folder for resources. Deleting it deletes everything inside. |
| **Container Registry (ACR)** | A private Docker registry. `az acr build` builds the image *in Azure*, so you don't need Docker locally. |
| **Container Apps environment** | A shared network and log workspace for several apps. |
| **Container App** | Runs one container with HTTPS ingress, secrets, revisions and scaling. |
| **Secrets → `secretref:`** | API keys are stored as app secrets and injected as environment variables. They never go into the image. |

## 0. Cost and timing

Rough estimate for everything running: **about $5–8 per day** (backend 2 vCPU/4 GiB ≈ $5, Qdrant ≈ $1.5,
frontend ≈ $0.5, registry ≈ $0.2, logs < $0.5). That's small against $200 of credit. Check real spend in
**Portal → Cost Management → Cost analysis**. It lags a few hours.

**Run `./teardown.sh` before your credit expires.** It's the only step that stops billing.

## 1. One-time setup on Ubuntu

```bash
# Azure CLI (+ the Container Apps extension the scripts add automatically)
curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
az login                      # opens a browser; pick the subscription with your credit
az account show -o table      # confirm it's the right one

# Python venv support (Ubuntu's python3 is fine, 3.10–3.12)
sudo apt install -y python3-venv python3-pip curl openssl
```

Docker and Node are **not** needed. Both images are built in Azure.

## 2. Get the free API keys

| Key | Where | Used for |
|---|---|---|
| `GROQ_API_KEY` | https://console.groq.com/keys | All chat (`openai/gpt-oss-120b` + `openai/gpt-oss-20b`) |
| `OPENROUTER_API_KEY` | https://openrouter.ai/keys | Embeddings (`nvidia/nemotron-3.5-embed-1b:free`) and the chat fallback |

```bash
cd ResearchRAG/backend
cp .env.example .env
nano .env                     # paste both keys; leave the rest as is
```

**Free-tier limits.** These are the only real constraint:

- **OpenRouter:** 50 requests/day across *all* `:free` models. Indexing a paper uses about 1 request, and each question uses about 1 more for its embedding. If you run out, set `EMBEDDING_PROVIDER=local` in `.env`. That runs `bge-small-en-v1.5` on CPU with no limit. Then re-run steps 2 and 3, because the vectors must match.
- **Groq:** limited per model, around 30 requests/min and ~8K tokens/min for gpt-oss-120b. One question makes 5–8 LLM calls, so ask one question at a time. If Groq returns 429, OpenRouter answers automatically.

## 3. Deploy, step by step

All scripts live in `deploy/azure/`. Settings such as names, region, sizes and paper count are in
`deploy/azure/config.sh`. Generated values (registry name, URLs, keys) are saved to
`deploy/azure/.state`, which is git-ignored.

```bash
cd ResearchRAG/deploy/azure
chmod +x *.sh          # make the scripts executable (once)
```

### Step 1: infrastructure + Qdrant (~5 min)

```bash
./1_infra.sh
```

This creates the resource group, the registry, the Container Apps environment, and Qdrant with a
random API key. Explore it in the portal: **Resource groups → rg-research-rag**.

> Qdrant keeps its data *inside the container*. That's fine for a day. If the app restarts, the index
> is empty again, so re-run step 2. A production deployment would use Qdrant Cloud or a managed disk.

### Step 2: index papers from your laptop (~3–5 min)

```bash
./2_ingest.sh        # 2 papers by default (INGEST_PAPERS in config.sh)
./2_ingest.sh 5      # or choose a number
```

This makes `backend/.venv`, installs CPU-only PyTorch and the dependencies, downloads the papers from
Hugging Face, and indexes them into the **Azure** Qdrant over HTTPS. It also rewrites
`backend/data/arxiv_manifest.json`, which step 3 bakes into the image.

### Step 3: the API (~10 min on the first build)

```bash
./3_backend.sh
```

1. `az acr build` uploads `backend/` and runs `backend/Dockerfile` in Azure. That installs torch and
   pre-downloads the reranker model.
2. It creates the container app with your keys as **secrets**, plus a generated `API_KEYS` value so the
   API isn't open to the internet.
3. It waits for `/health` and prints the URL and API key.

Try it: open `<API_URL>/docs`, click **Authorize**, paste the key, then run `POST /chat`.

### Step 4: the web UI (~3 min)

```bash
./4_frontend.sh
```

This builds the React app with the API URL compiled in, serves it with nginx, and restricts the API's
CORS to that one origin. Open the printed URL.

> `VITE_API_KEY` is compiled into the JavaScript, so anyone who opens the site can read it. That's
> acceptable for a practice deployment. The API's rate limiter is the real protection.

## 4. Look around

```bash
./status.sh                                                           # apps, URLs, health, collections
az containerapp logs show -n research-rag-api -g rg-research-rag --follow   # live logs
az containerapp revision list -n research-rag-api -g rg-research-rag -o table
```

In the portal, open **research-rag-api** and look at:

- **Revisions:** every `./3_backend.sh` run creates a new one.
- **Secrets**
- **Log stream**
- **Metrics:** CPU, memory and requests.

**Changing code or settings:** edit the code or `backend/.env`, then re-run `./3_backend.sh`. You get a
new image tag and a new revision with zero downtime. If you change the embedding model or provider,
run `./2_ingest.sh` first.

## 5. Tear down

```bash
./teardown.sh        # asks you to type the resource-group name, then deletes everything
az group exists -n rg-research-rag     # "false" once deletion finishes
```

Your code, `backend/.env` and the downloaded corpus stay on your laptop.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `az: command not found` | Install the CLI (section 1) and open a new terminal |
| `MissingSubscriptionRegistration` | Step 1 registers the providers. Wait a minute and re-run it |
| Step 3 build fails on `pip install` | Re-run it. Transient PyPI/PyTorch download errors are common |
| `/health` shows `agent: down` | Run `az containerapp logs show ... --tail 100`. Usually a missing or wrong key in `backend/.env`. Fix it and re-run step 3 |
| Answers say there are no papers | Qdrant restarted and lost its data. Re-run `./2_ingest.sh` |
| `429` / "rate limit" in logs | Free-tier limit. Wait a minute (Groq) or until tomorrow (OpenRouter's 50/day), or switch to `EMBEDDING_PROVIDER=local` |
| Browser shows a CORS error | Step 4 restarts the API with the new CORS setting. Wait ~1 minute and reload |
