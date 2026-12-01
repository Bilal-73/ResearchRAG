# Deploying by hand in the Azure portal

This is the click-by-click version of `deploy/azure/*.sh`. You build every piece yourself so you see
what each one is. Allow about 1.5–2 hours. Portal labels change now and then. If a button has moved,
look for the same word nearby.

## The services you'll use

| # | Azure service | What it is | Here it runs | Cost/day (approx.) |
|---|---|---|---|---|
| 1 | **Resource group** | A folder for resources. Deleting it deletes everything inside. | `rg-research-rag` | free |
| 2 | **Container Registry (ACR)**, Basic | Your private Docker image store. It can also *build* images. | the API + web images | ~$0.20 |
| 3 | **Container Apps environment** | A shared network and log space that container apps live in | `cae-research-rag` | free |
| 3b | **Log Analytics workspace** | Collects container logs. Created automatically with 3. | logs | < $0.50 |
| 4 | **Container App** `qdrant` | Runs one container with an HTTPS URL, secrets, revisions and scaling | Qdrant vector DB (public Docker Hub image) | ~$1.30 |
| 5 | **Container App** `research-rag-api` | ″ | FastAPI + LangGraph backend | ~$5 |
| 6 | **Container App** `research-rag-web` | ″ | React UI behind nginx | ~$0.60 |
| — | **Cloud Shell** | A browser terminal with `az` and `git` preinstalled | used only to *build* images | free (no storage) |
| — | **Cost Management** | Spending and budget alerts | watching your $200 | free |

Outside Azure, the backend calls **Groq** (chat) and **OpenRouter** (embeddings plus chat fallback) over HTTPS.

```
 Browser ──► research-rag-web ──► research-rag-api ──► qdrant
                (nginx)              │   (secrets: keys)     ▲
                                     ├──► Groq               │ step 5: your laptop
                                     └──► OpenRouter         │ indexes papers here
```

Have these ready before you start: your Groq key, your OpenRouter key, and two random passwords made
on your laptop:

```bash
openssl rand -hex 24     # -> QDRANT KEY   (protects the database)
openssl rand -hex 20     # -> APP KEY      (protects the API)
```

Keep all four in a text file **outside** the repo.

---

## Step 1: Budget alert (2 min, recommended first)

1. In the portal, search for **Cost Management**, then open **Budgets** and click **+ Add**.
2. Scope: your subscription. Amount: `20` (USD). Alert at 50% and 100% to your email.

You'll get an email well before anything surprising happens.

## Step 2: Resource group

1. Search for **Resource groups** and click **+ Create**.
2. Name: `rg-research-rag`. Region: **East US**. Groq and OpenRouter are US-hosted, so a US region keeps LLM calls fast.
3. Click **Review + create**, then **Create**.

Use this resource group and region for everything below.

## Step 3: Container Registry

1. Search for **Container registries** and click **+ Create**.
2. Resource group: `rg-research-rag`. Registry name: something unique and lowercase, e.g. `researchrag<yourinitials>`.
3. Location: East US. Pricing plan: **Basic**.
4. Click **Review + create**, then **Create**.
5. When it's done, open the registry and go to **Settings → Access keys**. Turn on **Admin user**.
   That lets Container Apps pull images with a username and password. Production setups use a
   managed identity instead.

## Step 4: Qdrant (first container app + the environment)

1. Search for **Container Apps** and click **+ Create → Container App**.
2. **Basics** tab:
   - Resource group: `rg-research-rag`. Name: `qdrant`. Region: East US.
   - Container Apps environment: **Create new**, name `cae-research-rag`, plan **Consumption only**.
     This also creates the Log Analytics workspace.
3. **Container** tab:
   - Untick **Use quickstart image**.
   - Image source: **Docker Hub or other registries**. Image type: **Public**.
   - Registry login server: `docker.io`. Image and tag: `qdrant/qdrant:latest`.
   - CPU and memory: **0.5 cores, 1 Gi**.
   - Environment variables: add `QDRANT__SERVICE__API_KEY`, source **Manual entry**, value = your **QDRANT KEY**.
     (Step 7 shows the proper secret way.)
4. **Ingress** tab:
   - Ingress **Enabled**, traffic **Accepting traffic from anywhere**, type **HTTP**.
   - Target port **6333**.
5. Click **Review + create**, then **Create**. This takes a few minutes the first time because it also builds the environment.
6. **Important:** open the `qdrant` app and go to **Application → Scale** (or "Scale and replicas"). Set
   **Min replicas 1, Max replicas 1**, then save. The default minimum is 0, which means the app scales
   to zero when idle and *wipes the index*. Qdrant keeps its data inside the container.
7. **Check:** on the app's **Overview**, copy the **Application Url**. Open `<that url>/dashboard`, enter
   your QDRANT KEY, and you should see an empty Collections page.

## Step 5: Index 2 papers into it, from your laptop

In `backend/.env` set the keys, and point Qdrant at Azure. `:443` is required.

```
GROQ_API_KEY=...
OPENROUTER_API_KEY=...
QDRANT_URL=https://<qdrant-application-url-without-https>:443
QDRANT_API_KEY=<QDRANT KEY>
REDIS_CACHE_ENABLED=false
```

Then:

```bash
cd ~/Downloads/ResearchRAG/backend
sudo apt install -y python3-venv
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements-ingest.txt
.venv/bin/python scripts/download_corpus.py --limit 2
.venv/bin/python scripts/run_ingestion.py --force --limit 2
```

**Check:** refresh the Qdrant dashboard. A collection named `arxiv_papers` should be there, with points in it.

Ingestion rewrote `backend/data/arxiv_manifest.json` (the paper titles). Push the code so Cloud Shell
can build from it:

```bash
cd ~/Downloads/ResearchRAG
git add -A && git commit -m "Groq/OpenRouter providers + Azure deployment" && git push
```

`.env` is git-ignored, so your keys are **not** pushed. Run `git status` first to confirm.

## Step 6: Build the API image (Cloud Shell)

1. Click the **>_** icon in the portal's top bar. Choose **Bash**, then **No storage account required**.
   Pick your subscription and click **Apply**.
2. Run:

```bash
git clone https://github.com/Bilal-73/ResearchRAG && cd ResearchRAG
az acr build -r <your-registry-name> -t research-rag-api:v1 backend
```

`az acr build` uploads the `backend/` folder and runs its `Dockerfile` *inside the registry*. The
first build takes about 5–10 minutes because of PyTorch and the reranker model.

If the repo is private, `git clone` asks for your GitHub username and a personal access token as the password.

**Check:** in your registry, open **Services → Repositories**. You should see `research-rag-api` with tag `v1`.

## Step 7: The API container app (and secrets, properly)

1. Go to **Container Apps** and click **+ Create → Container App**.
2. Name: `research-rag-api`. Environment: the existing `cae-research-rag`.
3. **Container** tab:
   - Image source: **Azure Container Registry**. Pick your registry, image `research-rag-api`, tag `v1`.
   - CPU and memory: **2 cores, 4 Gi**. Torch and the reranker need it.
   - Environment variables (all **Manual entry**; none of these is secret):

     | Name | Value |
     |---|---|
     | `LLM_PROVIDER` | `groq` |
     | `EMBEDDING_PROVIDER` | `openrouter` |
     | `QDRANT_URL` | same as in your `.env` (with `:443`) |
     | `REDIS_CACHE_ENABLED` | `false` |
     | `TRUST_FORWARDED_FOR` | `true` |
     | `CORS_ORIGINS` | `*` (narrowed in step 9) |

4. **Ingress** tab: Enabled, from anywhere, HTTP, target port **8000**.
5. Click **Review + create**, then **Create**.
6. Open the app and go to **Settings → Secrets**. Click **+ Add** four times:

   | Key | Value |
   |---|---|
   | `groq-key` | your Groq key |
   | `openrouter-key` | your OpenRouter key |
   | `qdrant-key` | QDRANT KEY |
   | `api-keys` | APP KEY |

7. Go to **Application → Containers** (or "Revisions and replicas", then **Edit and deploy**). Select the
   container and add these environment variables, each with source **Reference a secret**:

   | Name | Secret |
   |---|---|
   | `GROQ_API_KEY` | `groq-key` |
   | `OPENROUTER_API_KEY` | `openrouter-key` |
   | `QDRANT_API_KEY` | `qdrant-key` |
   | `API_KEYS` | `api-keys` |

   Save, then click **Create**. This creates a **new revision**. Look at **Revisions** to see the old and new one.
8. Go to **Scale** and set **Min 1, Max 1**. Conversation memory lives in the process, so keep exactly one replica.
9. **Check:** open `<api url>/health` and wait about a minute after each new revision. Then open
   `<api url>/docs`, click **Authorize**, paste the APP KEY, and try **POST /chat** with
   `{"message": "What are these papers about?"}`.

   If health says something is `down`, open **Monitoring → Log stream**. It's usually a mistyped key.

## Step 8: Build and run the web UI

In Cloud Shell, inside `ResearchRAG`:

```bash
az acr build -r <your-registry-name> -t research-rag-web:v1 frontend \
  --build-arg VITE_API_BASE_URL=https://<api-application-url-without-https> \
  --build-arg VITE_API_KEY=<APP KEY>
```

Vite bakes these values into the JavaScript at build time. That's why they are build arguments rather
than environment variables. It also means the APP KEY is visible to anyone who opens the site. That's
acceptable for practice; the API's rate limiter is the real guard.

Then create a container app: name `research-rag-web`, same environment. Image from ACR `research-rag-web:v1`.
CPU and memory **0.25 / 0.5 Gi**. Ingress from anywhere, target port **80**. After creating it, set Scale to **Min 1, Max 1**.

## Step 9: Lock CORS to the UI

1. Open `research-rag-api` and go to **Containers → Edit and deploy**.
2. Change `CORS_ORIGINS` to the web app's URL, e.g. `https://research-rag-web.<something>.eastus.azurecontainerapps.io`, with no trailing slash.
3. Click **Create**. That makes another new revision.

**Done.** Open the web app's URL and ask a question.

## Step 10: Explore what you built

- **Revisions:** every configuration change made a new one, and you can switch traffic between them.
- **Log stream** and **Logs** (Log Analytics). Try this query:
  `ContainerAppConsoleLogs_CL | where ContainerAppName_s == "research-rag-api" | take 50`
- **Metrics:** CPU, memory, requests and replica count.
- **Resource group → Resource visualizer:** a diagram of everything you created.
- **Cost Management → Cost analysis**, filtered to `rg-research-rag`. It updates a few hours behind.

## Step 11: Delete everything (before your credit expires on 3 Dec)

1. Go to **Resource groups → rg-research-rag → Delete resource group**.
2. Type the name and click **Delete**.

That removes all six services in one go. Also delete the budget (step 1) if you like. Your code and
`.env` on your laptop are untouched.

## If something goes wrong

| Symptom | Fix |
|---|---|
| Qdrant dashboard shows an empty collection list later | It restarted, or min replicas was 0. Set min 1 and re-run step 5's ingestion command |
| API `/health` is down after creating it | Expected until step 7.7 adds the keys. After that, check the Log stream |
| `401 unauthorized` from the API | Send header `X-API-Key: <APP KEY>`, or click Authorize in `/docs` |
| `429` / rate limit in logs | Free-tier limit. Groq resets within a minute; OpenRouter allows 50 requests/day |
| CORS error in the browser | `CORS_ORIGINS` must exactly match the web URL: `https://`, no trailing `/` |
| `az acr build` fails during `pip install` | Run it again. Download hiccups are common |
