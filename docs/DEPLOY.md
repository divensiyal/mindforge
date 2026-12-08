# Deploying MindForge

The API runs on **Render** (Docker, free plan) and the dashboard on **Vercel** (static site, free). Every push to `main` redeploys both. GitHub Actions runs the tests and builds the Docker image first.

## 0. Get an LLM key (optional but recommended)

Without a key the deployed app runs in demo mode. For real results, create a free API key at <https://console.groq.com> and pick a current model from Groq's model list. Any OpenAI-compatible provider works the same way.

Never commit the key. It goes only into Render's dashboard.

## 1. API on Render

1. Sign in at <https://render.com> with GitHub.
2. **New > Blueprint**, pick `divensiyal/mindforge`. Render reads `render.yaml`.
3. Fill the secret values it asks for:
   - `MINDFORGE_LLM_API_KEY`: your Groq key
   - `MINDFORGE_LLM_MODEL`: the model id you picked
   - `MINDFORGE_CORS_ORIGINS`: leave `*` for now, set it to your Vercel URL after step 2
4. **Apply**. The first build takes a few minutes. When it's live, open
   `https://<your-service>.onrender.com/health`. You should see `"llm_configured": true`.

Free Render services sleep after a period of no traffic and take up to a minute to wake on the next request. The dashboard shows "Waking the server…" during that time.

## 2. Dashboard on Vercel

1. Sign in at <https://vercel.com> with GitHub, **Add New > Project**, import `divensiyal/mindforge`.
2. Set **Root Directory** to `frontend`. Vercel detects Vite.
3. Add the environment variable `VITE_API_URL` = your Render URL (no trailing slash).
4. **Deploy**.

## 3. Lock CORS

Back in Render, set `MINDFORGE_CORS_ORIGINS` to the Vercel URL (e.g. `https://mindforge-divensiyal.vercel.app`). After that, only your dashboard can call the API from a browser.

## Demo protections

| Setting | Default | What it does |
|---|---|---|
| `MINDFORGE_RATE_LIMIT_PER_HOUR` | 10 on Render | Runs per visitor IP per hour on the expensive endpoints (`0` disables) |
| `MINDFORGE_MAX_ITEMS_LIVE` | 20 | Max test questions per run with a real LLM, to stay inside free-tier quotas |
| Document size cap | 200,000 characters | Rejects oversized uploads |

The LLM client retries 429s and 5xx errors with exponential backoff (honouring `Retry-After`), so short provider rate limits slow a run down instead of failing it.

## Run the deployed container locally

```bash
docker compose up --build     # http://localhost:8000/docs
```
