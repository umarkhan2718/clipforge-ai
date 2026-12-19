---
title: Clipforge
emoji: 🎬
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Turn long videos into vertical AI clips automatically
---

# Clipforge

Self-serve AI clipping: upload a long video (podcast, stream, interview),
the built-in AI transcribes it, finds the best moments, renders vertical
9:16 clips with burned-in captions, and you download them — all automatic,
no manual handling.

## Plans

| Plan | Price | Clips/month | Export |
|---|---|---|---|
| Free | $0 | 3 | 720p, Clipforge watermark |
| Creator | $9/mo | 30 | 1080p, no watermark |
| Pro | $19/mo | 100 | 1080p, no watermark, priority processing |

Payments run through Polar. Users check out with the same email they use in
the studio; the app verifies the subscription via the Polar API and unlocks
credits automatically.

## How it works

1. User enters email → `POST /api/plan-check` verifies plan + credits.
2. User uploads a video (≤500MB) → `POST /api/jobs` creates a background job.
3. Pipeline: FFmpeg audio extraction → Groq Whisper transcription →
   Groq LLM moment scoring (heuristic fallback) → FFmpeg 9:16 crop +
   caption burn-in (+ watermark on Free).
4. Frontend polls `GET /api/jobs/{id}` and shows clip previews + downloads.
5. Source uploads are deleted after processing; clip files expire after
   24 hours. Monthly credits are tracked per email in SQLite.

Only clip content you own or have permission to use.

## Environment variables (set as Space secrets)

| Variable | Required | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Yes | Groq Whisper transcription + LLM scoring (free tier at console.groq.com) |
| `POLAR_ACCESS_TOKEN` | For paid plans | Polar organization access token for subscription checks. Without it, everyone is on Free and the UI says verification isn't configured — paid plans are never faked. |
| `CLIPFORGE_TEST_TRANSCRIPT` | No | Path to transcript JSON; skips Groq (local testing only) |
| `DATA_DIR` | No | Jobs/SQLite directory (default `./data`) |
| `MAX_UPLOAD_MB` | No | Upload cap (default 500) |
| `JOB_TTL_HOURS` | No | Hours before job files expire (default 24) |

## Run locally

```bash
cd app
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
GROQ_API_KEY=your_key .venv/bin/uvicorn main:app --host 0.0.0.0 --port 7860
# open http://localhost:7860
```

Local test without a Groq key (uses a fixture transcript):

```bash
CLIPFORGE_TEST_TRANSCRIPT=/path/to/transcript.json \
  .venv/bin/uvicorn main:app --port 7860
```

## Deploy on Hugging Face Spaces

1. Create a new Space with SDK **Docker**.
2. Push this folder's contents to the Space repo.
3. In Space **Settings → Variables and secrets**, add `GROQ_API_KEY` and
   `POLAR_ACCESS_TOKEN` as secrets.
4. The Space builds the Dockerfile and serves on port 7860.

Note: free Spaces have ephemeral storage — SQLite credits and job files reset
on rebuild/restart. That's acceptable for launch; move `DATA_DIR` to
persistent storage (or swap SQLite for a hosted DB) once revenue covers it.
