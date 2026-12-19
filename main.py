"""Clipforge — self-serve AI long-video-to-clips web app.

FastAPI backend + static frontend. Users upload a video, the built-in
pipeline transcribes/scores/renders vertical clips automatically, and
users download clips according to their plan. No manual handling.

Env vars:
  GROQ_API_KEY              Groq key for Whisper transcription + LLM scoring
  POLAR_ACCESS_TOKEN        Polar organization access token (plan checks)
  CLIPFORGE_TEST_TRANSCRIPT Path to transcript JSON (local testing only)
  CLIPFORGE_TEST_PLAN       Force a plan for local tests; only honoured
                            when CLIPFORGE_TEST_TRANSCRIPT is also set
  DATA_DIR                  Where jobs/SQLite live (default ./data)
  MAX_UPLOAD_MB             Upload cap in MB (default 500)
  JOB_TTL_HOURS             Hours before job files expire (default 24)
"""
import heapq
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import uuid
import zipfile
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import pipeline

BASE_DIR = Path(__file__).parent
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR / "data"))
JOBS_DIR = DATA_DIR / "jobs"
DB_PATH = DATA_DIR / "clipforge.db"
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "500")) * 1024 * 1024
JOB_TTL_SECONDS = int(os.environ.get("JOB_TTL_HOURS", "24")) * 3600
MAX_DURATION_SECONDS = 3 * 3600
ALLOWED_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

ALL_CAPTION_STYLES = ["bold_yellow", "clean_white", "neon_green"]
PLANS = {
    "free": {"name": "Free", "monthly_clips": 3, "watermark": True,
             "width": 720, "height": 1280, "price": 0, "priority": 0,
             "caption_styles": ["bold_yellow"], "bulk_download": False,
             "brand_kit": False},
    "creator": {"name": "Creator", "monthly_clips": 30, "watermark": False,
                "width": 1080, "height": 1920, "price": 9, "priority": 1,
                "caption_styles": ALL_CAPTION_STYLES,
                "bulk_download": False, "brand_kit": False},
    "pro": {"name": "Pro", "monthly_clips": 100, "watermark": False,
            "width": 1080, "height": 1920, "price": 19, "priority": 2,
            "caption_styles": ALL_CAPTION_STYLES,
            "bulk_download": True, "brand_kit": True},
}
CHECKOUTS = {
    "creator": "https://buy.polar.sh/polar_cl_FjmysHANraqvj2c14Iz9SqGRWMlaarjgUEIzj1VuazW",
    "pro": "https://buy.polar.sh/polar_cl_RhHhAXSaTb5RQumlSkYBTuQ322tQjoYOZrfZj0Z2jnx",
}

app = FastAPI(title="Clipforge", docs_url=None, redoc_url=None)
# No CORS middleware: same-origin only by design.

_db_lock = threading.Lock()


def db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with _db_lock, db() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS usage (
            email TEXT, month TEXT, clips_used INTEGER DEFAULT 0,
            PRIMARY KEY (email, month))""")
        conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, email TEXT, plan TEXT, status TEXT,
            progress INTEGER DEFAULT 0, message TEXT DEFAULT '',
            requested INTEGER DEFAULT 0, clips_json TEXT DEFAULT '[]',
            created_at REAL, expires_at REAL)""")
        cols = {r["name"] for r in
                conn.execute("PRAGMA table_info(jobs)").fetchall()}
        for col, ddl in (("stage", "TEXT DEFAULT ''"),
                         ("caption_style", "TEXT DEFAULT 'bold_yellow'"),
                         ("brand_text", "TEXT DEFAULT ''")):
            if col not in cols:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {col} {ddl}")


def current_month():
    return datetime.now(timezone.utc).strftime("%Y-%m")


def clips_used(email):
    with _db_lock, db() as conn:
        row = conn.execute(
            "SELECT clips_used FROM usage WHERE email=? AND month=?",
            (email, current_month())).fetchone()
    return row["clips_used"] if row else 0


def adjust_usage(email, delta):
    with _db_lock, db() as conn:
        conn.execute(
            """INSERT INTO usage (email, month, clips_used) VALUES (?, ?, ?)
               ON CONFLICT(email, month)
               DO UPDATE SET clips_used = MAX(0, clips_used + ?)""",
            (email, current_month(), max(delta, 0), delta))


# ---------------------------------------------------------------- Polar ----
_plan_cache = {}
_plan_cache_lock = threading.Lock()


def _polar_get(path, token, params=None):
    import requests
    resp = requests.get(f"https://api.polar.sh/v1{path}",
                        headers={"Authorization": f"Bearer {token}"},
                        params=params or {}, timeout=15)
    resp.raise_for_status()
    return resp.json()


def check_plan(email):
    """Return (plan_key, verified, note). Never fakes a paid plan."""
    # Local testing only: never active in production (needs test transcript).
    test_plan = os.environ.get("CLIPFORGE_TEST_PLAN", "")
    if test_plan in PLANS and os.environ.get("CLIPFORGE_TEST_TRANSCRIPT"):
        return test_plan, False, "Local test plan override."
    token = os.environ.get("POLAR_ACCESS_TOKEN", "")
    if not token:
        return "free", False, ("Plan verification is not configured on this "
                               "server yet, so the Free plan applies.")
    with _plan_cache_lock:
        cached = _plan_cache.get(email)
        if cached and time.time() - cached[0] < 300:
            return cached[1]
    try:
        customers = _polar_get("/customers/", token,
                               {"email": email, "limit": 10})
        items = customers.get("items", customers if isinstance(customers, list) else [])
        customer = next((c for c in items
                         if (c.get("email") or "").lower() == email), None)
        if not customer:
            result = ("free", True, "No Clipforge subscription found for this email.")
        else:
            subs = _polar_get("/subscriptions/", token,
                              {"customer_id": customer["id"], "active": "true",
                               "limit": 100})
            sub_items = subs.get("items", subs if isinstance(subs, list) else [])
            plan = "free"
            for sub in sub_items:
                if sub.get("status") not in (None, "active", "trialing"):
                    continue
                product = sub.get("product") or {}
                name = product.get("name", "")
                if not name and sub.get("product_id"):
                    name = _polar_get(f"/products/{sub['product_id']}",
                                      token).get("name", "")
                lname = name.lower()
                if "clipforge" in lname and "pro" in lname:
                    plan = "pro"
                    break
                if "clipforge" in lname and "creator" in lname:
                    plan = "creator"
            note = (f"Active {PLANS[plan]['name']} subscription verified."
                    if plan != "free" else
                    "No active Clipforge subscription found for this email.")
            result = (plan, True, note)
    except Exception:
        result = ("free", False,
                  "Plan verification failed, so the Free plan applies for now.")
    with _plan_cache_lock:
        _plan_cache[email] = (time.time(), result)
    return result


def plan_payload(email):
    plan_key, verified, note = check_plan(email)
    plan = PLANS[plan_key]
    used = clips_used(email)
    return {"email": email, "plan": plan_key, "plan_name": plan["name"],
            "monthly_clips": plan["monthly_clips"], "clips_used": used,
            "credits_remaining": max(0, plan["monthly_clips"] - used),
            "watermark": plan["watermark"],
            "resolution": f"{plan['width']}x{plan['height']}",
            "verified": verified, "note": note, "checkouts": CHECKOUTS,
            "caption_styles": plan["caption_styles"],
            "bulk_download": plan["bulk_download"],
            "brand_kit": plan["brand_kit"]}


# ----------------------------------------------------------------- jobs ----
_job_queue = []            # heap of (-priority, seq, job_id)
_queue_cond = threading.Condition()
_seq = 0
_rate = defaultdict(deque)  # key -> timestamps of job creations
_rate_lock = threading.Lock()
RATE_LIMIT_PER_HOUR = 6


def rate_limited(*keys):
    now = time.time()
    with _rate_lock:
        for key in keys:
            hits = _rate[key]
            while hits and hits[0] < now - 3600:
                hits.popleft()
            if len(hits) >= RATE_LIMIT_PER_HOUR:
                return True
        for key in keys:
            _rate[key].append(now)
    return False


def update_job(job_id, **fields):
    cols = ", ".join(f"{k}=?" for k in fields)
    with _db_lock, db() as conn:
        conn.execute(f"UPDATE jobs SET {cols} WHERE id=?",
                     (*fields.values(), job_id))


def get_job(job_id):
    with _db_lock, db() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id=?",
                           (job_id,)).fetchone()
    return dict(row) if row else None


def run_job(job_id):
    job = get_job(job_id)
    if not job:
        return
    job_dir = JOBS_DIR / job_id
    source = next(job_dir.glob("source.*"), None)
    plan = PLANS[job["plan"]]
    try:
        if source is None:
            raise RuntimeError("Uploaded file is missing. Please try again.")
        update_job(job_id, status="processing", progress=10,
                   message="Transcribing your video…")

        def progress(stage, pct):
            messages = {"transcribing": "Transcribing your video…",
                        "scoring": "AI is finding the best moments…",
                        "rendering": "Rendering your vertical clips…",
                        "done": "Done!"}
            update_job(job_id, progress=pct, stage=stage,
                       message=messages.get(stage, stage))

        clips = pipeline.process_video(
            source, job_dir / "clips", job["requested"],
            watermark=plan["watermark"], width=plan["width"],
            height=plan["height"], progress=progress,
            caption_style=job.get("caption_style") or "bold_yellow",
            overlay_text=(job.get("brand_text") or None)
            if plan["brand_kit"] else None)
        # Refund credits for clips that could not be produced.
        if len(clips) < job["requested"]:
            adjust_usage(job["email"], -(job["requested"] - len(clips)))
        update_job(job_id, status="done", progress=100,
                   message=f"{len(clips)} clip(s) ready to download.",
                   clips_json=json.dumps(clips))
    except Exception as exc:
        adjust_usage(job["email"], -job["requested"])  # full refund
        update_job(job_id, status="error", progress=0,
                   message=str(exc)[:300])
    finally:
        if source is not None:
            source.unlink(missing_ok=True)  # never keep the source upload


def worker():
    while True:
        with _queue_cond:
            while not _job_queue:
                _queue_cond.wait()
            _, _, job_id = heapq.heappop(_job_queue)
        run_job(job_id)


def cleanup_expired():
    while True:
        time.sleep(3600)
        now = time.time()
        with _db_lock, db() as conn:
            rows = conn.execute(
                "SELECT id FROM jobs WHERE expires_at < ? AND status != 'expired'",
                (now,)).fetchall()
        for row in rows:
            shutil.rmtree(JOBS_DIR / row["id"], ignore_errors=True)
            update_job(row["id"], status="expired", clips_json="[]",
                       message="This job has expired. Generate fresh clips anytime.")


@app.on_event("startup")
def startup():
    init_db()
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        threading.Thread(target=worker, daemon=True).start()
    threading.Thread(target=cleanup_expired, daemon=True).start()


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    return response


# ------------------------------------------------------------------ API ----
class PlanCheck(BaseModel):
    email: str


@app.get("/api/health")
def health():
    return {"ok": True, "service": "clipforge"}


@app.post("/api/plan-check")
def plan_check(body: PlanCheck):
    email = body.email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "Please enter a valid email address.")
    return plan_payload(email)


@app.post("/api/jobs")
async def create_job(request: Request, email: str = Form(...),
                     clip_count: int = Form(3),
                     caption_style: str = Form("bold_yellow"),
                     brand_text: str = Form(""),
                     file: UploadFile = File(...)):
    email = email.strip().lower()
    if not EMAIL_RE.match(email):
        raise HTTPException(422, "Please enter a valid email address.")
    if clip_count < 1 or clip_count > 100:
        raise HTTPException(422, "Clip count must be between 1 and 100.")

    # Sanitize filename: keep only a whitelisted extension.
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(
            415, "Unsupported file type. Upload an MP4, MOV, MKV, WebM or M4V video.")
    if file.content_type and not (file.content_type.startswith("video/")
                                  or file.content_type == "application/octet-stream"):
        raise HTTPException(415, "That file does not look like a video.")

    if caption_style not in ALL_CAPTION_STYLES:
        raise HTTPException(422, "Unknown caption style.")
    payload = plan_payload(email)
    plan = PLANS[payload["plan"]]
    # Server-side feature gating (UI mirrors this): free keeps the default
    # style; brand overlay is Pro-only.
    if caption_style not in plan["caption_styles"]:
        caption_style = "bold_yellow"
    brand_text = (pipeline.sanitize_overlay(brand_text)
                  if plan["brand_kit"] else "")
    if clip_count > payload["credits_remaining"]:
        raise HTTPException(
            403,
            f"Your {payload['plan_name']} plan has "
            f"{payload['credits_remaining']} clip credit(s) left this month, "
            f"but you requested {clip_count}. Reduce the clip count or upgrade "
            f"for more credits.")

    client_ip = request.client.host if request.client else "unknown"
    if rate_limited(f"email:{email}", f"ip:{client_ip}"):
        raise HTTPException(
            429, "Too many jobs in the last hour. Please wait a bit and retry.")

    job_id = uuid.uuid4().hex[:16]
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    source = job_dir / f"source{ext}"
    size = 0
    try:
        with open(source, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        413, f"Video is too large. Max upload is "
                             f"{MAX_UPLOAD_BYTES // (1024 * 1024)}MB.")
                out.write(chunk)
        if size == 0:
            raise HTTPException(422, "The uploaded file is empty.")
        try:
            info = pipeline.probe(source)
        except Exception:
            raise HTTPException(422, "Could not read that video file. "
                                     "Try an MP4 export instead.")
        if not info["has_video"]:
            raise HTTPException(422, "That file has no video track.")
        if not info["has_audio"]:
            raise HTTPException(422, "That video has no audio — Clipforge "
                                     "needs speech to find clip moments.")
        if info["duration"] < 25:
            raise HTTPException(422, "Video is too short. Upload a long video "
                                     "(at least ~30 seconds, ideally 10+ minutes).")
        if info["duration"] > MAX_DURATION_SECONDS:
            raise HTTPException(422, "Video is too long. Max length is 3 hours.")
    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    now = time.time()
    with _db_lock, db() as conn:
        conn.execute(
            """INSERT INTO jobs (id, email, plan, status, progress, message,
               requested, created_at, expires_at, stage, caption_style,
               brand_text)
               VALUES (?, ?, ?, 'queued', 5, 'Queued…', ?, ?, ?, 'queued',
                       ?, ?)""",
            (job_id, email, payload["plan"], clip_count, now,
             now + JOB_TTL_SECONDS, caption_style, brand_text))
    adjust_usage(email, clip_count)  # reserve credits up front

    global _seq
    with _queue_cond:
        _seq += 1
        heapq.heappush(_job_queue,
                       (-PLANS[payload["plan"]]["priority"], _seq, job_id))
        _queue_cond.notify()
    return {"job_id": job_id, "status": "queued", "plan": payload["plan"],
            "caption_style": caption_style,
            "credits_remaining": payload["credits_remaining"] - clip_count}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if not re.fullmatch(r"[a-f0-9]{16}", job_id):
        raise HTTPException(404, "Job not found.")
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    clips = []
    for clip in json.loads(job["clips_json"] or "[]"):
        clips.append({**clip,
                      "preview_url": f"/api/jobs/{job_id}/clips/{clip['file']}?inline=1",
                      "download_url": f"/api/jobs/{job_id}/clips/{clip['file']}"})
    plan = PLANS[job["plan"]]
    return {"job_id": job_id, "status": job["status"],
            "progress": job["progress"], "message": job["message"],
            "stage": job.get("stage") or job["status"],
            "plan": job["plan"], "clips": clips,
            "bulk_download": plan["bulk_download"],
            "download_all_url": (f"/api/jobs/{job_id}/download-all"
                                 if clips else None),
            "credits_remaining": plan_payload(job["email"])["credits_remaining"]}


@app.get("/api/jobs/{job_id}/download-all")
def download_all(job_id: str):
    """Pro bulk export: all clips as one zip (stored, mp4s don't shrink)."""
    if not re.fullmatch(r"[a-f0-9]{16}", job_id):
        raise HTTPException(404, "Job not found.")
    job = get_job(job_id)
    if not job:
        raise HTTPException(404, "Job not found.")
    if not PLANS[job["plan"]]["bulk_download"]:
        raise HTTPException(
            403, "Bulk download is a Pro feature. Upgrade to Pro to "
                 "download all clips as one zip, or download clips "
                 "individually.")
    clips = json.loads(job["clips_json"] or "[]")
    paths = [JOBS_DIR / job_id / "clips" / c["file"] for c in clips
             if re.fullmatch(r"clip-\d{2}\.mp4", c.get("file", ""))]
    paths = [p for p in paths if p.is_file()]
    if not paths:
        raise HTTPException(404, "No clips found or job expired.")
    zip_path = JOBS_DIR / job_id / "clipforge-clips.zip"
    if not zip_path.is_file():
        tmp_zip = zip_path.with_suffix(".tmp")
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED) as zf:
            for path in paths:
                zf.write(path, arcname=f"clipforge-{path.name}")
        tmp_zip.replace(zip_path)
    return FileResponse(zip_path, media_type="application/zip",
                        headers={"Content-Disposition":
                                 'attachment; filename="clipforge-clips.zip"'})


@app.get("/api/jobs/{job_id}/clips/{filename}")
def download_clip(job_id: str, filename: str, inline: int = 0):
    if not re.fullmatch(r"[a-f0-9]{16}", job_id) or \
            not re.fullmatch(r"clip-\d{2}\.mp4", filename):
        raise HTTPException(404, "Clip not found.")
    path = JOBS_DIR / job_id / "clips" / filename
    if not path.is_file():
        raise HTTPException(404, "Clip not found or expired.")
    disposition = "inline" if inline else "attachment"
    return FileResponse(path, media_type="video/mp4",
                        headers={"Content-Disposition":
                                 f'{disposition}; filename="clipforge-{filename}"'})


@app.exception_handler(HTTPException)
async def http_error(request, exc):
    return JSONResponse(status_code=exc.status_code,
                        content={"error": exc.detail})


app.mount("/", StaticFiles(directory=BASE_DIR / "static", html=True),
          name="static")
