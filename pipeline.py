"""Clipforge clipping pipeline.

Adapted from ~/workspace/clipforge/pipeline/clipforge.py (tested CLI).
Flow: extract audio -> transcribe (Groq Whisper) -> score moments
(Groq LLM, heuristic fallback) -> render 9:16 captioned clips (FFmpeg).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

GROQ_BASE = "https://api.groq.com/openai/v1"
WHISPER_MODEL = os.environ.get("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
LLM_MODEL = os.environ.get("GROQ_LLM_MODEL", "llama-3.3-70b-versatile")
CHUNK_SECONDS = 600  # 10-min audio chunks stay under Groq free-tier 25MB cap


def _run(cmd):
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def probe(path):
    """Return {'duration': float, 'has_video': bool, 'has_audio': bool}."""
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries",
         "format=duration:stream=codec_type", "-of", "json", str(path)],
        text=True)
    data = json.loads(out)
    types = [s.get("codec_type") for s in data.get("streams", [])]
    return {"duration": float(data.get("format", {}).get("duration", 0)),
            "has_video": "video" in types, "has_audio": "audio" in types}


def extract_audio_chunks(video, workdir):
    duration = probe(video)["duration"]
    chunks, start = [], 0.0
    while start < duration:
        chunk = Path(workdir) / f"audio_{int(start)}.mp3"
        _run(["ffmpeg", "-y", "-ss", str(start), "-t", str(CHUNK_SECONDS),
              "-i", str(video), "-vn", "-ac", "1", "-ar", "16000",
              "-b:a", "64k", str(chunk)])
        chunks.append((start, chunk))
        start += CHUNK_SECONDS
    return chunks


def transcribe(video, api_key, workdir):
    import requests
    segments = []
    for offset, chunk in extract_audio_chunks(video, workdir):
        with open(chunk, "rb") as fh:
            resp = requests.post(
                f"{GROQ_BASE}/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": (chunk.name, fh, "audio/mpeg")},
                data={"model": WHISPER_MODEL,
                      "response_format": "verbose_json",
                      "timestamp_granularities[]": "segment"},
                timeout=600)
        resp.raise_for_status()
        for seg in resp.json().get("segments", []):
            segments.append({"start": seg["start"] + offset,
                             "end": seg["end"] + offset,
                             "text": seg["text"].strip()})
    return segments


HOOK_WORDS = {"secret", "mistake", "never", "always", "why", "how", "stop",
              "truth", "money", "free", "best", "worst", "first", "nobody",
              "everyone", "actually", "listen", "remember", "important"}


def heuristic_clips(segments, count, min_len=20, max_len=60):
    """Score sliding windows by speech density + hook signals."""
    if segments and segments[-1]["end"] < min_len:
        min_len = max(5, segments[-1]["end"] * 0.6)
    candidates = []
    for i, seg in enumerate(segments):
        start, text, j = seg["start"], [], i
        while j < len(segments) and segments[j]["end"] - start <= max_len:
            text.append(segments[j]["text"])
            end = segments[j]["end"]
            if end - start >= min_len:
                joined = " ".join(text)
                words = re.findall(r"[a-z']+", joined.lower())
                span = max(end - start, 1)
                score = len(words) / span
                score += 6.0 * sum(w in HOOK_WORDS for w in words) / span
                score += (15.0 * joined.count("?")
                          + 10.0 * joined.count("!")) / span
                if span > 45:  # prefer tight clips over long windows
                    score -= (span - 45) * 0.05
                candidates.append({
                    "start": round(start, 2), "end": round(end, 2),
                    "hook": text[0][:80],
                    # normalize to a 0-100-ish display score
                    "score": round(min(99, max(1, score * 18)), 1),
                    "reason": "Strong hook and dense, self-contained moment"})
            j += 1
    candidates.sort(key=lambda c: -c["score"])
    picked = []
    for cand in candidates:
        if all(cand["end"] < p["start"] or cand["start"] > p["end"]
               for p in picked):
            picked.append(cand)
        if len(picked) == count:
            break
    return sorted(picked, key=lambda c: c["start"])


def llm_clips(segments, count, api_key):
    import requests
    transcript = "\n".join(
        f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}" for s in segments)
    prompt = (
        f"You are an expert short-form clip editor. From this timestamped "
        f"transcript, pick the {count} best standalone clips for TikTok/Reels/"
        f"Shorts. Each clip must be 20-60 seconds, start and end on segment "
        f"boundaries, make sense alone, and open with a strong hook. "
        f"Return ONLY a JSON array: "
        f'[{{"start": float, "end": float, "hook": "short hook title", '
        f'"score": 0-100, "reason": "one line"}}]\n\n{transcript[:60000]}')
    resp = requests.post(
        f"{GROQ_BASE}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={"model": LLM_MODEL, "temperature": 0.3,
              "messages": [{"role": "user", "content": prompt}]},
        timeout=300)
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"]
    match = re.search(r"\[.*\]", raw, re.S)
    clips = json.loads(match.group(0))
    duration = segments[-1]["end"] if segments else 0
    clean = []
    for c in clips:
        start, end = float(c["start"]), float(c["end"])
        if 10 <= end - start <= 90 and end <= duration + 1:
            clean.append({"start": round(start, 2), "end": round(end, 2),
                          "hook": str(c.get("hook", "Clip"))[:100],
                          "score": round(float(c.get("score", 0)), 1),
                          "reason": str(c.get("reason", ""))[:200]})
    return sorted(clean[:count], key=lambda c: c["start"])


def _srt_time(seconds):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_srt(segments, clip, path):
    lines, idx = [], 1
    for seg in segments:
        if seg["end"] <= clip["start"] or seg["start"] >= clip["end"]:
            continue
        start = max(seg["start"], clip["start"]) - clip["start"]
        end = min(seg["end"], clip["end"]) - clip["start"]
        lines += [str(idx), f"{_srt_time(start)} --> {_srt_time(end)}",
                  seg["text"], ""]
        idx += 1
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def render_clip(video, segments, clip, out_path, watermark=False,
                width=1080, height=1920):
    with tempfile.TemporaryDirectory() as tmp:
        srt = Path(tmp) / "captions.srt"
        _write_srt(segments, clip, srt)
        fontsize = 13 if width >= 1080 else 11
        style = (f"FontName=DejaVu Sans,FontSize={fontsize},Bold=1,"
                 "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                 "BorderStyle=1,Outline=2,Alignment=2,MarginV=90")
        vf = (f"crop='min(iw,ih*9/16)':ih,scale={width}:{height},"
              f"subtitles={srt}:force_style='{style}'")
        if watermark:
            vf += (",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/"
                   "DejaVuSans-Bold.ttf:text='Clipforge':"
                   f"fontsize={42 if width >= 1080 else 30}:"
                   "fontcolor=white@0.75:x=w-tw-36:y=36")
        _run(["ffmpeg", "-y", "-ss", str(clip["start"]),
              "-to", str(clip["end"]), "-i", str(video),
              "-vf", vf, "-c:v", "libx264", "-preset", "ultrafast",
              "-crf", "23", "-c:a", "aac", "-b:a", "128k",
              "-movflags", "+faststart", str(out_path)])


def process_video(video, out_dir, clip_count, watermark=False,
                  width=1080, height=1920, progress=None):
    """Full pipeline. Returns list of clip dicts with 'file' names.

    progress(stage, percent) is called as work advances, if given.
    Uses CLIPFORGE_TEST_TRANSCRIPT instead of Groq when set (local testing).
    """
    def report(stage, pct):
        if progress:
            progress(stage, pct)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key = os.environ.get("GROQ_API_KEY", "")
    test_transcript = os.environ.get("CLIPFORGE_TEST_TRANSCRIPT", "")

    report("transcribing", 20)
    if test_transcript:
        segments = json.loads(
            Path(test_transcript).read_text(encoding="utf-8"))["segments"]
    elif api_key:
        with tempfile.TemporaryDirectory() as tmp:
            segments = transcribe(video, api_key, tmp)
    else:
        raise RuntimeError(
            "Transcription is not configured on this server "
            "(GROQ_API_KEY is missing). Please try again later.")
    if not segments:
        raise RuntimeError(
            "No speech was detected in this video, so no clips could be made.")

    report("scoring", 55)
    clips = []
    if api_key and not test_transcript:
        try:
            clips = llm_clips(segments, clip_count, api_key)
        except Exception as exc:  # never fail the job on scoring
            print(f"LLM scoring failed ({exc}); using heuristic",
                  file=sys.stderr)
    if not clips:
        clips = heuristic_clips(segments, clip_count)
    if not clips:
        raise RuntimeError(
            "No clip-worthy moments found — try a longer video with speech.")

    manifest = []
    for i, clip in enumerate(clips, 1):
        report("rendering", 60 + int(35 * (i - 1) / max(len(clips), 1)))
        name = f"clip-{i:02d}.mp4"
        render_clip(video, segments, clip, out_dir / name,
                    watermark=watermark, width=width, height=height)
        manifest.append({**clip, "file": name,
                         "duration": round(clip["end"] - clip["start"], 1)})
    report("done", 100)
    return manifest
