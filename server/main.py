"""HTTP API for AI Video Assistant (runs on Render; the website on Vercel calls it).

Flow
  POST /api/jobs                 upload a recording (or send a link) → {"id": ...}
  GET  /api/jobs/{id}            poll: stage, progress, and the results when done
  POST /api/jobs/{id}/ask        chat with the video → {"answer": ...}
  GET  /api/jobs/{id}/report.md  everything as one Markdown file

Jobs live in memory for JOB_TTL_MINUTES and run one or two at a time, which keeps the
service inside a small free instance. Recordings are deleted as soon as they're processed.
"""
import os
import re
import shutil
import threading
import time
import uuid
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

load_dotenv()

from core.extractor import extract_action_items, extract_key_decisions, extract_questions  # noqa: E402
from core.rag_engine import ask_question, build_rag_chain  # noqa: E402
from core.summarizer import generate_title, summarize  # noqa: E402
from core.transcriber import engine_name, transcribe_all  # noqa: E402
from utils.audio_processor import InputError, YouTubeBlocked, new_workdir, prepare_audio  # noqa: E402
from utils.youtube_captions import CaptionsError, captions_available, fetch_transcript  # noqa: E402

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "300"))
JOB_TTL_MINUTES = int(os.getenv("JOB_TTL_MINUTES", "60"))
JOBS_PER_HOUR_PER_IP = int(os.getenv("JOBS_PER_HOUR_PER_IP", "6"))
WORKERS = int(os.getenv("WORKERS", "1"))
ALLOWED_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}

app = FastAPI(title="AI Video Assistant API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip().rstrip("/") for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()],
    allow_origin_regex=os.getenv("ALLOWED_ORIGIN_REGEX") or None,  # e.g. Vercel preview URLs
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

executor = ThreadPoolExecutor(max_workers=WORKERS)
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()
recent_by_ip: dict[str, deque] = defaultdict(deque)


# ── helpers ───────────────────────────────────────────────────────────────────
def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "?")


def _rate_limit(ip: str):
    now, window = time.time(), 3600
    q = recent_by_ip[ip]
    while q and now - q[0] > window:
        q.popleft()
    if JOBS_PER_HOUR_PER_IP and len(q) >= JOBS_PER_HOUR_PER_IP:
        raise HTTPException(429, f"That's {JOBS_PER_HOUR_PER_IP} videos this hour, the limit for this demo. Try again later.")
    q.append(now)


def _cleanup_old_jobs():
    cutoff = time.time() - JOB_TTL_MINUTES * 60
    with jobs_lock:
        for jid in [j for j, v in jobs.items() if v["created"] < cutoff]:
            jobs.pop(jid, None)


def _get_job(job_id: str) -> dict:
    job = jobs.get(job_id)
    if not job:
        raise HTTPException(404, "That analysis has expired or doesn't exist. Please run it again.")
    return job


def _set(job: dict, **kw):
    with jobs_lock:
        job.update(kw)


def count_items(text: str) -> int:
    if not text or re.search(r"\bno (action items|key decisions|key points|open questions)\b", text, re.I):
        return 0
    return len(re.findall(r"(?m)^\s*\d+[.)]\s", text)) or 1


def report_markdown(r: dict) -> str:
    return (
        f"# {r['title']}\n\n_{(str(round(r['minutes'])) + ' min · ') if r['minutes'] else ''}{r['words']:,} words · transcribed with {r['engine']}_\n\n"
        f"## Summary\n\n{r['summary']}\n\n## Action items\n\n{r['action_items']}\n\n"
        f"## Key points\n\n{r['key_decisions']}\n\n## Open questions\n\n{r['open_questions']}\n\n"
        f"## Transcript\n\n{r['transcript']}\n"
    )


# ── pipeline (runs in a worker thread) ────────────────────────────────────────
def run_pipeline(job: dict, source: str, workdir: str, language: str):
    started = time.time()
    try:
        _set(job, stage="audio", message="Getting the audio" if source.startswith("http") else "Preparing the audio")
        engine = engine_name(language)
        try:
            chunks, minutes = prepare_audio(source, workdir)
        except YouTubeBlocked:
            # YouTube won't serve audio to cloud servers; use the video's transcript instead
            if not captions_available():
                raise
            _set(job, stage="transcribing", progress=None,
                 message="YouTube blocked the audio download, so fetching the video's transcript instead")
            try:
                transcript, minutes, _lang = fetch_transcript(source)
            except CaptionsError as e:
                raise InputError(f"YouTube blocked the audio download, and the transcript fallback failed too: {e} "
                                 "Download the video and upload the file instead.") from e
            limit = int(os.getenv("MAX_AUDIO_MINUTES", "60") or 0)
            if limit and minutes > limit:
                raise InputError(f"That video is {minutes:.0f} minutes long; this deployment handles up to {limit}.")
            engine = "YouTube transcript (Supadata)"
        else:
            _set(job, stage="transcribing", minutes=minutes, progress=0.0,
                 message=f"Transcribing {minutes:.0f} min with {engine}")
            transcript = transcribe_all(
                chunks, language,
                on_progress=lambda d, t: _set(job, progress=d / t, message=f"Transcribing · part {d} of {t}"),
            )
        if not transcript:
            raise InputError("No speech was found in that recording.")

        _set(job, stage="summarising", message="Writing the title and summary")
        title = generate_title(transcript).strip().strip('"') or "Untitled video"
        summary = summarize(transcript)

        _set(job, stage="extracting", message="Finding action items, decisions and open questions")
        action_items = extract_action_items(transcript)
        decisions = extract_key_decisions(transcript)
        questions = extract_questions(transcript)

        _set(job, stage="indexing", message="Indexing the transcript for chat")
        rag_chain = build_rag_chain(transcript)

        result = {
            "title": title, "summary": summary, "action_items": action_items,
            "key_decisions": decisions, "open_questions": questions, "transcript": transcript,
            "minutes": minutes, "words": len(transcript.split()), "engine": engine,
        }
        result["counts"] = {k: count_items(result[k]) for k in ("action_items", "key_decisions", "open_questions")}
        _set(job, stage="done", message=f"Done in {time.time() - started:.0f} s", result=result, rag_chain=rag_chain)
    except InputError as e:
        _set(job, stage="error", message=str(e))
    except Exception as e:  # API failures etc.
        _set(job, stage="error", message=f"Something went wrong: {type(e).__name__}: {str(e)[:300]}")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


# ── routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"ok": True, "mistral": bool(os.getenv("MISTRAL_API_KEY")), "sarvam": bool(os.getenv("SARVAM_API_KEY")),
            "captions": captions_available(),
            "engine": engine_name("english"), "max_minutes": int(os.getenv("MAX_AUDIO_MINUTES", "60") or 0),
            "max_upload_mb": MAX_UPLOAD_MB}


@app.post("/api/jobs")
async def create_job(
    request: Request,
    language: str = Form("english"),
    url: str | None = Form(None),
    file: UploadFile | None = File(None),
):
    _cleanup_old_jobs()
    language = "hinglish" if language.lower() == "hinglish" else "english"
    if language == "hinglish" and not os.getenv("SARVAM_API_KEY"):
        raise HTTPException(400, "Hinglish isn't switched on for this deployment.")
    if not os.getenv("MISTRAL_API_KEY"):
        raise HTTPException(503, "The server has no MISTRAL_API_KEY set.")
    if not file and not (url and url.strip()):
        raise HTTPException(400, "Upload a recording or paste a YouTube link.")
    _rate_limit(_client_ip(request))

    workdir = new_workdir()
    if file:
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext not in ALLOWED_EXT:
            shutil.rmtree(workdir, ignore_errors=True)
            raise HTTPException(400, "Unsupported file type. Use MP4, MOV, MKV, WEBM, AVI, MP3, WAV, M4A, AAC, OGG or FLAC.")
        source, size, limit = os.path.join(workdir, "upload" + ext), 0, MAX_UPLOAD_MB * 1024 * 1024
        with open(source, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    out.close()
                    shutil.rmtree(workdir, ignore_errors=True)
                    raise HTTPException(413, f"That file is over {MAX_UPLOAD_MB} MB.")
                out.write(chunk)
    else:
        source = url.strip()
        if not re.match(r"^https?://", source):
            shutil.rmtree(workdir, ignore_errors=True)
            raise HTTPException(400, "That doesn't look like a link.")

    job_id = uuid.uuid4().hex
    job = {"id": job_id, "created": time.time(), "stage": "queued", "message": "Waiting for a free slot",
           "progress": None, "minutes": None, "result": None, "rag_chain": None, "language": language}
    with jobs_lock:
        jobs[job_id] = job
    executor.submit(run_pipeline, job, source, workdir, language)
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = _get_job(job_id)
    return {k: job[k] for k in ("id", "stage", "message", "progress", "minutes", "result", "language")}


class Question(BaseModel):
    question: str


@app.post("/api/jobs/{job_id}/ask")
def ask(job_id: str, q: Question):
    job = _get_job(job_id)
    if job["stage"] != "done":
        raise HTTPException(409, "The video is still being analysed.")
    question = q.question.strip()[:500]
    if not question:
        raise HTTPException(400, "Ask a question.")
    return {"answer": ask_question(job["rag_chain"], question)}


@app.get("/api/jobs/{job_id}/report.md", response_class=PlainTextResponse)
def report(job_id: str):
    job = _get_job(job_id)
    if job["stage"] != "done":
        raise HTTPException(409, "The video is still being analysed.")
    name = re.sub(r"[^A-Za-z0-9 _-]", "", job["result"]["title"]).strip().replace(" ", "_")[:60] or "video"
    return PlainTextResponse(
        report_markdown(job["result"]), media_type="text/markdown",
        headers={"Content-Disposition": f'attachment; filename="{name}.md"'},
    )
