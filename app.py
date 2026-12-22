"""FastAPI backend for the ADHD-friendly Bionic Reader.

Run from inside `bionic reading/`:
    uvicorn app:app
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import audio_sync
import companion
import gpu
import practice
from bionic import to_bionic_html, tokenize_words
from ingestion import mark_matter, parse_book

BASE_DIR = Path(__file__).resolve().parent
BOOKS_DIR = BASE_DIR / "books"
STATIC_DIR = BASE_DIR / "static"
BOOKS_DIR.mkdir(exist_ok=True)

# A server restart (e.g. --reload) kills narration threads mid-job; drop their leftovers.
for _stale in audio_sync.CACHE_DIR.glob("*/*.partial.wav"):
    _stale.unlink(missing_ok=True)

BOOK_SCHEMA = 2  # 2 = part-prefixed EPUB titles + front/back matter flags

app = FastAPI(title="Bionic Reader")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")  # vendored KaTeX lives here


def _is_md(ch: dict) -> bool:
    return ch.get("format") == "markdown"


# --------------------------------------------------------------------------- #
# Book storage: books/<book_id>/book.json
# --------------------------------------------------------------------------- #
_book_cache: dict[str, dict] = {}


def _book_file(book_id: str) -> Path:
    if not re.fullmatch(r"[a-f0-9]{12}", book_id):
        raise HTTPException(404, "Unknown book")
    return BOOKS_DIR / book_id / "book.json"


def _upgrade_book(book: dict, path: Path) -> dict:
    """Refresh titles / matter flags of books parsed by an older version.

    Only titles and flags change; chapter numbers and text stay identical,
    so cached narration and the ChromaDB index remain valid.
    """
    sources = [s for s in path.parent.glob("source.*") if s.suffix.lower() != ".pdf"]  # never re-run docling
    try:
        fresh = parse_book(sources[0]) if sources else None
    except Exception:
        fresh = None
    if fresh and len(fresh) == len(book["chapters"]) and all(
        a["clean_text"] == b["clean_text"] for a, b in zip(fresh, book["chapters"])
    ):
        for old, new in zip(book["chapters"], fresh):
            old["title"], old["matter"] = new["title"], new["matter"]
    else:
        mark_matter(book["chapters"])
    book["schema"] = BOOK_SCHEMA
    path.write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
    return book


def _add_labels(book: dict) -> None:
    """Reading-order labels: real chapters are numbered 1..N, matter is not."""
    n = 0
    for ch in book["chapters"]:
        if ch.get("matter"):
            ch["reading_num"] = None
            ch["label"] = f"{'Front' if ch['matter'] == 'front' else 'Back'} matter · {ch['title']}"
        else:
            n += 1
            ch["reading_num"] = n
            if _is_md(ch):
                # PDF sections aren't chapters: "2 Method" keeps its own number, others get "n · ".
                ch["label"] = ch["title"] if re.match(r"\d", ch["title"]) else f"{n} · {ch['title']}"
            else:
                ch["label"] = f"Chapter {n} · {ch['title']}" if ch["title"] != f"Chapter {n}" else ch["title"]
    book["reading_total"] = n


def load_book(book_id: str) -> dict:
    if book_id in _book_cache:
        return _book_cache[book_id]
    path = _book_file(book_id)
    if not path.exists():
        raise HTTPException(404, "Unknown book")
    book = json.loads(path.read_text(encoding="utf-8"))
    if book.get("schema", 1) < BOOK_SCHEMA:
        book = _upgrade_book(book, path)
    _add_labels(book)
    _book_cache[book_id] = book
    return book


def get_chapter(book: dict, chapter_num: int) -> dict:
    for ch in book["chapters"]:
        if ch["chapter_num"] == chapter_num:
            return ch
    raise HTTPException(404, "Unknown chapter")


def _book_summary(book: dict) -> dict:
    return {"book_id": book["book_id"], "title": book["title"], "chapters": len(book["chapters"])}


# --------------------------------------------------------------------------- #
# Background audio jobs
#   * one narration at a time (_AUDIO_SLOT) so CPU jobs don't thrash each other
#   * the GPU is only taken inside audio_sync for stages that really use CUDA
#   * cancellable: every Kokoro chunk / Whisper segment / model load passes a
#     progress checkpoint that raises JobCancelled. If the worker is stuck in a
#     call that can't be interrupted (e.g. a CTranslate2 model load) for more
#     than CANCEL_GRACE_S, the job is marked cancelled anyway so the UI unlocks;
#     the worker stops at its next checkpoint and its result is thrown away.
# --------------------------------------------------------------------------- #
_jobs: dict[str, dict] = {}
_cancel: dict[str, threading.Event] = {}
_jobs_lock = threading.Lock()
# One narration at a time. A force-cancelled job that is stuck inside an
# uninterruptible call gives its slot up, so it can't block later jobs.
_slot_cond = threading.Condition()
_slot_holder: dict[str, str | None] = {"job": None}
_worker_threads: dict[str, int] = {}


def _slot_free() -> bool:
    holder = _slot_holder["job"]
    return holder is None or _jobs.get(holder, {}).get("state") == "cancelled"
ACTIVE_STATES = ("queued", "running", "cancelling")
CANCEL_GRACE_S = 5.0


def _settle(job: dict, state: str, **fields) -> None:
    """Final state for a job; never overrides a job already marked finished."""
    with _jobs_lock:
        if job.get("finished_at"):  # already force-cancelled: worker just stopped
            job["worker_stopped_at"] = time.time()
            return
        now = time.time()
        job.update(state=state, updated_at=now, finished_at=now, **fields)


def _run_audio_job(job_id: str, book_id: str, chapter: dict, voice: str, speed: float, lang: str, force: bool):
    job, cancel = _jobs[job_id], _cancel[job_id]

    def progress(stage: str, frac: float):
        if cancel.is_set():
            raise audio_sync.JobCancelled()
        job.update(stage=stage, progress=round(frac, 3), updated_at=time.time())

    try:
        _worker_threads[job_id] = threading.get_ident()
        # Wait for any other narration, but stay cancellable while queued.
        with _slot_cond:
            while not _slot_free():
                if cancel.is_set():
                    raise audio_sync.JobCancelled()
                _slot_cond.wait(timeout=0.25)
            _slot_holder["job"] = job_id
        try:
            if cancel.is_set():
                raise audio_sync.JobCancelled()
            job.update(state="running", stage="starting", updated_at=time.time())
            audio_sync.generate_chapter_audio(book_id, chapter, voice, speed, lang, force, progress)
        finally:
            with _slot_cond:
                if _slot_holder["job"] == job_id:
                    _slot_holder["job"] = None
                _slot_cond.notify_all()
        if cancel.is_set():
            raise audio_sync.JobCancelled()
        _settle(job, "done", stage="done", progress=1.0)
    except audio_sync.JobCancelled:
        _settle(job, "cancelled", stage="cancelled")
    except Exception as exc:
        _settle(job, "error", stage="failed", error=f"{type(exc).__name__}: {exc}")


def _force_cancel(job_id: str) -> None:
    """Grace period over: release the UI even if the worker hasn't reached a checkpoint."""
    job = _jobs.get(job_id)
    if job and job["state"] == "cancelling":
        _settle(job, "cancelled", stage="cancelled (stopping in background)")
        ident = _worker_threads.get(job_id)
        if ident is not None:
            gpu.abandon_gpu_stage(ident)  # chat shouldn't wait on a stuck worker
        with _slot_cond:
            _slot_cond.notify_all()  # the next queued job may start now


def _job_view(job_id: str) -> dict:
    job = dict(_jobs[job_id])
    now = time.time()
    job["job_id"] = job_id
    job["elapsed_s"] = round((job.get("finished_at") or now) - job["created_at"], 1)
    job["idle_s"] = round(now - job["updated_at"], 1) if job["state"] in ACTIVE_STATES else 0.0
    return job


# --------------------------------------------------------------------------- #
# Routes
# --------------------------------------------------------------------------- #
@app.get("/", response_class=HTMLResponse)
def index():
    # no-cache: the browser revalidates, so an updated UI is never served stale.
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/api/health")
def health():
    return {
        "kokoro_device": audio_sync._torch_device(),
        "whisper_device": audio_sync._whisper_device()[0],
        "ollama": companion.ollama_status(),
        "default_model": companion.DEFAULT_MODEL,
        "profiles": companion.PROFILES,
        "tutor_models": companion.TUTOR_MODELS,
    }


@app.get("/api/books")
def list_books():
    books = []
    for path in sorted(BOOKS_DIR.glob("*/book.json")):
        try:
            books.append(_book_summary(load_book(path.parent.name)))
        except Exception:
            continue
    return books


@app.post("/api/books")
async def upload_book(file: UploadFile = File(...), ocr: bool | None = Form(None)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in (".txt", ".epub", ".pdf"):
        raise HTTPException(400, "Please upload a .txt, .epub or .pdf file")
    data = await file.read()
    book_id = hashlib.sha1(data).hexdigest()[:12]
    book_dir = BOOKS_DIR / book_id
    if not (book_dir / "book.json").exists():
        book_dir.mkdir(parents=True, exist_ok=True)
        src = book_dir / f"source{suffix}"
        src.write_bytes(data)
        images_dir = audio_sync.CACHE_DIR / book_id / "images"
        try:
            # docling can take minutes on a long PDF: keep the event loop free.
            chapters = await run_in_threadpool(
                parse_book, src, **({"images_dir": images_dir, "image_url": f"/media/{book_id}/images",
                                     "ocr": ocr} if suffix == ".pdf" else {}))
        except Exception as exc:
            shutil.rmtree(book_dir, ignore_errors=True)
            shutil.rmtree(images_dir, ignore_errors=True)
            raise HTTPException(422, f"Could not parse book: {exc}")
        title = Path(file.filename).stem.replace("_", " ")
        if suffix == ".pdf":
            from ingestion import _pdf_title

            title = _pdf_title(src) or title
        if suffix == ".epub":
            try:
                from ebooklib import epub

                meta = epub.read_epub(str(src), options={"ignore_ncx": True}).get_metadata("DC", "title")
                if meta and meta[0][0]:
                    title = meta[0][0]
            except Exception:
                pass
        book = {"book_id": book_id, "title": title, "filename": file.filename,
                "schema": BOOK_SCHEMA, "chapters": chapters}
        (book_dir / "book.json").write_text(json.dumps(book, ensure_ascii=False), encoding="utf-8")
        _book_cache.pop(book_id, None)
    book = load_book(book_id)
    companion.index_book_async(book_id, book["chapters"])
    return _book_summary(book)


@app.delete("/api/books/{book_id}")
def delete_book(book_id: str):
    load_book(book_id)
    shutil.rmtree(BOOKS_DIR / book_id, ignore_errors=True)
    shutil.rmtree(audio_sync.CACHE_DIR / book_id, ignore_errors=True)
    _book_cache.pop(book_id, None)
    try:
        companion.delete_book(book_id)
    except Exception:
        pass
    return {"deleted": book_id}


@app.get("/api/books/{book_id}")
def book_detail(book_id: str):
    book = load_book(book_id)
    chapters = []
    for ch in book["chapters"]:
        chapters.append({
            "chapter_num": ch["chapter_num"],
            "title": ch["title"],
            "label": ch["label"],
            "reading_num": ch["reading_num"],
            "matter": ch.get("matter"),
            "words": len(tokenize_words(ch["clean_text"], _is_md(ch))),
            "audio": audio_sync.load_cached(book_id, ch["chapter_num"], ch["clean_text"]) is not None,
        })
    return {**_book_summary(book), "reading_total": book["reading_total"],
            "chapter_list": chapters, "index": companion.index_status(book_id)}


@app.get("/api/books/{book_id}/chapters/{chapter_num}")
def chapter_view(book_id: str, chapter_num: int, fixation: float = 0.4):
    book = load_book(book_id)
    ch = get_chapter(book, chapter_num)
    fixation = min(0.8, max(0.1, fixation))
    cached = audio_sync.load_cached(book_id, chapter_num, ch["clean_text"])
    timings = None
    if cached:
        timings = [[w["start"], w["end"]] for w in cached["words"]]
    return {
        "chapter_num": chapter_num,
        "title": ch["title"],
        "label": ch["label"],
        "html": to_bionic_html(ch["clean_text"], fixation, _is_md(ch)),
        "timings": timings,
        "audio_url": f"/api/books/{book_id}/chapters/{chapter_num}/audio.wav" if cached else None,
        "voice": cached.get("voice") if cached else None,
        "speed": cached.get("speed") if cached else None,
        "whisper_device": cached.get("whisper_device") if cached else None,
    }


@app.get("/media/{book_id}/images/{name}")
def book_image(book_id: str, name: str):
    """Figures extracted from a PDF (cache/<book_id>/images/)."""
    if not re.fullmatch(r"[a-f0-9]{12}", book_id) or not re.fullmatch(r"[\w.-]+\.(png|jpe?g|gif|webp)", name, re.I):
        raise HTTPException(404, "Unknown image")
    path = audio_sync.CACHE_DIR / book_id / "images" / name
    if not path.is_file():
        raise HTTPException(404, "Unknown image")
    return FileResponse(path, headers={"Cache-Control": "max-age=86400"})


@app.get("/api/books/{book_id}/chapters/{chapter_num}/audio.wav")
def chapter_audio(book_id: str, chapter_num: int):
    load_book(book_id)
    wav, _ = audio_sync.chapter_paths(book_id, chapter_num)
    if not wav.exists():
        raise HTTPException(404, "Audio not generated yet")
    return FileResponse(wav, media_type="audio/wav")


class AudioRequest(BaseModel):
    voice: str = audio_sync.DEFAULT_VOICE
    speed: float = Field(audio_sync.DEFAULT_SPEED, ge=0.5, le=2.0)
    lang_code: str = audio_sync.DEFAULT_LANG
    force: bool = False


@app.post("/api/books/{book_id}/chapters/{chapter_num}/audio")
def start_audio(book_id: str, chapter_num: int, req: AudioRequest):
    book = load_book(book_id)
    ch = get_chapter(book, chapter_num)
    if not re.fullmatch(r"[a-z]{2}_[a-z0-9_]+", req.voice):
        raise HTTPException(400, "Invalid voice name")
    # Kokoro's language follows the voice prefix: bm_/bf_ -> "b" (British), am_/af_ -> "a" (American).
    req.lang_code = req.voice[0]
    if not tokenize_words(ch["clean_text"], _is_md(ch)):
        raise HTTPException(400, "This section has nothing to narrate (only tables, figures or formulas).")
    with _jobs_lock:
        for jid, job in _jobs.items():  # de-duplicate in-flight jobs
            if job["book_id"] == book_id and job["chapter_num"] == chapter_num and job["state"] in ACTIVE_STATES:
                return _job_view(jid)
        job_id = uuid.uuid4().hex[:10]
        now = time.time()
        _cancel[job_id] = threading.Event()
        _jobs[job_id] = {"book_id": book_id, "chapter_num": chapter_num, "label": ch["label"],
                         "state": "queued", "stage": "queued", "progress": 0.0, "error": None,
                         "created_at": now, "updated_at": now, "finished_at": None}
    threading.Thread(
        target=_run_audio_job,
        args=(job_id, book_id, ch, req.voice, req.speed, req.lang_code, req.force),
        daemon=True,
        name=f"audio-{job_id}",
    ).start()
    return _job_view(job_id)


@app.get("/api/jobs")
def active_jobs():
    """Jobs still in progress (lets a reloaded page resume its progress bar)."""
    return [_job_view(j) for j, job in list(_jobs.items()) if job["state"] in ACTIVE_STATES]


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Unknown job (the server may have restarted)")
    return _job_view(job_id)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    if job_id not in _jobs:
        raise HTTPException(404, "Unknown job")
    job = _jobs[job_id]
    if job["state"] == "queued":
        _cancel[job_id].set()
        _settle(job, "cancelled", stage="cancelled")  # it never started: done at once
    elif job["state"] == "running":
        _cancel[job_id].set()
        job.update(state="cancelling", stage="cancelling", cancel_requested_at=time.time())
        timer = threading.Timer(CANCEL_GRACE_S, _force_cancel, args=(job_id,))
        timer.daemon = True
        timer.start()
    return _job_view(job_id)


@app.get("/api/books/{book_id}/index")
def get_index_status(book_id: str):
    load_book(book_id)
    return companion.index_status(book_id)


@app.post("/api/books/{book_id}/index")
def reindex(book_id: str):
    book = load_book(book_id)

    def run():
        try:
            companion.index_book(book_id, book["chapters"], force=True)
        except Exception:
            pass

    threading.Thread(target=run, daemon=True).start()
    return {"state": "indexing"}


class ChatRequest(BaseModel):
    book_id: str
    current_chapter: int = Field(..., ge=1)
    question: str = Field(..., min_length=1, max_length=2000)
    mode: str = "strict"
    history: list[dict] = []
    model: str | None = None
    action: str | None = None  # recap / cast / terms quick actions
    profile: str | None = None  # fast / accurate (companion.PROFILES)


class WarmRequest(BaseModel):
    profile: str
    mode: str = "strict"


@app.post("/api/companion/warm")
def companion_warm(req: WarmRequest):
    """Preload the chosen model in the background so the first answer isn't slow."""
    try:
        companion.model_for(req.profile)
    except ValueError as exc:
        raise HTTPException(400, str(exc))

    def run():
        try:
            companion.warm(req.profile, req.mode)
        except Exception as exc:  # busy GPU or Ollama offline: the question will load it
            print(f"[companion] warm-up of {req.profile} skipped: {exc}", flush=True)

    threading.Thread(target=run, daemon=True).start()
    return {"warming": companion.model_for(req.profile, req.mode)}


@app.post("/api/chat")
def chat(req: ChatRequest):
    book = load_book(req.book_id)
    get_chapter(book, req.current_chapter)  # 404 for a chapter that doesn't exist
    st = companion.index_status(req.book_id)
    if st.get("state") != "ready":
        raise HTTPException(409, f"The companion is still indexing this book ({st.get('state')}). Try again shortly.")
    try:
        return companion.ask(
            book_id=req.book_id,
            book_title=book["title"],
            chapters=book["chapters"],
            question=req.question,
            current_chapter=req.current_chapter,
            mode=req.mode,
            history=req.history,
            model=req.model or companion.model_for(req.profile, req.mode),
            action=req.action,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except companion.CompanionError as exc:
        raise HTTPException(exc.status, str(exc))
    except Exception as exc:
        raise HTTPException(502, f"Companion error: {type(exc).__name__}: {exc}")


# --------------------------------------------------------------------------- #
# Read-aloud practice (Whisper on the CPU: no VRAM, never blocks the companion)
# --------------------------------------------------------------------------- #
class PracticeStart(BaseModel):
    book_id: str
    chapter_num: int = Field(..., ge=1)
    start_word: int = Field(0, ge=0)


@app.post("/api/practice/start")
def practice_start(req: PracticeStart):
    book = load_book(req.book_id)
    ch = get_chapter(book, req.chapter_num)
    words = tokenize_words(ch["clean_text"], _is_md(ch))
    if not words:
        raise HTTPException(400, "This section has no words to read aloud.")
    if req.start_word >= len(words):
        raise HTTPException(400, "The start word is past the end of this section.")
    s = practice.start(words, req.start_word)
    return s.view()


@app.post("/api/practice/{session_id}/audio")
async def practice_audio(session_id: str, request: Request, since: int = 0):
    s = practice.get(session_id)
    if s is None:
        raise HTTPException(404, "Practice session not found (it may have timed out).")
    raw = await request.body()
    if len(raw) > 16000 * 4 * 10:
        raise HTTPException(413, "Send at most 10 s of audio per request.")
    s.add_audio(practice.pcm_from_bytes(raw))
    await run_in_threadpool(s.process)  # skipped if a transcription is already running
    return s.view(since)


@app.post("/api/practice/{session_id}/stop")
def practice_stop(session_id: str):
    summary = practice.stop(session_id)
    if summary is None:
        raise HTTPException(404, "Practice session not found (it may have timed out).")
    return summary
