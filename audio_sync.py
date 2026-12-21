"""Neural narration (Kokoro) + word-level alignment (Faster-Whisper).

Pipeline for one chapter:
  1. Kokoro `KPipeline` synthesises `clean_text` -> 24 kHz mono .wav (soundfile).
  2. Kokoro is deleted (and the CUDA cache cleared when it ran on the GPU).
  3. The .wav is read with soundfile, down-mixed to mono float32, resampled to
     16 kHz with numpy.interp and the *ndarray* is passed to
     `WhisperModel.transcribe(..., word_timestamps=True)`.  No file path is ever
     handed to faster-whisper, so PyAV (`av.open`) is never used.
  4. Whisper is deleted and the CUDA cache cleared.
  5. Whisper's words are aligned to the book's own words (the same indices the
     Bionic HTML spans use) and cached next to the audio:
         cache/<book_id>/chapter_<NNN>.wav
         cache/<book_id>/chapter_<NNN>.timings.json
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from bionic import speech_text, tokenize_words
from gpu import cuda_section, free_cuda, gpu_priority_section  # gpu also registers CUDA DLLs

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"

KOKORO_SR = 24_000
WHISPER_SR = 16_000
DEFAULT_LANG = "b"          # British English
DEFAULT_VOICE = "bm_george"
DEFAULT_SPEED = 1.15
WHISPER_MODEL = "base.en"
# CPU threads for narration. Half the cores by default, so Ollama (often
# partly offloaded to the CPU on a 4 GB card) stays responsive during a job.
AUDIO_CPU_THREADS = int(os.environ.get("BIONIC_AUDIO_THREADS", max(1, (os.cpu_count() or 4) // 2)))

ProgressCB = Callable[[str, float], None]

KOKORO_REPO = "hexgrad/Kokoro-82M"
SENTENCE_PAUSE_S = 0.18    # pause between sentences (scaled by speed)
PARAGRAPH_PAUSE_S = 0.45   # pause between paragraphs
SENTENCE_SPLIT = r"\n+|(?<=[.!?\u2026])\s+|(?<=[.!?\u2026][\"'\u2019\u201d)\]])\s+"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


class JobCancelled(Exception):
    """Raised from a progress callback to stop a narration job."""


def _noop(stage: str, frac: float) -> None:  # pragma: no cover
    pass


def _torch_device() -> str:
    """Device for Kokoro (PyTorch). A CPU-only torch build falls back to CPU."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


_whisper_cuda_ok: bool | None = None  # None = not probed yet


def _cuda_runtime_loadable() -> bool:
    """CTranslate2 needs the CUDA 12 cuBLAS DLL; probe it without loading a model."""
    if os.name != "nt":
        return True
    import ctypes

    try:
        ctypes.WinDLL("cublas64_12.dll")
        return True
    except OSError:
        return False


def _whisper_device() -> tuple[str, str]:
    """Device for Faster-Whisper (CTranslate2 has its own CUDA runtime, independent of torch).

    CUDA is used only if a GPU is visible AND the CUDA 12 runtime can be loaded,
    so a machine without cuBLAS never evicts Ollama for a doomed CUDA attempt.
    """
    global _whisper_cuda_ok
    if _whisper_cuda_ok is None:
        try:
            import ctranslate2

            _whisper_cuda_ok = ctranslate2.get_cuda_device_count() > 0 and _cuda_runtime_loadable()
        except Exception:
            _whisper_cuda_ok = False
    return ("cuda", "float16") if _whisper_cuda_ok else ("cpu", "int8")


# --------------------------------------------------------------------------- #
# Cache helpers
# --------------------------------------------------------------------------- #
def chapter_paths(book_id: str, chapter_num: int) -> tuple[Path, Path]:
    d = CACHE_DIR / book_id
    stem = f"chapter_{chapter_num:03d}"
    return d / f"{stem}.wav", d / f"{stem}.timings.json"


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def load_cached(book_id: str, chapter_num: int, clean_text: str | None = None) -> dict | None:
    """Return cached timings for a chapter, or None if missing / stale."""
    wav, js = chapter_paths(book_id, chapter_num)
    if not (wav.exists() and js.exists()):
        return None
    try:
        data = json.loads(js.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if clean_text is not None and data.get("text_hash") != text_hash(clean_text):
        return None
    return data


# --------------------------------------------------------------------------- #
# 1. Synthesis (Kokoro)
# --------------------------------------------------------------------------- #
def synthesize(
    text: str,
    out_path: Path,
    voice: str = DEFAULT_VOICE,
    speed: float = DEFAULT_SPEED,
    lang_code: str = DEFAULT_LANG,
    progress: ProgressCB = _noop,
) -> float:
    """Synthesise `text` to a 24 kHz wav. Returns duration in seconds.

    Takes the GPU only if Kokoro runs on CUDA. Kokoro is unloaded before returning.
    """
    device = _torch_device()
    with cuda_section(device):
        return _synthesize(text, out_path, voice, speed, lang_code, device, progress)


def _synthesize(text, out_path, voice, speed, lang_code, device, progress) -> float:
    from kokoro import KPipeline

    if device == "cpu":
        import torch

        torch.set_num_threads(AUDIO_CPU_THREADS)
    from kokoro import KModel

    tag = f"Kokoro ({device})"
    progress(f"{tag} · loading", 0.0)
    # Offline-first: resolve every file from the local cache, so a flaky
    # network can never stall a load (KPipeline would otherwise re-check
    # Hugging Face on every job). Only a never-downloaded file goes online.
    config = _hf_file(KOKORO_REPO, "config.json", progress, tag)
    weights = _hf_file(KOKORO_REPO, KModel.MODEL_NAMES[KOKORO_REPO], progress, tag)
    voice_file = _hf_file(KOKORO_REPO, f"voices/{voice}.pt", progress, tag)
    progress(f"{tag} · loading", 0.0)
    kmodel = KModel(repo_id=KOKORO_REPO, config=config, model=weights).to(device).eval()
    pipeline = KPipeline(lang_code=lang_code, repo_id=KOKORO_REPO, model=kmodel)
    try:
        progress(f"{tag} · synthesizing", 0.0)  # cancel checkpoint after the load
        total_chars = max(1, len(text))
        done_chars = 0
        chunks: list[np.ndarray] = []
        sentence_gap = np.zeros(int(SENTENCE_PAUSE_S * KOKORO_SR / speed), dtype=np.float32)
        para_gap = np.zeros(int(PARAGRAPH_PAUSE_S * KOKORO_SR / speed), dtype=np.float32)
        # Synthesise sentence by sentence: Kokoro yields one result per piece,
        # so every sentence is a cancel checkpoint (~1-2 s on CPU) instead of a
        # whole paragraph (often 5-10 s). Each piece's edge silence is trimmed
        # and replaced with a fixed pause, so pacing matches paragraph-level synthesis.
        for para in (p for p in text.split("\n\n") if p.strip()):
            for result in pipeline(para, voice=voice_file, speed=speed, split_pattern=SENTENCE_SPLIT):
                audio = getattr(result, "audio", None)
                if audio is None:
                    continue
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()
                chunks.append(_trim_silence(np.asarray(audio, dtype=np.float32).reshape(-1)))
                chunks.append(sentence_gap)
                done_chars += len(getattr(result, "graphemes", "") or "")
                progress(f"{tag} · synthesizing", min(0.99, done_chars / total_chars))
            if chunks:
                chunks[-1] = para_gap  # longer pause at the paragraph break
        if not chunks:
            raise RuntimeError("Kokoro produced no audio for this chapter.")
        full = np.concatenate(chunks)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), full, KOKORO_SR, subtype="PCM_16")
        return len(full) / KOKORO_SR
    finally:
        del pipeline, kmodel
        free_cuda()


def _trim_silence(audio: np.ndarray, threshold: float = 0.01, pad_s: float = 0.03) -> np.ndarray:
    """Cut leading/trailing near-silence (keeping a short pad) from one Kokoro piece."""
    loud = np.flatnonzero(np.abs(audio) > threshold)
    if loud.size == 0:
        return audio[:0]
    pad = int(pad_s * KOKORO_SR)
    return audio[max(0, loud[0] - pad): loud[-1] + pad + 1]


def _hf_file(repo: str, filename: str, progress: ProgressCB, tag: str) -> str:
    """Local cache first; download only if the file has never been fetched."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except Exception:
        progress(f"{tag} · downloading {filename.split('/')[-1]} (first use)", 0.0)
        return hf_hub_download(repo, filename)


def _whisper_model_path(progress: ProgressCB, tag: str) -> str:
    """Local snapshot of the Whisper model; download only on first use."""
    from huggingface_hub import snapshot_download

    repo = f"Systran/faster-whisper-{WHISPER_MODEL}"
    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception:
        progress(f"{tag} · downloading model (first use)", 0.0)
        return snapshot_download(repo, allow_patterns=["config.json", "model.bin", "tokenizer.json",
                                                       "vocabulary.*", "preprocessor_config.json"])


# --------------------------------------------------------------------------- #
# 2. Alignment (Faster-Whisper on an in-memory ndarray — never a file path)
# --------------------------------------------------------------------------- #
def load_audio_16k(path: Path) -> np.ndarray:
    """Read audio with soundfile -> mono float32 -> 16 kHz via numpy.interp."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = np.ascontiguousarray(data, dtype=np.float32)
    if sr != WHISPER_SR and len(data):
        target_len = int(round(len(data) * WHISPER_SR / sr))
        x_new = np.linspace(0, len(data) - 1, target_len)
        data = np.interp(x_new, np.arange(len(data)), data).astype(np.float32)
    return data


def transcribe_words(audio_16k: np.ndarray, progress: ProgressCB = _noop) -> tuple[list[dict], str]:
    """Word timestamps from Faster-Whisper. Returns (words, device used).

    The device is decided ONCE, before any alignment starts, and the job
    finishes on that device:
      * CUDA is used only if the runtime is available, the GPU is granted
        (Ollama evicted if free VRAM < ~1 GB, waiting at most ~3 s) and the
        model loads. Otherwise the job uses the CPU from the start.
      * Once segments are being decoded, an error fails the job; it is never
        silently restarted on another device at 0 %. (A CUDA failure is
        remembered so the next job goes straight to the CPU.)
    """
    global _whisper_cuda_ok
    assert isinstance(audio_16k, np.ndarray), "pass an ndarray, never a path (avoids PyAV)"
    device, compute_type = _whisper_device()
    if device == "cuda":
        with gpu_priority_section(
            "Whisper (cuda)", progress=lambda msg: progress(f"Whisper (cuda) · {msg}", 0.0)
        ) as granted:
            model = None
            if granted:
                try:
                    model = _load_whisper("cuda", compute_type, progress)
                except JobCancelled:
                    raise
                except Exception as exc:  # model load failed: nothing aligned yet
                    print(f"[audio_sync] Whisper failed to load on CUDA ({exc}); using CPU", flush=True)
                    _whisper_cuda_ok = False
            else:
                print("[audio_sync] VRAM not free within the wait; aligning this job on CPU", flush=True)
            if model is not None:
                # Committed to CUDA: from here on there is no device switch.
                try:
                    return _align(model, audio_16k, "cuda", progress), "cuda"
                except JobCancelled:
                    raise
                except Exception:
                    _whisper_cuda_ok = False  # next job starts on CPU
                    raise
    model = _load_whisper("cpu", "int8", progress)
    return _align(model, audio_16k, "cpu", progress), "cpu"


def _load_whisper(device: str, compute_type: str, progress: ProgressCB):
    from faster_whisper import WhisperModel

    tag = f"Whisper ({device})"
    path = _whisper_model_path(progress, tag)  # local path: no network check on load
    progress(f"{tag} · loading model", 0.0)
    model = WhisperModel(
        path, device=device, compute_type=compute_type,
        cpu_threads=AUDIO_CPU_THREADS if device == "cpu" else 0,
    )
    progress(f"Whisper ({device}) · model loaded", 0.0)  # cancel checkpoint
    return model


def _align(model, audio_16k: np.ndarray, device: str, progress: ProgressCB) -> list[dict]:
    tag = f"Whisper ({device})"
    print(f"[audio_sync] {tag}: aligning {len(audio_16k) / WHISPER_SR:.0f} s of audio", flush=True)
    try:
        duration = max(1e-6, len(audio_16k) / WHISPER_SR)
        progress(f"{tag} · aligning", 0.0)
        segments, _info = model.transcribe(
            audio_16k,
            language="en",
            word_timestamps=True,
            # The text is clean TTS speech, so greedy decoding is accurate
            # enough on CPU and several times faster than beam search.
            beam_size=5 if device == "cuda" else 1,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        words: list[dict] = []
        for seg in segments:  # generator: decoding happens here; cancel checked per segment
            for w in seg.words or []:
                words.append(
                    {"word": w.word.strip(), "start": round(float(w.start), 3), "end": round(float(w.end), 3)}
                )
            progress(f"{tag} · aligning", min(0.99, float(seg.end) / duration))
        return words
    finally:
        del model
        free_cuda()


# --------------------------------------------------------------------------- #
# 3. Map Whisper words -> book words (Bionic span indices)
# --------------------------------------------------------------------------- #
def _norm(word: str) -> str:
    return re.sub(r"[^a-z0-9]", "", word.lower().replace("’", "'"))


def _spread(weights: list[int], t0: float, t1: float) -> list[tuple[float, float]]:
    total = sum(weights) or 1
    out, t = [], t0
    for w in weights:
        dt = (t1 - t0) * w / total
        out.append((t, t + dt))
        t += dt
    return out


def align_to_text(source_words: list[str], whisper_words: list[dict], duration: float) -> list[dict]:
    """Give every source word a start/end time using Whisper's timings.

    Exact matches copy times; substituted runs (e.g. "1984" vs "nineteen
    eighty four") share the run's time span; words Whisper missed are
    interpolated between their neighbours.
    """
    n = len(source_words)
    src = [_norm(w) for w in source_words]
    hyp = [_norm(w["word"]) for w in whisper_words]
    starts: list[float | None] = [None] * n
    ends: list[float | None] = [None] * n

    sm = SequenceMatcher(None, src, hyp, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal" or (tag == "replace" and (i2 - i1) == (j2 - j1)):
            for k in range(i2 - i1):
                starts[i1 + k] = whisper_words[j1 + k]["start"]
                ends[i1 + k] = whisper_words[j1 + k]["end"]
        elif tag == "replace":
            t0, t1 = whisper_words[j1]["start"], whisper_words[j2 - 1]["end"]
            for k, (s, e) in enumerate(_spread([max(1, len(src[i])) for i in range(i1, i2)], t0, t1)):
                starts[i1 + k], ends[i1 + k] = s, e
        # "insert" (Whisper extra words) is ignored; "delete" (missed words) is
        # filled by interpolation below.

    # Interpolate runs of untimed words.
    i = 0
    while i < n:
        if starts[i] is not None:
            i += 1
            continue
        j = i
        while j < n and starts[j] is None:
            j += 1
        t0 = ends[i - 1] if i > 0 and ends[i - 1] is not None else 0.0
        t1 = starts[j] if j < n and starts[j] is not None else duration
        t1 = max(t1, t0)
        for k, (s, e) in enumerate(_spread([max(1, len(src[x])) for x in range(i, j)], t0, t1)):
            starts[i + k], ends[i + k] = s, e
        i = j

    # Enforce monotonic, non-overlapping times.
    out: list[dict] = []
    prev = 0.0
    for k in range(n):
        s = max(float(starts[k]), prev)
        e = max(float(ends[k]), s)
        out.append({"word": source_words[k], "start": round(s, 3), "end": round(e, 3)})
        prev = s
    return out


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def generate_chapter_audio(
    book_id: str,
    chapter: dict,
    voice: str = DEFAULT_VOICE,
    speed: float = DEFAULT_SPEED,
    lang_code: str = DEFAULT_LANG,
    force: bool = False,
    progress: ProgressCB = _noop,
) -> dict:
    """Synthesise + align one chapter, using the on-disk cache when valid."""
    num = int(chapter["chapter_num"])
    text = chapter["clean_text"]
    markdown = chapter.get("format") == "markdown"
    wav_path, json_path = chapter_paths(book_id, num)

    cached = load_cached(book_id, num, text)
    if cached and not force and cached.get("voice") == voice and abs(cached.get("speed", 0) - speed) < 1e-6:
        progress("done", 1.0)
        return cached

    t0 = time.time()
    # Build into a temp file; an existing cached chapter is only replaced on success.
    tmp_wav = wav_path.with_name(wav_path.stem + ".partial.wav")
    try:
        # Each stage takes the GPU only if it actually runs on CUDA.
        # Kokoro reads only the spoken parts: formulas in words, no code/tables/figures.
        duration = synthesize(speech_text(text, markdown), tmp_wav, voice, speed, lang_code, progress)
        progress("preparing audio", 0.0)
        audio_16k = load_audio_16k(tmp_wav)
        whisper_words, whisper_device = transcribe_words(audio_16k, progress)
    except BaseException:
        tmp_wav.unlink(missing_ok=True)  # cancelled or failed: discard the partial
        raise

    source_words = tokenize_words(text, markdown)
    timings = align_to_text(source_words, whisper_words, duration)
    data = {
        "book_id": book_id,
        "chapter_num": num,
        "voice": voice,
        "speed": speed,
        "lang_code": lang_code,
        "duration": round(duration, 3),
        "text_hash": text_hash(text),
        "generated_in_s": round(time.time() - t0, 1),
        "whisper_device": whisper_device,
        "words": timings,               # one entry per Bionic span (data-i)
        "whisper_words": whisper_words,  # raw [{"word","start","end"}]
    }
    try:
        progress("saving", 0.99)  # last cancel checkpoint: a cancelled job never replaces the cache
    except BaseException:
        tmp_wav.unlink(missing_ok=True)
        raise
    json_path.unlink(missing_ok=True)
    os.replace(tmp_wav, wav_path)
    json_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    progress("done", 1.0)
    return data
