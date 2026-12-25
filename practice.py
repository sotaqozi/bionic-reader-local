"""Read-aloud practice: follow a reader's voice through the text.

The browser streams microphone audio (16 kHz mono float32) in ~1 s chunks.
Each chunk is appended to a rolling buffer that Faster-Whisper `base.en`
transcribes on the CPU (int8). It uses no VRAM, so it never competes with
Ollama or a narration job for the GPU. The recognised words are aligned
to the book's words (the same indices as the reader's word spans) and
every passed word is marked:

    ok    read correctly
    miss  read as something else (we keep what was heard)
    skip  never read (the reader jumped over it)

Words near the end of the buffer can still change as more audio arrives, so
only words that ended at least `STABLE_S` before the end of the buffer are
committed; their audio is then cut from the buffer. The model always gets
NumPy arrays, never file paths (no PyAV).
"""

from __future__ import annotations

import threading
import time
import uuid
from difflib import SequenceMatcher

import numpy as np

import audio_sync

SR = audio_sync.WHISPER_SR
STABLE_S = 1.0          # words that ended this long before the buffer's end are final
MAX_BUFFER_S = 14.0     # keep at most this much uncommitted audio
MIN_AUDIO_S = 0.8       # don't transcribe less than this
LOOKAHEAD = 60          # expected words considered per alignment
SESSION_TTL_S = 30 * 60

_model = None
_model_lock = threading.Lock()
_sessions: dict[str, "Session"] = {}
_sessions_lock = threading.Lock()


def _norm(word: str) -> str:
    return audio_sync._norm(word)


def get_model():
    """Whisper base.en on the CPU, loaded once and kept (about 150 MB of RAM)."""
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel

            path = audio_sync._whisper_model_path(lambda *_: None, "practice")
            _model = WhisperModel(path, device="cpu", compute_type="int8",
                                  cpu_threads=audio_sync.AUDIO_CPU_THREADS)
        return _model


def warm_up() -> None:
    threading.Thread(target=get_model, daemon=True).start()


def _sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


# Alignment scores: a semi-global alignment of heard words (W) against the
# expected words (E). Trailing expected words are free (not read yet).
# A near miss scores below an extra word on purpose: otherwise words Whisper
# repeats from earlier text get pushed onto the next book words as misreads.
# A real misread between two correct words still wins (-0.7 beats an extra
# plus a skip, -1.6).
_OK, _MISS_NEAR, _SUB, _SKIP, _EXTRA = 2.0, -0.7, -1.0, -1.0, -0.6
MISS_RUN = 4            # this many misreads in a row aren't committed: likely misheard or misaligned


def align(expected: list[str], heard: list[str],
          lenient: list[bool] | None = None) -> list[tuple[int | None, int | None, str]]:
    """Return (expected index, heard index, kind) steps in order.

    kind: ok / miss / skip / extra. A hyphenated or run-together book word may
    match two heard words ("man-cook" vs "man cook"); those come back as one
    "ok" step on the first heard word plus an "extra" that is ignored, and two
    book words may match one heard word ("Arkadyevitch Oblonsky" heard as one).
    `lenient[i]` marks names: Whisper rarely spells them right, so a rough
    match counts as read correctly.
    """
    lenient = lenient or [False] * len(expected)
    n, m = len(expected), len(heard)
    neg = -1e9
    score = np.full((n + 1, m + 1), neg)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)  # 1 diag, 2 skip E, 3 extra W, 4 E~W+W, 5 E+E~W
    score[0, 0] = 0.0
    for j in range(1, m + 1):
        score[0, j] = score[0, j - 1] + _EXTRA
        back[0, j] = 3
    for i in range(1, n + 1):
        score[i, 0] = score[i - 1, 0] + _SKIP
        back[i, 0] = 2
        e = expected[i - 1]
        ok_at = 0.45 if lenient[i - 1] else 0.8
        for j in range(1, m + 1):
            s = _sim(e, heard[j - 1])
            diag = score[i - 1, j - 1] + (_OK if s >= ok_at else _MISS_NEAR if s >= 0.5 else _SUB)
            best, how = diag, 1
            v = score[i - 1, j] + _SKIP
            if v > best:
                best, how = v, 2
            v = score[i, j - 1] + _EXTRA
            if v > best:
                best, how = v, 3
            if j >= 2 and _sim(e, heard[j - 2] + heard[j - 1]) >= 0.85:
                v = score[i - 1, j - 2] + _OK + 0.5
                if v > best:
                    best, how = v, 4
            if i >= 2 and _sim(expected[i - 2] + e, heard[j - 1]) >= (0.6 if lenient[i - 1] else 0.85):
                v = score[i - 2, j - 1] + 2 * _OK + 0.5
                if v > best:
                    best, how = v, 5
            score[i, j] = best
            back[i, j] = how
    # Free end gap on E: the reader stopped somewhere inside the window.
    i_end = int(np.argmax(score[:, m]))
    steps: list[tuple[int | None, int | None, str]] = []
    i, j = i_end, m
    while i > 0 or j > 0:
        how = back[i, j]
        if how == 1:
            s = _sim(expected[i - 1], heard[j - 1])
            ok = s >= (0.45 if lenient[i - 1] else 0.8)
            steps.append((i - 1, j - 1, "ok" if ok else "miss"))
            i, j = i - 1, j - 1
        elif how == 5:
            steps.append((i - 1, j - 1, "ok"))
            steps.append((i - 2, j - 1, "ok"))
            i, j = i - 2, j - 1
        elif how == 2:
            steps.append((i - 1, None, "skip"))
            i -= 1
        elif how == 3:
            steps.append((None, j - 1, "extra"))
            j -= 1
        else:  # 4
            steps.append((None, j - 1, "extra"))
            steps.append((i - 1, j - 2, "ok"))
            i, j = i - 1, j - 2
    steps.reverse()
    return steps


class Session:
    def __init__(self, words: list[str], start: int):
        self.id = uuid.uuid4().hex[:12]
        self.words = words
        self.norm = [_norm(w) for w in words]
        # Names: capitalised words that never appear in lower case in this text.
        lower = {w for w in words if w[:1].islower()}
        self.lenient = [w[:1].isupper() and w.lower() not in lower for w in words]
        self.pos = max(0, min(start, len(words)))
        self.start = self.pos
        self.status: dict[int, str] = {}       # committed: idx -> ok/miss/skip
        self.heard: dict[int, str] = {}        # idx -> what was heard (misses)
        self.tentative = self.pos              # live cursor (uncommitted progress)
        self.buffer = np.zeros(0, dtype=np.float32)
        self.buffer_t0 = 0.0                   # absolute time of buffer[0]
        self.received_s = 0.0
        self.first_word_t: float | None = None
        self.last_word_t: float | None = None
        self.lock = threading.Lock()           # one transcription at a time
        self.data_lock = threading.Lock()
        self.touched = time.time()
        self.busy_s = 0.0
        self._trigrams: dict[tuple[str, str, str], list[int]] | None = None
        self.jumped = 0                        # times the reader was found elsewhere in the text
        self.lost_rounds = 0                   # passes in a row where nothing lined up

    # ------------------------------------------------------------------ #
    def add_audio(self, pcm: np.ndarray) -> None:
        with self.data_lock:
            self.buffer = np.concatenate([self.buffer, pcm])
            self.received_s += len(pcm) / SR
            self.touched = time.time()

    def _neutral(self, i: int) -> bool:
        # Words Whisper can't be held to: numbers ("1984") and symbols.
        w = self.norm[i]
        return not w or any(c.isdigit() for c in w)

    def process(self, final: bool = False) -> None:
        """Transcribe the buffer and commit stable words. Skips if already busy."""
        if not self.lock.acquire(blocking=final):
            return
        try:
            with self.data_lock:
                buf = self.buffer.copy()
                t0 = self.buffer_t0
            dur = len(buf) / SR
            if dur < MIN_AUDIO_S or self.pos >= len(self.words):
                return
            prompt = " ".join(self.words[max(0, self.pos - 20):self.pos]) or None
            began = time.time()
            segments, _ = get_model().transcribe(
                buf, language="en", word_timestamps=True, beam_size=1,
                # One greedy pass: the temperature fallback re-decodes clipped
                # audio up to 5 more times (2-5 s per call instead of ~0.5 s).
                temperature=0.0,
                condition_on_previous_text=False, vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                initial_prompt=prompt,
            )
            heard = [w for seg in segments for w in (seg.words or []) if _norm(w.word)]
            self.busy_s += time.time() - began
            if not heard:
                if dur > 4.0:  # silence: drop all but the last second
                    self._trim(int((dur - 1.0) * SR))
                return

            heard_norm = [_norm(w.word) for w in heard]
            steps = self._align(heard_norm)
            # Nothing lines up here: the reader may have started (or jumped) somewhere
            # else, e.g. reading the passage again from the top. Look for them.
            # Before the first word: look at once. Mid-session only after three passes in a
            # row, because Whisper sometimes repeats a phrase from earlier for one pass.
            n_ok = sum(1 for *_, k in steps if k == "ok")
            lost = len(heard_norm) >= 5 and n_ok < max(2, 0.3 * len(heard_norm))
            self.lost_rounds = self.lost_rounds + 1 if lost else 0
            if lost and (not self.status or self.lost_rounds >= 3):
                j = self._locate(heard_norm)
                if j is not None and abs(j - self.pos) > 3:
                    self.lost_rounds = 0
                    if not self.status:
                        self.start = j
                    self.pos = self.tentative = j
                    self.jumped += 1
                    steps = self._align(heard_norm)

            cutoff = dur if final else dur - STABLE_S
            # Stop before a run of misreads: committed marks can't be taken back.
            run, stop_at = 0, len(steps)
            for k, (ei, hj, kind) in enumerate(steps):
                if kind == "miss" and not self._neutral(self.pos + ei):
                    run += 1
                    if run >= MISS_RUN:
                        stop_at = k - run + 1
                        break
                elif kind == "ok":
                    run = 0
            last_commit_e = None
            last_commit_t = None
            pending_skips: list[int] = []
            for ei, hj, kind in steps[:stop_at]:
                if hj is not None and heard[hj].end > cutoff:
                    break
                if kind == "skip":
                    pending_skips.append(ei)
                    continue
                if kind == "extra":
                    last_commit_t = heard[hj].end
                    continue
                # ok / miss: everything skipped before it is really skipped.
                for s in pending_skips:
                    self._mark(self.pos + s, "ok" if self._neutral(self.pos + s) else "skip")
                pending_skips = []
                idx = self.pos + ei
                k = "ok" if kind == "ok" or self._neutral(idx) else "miss"
                self._mark(idx, k, heard[hj].word.strip())
                last_commit_e = ei
                last_commit_t = heard[hj].end
                abs_t = t0 + heard[hj].end
                if self.first_word_t is None:
                    self.first_word_t = t0 + heard[hj].start
                self.last_word_t = abs_t

            # Live cursor: the furthest expected word matched anywhere in the buffer,
            # including words that aren't final yet.
            base = self.pos
            matched = [ei for ei, hj, kind in steps if kind in ("ok", "miss")]
            if last_commit_e is not None:
                self.pos = base + last_commit_e + 1
            self.tentative = max(self.pos, base + max(matched) + 1) if matched else self.pos
            if last_commit_t is not None:
                self._trim(int(last_commit_t * SR))
            elif dur > MAX_BUFFER_S:  # speech that doesn't match the text
                self._trim(int((dur - 5.0) * SR))
        finally:
            self.lock.release()

    def _align(self, heard_norm: list[str]):
        window_end = min(len(self.words), self.pos + LOOKAHEAD)
        return align(self.norm[self.pos:window_end], heard_norm, self.lenient[self.pos:window_end])

    def _locate(self, heard_norm: list[str]) -> int | None:
        """Where in the text the heard words are, if at least two word triples agree."""
        if self._trigrams is None:
            idx: dict[tuple[str, str, str], list[int]] = {}
            n = self.norm
            for i in range(len(n) - 2):
                idx.setdefault((n[i], n[i + 1], n[i + 2]), []).append(i)
            self._trigrams = idx
        votes: dict[int, int] = {}
        for k in range(len(heard_norm) - 2):
            for p in self._trigrams.get(tuple(heard_norm[k:k + 3]), ()):
                votes[p - k] = votes.get(p - k, 0) + 1
        if not votes:
            return None
        best, n = max(votes.items(), key=lambda kv: (kv[1], -abs(kv[0] - self.pos)))
        return max(0, best) if n >= 2 else None

    def _mark(self, idx: int, kind: str, heard: str = "") -> None:
        self.status[idx] = kind
        if kind == "miss":
            self.heard[idx] = heard

    def _trim(self, samples: int) -> None:
        with self.data_lock:
            samples = max(0, min(samples, len(self.buffer)))
            self.buffer = self.buffer[samples:]
            self.buffer_t0 += samples / SR

    # ------------------------------------------------------------------ #
    def view(self, since: int = 0) -> dict:
        counts = {"ok": 0, "miss": 0, "skip": 0}
        for k in self.status.values():
            counts[k] += 1
        spoken = (self.last_word_t - self.first_word_t) if self.first_word_t is not None else 0.0
        read = counts["ok"] + counts["miss"]
        return {
            "session_id": self.id,
            "pos": self.pos,
            "tentative": self.tentative,
            "status": [[i, k, self.heard.get(i, "")] for i, k in sorted(self.status.items()) if i >= since],
            "counts": counts,
            "accuracy": round(100 * counts["ok"] / max(1, sum(counts.values()))),
            "wpm": round(read / spoken * 60) if spoken > 5 else None,
            "seconds": round(self.received_s, 1),
            # Time from the first to the last word heard: words read / this = wpm.
            "spoken_s": round(spoken, 1),
            "start": self.start,
            "jumped": self.jumped,
            "done": self.pos >= len(self.words),
            "lag_s": round(len(self.buffer) / SR, 1),
        }

    def summary(self) -> dict:
        v = self.view()
        v["misses"] = [{"i": i, "expected": self.words[i], "heard": self.heard.get(i, "")}
                       for i, k in sorted(self.status.items()) if k == "miss"]
        v["skips"] = [i for i, k in sorted(self.status.items()) if k == "skip"]
        return v


# ---------------------------------------------------------------------- #
def start(words: list[str], start_idx: int) -> Session:
    _gc()
    s = Session(words, start_idx)
    with _sessions_lock:
        _sessions[s.id] = s
    warm_up()
    return s


def get(session_id: str) -> Session | None:
    with _sessions_lock:
        return _sessions.get(session_id)


def stop(session_id: str) -> dict | None:
    with _sessions_lock:
        s = _sessions.pop(session_id, None)
    if s is None:
        return None
    s.process(final=True)
    return s.summary()


def _gc() -> None:
    now = time.time()
    with _sessions_lock:
        for sid in [k for k, s in _sessions.items() if now - s.touched > SESSION_TTL_S]:
            _sessions.pop(sid, None)


def pcm_from_bytes(raw: bytes) -> np.ndarray:
    """Little-endian float32 mono samples at 16 kHz, as the browser sends them."""
    pcm = np.frombuffer(raw[: len(raw) // 4 * 4], dtype="<f4").astype(np.float32)
    return np.clip(np.nan_to_num(pcm), -1.0, 1.0)
