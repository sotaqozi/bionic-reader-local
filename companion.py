"""Spoiler-free local book companion (ChromaDB retrieval + Ollama).

The spoiler wall is enforced at retrieval time with ChromaDB metadata:
    where={"$and": [{"book_id": book_id}, {"chapter_num": {"$lte": current_chapter}}]}
so passages beyond the reader's current chapter never reach the model.

Embeddings: ChromaDB's default ONNX MiniLM model (CPU, no VRAM). Set
BIONIC_EMBED=ollama:<model> (e.g. ollama:bge-m3) to embed with Ollama instead.
"""

from __future__ import annotations

import os
import re
import threading
from pathlib import Path

import requests

from gpu import OLLAMA_TIMEOUT, OLLAMA_URL, GPUBusy, ollama_section

BASE_DIR = Path(__file__).resolve().parent
CHROMA_DIR = BASE_DIR / "chroma_db"
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b")
# The companion's speed switch. qwen3.5:2b answers in seconds and can show its
# reasoning in the Study tutor, but makes more factual slips. Accurate uses
# qwen3:4b-instruct: not the default `qwen3:4b` tag, which is the Thinking
# build and reasons even with thinking off (~2000 hidden tokens, over a minute
# per answer). The Study tutor in Accurate uses that Thinking build on purpose:
# its reasoning is shown, and it takes about 85 s on a free 4 GB GPU (it can
# time out when a game or another app holds VRAM). To skip the reasoning, set
# BIONIC_ACCURATE_TUTOR_MODEL=qwen3:4b-instruct (about 40 s).
PROFILES = {
    "fast": os.environ.get("BIONIC_FAST_MODEL", "qwen3.5:2b"),
    "accurate": os.environ.get("BIONIC_ACCURATE_MODEL", "qwen3:4b-instruct"),
}
TUTOR_MODELS = {
    "fast": os.environ.get("BIONIC_FAST_TUTOR_MODEL", PROFILES["fast"]),
    "accurate": os.environ.get("BIONIC_ACCURATE_TUTOR_MODEL", DEFAULT_MODEL),
}
EMBED_BACKEND = os.environ.get("BIONIC_EMBED", "default")

CHUNK_CHARS = 1000
CHUNK_OVERLAP_PARAS = 1
TOP_K = 8

MODES = ("strict", "discussion", "tutor")
# Tutor answers reason first ("think": True), so they take longer and need more context.
TUTOR_TIMEOUT = float(os.environ.get("BIONIC_TUTOR_TIMEOUT", "240"))
TUTOR_NUM_CTX = int(os.environ.get("BIONIC_TUTOR_CTX", "6144"))
ACTION_TIMEOUT = float(os.environ.get("BIONIC_ACTION_TIMEOUT", "150"))  # Recap / Who's who / Key terms
# The accurate model only partly fits on a 4 GB GPU: loading it plus a long
# prompt can take a few minutes the first time.
ACCURATE_TIMEOUT = float(os.environ.get("BIONIC_ACCURATE_TIMEOUT", "240"))

# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
STRICT_PROMPT = """You are a spoiler-free reading companion for the book "{title}".
The reader is currently reading {position}. Nothing after that point exists for you.

RULES (follow all of them):
1. Answer ONLY from the PASSAGES below. They come only from the part of the book \
the reader has reached (up to and including {here}).
2. Do NOT use any knowledge you may have of this book, its author, adaptations, \
or summaries from your training data. Pretend you have never heard of it.
3. If a character, place, nickname or event does not appear in the passages, \
say plainly: "That hasn't appeared yet as of {here}" (or that you could not find it \
in what has been read so far). Never guess or speculate about what happens later.
4. Never hint at future events, foreshadowing payoffs, deaths, twists, or endings.
5. Keep answers short and scannable for an ADHD reader: a direct answer first, \
then up to 4 bullet points. Cite the bracketed labels, e.g. ({here}).
"""

DISCUSSION_PROMPT = """You are a thoughtful literary discussion partner for the book "{title}".
The reader is currently reading {position}.

You MAY discuss themes, symbolism, style, character psychology, historical context \
and interpretation, drawing on the PASSAGES below (up to and including {here}) and \
general literary knowledge.

ABSOLUTE SPOILER WALL:
- Never mention, hint at, or foreshadow ANY plot development, character fate, reveal, \
or event from after {here}, even if you know the book well.
- Do not say things like "this becomes important later" or "keep an eye on X".
- If answering would require later events, say you'll keep it spoiler-free and only \
discuss what has happened up to {here}.
Keep answers concise and well structured (short paragraphs or bullets). Cite the \
bracketed labels, e.g. ({here}).
"""

TUTOR_PROMPT = """You are a patient, encouraging study tutor helping a reader understand "{title}".
The reader is currently at {position}.

Your source of truth is the PASSAGES below (from the material up to and including {here}).

HOW TO ANSWER:
1. Open with a one- or two-sentence answer in plain language, no jargon.
2. Give one everyday analogy that captures the core idea.
3. Define every symbol and technical term you use. When a passage defines it, use that \
definition and cite the bracketed label, e.g. ({here}). If the passages don't define it, \
say you're assuming its usual meaning.
4. Break any derivation, proof or calculation into numbered steps (1., 2., 3., ...), one \
operation per step, each with a short "why".
5. Write all math in LaTeX: $...$ inline and $$...$$ on its own line for displayed equations. \
Never use \\( \\) or \\[ \\] delimiters.
6. If the passages don't cover the question, say so, then explain from general knowledge \
and label that part "General background (not from the text)". Never discuss later parts \
of this material beyond {here}.
7. End with one short check-your-understanding question.
Keep it ADHD-friendly: short paragraphs, no filler, bold only the key term.
"""

# Quick actions: preset requests answered with the STRICT rules, but with
# passages picked for the task instead of by similarity to a question.
ACTIONS = {
    "recap": """
TASK: "Previously on…" recap for a reader picking the book up again.
Write two parts, using only the passages:
**So far**: 3 to 5 bullets with the main story (or argument) up to {here}, oldest first.
**Where you left off**: 2 or 3 bullets on the most recent passages.
For this task, ignore the 4-bullet limit above. No predictions about what comes next.""",
    "cast": """
TASK: "Who's who" so far.
List the people (and any important groups or places) who have appeared up to {here}, most important first, at most 10, one line each: **Name**: who they are and how they relate to the others, only as the passages show it. Skip anyone the passages don't describe.
For this task, ignore the 4-bullet limit above.""",
    "terms": """
TASK: key terms so far.
List the key terms, concepts, symbols or formulas introduced up to {here}, at most 10, one line each: **Term**: a plain-language definition taken from the passages (write math in LaTeX, $...$). Skip anything the passages don't define.
For this task, ignore the 4-bullet limit above.""",
}
# The user turn for a quick action: an explicit request, so small models
# don't treat the button label as small talk.
ACTION_ASK = {
    "recap": "Write the \"Previously on…\" recap described in TASK, from the passages.",
    "cast": "Write the \"Who's who\" list described in TASK, from the passages.",
    "terms": "Write the key terms list described in TASK, from the passages.",
}
ACTION_QUERIES = {
    "recap": "the main events, what happened, decisions and turning points",
    "terms": "definition of a key term or concept, is defined as, we call, formula",
}
_NAME_RE = re.compile(r"\b[A-Z][a-z]+(?:[-'’][A-Z]?[a-z]+)*\b")


def frequent_names(chapters: list[dict], current_chapter: int, top: int = 14) -> list[str]:
    """Capitalised words that never appear in lower case, most frequent first.

    Only chapters up to `current_chapter` are read, so the list can't spoil anything.
    """
    text = "\n".join(c.get("clean_text", "") for c in chapters if int(c["chapter_num"]) <= current_chapter)
    lower = set(re.findall(r"\b[a-z][a-z'’-]*\b", text))
    counts: dict[str, int] = {}
    for w in (re.sub(r"['’]s$", "", m) for m in _NAME_RE.findall(text)):
        if w.lower() not in lower:
            counts[w] = counts.get(w, 0) + 1
    return [w for w, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n >= 2][:top]


def recent_passages(book_id: str, chapters: list[dict], current_chapter: int, n: int = 8) -> list[dict]:
    """Evenly spaced chunks from the last few sections up to current_chapter."""
    nums = sorted(int(c["chapter_num"]) for c in chapters if int(c["chapter_num"]) <= current_chapter)
    lo = nums[max(0, len(nums) - 3)] if nums else current_chapter
    col = get_collection()
    res = col.get(where={"$and": [{"book_id": book_id}, {"chapter_num": {"$lte": int(current_chapter)}},
                                  {"chapter_num": {"$gte": int(lo)}}]}, include=["documents", "metadatas"])
    items = sorted(({"text": d, "chapter_num": int(m["chapter_num"]), "chunk_index": int(m["chunk_index"]),
                     "distance": 0.0} for d, m in zip(res["documents"], res["metadatas"])
                    if int(m["chapter_num"]) <= current_chapter),
                   key=lambda h: (h["chapter_num"], h["chunk_index"]))
    if len(items) <= n:
        return items
    # Weight towards the section being read: half the picks come from its last chunks.
    cur = [h for h in items if h["chapter_num"] == current_chapter]
    keep_cur = cur[-(n // 2):] if cur else []
    rest = [h for h in items if h not in keep_cur]
    step = max(1, len(rest) // (n - len(keep_cur)))
    return rest[::step][: n - len(keep_cur)] + keep_cur


# (similar passages, recent passages) per action. About 8 passages keep the
# prompt near 2.5k tokens: the chat runs with num_ctx 4096, and on a 4 GB card
# qwen3:4b is partly on the CPU, so a full context is slow.
ACTION_MIX = {"recap": (3, 5), "cast": (6, 2), "terms": (5, 3)}


def action_passages(action: str, book_id: str, chapters: list[dict], current_chapter: int) -> tuple[list[dict], str]:
    """(passages, extra prompt text) for a quick action."""
    extra = ""
    k_similar, n_recent = ACTION_MIX[action]
    if action == "cast":
        names = frequent_names(chapters, current_chapter)
        query = " ".join(names) or "characters and how they are related"
        hits = retrieve(book_id, query, current_chapter, k=k_similar)
        if names:
            extra = "\nNames seen so far (most mentioned first): " + ", ".join(names)
    else:
        hits = retrieve(book_id, ACTION_QUERIES[action], current_chapter, k=k_similar)
    seen = {(h["chapter_num"], h["chunk_index"]) for h in hits}
    for h in recent_passages(book_id, chapters, current_chapter, n=n_recent):
        if (h["chapter_num"], h["chunk_index"]) not in seen:
            hits.append(h)
    hits.sort(key=lambda h: (h["chapter_num"], h["chunk_index"]))
    return hits, extra


# --------------------------------------------------------------------------- #
# ChromaDB
# --------------------------------------------------------------------------- #
_client = None
_collection = None
_init_lock = threading.Lock()
_index_status: dict[str, dict] = {}


class _OllamaEmbedding:
    """Minimal Chroma embedding function backed by Ollama's /api/embed."""

    def __init__(self, model: str):
        self.model = model

    def __call__(self, input):  # Chroma EF protocol
        with ollama_section():
            r = requests.post(f"{OLLAMA_URL}/api/embed", json={"model": self.model, "input": list(input)},
                              timeout=(5, OLLAMA_TIMEOUT))
            r.raise_for_status()
            return r.json()["embeddings"]

    def embed_documents(self, input):
        return self(input)

    def embed_query(self, input):
        return self(input)

    @staticmethod
    def name() -> str:
        return "ollama_bionic"

    def get_config(self) -> dict:
        return {"model": self.model}

    @staticmethod
    def build_from_config(config: dict) -> "_OllamaEmbedding":
        return _OllamaEmbedding(config["model"])

    def is_legacy(self) -> bool:
        return False


def get_collection():
    global _client, _collection
    with _init_lock:
        if _collection is None:
            import chromadb

            _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
            if EMBED_BACKEND.startswith("ollama:"):
                model = EMBED_BACKEND.split(":", 1)[1]
                name = "bionic_books_" + re.sub(r"[^a-zA-Z0-9]", "_", model)
                _collection = _client.get_or_create_collection(
                    name, embedding_function=_OllamaEmbedding(model), metadata={"hnsw:space": "cosine"}
                )
            else:
                _collection = _client.get_or_create_collection("bionic_books", metadata={"hnsw:space": "cosine"})
        return _collection


def chunk_chapter(text: str, max_chars: int = CHUNK_CHARS) -> list[str]:
    """Paragraph-aware chunks of roughly `max_chars`, overlapping by one paragraph."""
    paragraphs = [p for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for para in paragraphs:
        # Split pathological giant paragraphs on sentence boundaries.
        pieces = [para] if len(para) <= max_chars * 1.5 else re.split(r"(?<=[.!?])\s+", para)
        for piece in pieces:
            if buf and size + len(piece) > max_chars:
                chunks.append("\n\n".join(buf))
                buf = buf[-CHUNK_OVERLAP_PARAS:] if CHUNK_OVERLAP_PARAS else []
                size = sum(len(b) for b in buf)
            buf.append(piece)
            size += len(piece)
    if buf:
        chunks.append("\n\n".join(buf))
    return chunks


def is_indexed(book_id: str) -> bool:
    res = get_collection().get(where={"book_id": book_id}, limit=1)
    return bool(res.get("ids"))


def index_book(book_id: str, chapters: list[dict], force: bool = False) -> int:
    """Embed every chapter of a book into ChromaDB. Returns number of chunks."""
    col = get_collection()
    status = _index_status.setdefault(book_id, {})
    status.update(state="indexing", done=0, total=len(chapters), error=None)
    try:
        if is_indexed(book_id):
            if not force:
                status.update(state="ready", done=len(chapters))
                return 0
            col.delete(where={"book_id": book_id})
        count = 0
        for i, ch in enumerate(chapters, start=1):
            num = int(ch["chapter_num"])
            chunks = chunk_chapter(ch["clean_text"])
            if chunks:
                col.add(
                    ids=[f"{book_id}:{num}:{k}" for k in range(len(chunks))],
                    documents=chunks,
                    metadatas=[
                        {"book_id": book_id, "chapter_num": num, "chunk_index": k, "chapter_title": ch.get("title", "")}
                        for k in range(len(chunks))
                    ],
                )
                count += len(chunks)
            status["done"] = i
        status["state"] = "ready"
        return count
    except Exception as exc:  # surfaced to the UI
        status.update(state="error", error=str(exc))
        raise


def index_status(book_id: str) -> dict:
    st = _index_status.get(book_id)
    if st:
        return dict(st)
    try:
        return {"state": "ready" if is_indexed(book_id) else "missing"}
    except Exception as exc:
        return {"state": "error", "error": str(exc)}


def index_book_async(book_id: str, chapters: list[dict]) -> None:
    def run():
        try:
            index_book(book_id, chapters)
        except Exception:
            pass

    threading.Thread(target=run, daemon=True, name=f"index-{book_id}").start()


def delete_book(book_id: str) -> None:
    get_collection().delete(where={"book_id": book_id})
    _index_status.pop(book_id, None)


def spoiler_filter(book_id: str, current_chapter: int) -> dict:
    return {"$and": [{"book_id": book_id}, {"chapter_num": {"$lte": int(current_chapter)}}]}


def retrieve(book_id: str, question: str, current_chapter: int, k: int = TOP_K) -> list[dict]:
    """Semantic search restricted to chapters <= current_chapter."""
    col = get_collection()
    res = col.query(query_texts=[question], n_results=k, where=spoiler_filter(book_id, current_chapter))
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        # Defence in depth: never let a later chapter through.
        if int(meta["chapter_num"]) > int(current_chapter):
            continue
        hits.append({"text": doc, "chapter_num": int(meta["chapter_num"]),
                     "chunk_index": int(meta["chunk_index"]), "distance": float(dist)})
    # Present passages in reading order so the model sees the story's sequence.
    hits.sort(key=lambda h: (h["chapter_num"], h["chunk_index"]))
    return hits


# --------------------------------------------------------------------------- #
# Ollama
# --------------------------------------------------------------------------- #
_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


class CompanionError(RuntimeError):
    """A user-facing companion failure, with the HTTP status to report."""

    def __init__(self, message: str, status: int = 503):
        super().__init__(message)
        self.status = status


def ollama_status() -> dict:
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        names = [m["name"] for m in r.json().get("models", [])]
        return {"online": True, "models": names}
    except Exception as exc:
        return {"online": False, "error": str(exc), "models": []}


def model_for(profile: str | None, mode: str = "strict") -> str:
    if profile is None:
        return DEFAULT_MODEL
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {tuple(PROFILES)}")
    return TUTOR_MODELS[profile] if mode == "tutor" else PROFILES[profile]


def warm(profile: str, mode: str = "strict") -> None:
    """Load a profile's model ahead of the first question (and unload the others)."""
    model = model_for(profile, mode)
    with ollama_section(queue_s=0.5):  # never wait behind narration for a warm-up
        _unload_other_profiles(model)
        requests.post(f"{OLLAMA_URL}/api/generate",
                      json={"model": model, "keep_alive": "10m", "options": {"num_ctx": 4096}}, timeout=(5, 300))


def _unload_other_profiles(model: str) -> None:
    """Free VRAM for `model`: a 4 GB card can't hold both companion models."""
    try:
        loaded = [m["name"] for m in requests.get(f"{OLLAMA_URL}/api/ps", timeout=3).json().get("models", [])]
    except Exception:
        return
    for name in loaded:
        if name != model and (name in PROFILES.values() or name in TUTOR_MODELS.values()):
            try:
                requests.post(f"{OLLAMA_URL}/api/generate", json={"model": name, "keep_alive": 0}, timeout=10)
            except requests.RequestException:
                pass


def strip_reasoning(content: str) -> str:
    """Remove <think>…</think> blocks, a reasoning preamble that has only a
    closing tag, and an unterminated <think> tail."""
    content = _THINK_RE.sub("", content)
    if "</think>" in content:
        content = content.rsplit("</think>", 1)[1]
    if "<think>" in content:
        content = content.split("<think>", 1)[0]
    return content.strip()


def _ollama_chat(model: str, messages: list[dict], think: bool = False,
                 timeout: float | None = None) -> tuple[str, str]:
    """Return (answer, reasoning). With think=True the model reasons first
    (Ollama's top-level "think" flag) and the reasoning comes back separately."""
    timeout = timeout or (TUTOR_TIMEOUT if think else OLLAMA_TIMEOUT)
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": think,
        "options": {"temperature": 0.6 if think else 0.3, "num_ctx": TUTOR_NUM_CTX if think else 4096},
        "keep_alive": "5m",
    }
    if model.startswith("qwen3") and not think:
        # Qwen3 soft switch, belt-and-braces with "think": False.
        payload["messages"] = [*messages[:-1], {**messages[-1], "content": messages[-1]["content"] + " /no_think"}]

    def post() -> requests.Response:
        try:
            # (connect timeout, read timeout): never wait forever on Ollama.
            return requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=(5, timeout))
        except requests.ReadTimeout:
            raise CompanionError(
                f"Ollama didn't answer within {int(timeout)} s. It may still be loading {model} "
                "or be busy with another request. Try again in a moment.", 504)
        except requests.ConnectionError:
            raise CompanionError(
                f"Ollama isn't reachable at {OLLAMA_URL} (it may have stopped or run out of GPU memory). "
                "Start the Ollama app or run `ollama serve`, then ask again.", 503)
        except requests.RequestException as exc:
            raise CompanionError(f"Request to Ollama failed: {exc}", 502)

    r = post()
    if r.status_code == 400 and "think" in r.text.lower():
        payload.pop("think")  # model without thinking support
        # The larger tutor context only makes room for reasoning; without it,
        # 4096 keeps more of the model on a small GPU.
        payload["options"]["num_ctx"] = 4096
        r = post()
    if r.status_code == 404:
        raise CompanionError(f"Model {model} isn't installed in Ollama. Run: ollama pull {model}", 503)
    if not r.ok:
        try:
            detail = r.json().get("error") or r.text
        except ValueError:
            detail = r.text
        raise CompanionError(f"Ollama error ({r.status_code}): {detail[:300]}", 502)
    message = r.json().get("message", {})
    content = message.get("content", "") or ""
    reasoning = (message.get("thinking") or "").strip()
    if not reasoning and "</think>" in content:  # older Ollama: reasoning inline
        head = content.rsplit("</think>", 1)[0]
        reasoning = head.split("<think>", 1)[-1].strip()
    answer = strip_reasoning(content)
    if not answer:
        if reasoning:
            raise CompanionError("The model used up its context while reasoning and never wrote an answer. "
                                 "Try a narrower question.", 502)
        raise CompanionError("The model returned an empty answer. Try rephrasing the question.", 502)
    return answer, reasoning


def _position(ch: dict, reading_total: int) -> tuple[str, str]:
    """(long description, short name) of where the reader is."""
    title = ch.get("title", "")
    if ch.get("reading_num"):
        return f'Chapter {ch["reading_num"]} of {reading_total} ("{title}")', f'Chapter {ch["reading_num"]}'
    return f'the {ch.get("matter") or "front"} matter ("{title}")', f'"{title}"'


def ask(
    book_id: str,
    book_title: str,
    chapters: list[dict],
    question: str,
    current_chapter: int,
    mode: str = "strict",
    history: list[dict] | None = None,
    model: str = DEFAULT_MODEL,
    action: str | None = None,
) -> dict:
    """Answer a question about the book without spoilers past `current_chapter`.

    `current_chapter` is the internal chapter_num of the section being read;
    retrieval is limited to chapter_num <= current_chapter.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if action is not None and action not in ACTIONS:
        raise ValueError(f"action must be one of {tuple(ACTIONS)}")
    by_num = {int(c["chapter_num"]): c for c in chapters}
    if int(current_chapter) not in by_num:
        raise ValueError(f"Unknown chapter {current_chapter}")
    current_chapter = int(current_chapter)
    reading_total = sum(1 for c in chapters if c.get("reading_num"))
    position, here = _position(by_num[current_chapter], reading_total)

    extra = ""
    try:
        if action:
            hits, extra = action_passages(action, book_id, chapters, current_chapter)
        else:
            hits = retrieve(book_id, question, current_chapter)
    except GPUBusy as exc:
        raise CompanionError(str(exc), 503)
    except requests.RequestException as exc:
        raise CompanionError(f"Embedding the question failed (Ollama: {exc}).", 503)

    def label(num: int) -> str:
        c = by_num.get(num, {})
        return c.get("label") or c.get("title") or f"Section {num}"

    passages = "\n\n".join(f"[{label(h['chapter_num'])}] {h['text']}" for h in hits) or "(no passages found)"
    if action:  # quick actions always use the strict, passages-only rules
        mode = "strict"
    template = {"strict": STRICT_PROMPT, "discussion": DISCUSSION_PROMPT, "tutor": TUTOR_PROMPT}[mode]
    system = template.format(title=book_title, position=position, here=here)
    if action:
        system += ACTIONS[action].format(here=here) + extra
        question = ACTION_ASK[action]
    system += f"\n\nPASSAGES (only up to and including {here}):\n{passages}"

    messages = [{"role": "system", "content": system}]
    for turn in ([] if action else (history or [])[-6:]):
        # Answers given further into the book would leak spoilers.
        if turn.get("chapter") is not None and int(turn["chapter"]) > current_chapter:
            continue
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages.append({"role": turn["role"], "content": str(turn["content"])[:2000]})
    messages.append({"role": "user", "content": question})

    try:
        with ollama_section():  # fails fast if narration is using CUDA
            if EMBED_BACKEND.startswith("ollama:"):
                # Don't keep the embedder in VRAM next to the chat model on a 4 GB card.
                try:
                    requests.post(f"{OLLAMA_URL}/api/generate",
                                  json={"model": EMBED_BACKEND.split(":", 1)[1], "keep_alive": 0}, timeout=10)
                except requests.RequestException:
                    pass
            _unload_other_profiles(model)
            # Quick actions read ~8 passages: allow longer than a normal question.
            timeout = max(OLLAMA_TIMEOUT, ACTION_TIMEOUT) if action else None
            if model in (PROFILES["accurate"], DEFAULT_MODEL) and mode != "tutor":
                timeout = max(timeout or 0, ACCURATE_TIMEOUT)
            answer, reasoning = _ollama_chat(model, messages, think=(mode == "tutor"), timeout=timeout)
    except GPUBusy as exc:
        raise CompanionError(str(exc), 503)

    return {
        "answer": answer,
        "reasoning": reasoning if mode == "tutor" else "",
        "mode": mode,
        "current_chapter": current_chapter,
        "position": position,
        "sources": [{"chapter_num": h["chapter_num"], "label": label(h["chapter_num"]),
                     "chunk_index": h["chunk_index"], "preview": h["text"][:160]} for h in hits],
    }
