# Bionic Reader

A local, offline-capable reader for ADHD-friendly **Bionic Reading**, with
word-synced neural narration (Kokoro + Faster-Whisper) and a **spoiler-free**
book companion (ChromaDB + Ollama).

![Reading Anna Karenina: bionic text with the spoken word highlighted, companion chat open](docs/screenshot.png)

Everything runs on your own machine: no accounts, no cloud APIs. Built and tested on Windows 11
with Python 3.12 and a 4 GB GPU; the commands below are PowerShell.

## Install

```powershell
git clone https://github.com/sotaqozi/bionic-reader-local.git
cd bionic-reader-local
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional: Whisper aligns words much faster on an NVIDIA GPU. Install the CUDA 12 runtime libraries
into the venv (see **Devices** under Notes):

```powershell
pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12
```

PDFs are parsed by [docling](https://github.com/docling-project/docling) on the CPU. Fetch its
models once (about 1.3 GB), after which PDF parsing works offline:

```powershell
docling-tools models download layout tableformer code_formula
```

For the companion, install [Ollama](https://ollama.com), keep it running and pull the model:

```powershell
ollama pull qwen3:4b
```

Kokoro voices and the Whisper `base.en` model download from Hugging Face on first use, then work
offline.

## Start

```powershell
uvicorn app:app
```

Open http://127.0.0.1:8000, click **+ Add book** and pick a `.txt`, `.epub` or `.pdf`.

## Using it

- **Generate narration** synthesizes the current chapter, then aligns every word. Chapters marked ♪
  already have audio cached in `cache/<book_id>/`. Pick a voice from the **Voice** list: British
  (`bm_`/`bf_`, default `bm_george`) or American (`am_`/`af_`). The language follows the voice.
  A voice is downloaded (about 0.5 MB) the first time it's used, then works offline.
- **Cancel** stops a job at the next sentence or Whisper segment, usually within 1–2 s. If the
  job is stuck in something that can't be interrupted, such as a model load, it is marked
  cancelled after 5 s anyway and the button comes back. The stuck worker's result is discarded.
- Click any word to jump the audio there. The spoken word is highlighted and the page follows it
  (scrolling yourself pauses that for 4 s). Untick **Follow** to freeze both the highlight and the
  page; tick it again to jump back to the spoken word.
- Shortcuts: **Space** play/pause, **← / →** ±5 s, **[ / ]** previous/next chapter.
- **Companion ⇥** opens the chat. The chapter selector sets the spoiler wall: retrieval only
  returns passages from chapters 1 to the one you're on.
  - **Strict recap**: answers only from those passages, and says so when someone hasn't appeared yet.
  - **Literary discussion**: themes and symbolism, never later plot.
  - **Study tutor**: for textbooks and papers. Explains in plain language with an analogy,
    defines each symbol from the passages, and breaks derivations into numbered steps. The model
    reasons first (`"think": true`), so answers take longer (up to `$env:BIONIC_TUTOR_TIMEOUT`,
    default 240 s). Its reasoning appears in a collapsible **Reasoning** box above the answer.
- Formulas (`$…$`, `$$…$$`) render with KaTeX in both the reader and the chat. KaTeX is
  vendored in `static/vendor/katex`, so it works offline.

## PDFs

- docling converts the PDF to Markdown, keeping headings, lists, tables and formulas (as LaTeX).
  Figures are saved to `cache/<book_id>/images/` and shown inline.
- Sections are split at the highest heading level that occurs at least twice. Numbering refines
  the level, so "2.1 Method" stays inside "2 Background". A heading with no text of its own (a part
  title) is merged into the next
  one; short sections stay separate. "References" and "Bibliography" count as back matter.
- Bionic bolding skips formulas, inline code and code blocks. Narration skips display equations,
  code, tables and figures, and reads short inline formulas aloud ("x sub i squared").
- Options (set before starting uvicorn):
  - `$env:BIONIC_PDF_FORMULAS = "0"`: skip formula recognition (much faster; formulas are then
    shown as "[formula could not be read]").
  - `$env:BIONIC_PDF_OCR = "1"`: OCR every page. OCR is off by default because digital PDFs
    already contain their text. A PDF with almost no text layer (a scan) is retried with OCR
    automatically.

## Files

| File | Role |
|---|---|
| `ingestion.py` | `.txt` / `.epub` / `.pdf` (docling) → `[{chapter_num, title, raw_text, clean_text}]` |
| `bionic.py` | Bionic HTML formatter (bolding rules, amber punctuation, `.w` word spans; skips LaTeX and code; Markdown blocks for PDFs) |
| `audio_sync.py` | Kokoro TTS → 24 kHz wav → 16 kHz ndarray → Faster-Whisper word timings → aligned to book words |
| `companion.py` | ChromaDB index (`chroma_db/`) + Ollama chat behind the spoiler wall |
| `gpu.py` | Shared GPU lock, CUDA cache clearing, Ollama model eviction |
| `app.py` | FastAPI backend; frontend is `static/index.html` |

Data lives next to the code: `books/` (parsed books), `cache/` (wav + timings), `chroma_db/`.

## Notes

- **4 GB VRAM**: only audio stages that really run on CUDA claim the GPU (see VRAM priority below).
  CPU stages never block chat and never evict Ollama.
- **Devices**: Kokoro follows PyTorch (the default Windows wheel is the CPU build, so it runs on
  the CPU). Whisper runs on CUDA (`float16`) whenever the CUDA 12 runtime can be found;
  `gpu.py` registers these folders at startup:
  1. `site-packages\nvidia\*\bin` from `nvidia-cublas-cu12` / `nvidia-cuda-runtime-cu12`
     (`pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12`),
  2. any folders in `$env:BIONIC_CUDA_DLL_DIRS`,
  3. otherwise Ollama's own copy, `%LOCALAPPDATA%\Programs\Ollama\lib\ollama\cuda_v12`.
  cuDNN comes bundled with CTranslate2. Without any of these, Whisper runs on CPU `int8`.
  The progress bar shows the device actually used, e.g. `Whisper (cuda) · aligning`.
- **VRAM priority**: Whisper outranks the companion. Before it loads on CUDA, it unloads Ollama
  only if free VRAM is below `$env:BIONIC_MIN_FREE_VRAM_MB` (default 1024). It runs in a short
  burst, about 10 s for a 5-minute chapter, then releases the GPU so Ollama reloads on the next
  question. A question asked during that burst waits up to `$env:BIONIC_CHAT_QUEUE_S`
  (default 10 s). The device is chosen once per job, before Whisper loads. If VRAM isn't free
  within `$env:BIONIC_GPU_WAIT_S` (default 3 s), or CUDA fails to load, the whole job aligns on the
  CPU. Alignment is never restarted on another device partway through. If CUDA fails mid-job, the
  job fails and the next one starts on the CPU.
- **Offline-first models**: Kokoro (model, config, voices) and Whisper load straight from the
  local Hugging Face cache, and go online only for a file that has never been downloaded. A flaky
  network can't stall a job.
- **No PyAV**: Whisper receives a NumPy array (soundfile → mono → `numpy.interp` to 16 kHz), never a path.
- **Embeddings** use ChromaDB's built-in MiniLM model on the CPU. It downloads about 80 MB the
  first time a book is indexed, then works offline. To use Ollama's `bge-m3` instead, run
  `$env:BIONIC_EMBED = "ollama:bge-m3"` before starting uvicorn.
- Narration jobs can be cancelled from the audio bar, and only one runs at a time (others queue).
  Chat keeps working during narration. Audio work runs on the CPU and is capped at half the cores
  (`$env:BIONIC_AUDIO_THREADS`), so Ollama stays responsive. Only a stage that really uses CUDA
  evicts Ollama, and chat refuses politely while one runs.
- Chapters are labelled in reading order: front and back matter (Imprint, Colophon…) aren't
  counted, so "Chapter 1" is the book's first real chapter. The spoiler wall covers that chapter
  and anything before it.
- Other settings: `$env:OLLAMA_MODEL` (default `qwen3:4b`), `$env:OLLAMA_URL`,
  `$env:OLLAMA_TIMEOUT` (seconds per chat request, default 90).

## License

MIT, see [LICENSE](LICENSE). KaTeX in `static/vendor/katex` is MIT-licensed by its authors
(see its own `LICENSE`).
