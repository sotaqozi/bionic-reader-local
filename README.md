# Bionic Reader

A reading app for long books, papers and PDFs that runs on your own computer. No accounts, no
cloud, no API keys.

Made by **sotaqozi**. Coded to [my playlist on Spotify](https://open.spotify.com/playlist/53tBfjqFZedeOjlCjKK9I3).

![The reader with its main controls numbered 1 to 6](docs/overview.png)

| | What it is | What you do |
|---|---|---|
| **1** | **+ Add book** | Pick a `.txt`, `.epub` or `.pdf` |
| **2** | **Chapters** | Move with ‹ › or the **[** **]** keys |
| **3** | **Reading modes** | Read, Pacer, Speed, Read aloud (keys **1**–**4**) |
| **4** | **Aa** | Font, spacing, page colour, Dyslexia-friendly |
| **5** | **Generate narration** | Make the audio once, then **Space** plays it |
| **6** | **Companion** | Ask about the book, without spoilers |

The first time you open the app, a short guide walks through these six controls. Press **?** to
see it again.

## Quick start

**1. Install** (once). Needs Python 3.12 and [Ollama](https://ollama.com). The full commands are
under [Install](#install).

```powershell
pip install -r requirements.txt
```

**2. Start** the app, then open http://127.0.0.1:8000.

```powershell
uvicorn app:app
```

**3. Add a book.** Click **+ Add a book**, or **Show me around** for the guide.

<img src="docs/welcome.png" alt="Welcome screen with Add a book and Show me around buttons, and a picture of each reading mode" width="720">

**4. Read.** Pick a mode, press **Space**, and open the companion when you have a question.

## Four ways to read

<table>
<tr>
<td width="50%"><img src="docs/mode-read.png" alt="Read mode: the spoken word is highlighted in blue"><br><b>Read</b>: the narrator reads and the spoken word lights up.</td>
<td width="50%"><img src="docs/mode-pacer.png" alt="Pacer mode: one line is bright, the rest of the page is dimmed"><br><b>Pacer</b>: one line at a time, at a pace you set (80–500 wpm).</td>
</tr>
<tr>
<td><img src="docs/mode-speed.png" alt="Speed mode: one word in the middle of the screen with an orange focus letter"><br><b>Speed</b>: one word at a time (150–700 wpm). Look at the orange letter.</td>
<td><img src="docs/mode-aloud.png" alt="Read-aloud summary: 103 words read of 112, 90% correct, 232 words a minute, with a correct, misread and skipped breakdown and Read it again and Keep going buttons"><br><b>Read aloud</b>: you read to the mic, the app marks skipped and misread words.</td>
</tr>
</table>

## Make the text comfortable

<img src="docs/display.png" alt="The Aa panel with the Dyslexia-friendly preset: wide font, extra spacing, blue-tinted page" width="720">

Open **Aa**. **Dyslexia-friendly** sets a wide font, extra spacing and a tinted page in one click.

## Ask about the book

<img src="docs/companion.png" alt="The companion answering who Levin is, using only chapters 1 to 5, with the source chapter shown under the answer" width="720">

Open **Companion ⇥**. It only reads the chapters up to the one you're on, so it can't spoil the
rest. **Recap so far**, **Who's who** and **Key terms** answer with one click.

## The guide

<img src="docs/guide.png" alt="The in-app guide pointing at the reading modes, with a picture of each mode" width="720">

Seven short steps, each pointing at the real button. **→** next, **←** back, **Esc** to close.

## How it works

Everything is one FastAPI server (`app.py`) and one page (`static/index.html`). The page talks to
the server over a small JSON API; the heavy work happens in a few Python modules, each with one
job.

```mermaid
flowchart LR
    UI["Browser<br/>static/index.html"] -->|JSON API| APP["app.py<br/>FastAPI"]
    APP --> ING["ingestion.py<br/>txt / epub / pdf (docling)"]
    APP --> BIO["bionic.py<br/>bionic HTML"]
    APP --> AUD["audio_sync.py<br/>Kokoro voice + Whisper timings"]
    APP --> COMP["companion.py<br/>spoiler-free Q&A"]
    APP --> PRAC["practice.py<br/>read-aloud tracking"]
    COMP --> CHROMA[("chroma_db/<br/>ChromaDB")]
    COMP --> OLL["Ollama<br/>qwen3 models"]
    AUD --> GPU["gpu.py<br/>shares the GPU"]
    COMP --> GPU
    ING --> BOOKS[("books/")]
    AUD --> CACHE[("cache/<br/>wav + word timings")]
```

<details>
<summary><b>What happens when you add a book, press play or ask a question</b></summary>

What happens on each action:

- **Adding a book**: `ingestion.py` splits it into chapters and saves them to `books/`. PDFs go
  through docling, which keeps headings, tables, formulas and figures. The book is then indexed
  in ChromaDB, chapter by chapter, for the companion.
- **Opening a chapter**: `bionic.py` turns the text into HTML with every word in its own span, so
  the page can bold, highlight, pace or flash words without asking the server again. The Pacer
  and Speed modes run entirely in the browser.
- **Generate narration**: a background job runs Kokoro to speak the chapter, then Faster-Whisper
  to find when each word is said, and matches those words back to the book's words. The wav and
  timings are cached in `cache/`, so a chapter is only narrated once. `gpu.py` makes sure Whisper
  and the chat model don't fight over a 4 GB GPU.
- **Asking the companion**: `companion.py` searches ChromaDB only in chapters up to the one you're
  on (the spoiler wall), puts the best passages into a prompt and asks a local model in Ollama.
  The Fast / Accurate switch picks which model.
- **Read aloud**: the browser sends your microphone audio once a second. `practice.py` runs a
  small Whisper on the CPU (so the GPU stays free), and lines up what it heard with the book's
  words to mark each one as read, misread or skipped. Audio is kept in memory only.

Nothing leaves your machine except the one-time model downloads (Hugging Face for Kokoro and
Whisper, Ollama for the chat models, docling's PDF models).

</details>

## Install

```powershell
git clone https://github.com/sotaqozi/bionic-reader-local.git
cd bionic-reader-local
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional: with an NVIDIA GPU, Whisper lines up the words much faster. Install the CUDA 12
runtime libraries into the venv (see **Devices** under Notes):

```powershell
pip install nvidia-cublas-cu12 nvidia-cuda-runtime-cu12
```

PDFs are parsed by [docling](https://github.com/docling-project/docling) on the CPU. Fetch its
models once (about 1.3 GB), after which PDF parsing works offline:

```powershell
docling-tools models download layout tableformer code_formula
```

For the companion, install [Ollama](https://ollama.com), keep it running and pull the two models
behind its **Fast** / **Accurate** switch, plus `qwen3:4b` for the Accurate Study tutor
(about 2.7, 2.5 and 2.5 GB):

```powershell
ollama pull qwen3.5:2b
```

```powershell
ollama pull qwen3:4b-instruct
```

```powershell
ollama pull qwen3:4b
```

On a 4 GB GPU, turn on flash attention and an 8-bit KV cache so more of each model fits in VRAM
(then restart Ollama):

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
[Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
```

Kokoro voices and the Whisper `base.en` model come from Hugging Face the first time they're
needed; after that, nothing goes online.

## Start

```powershell
uvicorn app:app
```

Open http://127.0.0.1:8000, click **+ Add book** and pick a `.txt`, `.epub` or `.pdf`.

## More detail

Everything below is reference. Open a section when you need it.

<details>
<summary><b>Reading modes</b></summary>

Switch with the bar at the top of the page, or keys **1**–**4**.

| Mode | What it does |
|---|---|
| **Read** | Scroll and read. With narration, the spoken word is highlighted and the page follows it. |
| **Pacer** | A guide moves down the page line by line at your pace (80–500 wpm) and dims everything else. **Start** or **Space** always uses that pace; if you play the narration from the player instead, the guide follows the voice. |
| **Speed** | One word at a time in the centre of the screen (150–700 wpm), with a marked focus letter, longer pauses at punctuation and paragraph ends, and the surrounding words below. The pauses are balanced so the real pace matches the number you set. |
| **Read aloud** | Read to the app through your microphone. While it records, the bar shows **Recording**, the time and how many words it has heard. Start anywhere: if you don't begin at the highlighted word, it finds where you are. It marks each word read correctly, misread (with what it heard) or skipped, and ends with a summary: words you actually read, accuracy, words a minute and reading time (first to last word, so the numbers agree). **Read it again** repeats the same passage; **Keep going** carries on from where you stopped. Click a misread word to hear the narrator say it. |

**Aa** (display) holds the text options: bionic bolding on or off, fixation, size, four fonts
(Sans, Serif, Wide, Round), letter, word and line spacing, and six page colours (two dark, sepia,
paper, and blue or green tints that work as coloured overlays). **Dyslexia-friendly** sets a wide
font, extra spacing and a tinted page in one click.

</details>

<details>
<summary><b>Narration, shortcuts and the companion</b></summary>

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
- Shortcuts: **Space** play/pause (in Pacer and Speed without narration: start/pause the mode;
  in Read aloud: start/stop), **← / →** ±5 s (Pacer: a line, Speed: 10 words), **[ / ]**
  previous/next chapter, **1–4** reading modes, **?** the guide.
- **Companion ⇥** opens the chat. **Accurate** (`qwen3:4b-instruct`, the default) and **Fast**
  (`qwen3.5:2b`) take about the same time on a free 4 GB RTX 3050 Ti: a question 10–17 s, Recap
  and Who's who 17–29 s. Fast uses less VRAM (1.9 vs 2.4 GB) but makes more slips, such as saying
  a character "hasn't appeared yet" when they have. Switching loads the other model in the
  background and unloads the first; only one fits. Avoid the plain `qwen3:4b` tag for questions:
  it is the Thinking build and reasons even with thinking off (50–125 s per answer).
  The chapter selector sets the spoiler wall: retrieval only returns passages from chapters 1 to
  the one you're on.
  - **Strict recap**: answers only from those passages, and says so when someone hasn't appeared yet.
  - **Literary discussion**: themes and symbolism, never later plot.
  - **Study tutor**: for textbooks and papers. Explains in plain language with an analogy,
    defines each symbol from the passages, and breaks derivations into numbered steps. The model
    reasons first and its reasoning appears in a collapsible **Reasoning** box above the answer:
    about 60 s with Fast, 85 s with Accurate (which uses the Thinking build `qwen3:4b`; limit
    `$env:BIONIC_TUTOR_TIMEOUT`, default 240 s). A game or another app using VRAM can push it
    past the limit.
  - Quick buttons: **Recap so far** ("previously on…" plus where you left off), **Who's who**
    (people met so far; names are counted from the chapters you've read) and **Key terms**
    (definitions so far). They use the strict, passages-only rules and take 17–29 s on a free
    4 GB GPU (limit `$env:BIONIC_ACTION_TIMEOUT`, default 150 s).
- Formulas (`$…$`, `$$…$$`) render with KaTeX in both the reader and the chat. KaTeX is
  vendored in `static/vendor/katex`, so it works offline.

</details>

<details>
<summary><b>PDFs</b></summary>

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

</details>

<details>
<summary><b>Files</b></summary>

| File | Role |
|---|---|
| `ingestion.py` | `.txt` / `.epub` / `.pdf` (docling) → `[{chapter_num, title, raw_text, clean_text}]` |
| `bionic.py` | Bionic HTML formatter (bolding rules, amber punctuation, `.w` word spans; skips LaTeX and code; Markdown blocks for PDFs) |
| `audio_sync.py` | Kokoro TTS → 24 kHz wav → 16 kHz ndarray → Faster-Whisper word timings → aligned to book words |
| `companion.py` | ChromaDB index (`chroma_db/`) + Ollama chat behind the spoiler wall |
| `gpu.py` | Shared GPU lock, CUDA cache clearing, Ollama model eviction |
| `practice.py` | Read aloud: CPU Whisper on the microphone stream, aligned to the book's words (ok / misread / skipped) |
| `app.py` | FastAPI backend; frontend is `static/index.html` |

Data lives next to the code: `books/` (parsed books), `cache/` (wav + timings), `chroma_db/`.

</details>

<details>
<summary><b>Notes</b></summary>

- **Read aloud uses no VRAM**: it runs its own Whisper `base.en` on the CPU (int8, about 0.5 s per
  pass), so the companion keeps the GPU. The browser sends 16 kHz audio once a second; words are
  final about 1–2 s after you say them. Names Whisper can't spell (capitalised words that never
  appear in lower case) are matched loosely, and numbers are never marked wrong. Your voice is
  processed in memory only and never saved.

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
- Other settings: `$env:BIONIC_FAST_MODEL` (default `qwen3.5:2b`), `$env:BIONIC_ACCURATE_MODEL`
  (default `qwen3:4b-instruct`), `$env:BIONIC_FAST_TUTOR_MODEL` / `$env:BIONIC_ACCURATE_TUTOR_MODEL`
  (Study tutor; defaults `qwen3.5:2b` and `qwen3:4b`, both show their reasoning),
  `$env:BIONIC_ACCURATE_TIMEOUT` (default 240 s), `$env:OLLAMA_URL`,
  `$env:OLLAMA_TIMEOUT` (seconds per chat request, default 90).

</details>

## Credits

Made by **sotaqozi**. Most of it was written with
[this playlist](https://open.spotify.com/playlist/53tBfjqFZedeOjlCjKK9I3) on.

## License

MIT, see [LICENSE](LICENSE). KaTeX in `static/vendor/katex` is MIT-licensed by its authors
(see its own `LICENSE`).
