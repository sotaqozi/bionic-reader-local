"""Book ingestion: parse .txt, .epub and .pdf files into structured chapters.

Each chapter is a dict:
    {"chapter_num": int, "title": str, "raw_text": str, "clean_text": str}

`clean_text` has whitespace normalised inside paragraphs while paragraph
breaks are preserved as a blank line ("\n\n").

PDF chapters additionally carry "format": "markdown": their clean_text is
Markdown from docling (headings, lists, pipe tables, $$LaTeX$$ formulas,
```code``` and ![figure](/media/...) images), one block per paragraph.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

# Lines that look like chapter headings in plain-text books.
_NUMBER_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    "fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty"
)
_HEADING_RE = re.compile(
    rf"^\s*(chapter|book|part|prologue|epilogue|letter)\b"
    rf"(\s+([0-9]+|[ivxlcdm]+|(?:{_NUMBER_WORDS})(?:[-\s](?:{_NUMBER_WORDS}))?))?"
    rf"[\s.:\-—]*(.{{0,80}})$",
    re.IGNORECASE,
)
_GUTENBERG_START = re.compile(r"^\s*\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*$", re.I | re.M)
_GUTENBERG_END = re.compile(r"^\s*\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*$", re.I | re.M)

# Fallback section size when a .txt file has no detectable chapter headings.
_FALLBACK_WORDS_PER_SECTION = 3000
# EPUB documents shorter than this (cover, copyright, ...) are skipped.
_MIN_EPUB_WORDS = 40


# --------------------------------------------------------------------------- #
# Text normalisation
# --------------------------------------------------------------------------- #
def clean_text(raw_text: str) -> str:
    """Collapse whitespace inside paragraphs and keep paragraph breaks as '\\n\\n'.

    Paragraphs are separated by blank lines. If the text contains no blank
    lines at all (one paragraph per line), every non-empty line is treated
    as its own paragraph.
    """
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    text = text.replace("​", "").replace("﻿", "")
    if re.search(r"\n[ \t]*\n", text):
        blocks = re.split(r"\n[ \t]*\n+", text)
    else:
        blocks = text.split("\n")
    paragraphs = [re.sub(r"\s+", " ", b).strip() for b in blocks]
    return "\n\n".join(p for p in paragraphs if p)


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text))


# --------------------------------------------------------------------------- #
# Plain text
# --------------------------------------------------------------------------- #
def _read_text_file(path: Path) -> str:
    data = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _strip_gutenberg(text: str) -> str:
    start = _GUTENBERG_START.search(text)
    if start:
        text = text[start.end():]
    end = _GUTENBERG_END.search(text)
    if end:
        text = text[: end.start()]
    return text


def _is_heading(line: str, prev_blank: bool, next_blank: bool) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return False
    # Headings normally stand on their own line.
    if not (prev_blank and next_blank):
        return False
    return bool(_HEADING_RE.match(stripped))


def parse_txt(path: str | Path) -> list[dict]:
    text = _strip_gutenberg(_read_text_file(Path(path)))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    sections: list[tuple[str, list[str]]] = []
    current_title = "Front Matter"
    current: list[str] = []
    for i, line in enumerate(lines):
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i == len(lines) - 1 or not lines[i + 1].strip()
        if _is_heading(line, prev_blank, next_blank):
            sections.append((current_title, current))
            current_title = re.sub(r"\s+", " ", line.strip())
            current = []
        else:
            current.append(line)
    sections.append((current_title, current))

    chapters: list[dict] = []
    # Drop empty or near-empty sections (e.g. table of contents lines).
    detected = [(t, "\n".join(body)) for t, body in sections if _word_count("\n".join(body)) >= 20]

    if len(detected) <= 1:
        # No usable headings: split into fixed-size sections on paragraph bounds.
        bodies: list[str] = []
        buf: list[str] = []
        count = 0
        for para in clean_text(text).split("\n\n"):
            buf.append(para)
            count += _word_count(para)
            if count >= _FALLBACK_WORDS_PER_SECTION:
                bodies.append("\n\n".join(buf))
                buf, count = [], 0
        if buf:
            bodies.append("\n\n".join(buf))
        detected = [(f"Section {i}", body) for i, body in enumerate(bodies, start=1)]

    for num, (title, raw) in enumerate(detected, start=1):
        chapters.append(
            {
                "chapter_num": num,
                "title": title or f"Chapter {num}",
                "raw_text": raw.strip("\n"),
                "clean_text": clean_text(raw),
            }
        )
    return chapters


# --------------------------------------------------------------------------- #
# EPUB
# --------------------------------------------------------------------------- #
_BLOCK_TAGS = [
    "p", "div", "section", "article", "blockquote", "li", "pre", "tr",
    "h1", "h2", "h3", "h4", "h5", "h6", "dt", "dd", "figcaption", "hr",
]


def _html_to_text(html_bytes: bytes) -> tuple[str, str | None]:
    """Return (text_with_paragraph_breaks, first_heading)."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html_bytes, "html.parser")
    for tag in soup(["script", "style", "head", "title", "nav"]):
        tag.decompose()
    for sup in soup.find_all("sup"):  # footnote markers
        if sup.get_text(strip=True).isdigit():
            sup.decompose()

    heading = None
    for level in ("h1", "h2", "h3"):
        h = soup.find(level)
        if h and h.get_text(strip=True):
            heading = re.sub(r"\s+", " ", h.get_text(" ", strip=True))
            break

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(_BLOCK_TAGS):
        tag.insert_before("\n\n")
        tag.insert_after("\n\n")
    body = soup.body or soup
    return body.get_text(), heading


def parse_epub(path: str | Path) -> list[dict]:
    from ebooklib import ITEM_DOCUMENT, epub

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        book = epub.read_epub(str(path), options={"ignore_ncx": True})

    # Map document href -> TOC title, prefixed with its parent sections so
    # nested chapters read "Part I · I" instead of a bare "I".
    toc_titles: dict[str, str] = {}

    def join(prefix: str, title: str) -> str:
        title = re.sub(r"\s+", " ", title or "").strip()
        return f"{prefix} · {title}" if prefix and title else (title or prefix)

    def walk(entries, prefix: str = ""):
        for entry in entries:
            if isinstance(entry, tuple) and len(entry) == 2:
                section, children = entry
                name = join(prefix, getattr(section, "title", ""))
                if getattr(section, "href", None):
                    toc_titles.setdefault(section.href.split("#")[0], name)
                walk(children, name)
            elif getattr(entry, "href", None):
                toc_titles.setdefault(entry.href.split("#")[0], join(prefix, entry.title))

    toc = list(book.toc)
    if len(toc) == 1 and isinstance(toc[0], tuple):
        toc = list(toc[0][1])  # a single wrapper section (usually the book title) adds no information
    walk(toc)

    chapters: list[dict] = []
    for item_id, _linear in book.spine:
        item = book.get_item_with_id(item_id)
        if item is None or item.get_type() != ITEM_DOCUMENT:
            continue
        raw, heading = _html_to_text(item.get_content())
        cleaned = clean_text(raw)
        if _word_count(cleaned) < _MIN_EPUB_WORDS:
            continue
        num = len(chapters) + 1
        title = toc_titles.get(item.get_name()) or heading or f"Chapter {num}"
        # Avoid narrating the heading twice: drop it if it opens the body.
        first, _, rest = cleaned.partition("\n\n")
        if heading and rest and first.strip().lower() == heading.strip().lower():
            cleaned = rest
        chapters.append(
            {
                "chapter_num": num,
                "title": re.sub(r"\s+", " ", title).strip(),
                "raw_text": raw.strip(),
                "clean_text": cleaned,
            }
        )
    return chapters


# --------------------------------------------------------------------------- #
# PDF (docling -> Markdown)
# --------------------------------------------------------------------------- #
# Formula enrichment turns formula images into LaTeX (a CPU model; slower).
PDF_FORMULAS = os.environ.get("BIONIC_PDF_FORMULAS", "1") != "0"
# OCR is off by default: digital PDFs already contain their text.
PDF_OCR = os.environ.get("BIONIC_PDF_OCR", "0") == "1"
PDF_THREADS = int(os.environ.get("BIONIC_PDF_THREADS", str(max(1, (os.cpu_count() or 4) // 2))))
# Only a heading with no text of its own (a part title right before its first
# chapter) is merged into the next section; short sections such as a 2-line
# legal article stay separate so they appear in the chapter list.
_MIN_PDF_SECTION_WORDS = 1
_NUMBERED_RE = re.compile(r"^(?:(?:chapter|section|part)\s+)?(\d+(?:\.\d+)*)\.?\s+\S", re.I)
_IMG_LINK_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def _docling_artifacts() -> str | None:
    """Models fetched with `docling-tools models download` (offline-first)."""
    from docling.datamodel.settings import settings

    path = Path(os.environ.get("DOCLING_ARTIFACTS_PATH", settings.cache_dir / "models"))
    return str(path) if (path / "docling-project--docling-layout-heron").exists() else None


def _enable_formula_kv_cache() -> None:
    """Make docling's formula model use its KV cache.

    CodeFormulaV2 ships `"use_cache": false` in its generation_config, and
    transformers (4.5x) swaps docling's use_cache=True back to that model
    default because True is also the library default. Without the cache every
    generated token re-runs the vision encoder: ~3.5 s/token on CPU, i.e.
    minutes per formula. Setting the loaded model's own default fixes it."""
    from docling.models.inference_engines.vlm import transformers_engine as te

    if getattr(te.TransformersVlmEngine, "_bionic_kv_patch", False):
        return
    original = te.TransformersVlmEngine._load_model_for_repo

    def load(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        use = bool(getattr(self.options, "use_kv_cache", True))
        for cfg in (getattr(getattr(self, "vlm_model", None), "generation_config", None),
                    getattr(self, "generation_config", None)):
            if cfg is not None:
                cfg.use_cache = use
        return result

    te.TransformersVlmEngine._load_model_for_repo = load
    te.TransformersVlmEngine._bionic_kv_patch = True


def convert_pdf(path: str | Path, images_dir: Path, ocr: bool, formulas: bool) -> str:
    """Run docling and return Markdown; figures are written into images_dir."""
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling_core.types.doc import ImageRefMode

    opts = PdfPipelineOptions(
        do_ocr=ocr,
        do_table_structure=True,
        do_formula_enrichment=formulas,
        generate_picture_images=True,
        images_scale=2.0,  # crisp figures
        artifacts_path=_docling_artifacts(),
        # CPU only: the GPU belongs to Whisper/Ollama on a 4 GB card.
        accelerator_options=AcceleratorOptions(num_threads=PDF_THREADS, device=AcceleratorDevice.CPU),
    )
    if formulas:
        from docling.datamodel.vlm_engine_options import TransformersVlmEngineOptions

        # The formula model defaults to bfloat16, which most CPUs emulate very
        # slowly (an hour+ for a few formulas). float32 is fast on any CPU.
        cf = opts.code_formula_options.model_copy(deep=True)
        cf.engine_options = TransformersVlmEngineOptions(device=AcceleratorDevice.CPU, torch_dtype="float32",
                                                         use_kv_cache=True)
        opts.code_formula_options = cf
        _enable_formula_kv_cache()
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    doc = converter.convert(str(path)).document

    images_dir.mkdir(parents=True, exist_ok=True)
    md_path = images_dir.parent / "docling.md"
    doc.save_as_markdown(md_path, artifacts_dir=images_dir, image_mode=ImageRefMode.REFERENCED,
                         escape_html=False, escaping_underscores=False)
    markdown = md_path.read_text(encoding="utf-8")
    md_path.unlink(missing_ok=True)
    return markdown


def _strip_emphasis(text: str) -> str:
    """Drop **bold** / *italic* markers outside formulas and code."""
    from bionic import segments

    out = []
    for kind, seg in segments(text):
        if kind == "text":
            seg = re.sub(r"\*\*(.+?)\*\*", r"\1", seg)
            seg = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"\1", seg)
        out.append(seg)
    return "".join(out)


def _md_blocks(markdown: str, image_url: str) -> list[str]:
    """Normalise docling Markdown into "\\n\\n"-separable blocks."""
    text = markdown.replace("\r\n", "\n").replace("\u00a0", " ")
    # Keep fenced code blocks intact: their blank lines become "\n\u00a0\n".
    text = re.sub(r"```.*?```", lambda m: m.group(0).replace("\n\n", "\n\u00a0\n"), text, flags=re.S)

    def fix_image(m: re.Match) -> str:
        name = Path(m.group(2).replace("%20", " ")).name
        return f"![{m.group(1)}]({image_url}/{name})"

    out: list[str] = []
    for block in re.split(r"\n[ \t]*\n+", text):
        block = block.strip("\n")
        if not block.strip():
            continue
        s = block.strip()
        if s.startswith("```") or s.startswith("|"):
            out.append(s)
            continue
        s = _IMG_LINK_RE.sub(fix_image, s)
        if s.startswith("<!--") and "image" in s:
            continue  # a figure docling couldn't crop
        if s.startswith("$$") and s.endswith("$$"):
            out.append("$$" + re.sub(r"\s+", " ", s[2:-2]).strip() + "$$")
            continue
        lines = s.split("\n")
        if len(lines) > 1 and all(re.match(r"^\s*(?:[-*+•]|\d+[.)])\s+", ln) for ln in lines):
            out.append("\n".join(_strip_emphasis(re.sub(r"[ \t]+", " ", ln.strip())) for ln in lines))
            continue
        # Image refs may sit alone on a line inside a text block: split them out.
        parts = re.split(r"(!\[[^\]]*\]\([^)]+\))", s)
        for part in parts:
            part = re.sub(r"\s+", " ", part).strip()
            if part:
                out.append(part if part.startswith("![") else _strip_emphasis(part))
    return out


def _heading_rank(block: str) -> tuple[int, str] | None:
    """(rank, title) of a Markdown heading; lower rank = higher in the outline.

    docling emits most headings at the same Markdown level, so section
    numbering ("2.1 Method") refines it: 2 -> rank 20, 2.1 -> 21."""
    m = re.match(r"^(#{1,6})\s+(.+)$", block)
    if not m:
        return None
    title = m.group(2).strip()
    num = _NUMBERED_RE.match(title)
    depth = len(num.group(1).split(".")) if num else 1
    return len(m.group(1)) * 10 + depth - 1, title


def _split_sections(blocks: list[str], doc_title: str) -> list[tuple[str, list[str]]]:
    ranks = [_heading_rank(b) for b in blocks]
    present = sorted({r[0] for r in ranks if r})
    # Split at the highest outline level that occurs at least twice (a lone
    # top heading is usually the document's title).
    split_rank = next((r for r in present if sum(1 for x in ranks if x and x[0] == r) >= 2), None)

    sections: list[tuple[str, list[str]]] = []
    title, body = doc_title, []
    for block, rank in zip(blocks, ranks):
        if rank and split_rank is not None and rank[0] <= split_rank:
            sections.append((title, body))
            title, body = rank[1], []
        else:
            body.append(block)
    sections.append((title, body))

    # Merge near-empty sections (a part title right before its first chapter)
    # into the next one, keeping their heading inside the body.
    merged: list[tuple[str, list[str]]] = []
    carry: list[str] = []
    for i, (t, b) in enumerate(sections):
        content = carry + b
        words = sum(_word_count(x) for x in b if not x.startswith(("$$", "![", "```", "|")))
        has_media = any(x.startswith(("$$", "![", "|")) for x in b)
        if words < _MIN_PDF_SECTION_WORDS and not has_media and i < len(sections) - 1:
            carry = content + ([f"## {t}"] if t and t != doc_title else [])
            continue
        merged.append((t, content))
        carry = []
    return [(t, b) for t, b in merged if b]


def _pdf_title(path: Path) -> str | None:
    try:
        import pypdfium2 as pdfium

        meta = pdfium.PdfDocument(str(path)).get_metadata_dict()
        title = (meta.get("Title") or "").strip()
        return title or None
    except Exception:
        return None


def parse_pdf(
    path: str | Path,
    images_dir: str | Path | None = None,
    image_url: str = "",
    ocr: bool | None = None,
    formulas: bool | None = None,
) -> list[dict]:
    """PDF -> Markdown chapters split by heading level.

    Figures go to `images_dir` and are referenced as `image_url/<file>`."""
    path = Path(path)
    images_dir = Path(images_dir) if images_dir else path.parent / "images"
    ocr = PDF_OCR if ocr is None else ocr
    formulas = PDF_FORMULAS if formulas is None else formulas

    markdown = convert_pdf(path, images_dir, ocr=ocr, formulas=formulas)
    if not ocr and _word_count(re.sub(r"!\[[^\]]*\]\([^)]*\)|<!--.*?-->", "", markdown)) < 50:
        # Almost no text layer: a scanned PDF. Retry once with OCR.
        markdown = convert_pdf(path, images_dir, ocr=True, formulas=formulas)

    blocks = _md_blocks(markdown, image_url.rstrip("/"))
    doc_title = _pdf_title(path) or path.stem.replace("_", " ")
    first = _heading_rank(blocks[0]) if blocks else None
    if first and first[0] < 20 and not _pdf_title(path):
        doc_title = first[1]
    sections = _split_sections(blocks, doc_title)

    if len(sections) <= 1:  # no usable headings: fixed-size sections
        sections, buf, count = [], [], 0
        for block in blocks:
            buf.append(block)
            count += _word_count(block)
            if count >= _FALLBACK_WORDS_PER_SECTION:
                sections.append((f"Section {len(sections) + 1}", buf))
                buf, count = [], 0
        if buf:
            sections.append((f"Section {len(sections) + 1}", buf))

    chapters = []
    for num, (title, body) in enumerate(sections, start=1):
        text = "\n\n".join(body)
        chapters.append({
            "chapter_num": num,
            "title": re.sub(r"\s+", " ", title).strip() or f"Section {num}",
            "raw_text": text,
            "clean_text": text,
            "format": "markdown",
        })
    return chapters


# --------------------------------------------------------------------------- #
# Front / back matter
# --------------------------------------------------------------------------- #
_MATTER_RE = re.compile(
    r"^(title ?page|half ?title|cover|imprint|copyright|uncopyright|colophon|contents|"
    r"table of contents|dedication|epigraph|frontispiece|front matter|license|"
    r"acknowledge?ments?|about the (author|publisher|translator)|also by .*|endnotes|"
    r"bibliography|references|index|the full project gutenberg license.*)$",
    re.IGNORECASE,
)


def mark_matter(chapters: list[dict]) -> list[dict]:
    """Set chapter["matter"] to "front", "back" or None (a real chapter)."""
    seen_body = False
    for ch in chapters:
        last = ch.get("title", "").split("·")[-1].strip()
        if _MATTER_RE.match(last):
            ch["matter"] = "back" if seen_body else "front"
        else:
            ch["matter"] = None
            seen_body = True
    if not seen_body:  # never hide everything
        for ch in chapters:
            ch["matter"] = None
    return chapters


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def parse_book(path: str | Path, **pdf_options) -> list[dict]:
    """Parse a .txt, .epub or .pdf file into a list of chapter dicts.

    `pdf_options` go to `parse_pdf` (images_dir, image_url, ocr, formulas)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".epub":
        chapters = parse_epub(path)
    elif suffix == ".pdf":
        chapters = parse_pdf(path, **pdf_options)
    elif suffix in (".txt", ".text", ".md"):
        chapters = parse_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {suffix!r} (use .txt, .epub or .pdf)")
    if not chapters:
        raise ValueError("No readable text found in this book.")
    return mark_matter(chapters)
