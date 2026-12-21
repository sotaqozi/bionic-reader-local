"""Bionic Reading HTML formatter.

Typographic rules
-----------------
* 1-character words ("a", "I")           -> unbolded
* 2-character words ("is", "in", "on")   -> bold the 1st character
* 3-character words                       -> bold the 1st character, EXCEPT when
  the 2nd and 3rd characters are the same letter ("all" -> <b>al</b>l) so the
  trailing double letter does not snag the eye
* words >= 4 characters                   -> bold max(1, ceil(len * fixation))
* punctuation ; , . ! ? — :               -> <span class="punct">…</span> (amber)

Every spoken word is wrapped in <span class="w" data-i="N"> where N is the
word's index in `tokenize_words(text)`; audio timings use the same index so
the reader can highlight / seek word by word.

Protected regions are never bolded, never word-indexed and never narrated:
    $…$, $$…$$     LaTeX (rendered by KaTeX in the browser: <span class="tex">)
    `…`, ```…```   inline code and fenced code blocks

Markdown chapters (from PDFs, `markdown=True`) also get block structure:
headings, lists, tables, figures and display equations. Plain-text and EPUB
chapters keep the original paragraph-only layout (and identical word indices).
"""

from __future__ import annotations

import html
import math
import re
from typing import Iterator

PUNCT_CHARS = ";,.!?—:"

# A "word" is a run of letters/digits, allowing internal apostrophes and
# hyphens (don't, Anna's, well-known).
_WORD = r"[^\W_]+(?:['’\-][^\W_]+)*"
_TOKEN_RE = re.compile(rf"(?P<word>{_WORD})|(?P<punct>[{re.escape(PUNCT_CHARS)}])|(?P<other>.)", re.S)
_WORD_RE = re.compile(_WORD)

# Inline protected regions. `$…$` must hug its content (no space just inside
# the dollars), so prices like "$5 and $10" stay ordinary text.
_PROTECT_RE = re.compile(
    r"(?P<dmath>\$\$.+?\$\$)"
    r"|(?P<imath>(?<![\\$\w])\$(?=[^\s$])(?:\\.|[^$\\\n])+?(?<=[^\s\\])\$(?![\w$]))"
    r"|(?P<code>`[^`\n]+`)",
    re.S,
)

# Markdown blocks (one block = one "\n\n"-separated paragraph).
_FENCE_RE = re.compile(r"^```[^\n]*\n(.*?)\n?```\s*$", re.S)
_DMATH_BLOCK_RE = re.compile(r"^\$\$(.+?)\$\$$", re.S)
_IMAGE_RE = re.compile(r"^!\[([^\]]*)\]\((/media/[A-Za-z0-9_./-]+)\)$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.S)
_COMMENT_RE = re.compile(r"^<!--(.*?)-->$", re.S)
_LIST_ITEM_RE = re.compile(r"^\s*(?:([-*+•])|(\d+)[.)])\s+(.*)$")
_TABLE_SEP_RE = re.compile(r"^\|?[\s:|-]+\|?$")


# --------------------------------------------------------------------------- #
# Words
# --------------------------------------------------------------------------- #
def bold_length(word: str, fixation: float = 0.4) -> int:
    """Number of leading characters of `word` to bold."""
    n = len(word)
    if n <= 1:
        return 0
    if n == 2:
        return 1
    if n == 3:
        return 2 if word[1].lower() == word[2].lower() else 1
    return min(n, max(1, math.ceil(n * fixation)))


def bionic_word(word: str, fixation: float = 0.4) -> str:
    """Format a single word as Bionic HTML (escaped)."""
    if not any(ch.isalpha() for ch in word):  # pure numbers stay plain
        return html.escape(word)
    k = bold_length(word, fixation)
    if k == 0:
        return html.escape(word)
    return f"<b>{html.escape(word[:k])}</b>{html.escape(word[k:])}"


def punct_span(ch: str) -> str:
    return f'<span class="punct">{html.escape(ch)}</span>'


# --------------------------------------------------------------------------- #
# Segmentation (shared by HTML, word indices and narration text, so the three
# always agree on which words exist)
# --------------------------------------------------------------------------- #
def segments(text: str) -> Iterator[tuple[str, str]]:
    """Split inline text into ("text" | "dmath" | "imath" | "code", piece)."""
    pos = 0
    for m in _PROTECT_RE.finditer(text):
        if m.start() > pos:
            yield "text", text[pos:m.start()]
        yield m.lastgroup, m.group(0)
        pos = m.end()
    if pos < len(text):
        yield "text", text[pos:]


def blocks(clean_text: str, markdown: bool = False) -> Iterator[tuple[str, object]]:
    """Classify each paragraph. Spoken kinds: "text", "heading", "list"."""
    for para in clean_text.split("\n\n"):
        if not para.strip():
            continue
        if not markdown:
            yield "text", para
            continue
        s = para.strip()
        if s.startswith("```") and (m := _FENCE_RE.match(s)):
            yield "code", m.group(1).replace("\n\u00a0\n", "\n\n")
        elif m := _DMATH_BLOCK_RE.match(s):
            yield "math", m.group(1).strip()
        elif m := _IMAGE_RE.match(s):
            yield "image", (m.group(1), m.group(2))
        elif m := _COMMENT_RE.match(s):
            yield "comment", m.group(1).strip()
        elif m := _HEADING_RE.match(s):
            yield "heading", (len(m.group(1)), m.group(2).strip())
        elif s.startswith("|") and all(line.strip().startswith("|") for line in s.split("\n")):
            yield "table", s
        elif all(_LIST_ITEM_RE.match(line) for line in s.split("\n")):
            items = [_LIST_ITEM_RE.match(line) for line in s.split("\n")]
            yield "list", (bool(items[0].group(2)), [it.group(3) for it in items])
        else:
            yield "text", s


def _spoken_texts(clean_text: str, markdown: bool) -> Iterator[str]:
    """Every inline string whose words are indexed (and narrated)."""
    for kind, value in blocks(clean_text, markdown):
        if kind == "text":
            yield value
        elif kind == "heading":
            yield value[1]
        elif kind == "list":
            yield from value[1]


def tokenize_words(text: str, markdown: bool = False) -> list[str]:
    """Return the spoken words of `text` in reading order (same indices as the HTML spans)."""
    words: list[str] = []
    for piece in _spoken_texts(text, markdown):
        for kind, seg in segments(piece):
            if kind == "text":
                words.extend(_WORD_RE.findall(seg))
    return words


# --------------------------------------------------------------------------- #
# Narration text
# --------------------------------------------------------------------------- #
_TEX_WORDS = {
    r"\alpha": "alpha", r"\beta": "beta", r"\gamma": "gamma", r"\delta": "delta", r"\epsilon": "epsilon",
    r"\varepsilon": "epsilon", r"\theta": "theta", r"\lambda": "lambda", r"\mu": "mu", r"\pi": "pi",
    r"\sigma": "sigma", r"\tau": "tau", r"\phi": "phi", r"\varphi": "phi", r"\omega": "omega",
    r"\Delta": "delta", r"\Sigma": "sigma", r"\Omega": "omega", r"\nabla": "nabla", r"\partial": "partial",
    r"\infty": "infinity", r"\cdot": " times ", r"\times": " times ", r"\leq": " is at most ",
    r"\le": " is at most ", r"\geq": " is at least ", r"\ge": " is at least ", r"\neq": " is not equal to ",
    r"\approx": " is approximately ", r"\in": " in ", r"\to": " to ", r"\rightarrow": " to ",
    r"\sum": "the sum of ", r"\int": "the integral of ", r"\sqrt": "the square root of ",
    r"\log": "log ", r"\ln": "ln ", r"\exp": "exp ", r"\sin": "sine ", r"\cos": "cosine ",
}


def speak_tex(tex: str, max_words: int = 12) -> str:
    """A rough spoken form of a short inline formula ("x_i^2" -> "x sub i squared")."""
    t = tex.strip("$ ")
    t = re.sub(r"\\(?:mathrm|mathbf|mathit|mathcal|text|operatorname|boldsymbol)\s*\{([^{}]*)\}", r"\1", t)
    t = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r" \1 over \2 ", t)
    t = re.sub(r"\^\s*\{?2\}?", " squared ", t)
    t = re.sub(r"\^\s*\{?3\}?", " cubed ", t)
    t = re.sub(r"\^\s*\{([^{}]*)\}|\^\s*(\w)", lambda m: f" to the {m.group(1) or m.group(2)} ", t)
    t = re.sub(r"_\s*\{([^{}]*)\}|_\s*(\w)", lambda m: f" sub {m.group(1) or m.group(2)} ", t)
    for cmd in sorted(_TEX_WORDS, key=len, reverse=True):
        t = re.sub(re.escape(cmd) + r"(?![A-Za-z])", _TEX_WORDS[cmd], t)
    t = t.replace("=", " equals ").replace("+", " plus ").replace("<", " is less than ").replace(">", " is greater than ")
    t = re.sub(r"(?<=\s)-(?=\s)|^-", " minus ", t)
    t = re.sub(r"\\[A-Za-z]+|[{}\\^_&]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t if t and len(t.split()) <= max_words else "a formula"


def speech_text(clean_text: str, markdown: bool = False) -> str:
    """The text Kokoro reads: spoken blocks only, inline formulas in words,
    code and display math left out. Plain chapters come back unchanged."""
    paras: list[str] = []
    for piece in _spoken_texts(clean_text, markdown):
        out: list[str] = []
        for kind, seg in segments(piece):
            if kind == "text":
                out.append(seg)
            elif kind == "imath":
                out.append(speak_tex(seg))
        para = re.sub(r"\s+", " ", "".join(out)).strip()
        if para and _WORD_RE.search(para):
            paras.append(para)
    return "\n\n".join(paras)


# --------------------------------------------------------------------------- #
# HTML
# --------------------------------------------------------------------------- #
def _tex_html(tex: str, display: bool) -> str:
    """Raw LaTeX for KaTeX to render client-side (shown as-is if KaTeX is missing)."""
    cls = "tex display" if display else "tex"
    return f'<span class="{cls}">{html.escape(tex)}</span>'


def inline_html(text: str, fixation: float = 0.4, start_index: int = 0, indexed: bool = True) -> tuple[str, int]:
    """Bionic HTML for one inline string; returns (html, next_word_index).
    With indexed=False words are bolded but get no .w span (tables)."""
    out: list[str] = []
    idx = start_index
    for kind, seg in segments(text):
        if kind == "dmath":
            out.append(_tex_html(seg[2:-2], display=True))
        elif kind == "imath":
            out.append(_tex_html(seg[1:-1], display=False))
        elif kind == "code":
            out.append(f"<code>{html.escape(seg[1:-1])}</code>")
        else:
            for m in _TOKEN_RE.finditer(seg):
                if m.lastgroup == "word":
                    word = m.group("word")
                    if indexed:
                        out.append(f'<span class="w" data-i="{idx}">{bionic_word(word, fixation)}</span>')
                        idx += 1
                    else:
                        out.append(bionic_word(word, fixation))
                elif m.lastgroup == "punct":
                    out.append(punct_span(m.group("punct")))
                else:
                    out.append(html.escape(m.group("other")))
    return "".join(out), idx


def paragraph_to_html(paragraph: str, fixation: float = 0.4, start_index: int = 0) -> tuple[str, int]:
    """Convert one paragraph; returns (html, next_word_index)."""
    return inline_html(paragraph, fixation, start_index)


def _table_html(block: str, fixation: float) -> str:
    rows = [line.strip().strip("|").split("|") for line in block.split("\n")]
    lines = block.split("\n")
    head: list[list[str]] = []
    body: list[list[str]] = []
    for i, (line, cells) in enumerate(zip(lines, rows)):
        if _TABLE_SEP_RE.match(line.strip()) and "-" in line:
            head, body = body, []  # rows before the separator are the header
            continue
        body.append(cells)

    def row(cells: list[str], tag: str) -> str:
        return "<tr>" + "".join(f"<{tag}>{inline_html(c.strip(), fixation, indexed=False)[0]}</{tag}>"
                                for c in cells) + "</tr>"

    thead = "<thead>" + "".join(row(r, "th") for r in head) + "</thead>" if head else ""
    return f'<div class="table-wrap"><table>{thead}<tbody>{"".join(row(r, "td") for r in body)}</tbody></table></div>'


def to_bionic_html(clean_text: str, fixation: float = 0.4, markdown: bool = False) -> str:
    """Convert normalised text (paragraphs separated by '\\n\\n') to Bionic HTML."""
    parts: list[str] = []
    idx = 0
    for kind, value in blocks(clean_text, markdown):
        if kind == "text":
            body, idx = inline_html(value, fixation, idx)
            parts.append(f"<p>{body}</p>")
        elif kind == "heading":
            level, title = value
            body, idx = inline_html(title, fixation, idx)
            tag = f"h{min(6, max(3, level + 1))}"
            parts.append(f'<{tag} class="sub">{body}</{tag}>')
        elif kind == "list":
            ordered, items = value
            lis = []
            for item in items:
                body, idx = inline_html(item, fixation, idx)
                lis.append(f"<li>{body}</li>")
            tag = "ol" if ordered else "ul"
            parts.append(f"<{tag}>{''.join(lis)}</{tag}>")
        elif kind == "math":
            parts.append(f'<div class="math-block">{_tex_html(value, display=True)}</div>')
        elif kind == "code":
            parts.append(f'<pre class="code"><code>{html.escape(value)}</code></pre>')
        elif kind == "image":
            alt, url = value
            cap = f"<figcaption>{html.escape(alt)}</figcaption>" if alt and alt.lower() not in ("image", "figure") else ""
            parts.append(f'<figure><img src="{html.escape(url)}" alt="{html.escape(alt or "Figure")}" loading="lazy">{cap}</figure>')
        elif kind == "table":
            parts.append(_table_html(value, fixation))
        elif kind == "comment" and "formula" in value:
            parts.append('<div class="tex-missing">[formula could not be read from the PDF]</div>')
    return "\n".join(parts)
