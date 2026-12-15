"""
Parse the CAD codebook PDF into semantically meaningful chunks.

Strategy: rather than blindly splitting by length, we parse the PDF text
and split on section/subsection headers that match the CAD codebook structure
(e.g. "1.2 | Identity-directed abuse", "1.2.3 Derogation", "1.4 | Counter-speech").
Each chunk gets a label-relevant tag so the retriever has more signal.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path

import pdfplumber


# Heading patterns observed in cad_codebook_april2021.pdf
HEAD_TOP = re.compile(r"^\s*1\.\s*(\d+)\s*[|]\s*(.+?)\s*$")            # "1.2 | Identity-directed abuse"
HEAD_SUB = re.compile(r"^\s*1\.\s*(\d+)\.\s*(\d+)\s+(.+?)\s*$")        # "1.2.3 Derogation"
HEAD_SUB_DOT = re.compile(r"^\s*1\.\s*(\d+)\.(\d+)\s+(.+?)\s*$")
SECTION_KEYWORDS = {
    "Neutral", "Identity-directed abuse", "Threatening language",
    "Glorification", "Derogation", "Animosity", "Dehumanisation",
    "Person-directed abuse", "Counter-speech", "Non-hateful Slurs",
    "Affiliation-directed abuse", "Context",
    # subtype headers
    "Abuse about a person", "Abuse to a person",
}

# Map section titles to CAD label tags (for retriever conditioning / dedup)
SECTION_TO_LABEL_TAG = {
    "Neutral": "Neutral",
    "Identity-directed abuse": "IdentityDirectedAbuse",
    "Threatening language": "IdentityDirectedAbuse/threatening",
    "Glorification": "IdentityDirectedAbuse/glorification",
    "Derogation": "IdentityDirectedAbuse/derogation",
    "Animosity": "IdentityDirectedAbuse/animosity",
    "Dehumanisation": "IdentityDirectedAbuse/dehumanization",
    "Person-directed abuse": "PersonDirectedAbuse",
    "Abuse about a person": "PersonDirectedAbuse/about",
    "Abuse to a person": "PersonDirectedAbuse/to",
    "Counter-speech": "CounterSpeech",
    "Non-hateful Slurs": "Slur",
    "Affiliation-directed abuse": "AffiliationDirectedAbuse",
    "Context": "ContextAnnotation",
}


@dataclass
class Chunk:
    chunk_id: str
    section: str         # e.g. "Derogation"
    label_tag: str       # e.g. "IdentityDirectedAbuse/derogation"
    page_start: int
    page_end: int
    text: str


def _extract_pages(pdf_path: str | Path) -> list[str]:
    pages: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return pages


def _looks_like_heading(line: str) -> str | None:
    """If `line` is a section heading, return the canonical section title; else None."""
    if not line:
        return None
    stripped = line.strip()
    if len(stripped) > 80:
        return None
    # Direct exact section names
    for s in SECTION_KEYWORDS:
        if stripped == s or stripped.lower().rstrip(":") == s.lower():
            return s
        # 1.X | <Section name> style
        if stripped.endswith(s) and ("|" in stripped or re.match(r"^\s*1\.\d", stripped)):
            return s
    # Numbered subsection like "1.2.3 Derogation"
    m = HEAD_SUB.match(stripped)
    if m:
        title = m.group(3).strip()
        return title if title in SECTION_KEYWORDS else None
    return None


BULLET_CHARS = r'[•●○▪■◦◼]'


def _split_into_sentences(text: str) -> list[str]:
    """Sentence splitter for codebook PDF text using NLTK Punkt.

    Pre-processing:
      - Bullet chars are converted to newlines so each bullet item is treated
        as its own logical line (Punkt may otherwise glue them together).
      - Within each line, whitespace is collapsed so PDF visual line breaks
        inside a sentence are repaired.

    Then nltk.sent_tokenize handles abbreviations (e.g., i.e., Mr., U.S., ...)
    far more reliably than regex.
    """
    from nltk.tokenize import sent_tokenize  # local import keeps module import light

    text = re.sub(BULLET_CHARS, "\n", text)
    sentences: list[str] = []
    for paragraph in text.split("\n"):
        p = re.sub(r"\s+", " ", paragraph).strip()
        if not p:
            continue
        for s in sent_tokenize(p):
            s = s.strip()
            if s:
                sentences.append(s)
    return sentences


def _greedy_sentence_pack(
    sentences: list[str], target_chars: int, overlap_sents: int = 1,
) -> list[str]:
    """Pack sentences into ~target_chars chunks; carry overlap_sents from the
    previous chunk into the next to preserve cross-boundary context."""
    pieces: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for s in sentences:
        if buf and buf_len + len(s) + 1 > target_chars:
            pieces.append(" ".join(buf))
            if overlap_sents > 0 and len(buf) >= overlap_sents:
                buf = buf[-overlap_sents:] + [s]
            else:
                buf = [s]
            buf_len = sum(len(x) + 1 for x in buf)
        else:
            buf.append(s)
            buf_len += len(s) + 1
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def chunk_codebook(
    pdf_path: str | Path,
    subchunk_chars: int | None = None,
    overlap_sents: int = 1,
    atomic_sentences: bool = False,
) -> list[Chunk]:
    """Parse codebook PDF into chunks.

    Modes:
      - `atomic_sentences=True`: each chunk = ONE sentence (uses NLTK Punkt).
        Overrides subchunk_chars. Best paired with a higher `top_k` (e.g. 10).
      - `subchunk_chars=N`: pack sentences into ~N-char chunks (overlap_sents
        trailing sentences carry over to the next chunk).
      - both unset: keep whole section as one chunk (original behavior).
    """
    pages = _extract_pages(pdf_path)
    flat: list[tuple[int, str]] = []
    for i, page_text in enumerate(pages, start=1):
        for line in page_text.split("\n"):
            flat.append((i, line))

    chunks: list[Chunk] = []
    current_section: str | None = None
    current_lines: list[str] = []
    current_page_start = 1
    current_page_end = 1

    def flush():
        nonlocal current_lines, current_section, current_page_start, current_page_end
        if current_section and current_lines:
            cleaned = [ln for ln in current_lines if ln.strip()]
            text = _postprocess("\n".join(cleaned))
            if not text.strip():
                current_lines = []
                return
            tag = SECTION_TO_LABEL_TAG.get(current_section, current_section)
            # Decide pieces: atomic sentences, packed sub-chunks, or whole section
            if atomic_sentences:
                pieces = _split_into_sentences(text)
            elif subchunk_chars and subchunk_chars > 0:
                sentences = _split_into_sentences(text)
                pieces = _greedy_sentence_pack(sentences, subchunk_chars, overlap_sents=overlap_sents)
            else:
                pieces = [text]
            for j, piece in enumerate(pieces):
                if not piece.strip():
                    continue
                base = re.sub(r'[^a-zA-Z0-9]+', '_', current_section).strip('_')[:40]
                suffix = f"_p{j:02d}" if len(pieces) > 1 else ""
                cid = f"cb_{len(chunks):02d}_{base}{suffix}"
                chunks.append(
                    Chunk(
                        chunk_id=cid,
                        section=current_section,
                        label_tag=tag,
                        page_start=current_page_start,
                        page_end=current_page_end,
                        text=piece,
                    )
                )
        current_lines = []

    # The codebook starts with "Key advice for completing annotations" before any 1.X section.
    # We treat content before the first section as an "Annotator guidance" chunk.
    intro_started = True
    current_section = "Annotator guidance"
    current_page_start = 1

    for page_no, line in flat:
        head = _looks_like_heading(line)
        if head:
            flush()
            current_section = head
            current_page_start = page_no
            current_page_end = page_no
            continue
        current_lines.append(line)
        current_page_end = page_no

    flush()
    # Drop empty/trivial chunks. Looser threshold in atomic mode (single sentences are short).
    min_chars = 10 if atomic_sentences else 100
    chunks = [c for c in chunks if len(c.text) > min_chars]
    return chunks


def _postprocess(text: str) -> str:
    # Remove page header noise like "The Contextual Abuse Dataset | Codebook" and page numbers
    out = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            continue
        if "Codebook" in s and "Contextual Abuse" in s:
            continue
        if re.fullmatch(r"\d{1,3}", s):
            continue
        if re.fullmatch(r"20\d{2}", s):
            continue
        out.append(s)
    return "\n".join(out)


def save_chunks(chunks: list[Chunk], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def load_chunks(path: str | Path) -> list[Chunk]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out.append(Chunk(**d))
    return out


def main():
    import argparse
    from src.utils.io import load_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--out", default=None, help="Output JSONL path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pdf_path = cfg["paths"]["cad_codebook_pdf"]
    out = args.out or str(Path(cfg["paths"]["data_dir"]) / "codebook_chunks.jsonl")

    chunks = chunk_codebook(pdf_path)
    save_chunks(chunks, out)
    print(f"Saved {len(chunks)} codebook chunks → {out}")
    for c in chunks:
        print(f"  [{c.chunk_id}] {c.section:<32} (p{c.page_start}-{c.page_end}, {len(c.text)} chars)")


if __name__ == "__main__":
    main()
