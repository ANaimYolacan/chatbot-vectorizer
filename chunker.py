"""
Smart semantic chunking for Turkish university documents.

Splits sections into chunks that are:
  - Semantically complete (never cut mid-sentence)
  - Context-aware (section title prepended, overlap between chunks)
  - Appropriately sized for embedding retrieval
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

import nltk

from config import CHUNK_MAX_CHARS, CHUNK_OVERLAP_CHARS, LANGUAGE


# ── Ensure NLTK data is available ───────────────────────────────────────────────
def _ensure_nltk_data():
    """Download the punkt_tab tokeniser if not already present."""
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        print("Downloading NLTK punkt_tab tokeniser…")
        nltk.download("punkt_tab", quiet=True)


_ensure_nltk_data()


@dataclass
class Chunk:
    """A single chunk ready for vectorisation."""

    text: str                # The chunk content (with section title prepended)
    source_file: str
    page_start: int
    page_end: int
    section_title: str
    chunk_index: int         # Index within the parent section

    def __repr__(self) -> str:
        preview = self.text[:80].replace("\n", " ")
        return (
            f"Chunk(section={self.section_title!r}, idx={self.chunk_index}, "
            f"len={len(self.text)}, preview={preview!r}…)"
        )


def _split_into_paragraphs(text: str) -> list[str]:
    """
    Split text into paragraphs.

    A paragraph boundary is two or more newlines, or a single newline
    followed by an indent / bullet / numbered list item.
    """
    # Primary split: double newline
    raw_paragraphs = re.split(r"\n\s*\n", text)

    paragraphs = []
    for para in raw_paragraphs:
        para = para.strip()
        if para:
            paragraphs.append(para)

    return paragraphs


def _split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences using NLTK's Turkish tokeniser.

    Falls back to a regex splitter if NLTK fails.
    """
    try:
        sentences = nltk.sent_tokenize(text, language=LANGUAGE)
    except Exception:
        # Fallback: split on sentence-ending punctuation
        sentences = re.split(r"(?<=[.!?])\s+", text)

    return [s.strip() for s in sentences if s.strip()]


def _build_chunks_from_sentences(
    sentences: list[str],
    max_chars: int,
    overlap_chars: int,
) -> list[str]:
    """
    Group sentences into chunks respecting max_chars.

    Adds overlap from the end of the previous chunk to the start of the next.
    """
    if not sentences:
        return []

    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for sentence in sentences:
        sentence_len = len(sentence)

        # If a single sentence exceeds max_chars, it becomes its own chunk
        if sentence_len > max_chars:
            # Flush current
            if current_parts:
                chunks.append(" ".join(current_parts))
                current_parts = []
                current_len = 0
            chunks.append(sentence)
            continue

        # Would adding this sentence exceed the limit?
        additional = sentence_len + (1 if current_parts else 0)  # +1 for space
        if current_len + additional > max_chars and current_parts:
            # Flush current chunk
            chunks.append(" ".join(current_parts))

            # Build overlap: take sentences from the end of the flushed chunk
            overlap_parts: list[str] = []
            overlap_len = 0
            for prev_sent in reversed(current_parts):
                if overlap_len + len(prev_sent) + 1 > overlap_chars:
                    break
                overlap_parts.insert(0, prev_sent)
                overlap_len += len(prev_sent) + 1

            current_parts = overlap_parts + [sentence]
            current_len = sum(len(p) for p in current_parts) + len(current_parts) - 1
        else:
            current_parts.append(sentence)
            current_len += additional

    # Flush remaining
    if current_parts:
        chunks.append(" ".join(current_parts))

    return chunks


def chunk_section(
    title: str,
    content: str,
    source_file: str,
    page_start: int,
    page_end: int,
    max_chars: int = CHUNK_MAX_CHARS,
    overlap_chars: int = CHUNK_OVERLAP_CHARS,
) -> list[Chunk]:
    """
    Split a single section into semantically complete chunks.

    Algorithm:
        1. If the section fits in one chunk → return it directly
        2. Otherwise, split into paragraphs
        3. Group paragraphs until max_chars is reached
        4. If a single paragraph exceeds max_chars, split it at sentence boundaries
        5. Prepend the section title to every chunk for context
    """
    # The title prefix that gets prepended to each chunk
    title_prefix = f"[{title}]\n" if title else ""
    available_chars = max_chars - len(title_prefix)

    # Case 1: entire section fits in one chunk
    if len(content) <= available_chars:
        return [Chunk(
            text=f"{title_prefix}{content}".strip(),
            source_file=source_file,
            page_start=page_start,
            page_end=page_end,
            section_title=title,
            chunk_index=0,
        )]

    # Case 2: split into paragraphs, then into sentences if needed
    paragraphs = _split_into_paragraphs(content)

    # Expand paragraphs that are too large into individual sentences
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= available_chars:
            units.append(para)
        else:
            # Paragraph too large → split into sentences
            sentences = _split_into_sentences(para)
            units.extend(sentences)

    # Now group units into chunks
    raw_chunks = _build_chunks_from_sentences(units, available_chars, overlap_chars)

    # Build Chunk objects with title prefix
    return [
        Chunk(
            text=f"{title_prefix}{chunk_text}".strip(),
            source_file=source_file,
            page_start=page_start,
            page_end=page_end,
            section_title=title,
            chunk_index=i,
        )
        for i, chunk_text in enumerate(raw_chunks)
    ]


def chunk_sections(sections) -> list[Chunk]:
    """
    Chunk a list of Section objects (from pdf_parser) into Chunk objects.

    Parameters
    ----------
    sections : list[pdf_parser.Section]
        Output from pdf_parser.parse_pdf or parse_directory.

    Returns
    -------
    list[Chunk]
        Flat list of chunks ready for vectorisation.
    """
    all_chunks: list[Chunk] = []

    for section in sections:
        chunks = chunk_section(
            title=section.title,
            content=section.content,
            source_file=section.source_file,
            page_start=section.page_start,
            page_end=section.page_end,
        )
        all_chunks.extend(chunks)

    print(f"🔪 Chunked {len(sections)} sections → {len(all_chunks)} chunks")

    # Stats
    lengths = [len(c.text) for c in all_chunks]
    if lengths:
        avg = sum(lengths) / len(lengths)
        print(f"   Avg chunk length: {avg:.0f} chars | "
              f"Min: {min(lengths)} | Max: {max(lengths)}")

    return all_chunks
