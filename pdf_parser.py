"""
PDF text extraction with structural awareness.

Uses PyMuPDF (fitz) to extract text block-by-block, detects section headers
via font-size heuristics, and returns a list of structured Section objects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF


@dataclass
class Section:
    """A semantically coherent section extracted from a PDF."""

    title: str
    content: str
    page_start: int           # 1-indexed
    page_end: int             # 1-indexed
    source_file: str

    def full_text(self) -> str:
        """Return title + content combined for downstream processing."""
        if self.title:
            return f"{self.title}\n{self.content}"
        return self.content

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return (
            f"Section(title={self.title!r}, pages={self.page_start}-{self.page_end}, "
            f"preview={preview!r}…)"
        )


def _median_font_size(blocks: list[dict]) -> float:
    """Compute the median font size across all text spans in the document."""
    sizes: list[float] = []
    for blk in blocks:
        for span in blk.get("spans", []):
            sizes.append(span["size"])
    if not sizes:
        return 12.0
    sizes.sort()
    mid = len(sizes) // 2
    return sizes[mid]


def _extract_blocks(page: fitz.Page) -> list[dict]:
    """
    Extract text blocks from a single page.

    Each block is a dict with keys:
        - text: the full block text
        - spans: list of {text, size, flags} for fine-grained analysis
        - bbox: (x0, y0, x1, y1) bounding box
    """
    blocks = []
    raw = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)

    for block in raw.get("blocks", []):
        if block.get("type") != 0:          # skip image blocks
            continue

        spans_data = []
        full_text_parts = []

        for line in block.get("lines", []):
            line_parts = []
            for span in line.get("spans", []):
                txt = span.get("text", "")
                if not txt.strip():
                    continue
                line_parts.append(txt)
                spans_data.append({
                    "text": txt,
                    "size": span.get("size", 12.0),
                    "flags": span.get("flags", 0),   # bold=16, italic=2
                })
            if line_parts:
                full_text_parts.append("".join(line_parts))

        full_text = "\n".join(full_text_parts).strip()
        if not full_text:
            continue

        blocks.append({
            "text": full_text,
            "spans": spans_data,
            "bbox": block.get("bbox", (0, 0, 0, 0)),
        })

    return blocks


def _is_header(block: dict, median_size: float, threshold: float = 1.15) -> bool:
    """
    Decide whether a block is a section header.

    Heuristics:
        - Dominant font size is notably larger than the document median
        - OR the text is bold and short (≤ 120 chars)
        - The text is at most a few lines (headers aren't paragraphs)
    """
    text = block["text"]

    # Headers are short
    if len(text) > 200 or text.count("\n") > 3:
        return False

    spans = block.get("spans", [])
    if not spans:
        return False

    # Dominant font size (weighted by character count)
    total_chars = sum(len(s["text"]) for s in spans) or 1
    weighted_size = sum(s["size"] * len(s["text"]) for s in spans) / total_chars

    if weighted_size >= median_size * threshold:
        return True

    # Bold check (flag bit 4 = 16 means bold)
    bold_chars = sum(len(s["text"]) for s in spans if s["flags"] & 16)
    if bold_chars / total_chars > 0.6 and len(text) <= 120:
        return True

    return False


def _clean_text(text: str) -> str:
    """Basic text cleanup."""
    # Collapse excessive whitespace but keep paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(pdf_path: str | Path) -> list[Section]:
    """
    Parse a single PDF file into a list of Section objects.

    Each section has a title (if a header was detected) and its body content,
    along with page range and source file metadata.
    """
    pdf_path = Path(pdf_path)
    doc = fitz.open(str(pdf_path))

    # First pass: collect all blocks with page numbers
    all_blocks: list[tuple[dict, int]] = []   # (block, 1-indexed page)
    for page_num in range(len(doc)):
        page = doc[page_num]
        blocks = _extract_blocks(page)
        for blk in blocks:
            all_blocks.append((blk, page_num + 1))

    if not all_blocks:
        doc.close()
        return []

    # Compute document-wide median font size
    flat_blocks = [b for b, _ in all_blocks]
    median_sz = _median_font_size(flat_blocks)

    # Second pass: segment into sections
    sections: list[Section] = []
    current_title = ""
    current_content_parts: list[str] = []
    current_page_start = 1
    current_page_end = 1

    for blk, page_no in all_blocks:
        if _is_header(blk, median_sz):
            # Flush the previous section
            if current_content_parts:
                body = _clean_text("\n".join(current_content_parts))
                if body:
                    sections.append(Section(
                        title=current_title,
                        content=body,
                        page_start=current_page_start,
                        page_end=current_page_end,
                        source_file=pdf_path.name,
                    ))

            current_title = blk["text"].strip()
            current_content_parts = []
            current_page_start = page_no
            current_page_end = page_no
        else:
            current_content_parts.append(blk["text"])
            current_page_end = page_no

    # Flush the last section
    if current_content_parts:
        body = _clean_text("\n".join(current_content_parts))
        if body:
            sections.append(Section(
                title=current_title,
                content=body,
                page_start=current_page_start,
                page_end=current_page_end,
                source_file=pdf_path.name,
            ))

    doc.close()
    return sections


def parse_directory(directory: str | Path) -> list[Section]:
    """Parse all PDFs in a directory and return a flat list of sections."""
    directory = Path(directory)
    all_sections: list[Section] = []

    pdf_files = sorted(directory.glob("*.pdf"))
    if not pdf_files:
        print(f"⚠  No PDF files found in {directory}")
        return []

    for pdf_file in pdf_files:
        print(f"📄 Parsing: {pdf_file.name}")
        try:
            sections = parse_pdf(pdf_file)
            print(f"   → {len(sections)} sections extracted")
            all_sections.extend(sections)
        except Exception as e:
            print(f"   ❌ Error parsing {pdf_file.name}: {e}")

    print(f"\n✅ Total: {len(all_sections)} sections from {len(pdf_files)} PDFs")
    return all_sections
