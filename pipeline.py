"""
End-to-end ingestion pipeline.

    PDF files → pdf_parser → chunker → vectorizer → vector_store → disk

Usage:
    python pipeline.py                      # Uses defaults from config.py
    python pipeline.py --pdf-dir ./my_pdfs  # Override PDF directory
    python pipeline.py --rebuild            # Force rebuild even if DB exists
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from config import PDF_DIR, DB_DIR
from pdf_parser import parse_directory
from chunker import chunk_sections
from vectorizer import Vectorizer
from vector_store import VectorStore


def ingest(
    pdf_dir: str | Path = PDF_DIR,
    db_dir: str | Path = DB_DIR,
    rebuild: bool = False,
) -> VectorStore:
    """
    Run the full ingestion pipeline.

    Parameters
    ----------
    pdf_dir : Path
        Directory containing source PDF files.
    db_dir : Path
        Directory to save the FAISS index + metadata.
    rebuild : bool
        If True, rebuild even if a saved DB exists.

    Returns
    -------
    VectorStore
        The populated vector store.
    """
    pdf_dir = Path(pdf_dir)
    db_dir = Path(db_dir)

    # Check if DB already exists
    if not rebuild and (db_dir / "index.faiss").exists():
        print(f"Vector DB already exists at {db_dir}. Use --rebuild to recreate.")
        return VectorStore.load(db_dir)

    print("=" * 60)
    print("  UNIVERSITY CHATBOT — PDF INGESTION PIPELINE")
    print("=" * 60)
    start = time.time()

    # ── Step 1: Parse PDFs ──────────────────────────────────────────────────
    print("\nStep 1/4: Parsing PDFs…")
    if not pdf_dir.exists():
        pdf_dir.mkdir(parents=True, exist_ok=True)
        print(f"⚠  Created empty PDF directory: {pdf_dir}")
        print(f"   Drop your university PDF files there and re-run.")
        sys.exit(1)

    sections = parse_directory(pdf_dir)
    if not sections:
        print("No sections extracted. Check your PDF files.")
        sys.exit(1)

    # ── Step 2: Chunk sections ──────────────────────────────────────────────
    print("\nStep 2/4: Chunking into semantically complete pieces…")
    chunks = chunk_sections(sections)
    if not chunks:
        print("No chunks produced.")
        sys.exit(1)

    # ── Step 3: Vectorise ───────────────────────────────────────────────────
    print("\nStep 3/4: Generating embeddings…")
    vec = Vectorizer()
    texts = [c.text for c in chunks]
    embeddings = vec.embed(texts)
    print(f"Embedded {len(texts)} chunks → shape {embeddings.shape}")

    # ── Step 4: Store ───────────────────────────────────────────────────────
    print("\nStep 4/4: Building vector store…")
    store = VectorStore(dimension=embeddings.shape[1])

    metadata = [
        {
            "text": c.text,
            "source_file": c.source_file,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "section_title": c.section_title,
            "chunk_index": c.chunk_index,
        }
        for c in chunks
    ]

    store.add(embeddings, metadata)
    store.save(db_dir)

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"DONE in {elapsed:.1f}s — {store.size} vectors stored")
    print(f"Database saved to: {db_dir}")
    print(f"{'=' * 60}")

    return store


def main():
    parser = argparse.ArgumentParser(
        description="Ingest university PDF guidelines into a vector database."
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=PDF_DIR,
        help=f"Directory containing PDF files (default: {PDF_DIR})",
    )
    parser.add_argument(
        "--db-dir",
        type=Path,
        default=DB_DIR,
        help=f"Directory to save vector DB (default: {DB_DIR})",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuild even if the database already exists",
    )
    args = parser.parse_args()

    ingest(pdf_dir=args.pdf_dir, db_dir=args.db_dir, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
