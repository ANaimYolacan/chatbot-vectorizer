"""
FAISS-based vector store with metadata persistence.

Uses IndexFlatIP (inner product) on L2-normalised vectors,
which is equivalent to cosine similarity search.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import faiss
import numpy as np

from config import EMBEDDING_DIMENSION, TOP_K, SIMILARITY_THRESHOLD


@dataclass
class SearchResult:
    """A single search result with metadata."""

    text: str
    score: float                 # Cosine similarity (0..1)
    source_file: str
    page_start: int
    page_end: int
    section_title: str
    chunk_index: int

    def __repr__(self) -> str:
        preview = self.text[:60].replace("\n", " ")
        return (
            f"SearchResult(score={self.score:.3f}, source={self.source_file!r}, "
            f"section={self.section_title!r}, preview={preview!r}…)"
        )


class VectorStore:
    """FAISS vector database with parallel metadata storage."""

    def __init__(self, dimension: int = EMBEDDING_DIMENSION):
        self.dimension = dimension
        # Inner product on normalised vectors = cosine similarity
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata: list[dict] = []

    @property
    def size(self) -> int:
        """Number of vectors in the store."""
        return self.index.ntotal

    def add(self, vectors: np.ndarray, metadata_list: list[dict]) -> None:
        """
        Add vectors and their metadata to the store.

        Parameters
        ----------
        vectors : np.ndarray
            Shape (n, dimension), float32, should be L2-normalised.
        metadata_list : list[dict]
            One metadata dict per vector. Expected keys:
            text, source_file, page_start, page_end, section_title, chunk_index
        """
        if len(vectors) != len(metadata_list):
            raise ValueError(
                f"Vector count ({len(vectors)}) != metadata count ({len(metadata_list)})"
            )

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected shape (n, {self.dimension}), got {vectors.shape}"
            )

        self.index.add(vectors.astype(np.float32))
        self.metadata.extend(metadata_list)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = TOP_K,
        threshold: float = SIMILARITY_THRESHOLD,
    ) -> list[SearchResult]:
        """
        Search for the most similar chunks to the query vector.

        Parameters
        ----------
        query_vector : np.ndarray
            Shape (1, dimension), float32, L2-normalised.
        top_k : int
            Maximum number of results to return.
        threshold : float
            Minimum cosine similarity score to include.

        Returns
        -------
        list[SearchResult]
            Ranked by descending similarity score.
        """
        if self.size == 0:
            return []

        # FAISS search
        scores, indices = self.index.search(
            query_vector.astype(np.float32).reshape(1, -1),
            min(top_k, self.size),
        )

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:           # FAISS returns -1 for empty slots
                continue
            if score < threshold:
                continue

            meta = self.metadata[idx]
            results.append(SearchResult(
                text=meta["text"],
                score=float(score),
                source_file=meta["source_file"],
                page_start=meta["page_start"],
                page_end=meta["page_end"],
                section_title=meta["section_title"],
                chunk_index=meta["chunk_index"],
            ))

        return results

    def save(self, directory: str | Path) -> None:
        """
        Persist the FAISS index and metadata to disk.

        Creates two files:
            - index.faiss   — the FAISS index
            - metadata.pkl  — pickled metadata list
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(directory / "index.faiss"))

        with open(directory / "metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)

        print(f"💾 Vector store saved to {directory} ({self.size} vectors)")

    @classmethod
    def load(cls, directory: str | Path) -> VectorStore:
        """
        Load a previously saved vector store from disk.

        Parameters
        ----------
        directory : str | Path
            Directory containing index.faiss and metadata.pkl.

        Returns
        -------
        VectorStore
            The loaded vector store, ready for search.
        """
        directory = Path(directory)

        index_path = directory / "index.faiss"
        meta_path = directory / "metadata.pkl"

        if not index_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"Vector store files not found in {directory}. "
                f"Run the ingestion pipeline first."
            )

        index = faiss.read_index(str(index_path))

        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)

        store = cls(dimension=index.d)
        store.index = index
        store.metadata = metadata

        print(f"Vector store loaded from {directory} ({store.size} vectors)")
        return store
