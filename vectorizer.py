"""
Embedding generation using sentence-transformers.

Uses a multilingual model that supports Turkish.
Vectors are L2-normalised so dot product = cosine similarity.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL, EMBEDDING_DIMENSION


class Vectorizer:
    """Wrapper around a sentence-transformers model for embedding generation."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = EMBEDDING_DIMENSION
        print(f"Model loaded (dimension={self.dimension})")

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a list of texts into normalised vectors.

        Parameters
        ----------
        texts : list[str]
            The texts to embed.
        batch_size : int
            Batch size for encoding (tune based on available RAM).

        Returns
        -------
        np.ndarray
            Shape (len(texts), dimension), float32, L2-normalised.
        """
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 10,
            normalize_embeddings=True,     # L2 normalise → dot product = cosine sim
            convert_to_numpy=True,
        )

        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """
        Embed a single query string.

        Returns
        -------
        np.ndarray
            Shape (1, dimension), float32, L2-normalised.
        """
        return self.embed([query])
