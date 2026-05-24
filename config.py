"""
Centralised configuration for the university chatbot vectorisation pipeline.
"""

from pathlib import Path

# ── Paths ───────────────────────────────────────────────────────────────────────
PDF_DIR = Path("./pdfs")                 # Drop university guideline PDFs here
DB_DIR  = Path("./vector_db")            # FAISS index + metadata saved here

# ── Embedding model ─────────────────────────────────────────────────────────────
# ~470 MB download on first run; produces 768-dim vectors.
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"
EMBEDDING_DIMENSION = 768

# ── Chunking ────────────────────────────────────────────────────────────────────
CHUNK_MAX_CHARS   = 1500     # Target max characters per chunk (~250-300 words in Turkish)
CHUNK_OVERLAP_CHARS = 200    # Overlap between consecutive chunks for context continuity
LANGUAGE          = "turkish" # Used by nltk sentence tokeniser

# ── Search ──────────────────────────────────────────────────────────────────────
TOP_K               = 3       # Number of results to feed into Qwen for relevance ranking
SIMILARITY_THRESHOLD = 0.25   # Minimum cosine similarity to consider a match

# ── Qwen 2.5 LLM ───────────────────────────────────────────────────────────────
# Model variant — pick one based on your hardware:
#   "Qwen/Qwen2.5-0.5B-Instruct"  →  ~1 GB RAM   (fastest, least capable)
#   "Qwen/Qwen2.5-1.5B-Instruct"  →  ~3 GB RAM   (good balance for CPU)
#   "Qwen/Qwen2.5-3B-Instruct"    →  ~6 GB RAM   (better quality)
#   "Qwen/Qwen2.5-7B-Instruct"    →  ~14 GB RAM  (best quality, needs GPU)
QWEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# Generation parameters
QWEN_MAX_NEW_TOKENS  = 512      # Max tokens in generated response
QWEN_TEMPERATURE     = 0.7      # Creativity (0.0 = deterministic, 1.0 = creative)
QWEN_TOP_P           = 0.9      # Nucleus sampling
QWEN_REPETITION_PENALTY = 1.1   # Penalise repetition (>1.0 discourages repeats)

