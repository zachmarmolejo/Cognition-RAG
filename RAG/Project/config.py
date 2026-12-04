"""
Centralized configuration for the RAG service.

All tunable parameters are loaded from environment variables with sensible
defaults.  Import this module instead of hardcoding values elsewhere.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
CHROMA_PATH = os.environ.get("CHROMA_PATH", str(PROJECT_DIR / "chroma"))
DATA_PATH = os.environ.get("DATA_PATH", str(PROJECT_DIR / "data" / "ingest"))

# ---------------------------------------------------------------------------
# Text splitting
# ---------------------------------------------------------------------------
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "2000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "100"))

# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------
SIMILARITY_THRESHOLD = float(os.environ.get("SIMILARITY_THRESHOLD", "0.7"))
K_RESULTS = int(os.environ.get("K_RESULTS", "5"))

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_NAME = os.environ.get("MODEL_NAME", "gpt-4o-mini")

# ---------------------------------------------------------------------------
# CORS (middleware)
# ---------------------------------------------------------------------------
_default_origins = "http://localhost:3000,http://localhost:5173"
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", _default_origins).split(",")
