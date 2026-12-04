"""Shared fixtures for the test suite."""

import sys
from pathlib import Path

# Ensure the RAG project package is importable in tests.
_rag_dir = str(Path(__file__).resolve().parent.parent / "RAG" / "Project")
if _rag_dir not in sys.path:
    sys.path.insert(0, _rag_dir)
