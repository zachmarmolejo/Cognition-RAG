"""Tests for create_database document loading and chunking logic."""

import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

from langchain.schema import Document

# Ensure imports work
_rag_dir = str(Path(__file__).resolve().parent.parent / "RAG" / "Project")
if _rag_dir not in sys.path:
    sys.path.insert(0, _rag_dir)

from create_database import split_text, load_documents


def test_split_text_produces_chunks():
    """split_text should break a large document into smaller chunks."""
    long_content = "word " * 1000  # ~5000 chars
    docs = [Document(page_content=long_content, metadata={"source": "test.md"})]

    chunks = split_text(docs)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.page_content) <= 2000 + 50  # allow minor overshoot from splitter


def test_split_text_preserves_metadata():
    """Each chunk should retain the source metadata from the original document."""
    docs = [Document(page_content="word " * 500, metadata={"source": "notes.md"})]

    chunks = split_text(docs)

    for chunk in chunks:
        assert chunk.metadata["source"] == "notes.md"
        assert "start_index" in chunk.metadata


def test_split_text_empty_input():
    """split_text should handle an empty document list."""
    chunks = split_text([])
    assert chunks == []


@patch("create_database.DirectoryLoader")
def test_load_documents_calls_loader(mock_loader_cls):
    """load_documents should instantiate a DirectoryLoader and call .load()."""
    mock_loader = MagicMock()
    mock_loader.load.return_value = [
        Document(page_content="test content", metadata={"source": "test.md"})
    ]
    mock_loader_cls.return_value = mock_loader

    docs = load_documents()

    assert len(docs) == 1
    mock_loader.load.assert_called_once()
