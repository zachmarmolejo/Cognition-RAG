"""Tests for query_data.query() with mocked LLM and vector store."""

from unittest.mock import patch, MagicMock
from langchain.schema import Document

from query_data import query


def _make_mock_results(scores=None):
    """Return a list of (Document, score) tuples for testing."""
    if scores is None:
        scores = [0.85, 0.80]
    return [
        (Document(page_content=f"chunk {i}", metadata={"source": f"doc{i}.md"}), s)
        for i, s in enumerate(scores)
    ]


@patch("query_data.ChatOpenAI")
@patch("query_data.Chroma")
@patch("query_data.OpenAIEmbeddings")
def test_query_returns_response_with_sources(mock_embed, mock_chroma_cls, mock_llm_cls):
    """When relevant documents exist, query() should return the model answer
    with sources appended."""
    mock_db = MagicMock()
    mock_db.similarity_search_with_relevance_scores.return_value = _make_mock_results()
    mock_chroma_cls.return_value = mock_db

    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Test answer"
    mock_model.invoke.return_value = mock_response
    mock_llm_cls.return_value = mock_model

    result = query("What is red teaming?", chroma_path="/tmp/fake_chroma")

    assert "Test answer" in result
    assert "Sources:" in result
    assert "doc0.md" in result
    mock_db.similarity_search_with_relevance_scores.assert_called_once()
    mock_model.invoke.assert_called_once()


@patch("query_data.ChatOpenAI")
@patch("query_data.Chroma")
@patch("query_data.OpenAIEmbeddings")
def test_query_no_results_returns_unable(mock_embed, mock_chroma_cls, mock_llm_cls):
    """When the vector store returns no results, query() should return the
    'unable to find' message."""
    mock_db = MagicMock()
    mock_db.similarity_search_with_relevance_scores.return_value = []
    mock_chroma_cls.return_value = mock_db

    result = query("nonsense query", chroma_path="/tmp/fake_chroma")

    assert result == "Unable to find matching results."
    mock_llm_cls.return_value.invoke.assert_not_called()


@patch("query_data.ChatOpenAI")
@patch("query_data.Chroma")
@patch("query_data.OpenAIEmbeddings")
def test_query_low_score_returns_unable(mock_embed, mock_chroma_cls, mock_llm_cls):
    """When the best result is below the similarity threshold, query() should
    return the 'unable to find' message."""
    mock_db = MagicMock()
    mock_db.similarity_search_with_relevance_scores.return_value = _make_mock_results(
        scores=[0.3, 0.2]
    )
    mock_chroma_cls.return_value = mock_db

    result = query("bad query", chroma_path="/tmp/fake_chroma")

    assert result == "Unable to find matching results."


@patch("query_data.ChatOpenAI")
@patch("query_data.Chroma")
@patch("query_data.OpenAIEmbeddings")
def test_query_with_conversation_history(mock_embed, mock_chroma_cls, mock_llm_cls):
    """Conversation history should be passed into the prompt."""
    mock_db = MagicMock()
    mock_db.similarity_search_with_relevance_scores.return_value = _make_mock_results()
    mock_chroma_cls.return_value = mock_db

    mock_model = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "Follow-up answer"
    mock_model.invoke.return_value = mock_response
    mock_llm_cls.return_value = mock_model

    result = query(
        "Tell me more",
        conversation_history="Question: what is red teaming?\nAnswer: It is ...\n",
        chroma_path="/tmp/fake_chroma",
    )

    assert "Follow-up answer" in result
    # Verify the prompt included the history
    prompt_arg = mock_model.invoke.call_args[0][0]
    assert "what is red teaming?" in prompt_arg
