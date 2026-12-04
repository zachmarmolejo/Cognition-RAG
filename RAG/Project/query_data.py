"""
Query the RAG vector store and return an augmented answer.

Can be used as a library (import ``query``) or from the command line::

    python query_data.py "What is red teaming?"
"""

import argparse
from typing import Optional, List, Tuple

from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.prompts import ChatPromptTemplate

from config import (
    CHROMA_PATH,
    SIMILARITY_THRESHOLD,
    K_RESULTS,
    MODEL_NAME,
)

PROMPT_TEMPLATE = """
You are part of an ongoing conversation, this is the previous conversation history. Note there will be no history if it is the initial request:

{conversation_history}

Answer the following question while considering the previous conversation context to ensure coherence and relevance. Use the provided context and integrate it with the ongoing discussion:

{context}

---

Note if the context does not align with the conversation history (unless there is no conversation history yet), return "Unable to find matching results."

If the question asks for a command-line example, ensure that the command is provided within a code block with syntax highlighting.

Question: {question}
"""


def query(
    question: str,
    conversation_history: str = "",
    chroma_path: Optional[str] = None,
    similarity_threshold: Optional[float] = None,
    k_results: Optional[int] = None,
    model_name: Optional[str] = None,
) -> str:
    """Query the RAG database and return a formatted response.

    Parameters
    ----------
    question : str
        The user's question.
    conversation_history : str, optional
        Formatted previous Q&A pairs for multi-turn context.
    chroma_path : str, optional
        Override the default ChromaDB persist directory.
    similarity_threshold : float, optional
        Minimum relevance score (0-1). Results below this are discarded.
    k_results : int, optional
        Number of similar documents to retrieve.
    model_name : str, optional
        OpenAI model identifier.

    Returns
    -------
    str
        The model's answer with appended source references, or
        ``"Unable to find matching results."`` when no relevant documents
        are found.
    """
    _chroma_path = chroma_path or CHROMA_PATH
    _threshold = similarity_threshold if similarity_threshold is not None else SIMILARITY_THRESHOLD
    _k = k_results or K_RESULTS
    _model = model_name or MODEL_NAME

    # Prepare the vector store.
    embedding_function = OpenAIEmbeddings()
    db = Chroma(persist_directory=_chroma_path, embedding_function=embedding_function)

    # Search the DB.
    results: List[Tuple] = db.similarity_search_with_relevance_scores(question, k=_k)
    if len(results) == 0 or results[0][1] < _threshold:
        return "Unable to find matching results."

    context_text = "\n\n---\n\n".join([doc.page_content for doc, _score in results])
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(
        conversation_history=conversation_history,
        context=context_text,
        question=question,
    )

    model = ChatOpenAI(model=_model)
    response_text = model.invoke(prompt).content

    sources = [doc.metadata.get("source", None) for doc, _score in results]
    formatted_response = f"{response_text}\nSources: {sources}"
    return formatted_response


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query_text", type=str, help="The query text.")
    args = parser.parse_args()

    result = query(args.query_text)
    print(result)


if __name__ == "__main__":
    main()
