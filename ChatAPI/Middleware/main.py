"""
FastAPI middleware that sits between the anse Web UI and the RAG service.

Incoming chat-completion requests are first answered by the RAG database.
If no relevant documents are found the request is forwarded to the OpenAI
API as a fallback.
"""

import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from openai import OpenAI
import logging

# ---------------------------------------------------------------------------
# Make the RAG project importable so we can call query_data.query() directly
# instead of shelling out via subprocess.
# ---------------------------------------------------------------------------
_rag_project_dir = str(Path(__file__).resolve().parent.parent.parent / "RAG" / "Project")
if _rag_project_dir not in sys.path:
    sys.path.insert(0, _rag_project_dir)

from query_data import query as rag_query  # noqa: E402
from config import CORS_ORIGINS  # noqa: E402

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = FastAPI()

client = OpenAI()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# CORS -- configurable via CORS_ORIGINS env var (comma-separated).
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------
class Message(BaseModel):
    role: str = Field(..., description="Role of the message sender, e.g., 'user'")
    content: str = Field(..., description="Content of the message")


class RequestModel(BaseModel):
    messages: List[Message] = Field(..., description="List of messages")
    max_tokens: int = Field(..., description="Maximum number of tokens")
    model: str = Field(..., description="Model to be used, e.g., 'gpt-4'")
    temperature: float = Field(..., description="Sampling temperature")
    stream: bool = Field(..., description="Whether to stream the response")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_conversation_history(messages: List[Message]) -> str:
    """Format the conversation history from the message list."""
    history = ""
    for msg in messages[:-1]:  # everything except the latest message
        if msg.role == "user":
            history += f"\nQuestion: {msg.content}\n"
        elif msg.role == "assistant":
            history += f"\nAnswer: {msg.content}\n"
    return history


async def forward_request_to_openai(data: RequestModel):
    """Send data to the OpenAI API."""
    try:
        response_content = ""
        stream = client.chat.completions.create(
            model=data.model,
            messages=[message.model_dump() for message in data.messages],
            max_tokens=data.max_tokens,
            temperature=data.temperature,
            stream=data.stream,
        )

        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                response_content += chunk.choices[0].delta.content

        logger.info("OpenAI API request successful")
        return {"choices": [{"message": {"role": "assistant", "content": response_content}}]}
    except KeyError as e:
        logger.error(f"OpenAI API request failed: {e}")
        raise HTTPException(status_code=500, detail=f"OpenAI API request failed: {e}")


async def request_data_from_rag_database(messages: List[Message]):
    """Query the local RAG database directly (no subprocess)."""
    if not messages:
        return {"choices": [{"message": {"role": "assistant", "content": "Unable to find matching results."}}]}

    question = messages[-1].content
    conversation_history = _build_conversation_history(messages)

    logger.info(f"RAG query: {question}")

    result = rag_query(question=question, conversation_history=conversation_history)
    return {"choices": [{"message": {"role": "assistant", "content": result}}]}


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------
@app.post("/v1/chat/completions")
async def process_request(request: RequestModel):
    response = await request_data_from_rag_database(request.messages)
    response_content = response["choices"][0]["message"]["content"]

    if "Unable to find matching results." not in response_content:
        return response
    else:
        response = await forward_request_to_openai(request)
        return response
