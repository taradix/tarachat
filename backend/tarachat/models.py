
from pydantic import BaseModel, Field

MAX_MESSAGE_LENGTH = 4000
MAX_HISTORY_CONTENT_LENGTH = 8000  # replies are capped by max_tokens, so this only stops crafted requests


class ChatMessage(BaseModel):
    """Chat message model."""
    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content", max_length=MAX_HISTORY_CONTENT_LENGTH)


class ChatRequest(BaseModel):
    """Chat request model."""
    message: str = Field(..., description="User message", min_length=1, max_length=MAX_MESSAGE_LENGTH)
    conversation_history: list[ChatMessage] | None = Field(
        default_factory=list,
        description="Previous conversation history"
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
