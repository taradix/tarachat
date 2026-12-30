import pytest
from pydantic import ValidationError

from tarachat.models import (
    MAX_HISTORY_CONTENT_LENGTH,
    MAX_MESSAGE_LENGTH,
    ChatRequest,
)


class TestChatRequest:
    def test_too_long_message_raises(self):
        with pytest.raises(ValidationError):
            ChatRequest(message="x" * (MAX_MESSAGE_LENGTH + 1))

    def test_too_long_history_content_raises(self):
        with pytest.raises(ValidationError):
            ChatRequest(message="Hi", conversation_history=[{"role": "user", "content": "x" * (MAX_HISTORY_CONTENT_LENGTH + 1)}])
