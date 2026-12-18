import pytest

import app.services.ai_service as ai_module
from app.services.ai_service import NOVARAAI


@pytest.fixture
def ai():
    instance = NOVARAAI()
    yield instance
    instance.shutdown_memory_executor(wait=True)


def test_chat_handles_memory_management_without_calling_ai(
    ai,
    monkeypatch,
):
    saved_messages = []
    extraction_calls = []
    management_calls = []

    def fake_management(message, session_id="default"):

        management_calls.append((message, session_id))

        return {
            "status": "confirmation_required",
            "message": "Are you sure you want to delete all memories?",
        }

    monkeypatch.setattr(
        ai_module.memory_management_service,
        "process_request",
        fake_management,
    )

    monkeypatch.setattr(
        ai,
        "build_messages",
        lambda *args, **kwargs: pytest.fail(
            "AI messages should not be built for memory commands."
        ),
    )

    monkeypatch.setattr(
        ai,
        "local_response",
        lambda messages: pytest.fail(
            "Local AI should not be called for memory commands."
        ),
    )

    monkeypatch.setattr(
        ai,
        "schedule_memory_extraction",
        lambda message: extraction_calls.append(message),
    )

    monkeypatch.setattr(
        ai_module,
        "save_message",
        lambda role, content, session_id="default": (
            saved_messages.append((role, content, session_id))
        ),
    )

    result = ai.chat(
        "Delete all my memories.",
        session_id="management_session",
    )

    assert result["provider"] == "memory"
    assert result["response"] == (
        "Are you sure you want to delete all memories?"
    )
    assert result["session_id"] == "management_session"

    assert management_calls == [
        ("Delete all my memories.", "management_session")
    ]

    assert saved_messages == [
        (
            "user",
            "Delete all my memories.",
            "management_session",
        ),
        (
            "assistant",
            "Are you sure you want to delete all memories?",
            "management_session",
        ),
    ]

    assert extraction_calls == []


def test_chat_formats_retrieved_memories(
    ai,
    monkeypatch,
):
    monkeypatch.setattr(
        ai_module.memory_management_service,
        "process_request",
        lambda message, session_id="default": {
            "status": "retrieved",
            "count": 1,
            "message": "Here are your saved memories:",
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Python",
                }
            ],
        },
    )

    monkeypatch.setattr(
        ai_module,
        "save_message",
        lambda *args, **kwargs: None,
    )

    monkeypatch.setattr(
        ai,
        "schedule_memory_extraction",
        lambda message: pytest.fail(
            "Memory extraction must not run for memory retrieval."
        ),
    )

    result = ai.chat("What do you remember about me?")

    assert result["provider"] == "memory"
    assert "backend_language: Python" in result["response"]
    assert "[preference]" in result["response"]


def test_stream_chat_handles_memory_management_without_ai(
    ai,
    monkeypatch,
):
    saved_messages = []
    extraction_calls = []

    monkeypatch.setattr(
        ai_module.memory_management_service,
        "process_request",
        lambda message, session_id="default": {
            "status": "completed",
            "message": "Your project memories have been deleted.",
        },
    )

    monkeypatch.setattr(
        ai,
        "build_messages",
        lambda *args, **kwargs: pytest.fail(
            "AI messages should not be built for memory commands."
        ),
    )

    monkeypatch.setattr(
        ai,
        "local_stream_response",
        lambda messages: pytest.fail(
            "AI streaming should not run for memory commands."
        ),
    )

    monkeypatch.setattr(
        ai,
        "schedule_memory_extraction",
        lambda message: extraction_calls.append(message),
    )

    monkeypatch.setattr(
        ai_module,
        "save_message",
        lambda role, content, session_id="default": (
            saved_messages.append((role, content, session_id))
        ),
    )

    chunks = list(
        ai.stream_chat(
            "Forget my project memories.",
            session_id="stream_management_session",
        )
    )

    assert chunks == [
        "Your project memories have been deleted."
    ]

    assert saved_messages == [
        (
            "user",
            "Forget my project memories.",
            "stream_management_session",
        ),
        (
            "assistant",
            "Your project memories have been deleted.",
            "stream_management_session",
        ),
    ]

    assert extraction_calls == []


def test_memory_management_uses_the_requested_session(
    ai,
    monkeypatch,
):
    requested_sessions = []

    def fake_management(message, session_id="default"):

        requested_sessions.append(session_id)

        return {
            "status": "cancelled",
            "message": "Memory deletion cancelled.",
        }

    monkeypatch.setattr(
        ai_module.memory_management_service,
        "process_request",
        fake_management,
    )

    monkeypatch.setattr(
        ai_module,
        "save_message",
        lambda *args, **kwargs: None,
    )

    result = ai.chat(
        "No, cancel.",
        session_id="separate_session",
    )

    assert result["provider"] == "memory"
    assert requested_sessions == ["separate_session"]
