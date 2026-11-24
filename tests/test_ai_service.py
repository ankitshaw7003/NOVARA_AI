
import pytest

from app.services.ai_service import NOVARAAI, novara_ai
from app.services.memory_extraction_service import (
    memory_extraction_service,
)


def test_ai_chat_uses_local_provider(monkeypatch):

    saved_messages = []
    scheduled_messages = []

    monkeypatch.setattr(
        novara_ai,
        "provider",
        "local",
    )

    monkeypatch.setattr(
        novara_ai,
        "build_messages",
        lambda message, session_id="default": [
            {
                "role": "user",
                "content": message,
            }
        ],
    )

    monkeypatch.setattr(
        novara_ai,
        "local_response",
        lambda messages: "Hello! I am NOVARA.",
    )

    monkeypatch.setattr(
        novara_ai,
        "schedule_memory_extraction",
        lambda message: scheduled_messages.append(message),
    )

    def fake_save(role, content, session_id="default"):

        saved_messages.append(
            (role, content)
        )

    monkeypatch.setattr(
        "app.services.ai_service.save_message",
        fake_save,
    )

    result = novara_ai.chat("Hello NOVARA")

    assert result["assistant"] == "NOVARA"
    assert result["provider"] == "ollama"
    assert result["response"] == "Hello! I am NOVARA."

    assert saved_messages == [
        ("user", "Hello NOVARA"),
        ("assistant", "Hello! I am NOVARA."),
    ]

    assert scheduled_messages == ["Hello NOVARA"]


def test_ai_rejects_empty_message():

    with pytest.raises(ValueError):
        novara_ai.chat("   ")


def test_ai_chat_uses_requested_session(monkeypatch):

    saved_messages = []
    requested_sessions = []
    scheduled_messages = []

    monkeypatch.setattr(
        novara_ai,
        "provider",
        "local",
    )

    def fake_build_messages(message, session_id="default"):

        requested_sessions.append(session_id)

        return [
            {
                "role": "user",
                "content": message,
            }
        ]

    monkeypatch.setattr(
        novara_ai,
        "build_messages",
        fake_build_messages,
    )

    monkeypatch.setattr(
        novara_ai,
        "local_response",
        lambda messages: "Hello from NOVARA.",
    )

    monkeypatch.setattr(
        novara_ai,
        "schedule_memory_extraction",
        lambda message: scheduled_messages.append(message),
    )

    monkeypatch.setattr(
        "app.services.ai_service.save_message",
        lambda role, content, session_id="default": (
            saved_messages.append(
                (role, content, session_id)
            )
        ),
    )

    result = novara_ai.chat(
        "Hello",
        session_id="session_123",
    )

    assert result["session_id"] == "session_123"

    assert requested_sessions == ["session_123"]

    assert saved_messages == [
        ("user", "Hello", "session_123"),
        ("assistant", "Hello from NOVARA.", "session_123"),
    ]

    assert scheduled_messages == ["Hello"]


def test_memory_extraction_scheduled_after_streaming_chat(
    monkeypatch,
):

    saved_messages = []
    scheduled_messages = []

    monkeypatch.setattr(
        novara_ai,
        "provider",
        "local",
    )

    monkeypatch.setattr(
        novara_ai,
        "build_messages",
        lambda message, session_id="default": [
            {
                "role": "user",
                "content": message,
            }
        ],
    )

    monkeypatch.setattr(
        novara_ai,
        "local_stream_response",
        lambda messages: iter([
            "Hello ",
            "from NOVARA.",
        ]),
    )

    monkeypatch.setattr(
        novara_ai,
        "schedule_memory_extraction",
        lambda message: scheduled_messages.append(message),
    )

    monkeypatch.setattr(
        "app.services.ai_service.save_message",
        lambda role, content, session_id="default": (
            saved_messages.append(
                (role, content, session_id)
            )
        ),
    )

    chunks = list(
        novara_ai.stream_chat(
            "Hello NOVARA",
            session_id="stream_session",
        )
    )

    assert chunks == [
        "Hello ",
        "from NOVARA.",
    ]

    assert saved_messages == [
        ("user", "Hello NOVARA", "stream_session"),
        ("assistant", "Hello from NOVARA.", "stream_session"),
    ]

    assert scheduled_messages == ["Hello NOVARA"]


def test_failed_ai_generation_does_not_schedule_memory(
    monkeypatch,
):

    scheduled_messages = []
    saved_messages = []

    monkeypatch.setattr(
        novara_ai,
        "provider",
        "local",
    )

    monkeypatch.setattr(
        novara_ai,
        "build_messages",
        lambda message, session_id="default": [],
    )

    def failed_response(messages):

        raise RuntimeError("AI generation failed.")

    monkeypatch.setattr(
        novara_ai,
        "local_response",
        failed_response,
    )

    monkeypatch.setattr(
        novara_ai,
        "schedule_memory_extraction",
        lambda message: scheduled_messages.append(message),
    )

    monkeypatch.setattr(
        "app.services.ai_service.save_message",
        lambda role, content, session_id="default": (
            saved_messages.append(
                (role, content)
            )
        ),
    )

    with pytest.raises(RuntimeError):

        novara_ai.chat(
            "Remember my project.",
        )

    assert scheduled_messages == []
    assert saved_messages == []


def test_background_extraction_failure_does_not_crash(
    monkeypatch,
    caplog,
):

    def failed_extraction(user_message):

        raise RuntimeError(
            "Simulated extraction failure."
        )

    monkeypatch.setattr(
        memory_extraction_service,
        "extract_and_save",
        failed_extraction,
    )

    with caplog.at_level("ERROR"):

        result = novara_ai._extract_memory_safely(
            "My current project is NOVARA_AI."
        )

    assert result == []

    assert (
        "Background long-term memory extraction failed."
        in caplog.text
    )


def test_memory_executor_waits_for_pending_extraction(
    monkeypatch,
):

    ai = NOVARAAI()
    extracted_messages = []

    monkeypatch.setattr(
        ai,
        "_extract_memory_safely",
        lambda message: extracted_messages.append(message),
    )

    result = ai.schedule_memory_extraction(
        "My project is NOVARA_AI."
    )

    assert result is True

    ai.shutdown_memory_executor(wait=True)

    assert extracted_messages == [
        "My project is NOVARA_AI."
    ]


def test_memory_executor_rejects_jobs_after_shutdown():

    ai = NOVARAAI()

    ai.shutdown_memory_executor(wait=True)

    result = ai.schedule_memory_extraction(
        "This job should not be scheduled."
    )

    assert result is False

    # Repeated shutdown should be safe.
    ai.shutdown_memory_executor(wait=True)

