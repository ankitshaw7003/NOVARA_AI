
import pytest

from app.services.ai_service import novara_ai


def test_ai_chat_uses_local_provider(monkeypatch):

    saved_messages = []

    monkeypatch.setattr(
        novara_ai,
        "provider",
        "local",
    )

    monkeypatch.setattr(
        novara_ai,
        "build_messages",
        lambda message: [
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

    def fake_save(role, content):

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


def test_ai_rejects_empty_message():

    with pytest.raises(ValueError):

        novara_ai.chat("   ")

