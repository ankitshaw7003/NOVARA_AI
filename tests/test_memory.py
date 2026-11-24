
import pytest

from app.core.config import settings

from app.services.memory_service import (
    initialize_memory,
    save_message,
    get_recent_messages,
    clear_memory,
)


@pytest.fixture
def test_database(tmp_path, monkeypatch):

    database = tmp_path / "test_novara.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()

    yield database


def test_memory_saves_and_retrieves_messages(test_database):

    save_message("user", "Hello NOVARA")

    save_message(
        "assistant",
        "Hello! How can I help?"
    )

    messages = get_recent_messages(limit=2)

    assert len(messages) == 2

    assert messages[0] == {
        "role": "user",
        "content": "Hello NOVARA",
    }

    assert messages[1] == {
        "role": "assistant",
        "content": "Hello! How can I help?",
    }


def test_memory_rejects_invalid_role(test_database):

    with pytest.raises(ValueError):
        save_message("admin", "Invalid message")


def test_memory_rejects_empty_message(test_database):

    with pytest.raises(ValueError):
        save_message("user", "   ")


def test_clear_memory(test_database):

    save_message("user", "Temporary message")

    clear_memory()

    assert get_recent_messages() == []


def test_memory_isolated_between_sessions(test_database):

    save_message("user", "Message from A", "session_A")
    save_message("user", "Message from B", "session_B")

    session_a = get_recent_messages(session_id="session_A")
    session_b = get_recent_messages(session_id="session_B")

    assert len(session_a) == 1
    assert len(session_b) == 1

    assert session_a[0]["content"] == "Message from A"
    assert session_b[0]["content"] == "Message from B"


def test_clear_only_selected_session(test_database):

    save_message("user", "Keep this", "session_A")
    save_message("user", "Delete this", "session_B")

    clear_memory("session_B")

    assert len(get_recent_messages(session_id="session_A")) == 1

    assert get_recent_messages(session_id="session_B") == []


def test_existing_default_session_compatibility(test_database):

    save_message("user", "Old-style message")

    messages = get_recent_messages()

    assert len(messages) == 1
    assert messages[0]["content"] == "Old-style message"

