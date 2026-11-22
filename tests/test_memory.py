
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

