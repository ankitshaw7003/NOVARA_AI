
import pytest

from app.core.config import settings

from app.services.memory_service import (
    initialize_memory,
    save_long_term_memory,
    get_long_term_memories,
    delete_long_term_memory,
    delete_long_term_memories,
    save_message,
    get_recent_messages,
)


@pytest.fixture
def deletion_database(tmp_path, monkeypatch):

    database = tmp_path / "test_memory_deletion.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()

    return database


def test_delete_single_memory_by_id(deletion_database):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    memories = get_long_term_memories()

    memory_id = memories[0]["id"]

    result = delete_long_term_memory(memory_id)

    assert result is True
    assert get_long_term_memories() == []


def test_delete_single_memory_returns_false_for_missing_id(
    deletion_database,
):

    result = delete_long_term_memory(9999)

    assert result is False


def test_delete_memories_by_category(deletion_database):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    save_long_term_memory(
        category="preference",
        memory_key="database",
        memory_value="PostgreSQL",
    )

    save_long_term_memory(
        category="project",
        memory_key="current_project",
        memory_value="NOVARA_AI",
    )

    deleted_count = delete_long_term_memories(
        category="preference",
    )

    assert deleted_count == 2

    remaining = get_long_term_memories()

    assert len(remaining) == 1
    assert remaining[0]["category"] == "project"
    assert remaining[0]["memory_key"] == "current_project"


def test_category_deletion_is_case_insensitive(
    deletion_database,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    deleted_count = delete_long_term_memories(
        category=" PREFERENCE ",
    )

    assert deleted_count == 1
    assert get_long_term_memories() == []


def test_delete_all_long_term_memories(deletion_database):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    save_long_term_memory(
        category="project",
        memory_key="current_project",
        memory_value="NOVARA_AI",
    )

    save_long_term_memory(
        category="skill",
        memory_key="primary_skill",
        memory_value="AI/ML",
    )

    deleted_count = delete_long_term_memories()

    assert deleted_count == 3
    assert get_long_term_memories() == []


def test_delete_all_returns_zero_when_empty(
    deletion_database,
):

    deleted_count = delete_long_term_memories()

    assert deleted_count == 0
    assert get_long_term_memories() == []


def test_category_deletion_returns_zero_when_not_found(
    deletion_database,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    deleted_count = delete_long_term_memories(
        category="unknown",
    )

    assert deleted_count == 0
    assert len(get_long_term_memories()) == 1


@pytest.mark.parametrize(
    "category",
    [
        "",
        "   ",
        123,
        [],
        {},
        "a" * 51,
    ],
)
def test_rejects_invalid_deletion_categories(
    deletion_database,
    category,
):

    with pytest.raises(ValueError):

        delete_long_term_memories(
            category=category,
        )


def test_deletion_does_not_affect_conversation_history(
    deletion_database,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    save_message(
        role="user",
        content="Hello NOVARA",
    )

    deleted_count = delete_long_term_memories()

    assert deleted_count == 1
    assert get_long_term_memories() == []

    messages = get_recent_messages()

    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "Hello NOVARA"


def test_delete_single_memory_rejects_invalid_ids(
    deletion_database,
):

    invalid_ids = [
        None,
        True,
        False,
        "1",
        0,
        -1,
        1.5,
    ]

    for memory_id in invalid_ids:

        with pytest.raises(ValueError):

            delete_long_term_memory(memory_id)

