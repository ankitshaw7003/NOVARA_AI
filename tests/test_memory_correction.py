
import pytest

from app.core.config import settings

from app.services.memory_service import (
    initialize_memory,
    save_long_term_memory,
    correct_long_term_memory,
    get_long_term_memories,
)


@pytest.fixture
def correction_database(tmp_path, monkeypatch):

    database = tmp_path / "test_memory_correction.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()

    return database


def test_corrects_existing_memory(correction_database):

    save_result = save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Java",
    )

    assert save_result == "inserted"

    result = correct_long_term_memory(
        category="preference",
        memory_key="backend_language",
        new_value="Python",
    )

    assert result == "updated"

    memories = get_long_term_memories(
        category="preference",
    )

    assert len(memories) == 1
    assert memories[0]["memory_key"] == "backend_language"
    assert memories[0]["memory_value"] == "Python"
    assert memories[0]["source"] == "user_correction"


def test_returns_not_found_for_missing_memory(
    correction_database,
):

    result = correct_long_term_memory(
        category="preference",
        memory_key="unknown_preference",
        new_value="Python",
    )

    assert result == "not_found"

    assert get_long_term_memories() == []


def test_returns_unchanged_for_same_value(
    correction_database,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    result = correct_long_term_memory(
        category="preference",
        memory_key="backend_language",
        new_value=" python ",
    )

    assert result == "unchanged"

    memories = get_long_term_memories(
        category="preference",
    )

    assert len(memories) == 1
    assert memories[0]["memory_value"] == "Python"
    assert memories[0]["source"] == "conversation"


def test_correction_preserves_unrelated_memories(
    correction_database,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Java",
    )

    save_long_term_memory(
        category="preference",
        memory_key="database_preference",
        memory_value="PostgreSQL",
    )

    result = correct_long_term_memory(
        category="preference",
        memory_key="backend_language",
        new_value="Python",
    )

    assert result == "updated"

    memories = get_long_term_memories(
        category="preference",
    )

    memories_by_key = {
        memory["memory_key"]: memory["memory_value"]
        for memory in memories
    }

    assert len(memories) == 2

    assert memories_by_key == {
        "backend_language": "Python",
        "database_preference": "PostgreSQL",
    }


@pytest.mark.parametrize(
    "category,memory_key,new_value,source",
    [
        (None, "backend_language", "Python", "user_correction"),
        ("preference", None, "Python", "user_correction"),
        ("preference", "backend_language", None, "user_correction"),
        ("preference", "backend_language", "Python", None),
        ("", "backend_language", "Python", "user_correction"),
        ("preference", "", "Python", "user_correction"),
        ("preference", "backend_language", "", "user_correction"),
        ("preference", "backend_language", "Python", ""),
    ],
)
def test_rejects_invalid_correction_inputs(
    correction_database,
    category,
    memory_key,
    new_value,
    source,
):

    with pytest.raises(ValueError):

        correct_long_term_memory(
            category=category,
            memory_key=memory_key,
            new_value=new_value,
            source=source,
        )

