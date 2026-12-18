import sqlite3

import pytest

from app.core.config import settings
from app.services import memory_service
from app.services.memory_service import (
    initialize_memory,
    save_long_term_memory,
    get_long_term_memories,
    get_all_memory_history,
    delete_long_term_memory,
    delete_long_term_memories,
    consolidate_exact_duplicates,
)


@pytest.fixture
def audit_database(tmp_path, monkeypatch):
    database = tmp_path / "test_memory_lifecycle_audit.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()
    return database


def seed_memory(category, key, value):
    result = save_long_term_memory(
        category=category,
        memory_key=key,
        memory_value=value,
    )
    assert result == "inserted"


def seed_duplicate_memory(database, category, key, value):
    """
    Insert a duplicate value directly into the isolated test DB.

    This intentionally bypasses application-level duplicate
    prevention to simulate legacy or inconsistent stored data.
    """
    with sqlite3.connect(database) as connection:
        connection.execute(
            """
            INSERT INTO long_term_memories (
                category,
                memory_key,
                memory_value,
                source
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                category,
                key,
                value,
                "test_fixture",
            ),
        )


def test_single_delete_records_original_value(audit_database):
    seed_memory("preference", "language", "Python")

    memory = get_long_term_memories()[0]

    assert delete_long_term_memory(memory["id"]) is True
    assert get_long_term_memories() == []

    history = get_all_memory_history()

    assert len(history) == 1
    assert history[0]["memory_id"] == memory["id"]
    assert history[0]["category"] == "preference"
    assert history[0]["memory_key"] == "language"
    assert history[0]["previous_value"] == "Python"
    assert history[0]["new_value"] == ""
    assert history[0]["change_reason"] == "user_deletion"


def test_missing_single_delete_creates_no_history(audit_database):
    assert delete_long_term_memory(9999) is False
    assert get_all_memory_history() == []


def test_bulk_delete_records_each_memory(audit_database):
    seed_memory("preference", "language", "Python")
    seed_memory("preference", "database", "PostgreSQL")
    seed_memory("project", "current", "NOVARA_AI")

    deleted_count = delete_long_term_memories(
        category="preference",
    )

    assert deleted_count == 2

    remaining = get_long_term_memories()

    assert len(remaining) == 1
    assert remaining[0]["category"] == "project"

    history = get_all_memory_history()

    assert len(history) == 2
    assert all(
        item["change_reason"] == "user_category_deletion"
        for item in history
    )

    assert {
        item["memory_key"]
        for item in history
    } == {"language", "database"}


def test_delete_all_records_every_memory(audit_database):
    seed_memory("preference", "language", "Python")
    seed_memory("project", "current", "NOVARA_AI")

    assert delete_long_term_memories() == 2
    assert get_long_term_memories() == []

    history = get_all_memory_history()

    assert len(history) == 2
    assert all(
        item["change_reason"] == "user_delete_all"
        for item in history
    )


def test_dry_run_does_not_delete_or_write_history(audit_database):
    seed_memory("preference", "language", "Python")

    seed_duplicate_memory(
        audit_database,
        "preference",
        "backend",
        " python ",
    )

    before = get_long_term_memories()
    history_before = get_all_memory_history()

    result = consolidate_exact_duplicates(dry_run=True)

    assert result["dry_run"] is True
    assert result["groups_found"] == 1
    assert result["deleted_count"] == 0
    assert len(result["duplicate_groups"][0]["duplicates"]) == 1

    assert get_long_term_memories() == before
    assert get_all_memory_history() == history_before


def test_apply_consolidation_records_duplicate_deletion(
    audit_database,
):
    seed_memory("preference", "language", "Python")

    seed_duplicate_memory(
        audit_database,
        "preference",
        "backend",
        " python ",
    )

    memories = get_long_term_memories(limit=200)
    memories_by_key = {
        memory["memory_key"]: memory
        for memory in memories
    }

    keeper_id = memories_by_key["language"]["id"]
    duplicate_id = memories_by_key["backend"]["id"]

    result = consolidate_exact_duplicates(dry_run=False)

    assert result["dry_run"] is False
    assert result["groups_found"] == 1
    assert result["deleted_count"] == 1

    remaining = get_long_term_memories()

    assert len(remaining) == 1
    assert remaining[0]["id"] == keeper_id

    history = get_all_memory_history()

    assert len(history) == 1
    assert history[0]["memory_id"] == duplicate_id
    assert history[0]["memory_key"] == "backend"
    assert history[0]["previous_value"] == " python "
    assert history[0]["new_value"] == ""
    assert (
        history[0]["change_reason"]
        == "exact_duplicate_consolidation"
    )


def test_bulk_delete_rolls_back_if_history_write_fails(
    audit_database,
    monkeypatch,
):
    seed_memory("preference", "language", "Python")
    seed_memory("preference", "database", "PostgreSQL")

    original = memory_service._record_memory_deletion
    call_count = 0

    def fail_on_second_record(connection, memory, change_reason):
        nonlocal call_count
        call_count += 1

        if call_count == 2:
            raise RuntimeError("Injected history failure")

        original(connection, memory, change_reason)

    monkeypatch.setattr(
        memory_service,
        "_record_memory_deletion",
        fail_on_second_record,
    )

    with pytest.raises(RuntimeError, match="Injected history failure"):
        delete_long_term_memories(category="preference")

    assert len(get_long_term_memories()) == 2
    assert get_all_memory_history() == []


def test_consolidation_rolls_back_if_history_write_fails(
    audit_database,
    monkeypatch,
):
    seed_memory("preference", "language", "Python")

    seed_duplicate_memory(
        audit_database,
        "preference",
        "backend",
        " python ",
    )

    original = memory_service._record_memory_deletion

    def fail_history(connection, memory, change_reason):
        raise RuntimeError("Injected consolidation history failure")

    monkeypatch.setattr(
        memory_service,
        "_record_memory_deletion",
        fail_history,
    )

    with pytest.raises(
        RuntimeError,
        match="Injected consolidation history failure",
    ):
        consolidate_exact_duplicates(dry_run=False)

    assert len(get_long_term_memories()) == 2
    assert get_all_memory_history() == []

    monkeypatch.setattr(
        memory_service,
        "_record_memory_deletion",
        original,
    )
