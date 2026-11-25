
import pytest

from app.core.config import settings

from app.services.memory_service import (
    initialize_memory,
    save_long_term_memory,
    get_long_term_memories,
)

from app.services.memory_management_service import (
    MemoryManagementService,
)


@pytest.fixture
def management_service(tmp_path, monkeypatch):

    database = tmp_path / "test_memory_management.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()

    service = MemoryManagementService()

    return service


def seed_memories():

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


def test_retrieve_memories(management_service):

    seed_memories()

    result = management_service.process_request(
        "What do you remember about me?"
    )

    assert result["status"] == "retrieved"
    assert result["count"] == 3
    assert len(result["memories"]) == 3


def test_delete_all_requires_confirmation(management_service):

    seed_memories()

    result = management_service.process_request(
        "Forget everything you remember about me."
    )

    assert result["status"] == "confirmation_required"
    assert len(get_long_term_memories()) == 3


def test_confirm_delete_all(management_service):

    seed_memories()

    management_service.process_request(
        "Delete all my memories."
    )

    result = management_service.process_request(
        "YES"
    )

    assert result["status"] == "completed"
    assert result["deleted_count"] == 3
    assert get_long_term_memories() == []


def test_cancel_delete_all(management_service):

    seed_memories()

    management_service.process_request(
        "Delete all my memories."
    )

    result = management_service.process_request(
        "NO"
    )

    assert result["status"] == "cancelled"
    assert len(get_long_term_memories()) == 3


def test_delete_category_requires_confirmation(
    management_service,
):

    seed_memories()

    result = management_service.process_request(
        "Forget my project memories."
    )

    assert result["status"] == "confirmation_required"
    assert result["category"] == "project"
    assert len(get_long_term_memories()) == 3


def test_confirm_category_deletion(management_service):

    seed_memories()

    management_service.process_request(
        "Forget my project memories."
    )

    result = management_service.process_request(
        "YES"
    )

    assert result["status"] == "completed"
    assert result["deleted_count"] == 1

    remaining = get_long_term_memories()

    assert len(remaining) == 2
    assert all(
        memory["category"] != "project"
        for memory in remaining
    )


def test_category_deletion_preserves_other_categories(
    management_service,
):

    seed_memories()

    management_service.process_request(
        "Forget my project memories."
    )

    management_service.process_request("YES")

    remaining_categories = {
        memory["category"]
        for memory in get_long_term_memories()
    }

    assert remaining_categories == {
        "preference",
        "skill",
    }


def test_pending_confirmation_is_session_isolated(
    management_service,
):

    seed_memories()

    management_service.process_request(
        "Delete all my memories.",
        session_id="session_a",
    )

    result = management_service.process_request(
        "YES",
        session_id="session_b",
    )

    assert result["status"] == "not_a_memory_management_request"
    assert len(get_long_term_memories()) == 3


def test_ambiguous_category_requests_clarification(
    management_service,
):

    result = management_service.process_request(
        "Forget my personal memories."
    )

    assert result["status"] == "clarification_required"


def test_unrelated_message_is_not_a_management_request(
    management_service,
):

    result = management_service.process_request(
        "Explain Python decorators."
    )

    assert result["status"] == (
        "not_a_memory_management_request"
    )


def test_confirmation_rejects_unrecognized_response(
    management_service,
):

    seed_memories()

    management_service.process_request(
        "Delete all my memories."
    )

    result = management_service.process_request(
        "Maybe later."
    )

    assert result["status"] == "confirmation_required"
    assert len(get_long_term_memories()) == 3


def test_empty_message_is_rejected(management_service):

    with pytest.raises(ValueError):

        management_service.process_request("   ")


def test_pending_deletion_is_cleared_after_confirmation(
    management_service,
):

    seed_memories()

    management_service.process_request(
        "Delete all my memories."
    )

    management_service.process_request("YES")

    result = management_service.process_request("YES")

    assert result["status"] == (
        "not_a_memory_management_request"
    )
