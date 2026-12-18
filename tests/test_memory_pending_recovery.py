import pytest

from app.services import memory_management_service as management_module
from app.services.memory_management_service import MemoryManagementService


def test_unrelated_message_does_not_consume_pending_confirmation(
    monkeypatch,
):
    service = MemoryManagementService()
    deleted = []

    monkeypatch.setattr(
        management_module,
        "delete_long_term_memories",
        lambda: deleted.append(True) or 3,
    )

    request = service.process_request(
        "Delete all memories",
        session_id="session_a",
    )

    assert request["status"] == "confirmation_required"

    unrelated = service.process_request(
        "What is Python?",
        session_id="session_a",
    )

    assert unrelated["status"] == (
        "not_a_memory_management_request"
    )
    assert deleted == []

    confirmed = service.process_request(
        "YES",
        session_id="session_a",
    )

    assert confirmed["status"] == "completed"
    assert deleted == [True]


def test_failed_deletion_keeps_confirmation_pending(
    monkeypatch,
):
    service = MemoryManagementService()
    attempts = []

    def delete_memories():
        attempts.append(True)

        if len(attempts) == 1:
            raise RuntimeError("Temporary database failure.")

        return 2

    monkeypatch.setattr(
        management_module,
        "delete_long_term_memories",
        delete_memories,
    )

    service.process_request(
        "Delete all memories",
        session_id="session_a",
    )

    with pytest.raises(RuntimeError):
        service.process_request(
            "YES",
            session_id="session_a",
        )

    result = service.process_request(
        "YES",
        session_id="session_a",
    )

    assert result["status"] == "completed"
    assert len(attempts) == 2


def test_pending_confirmation_remains_session_isolated(
    monkeypatch,
):
    service = MemoryManagementService()
    deleted = []

    monkeypatch.setattr(
        management_module,
        "delete_long_term_memories",
        lambda: deleted.append(True) or 1,
    )

    service.process_request(
        "Delete all memories",
        session_id="session_a",
    )

    result = service.process_request(
        "YES",
        session_id="session_b",
    )

    assert result["status"] == "not_a_memory_management_request"
    assert deleted == []

    result = service.process_request(
        "YES",
        session_id="session_a",
    )

    assert result["status"] == "completed"
    assert deleted == [True]
