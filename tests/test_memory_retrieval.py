
import pytest

import app.services.memory_retrieval_service as retrieval_module


def sample_memories():

    return [
        {
            "id": 1,
            "category": "project",
            "memory_key": "current_project",
            "memory_value": "novara_ai",
            "source": "conversation",
            "created_at": "2026-11-24 09:18:17",
            "updated_at": "2026-11-24 09:18:17",
        },
        {
            "id": 2,
            "category": "preference",
            "memory_key": "backend_language_preference",
            "memory_value": "python",
            "source": "conversation",
            "created_at": "2026-11-24 09:18:17",
            "updated_at": "2026-11-24 09:18:17",
        },
        {
            "id": 3,
            "category": "skill",
            "memory_key": "machine_learning",
            "memory_value": "TensorFlow and OpenCV",
            "source": "conversation",
            "created_at": "2026-11-24 09:18:17",
            "updated_at": "2026-11-24 09:18:17",
        },
        {
            "id": 4,
            "category": "fact",
            "memory_key": "favorite_color",
            "memory_value": "blue",
            "source": "conversation",
            "created_at": "2026-11-24 09:18:17",
            "updated_at": "2026-11-24 09:18:17",
        },
    ]


def patch_memories(monkeypatch, memories):

    monkeypatch.setattr(
        retrieval_module,
        "get_long_term_memories",
        lambda category=None, limit=50: memories[:limit],
    )


def test_retrieves_backend_language_preference(monkeypatch):

    patch_memories(
        monkeypatch,
        sample_memories(),
    )

    results = (
        retrieval_module.memory_retrieval_service
        .retrieve_relevant_memories(
            "What programming language do I prefer for backend development?"
        )
    )

    assert results
    assert results[0]["memory_key"] == "backend_language_preference"
    assert results[0]["memory_value"] == "python"
    assert results[0]["relevance_score"] > 0


def test_retrieves_current_project(monkeypatch):

    patch_memories(
        monkeypatch,
        sample_memories(),
    )

    results = (
        retrieval_module.memory_retrieval_service
        .retrieve_relevant_memories(
            "Tell me about my current project"
        )
    )

    assert results
    assert results[0]["memory_key"] == "current_project"
    assert results[0]["memory_value"] == "novara_ai"


def test_returns_empty_list_when_no_memories_exist(monkeypatch):

    patch_memories(monkeypatch, [])

    results = (
        retrieval_module.memory_retrieval_service
        .retrieve_relevant_memories(
            "What is my current project?"
        )
    )

    assert results == []


def test_retrieval_does_not_modify_original_memory_records(
    monkeypatch,
):

    memories = sample_memories()
    original_memories = [
        memory.copy()
        for memory in memories
    ]

    patch_memories(monkeypatch, memories)

    (
        retrieval_module.memory_retrieval_service
        .retrieve_relevant_memories(
            "What programming language do I prefer?"
        )
    )

    assert memories == original_memories


def test_key_matches_rank_above_category_only_matches():

    service = retrieval_module.MemoryRetrievalService()

    key_match = {
        "category": "fact",
        "memory_key": "backend_language",
        "memory_value": "Python",
    }

    category_match = {
        "category": "backend",
        "memory_key": "unrelated_information",
        "memory_value": "Something else",
    }

    key_score = service.calculate_score(
        "Tell me about my backend language",
        key_match,
    )

    category_score = service.calculate_score(
        "Tell me about my backend language",
        category_match,
    )

    assert key_score > category_score


def test_rewards_complete_memory_key_matches():

    service = retrieval_module.MemoryRetrievalService()

    memory = {
        "category": "project",
        "memory_key": "current_project",
        "memory_value": "NOVARA_AI",
    }

    score = service.calculate_score(
        "Tell me about my current project",
        memory,
    )

    basic_score = (
        len(
            service.tokenize("Tell me about my current project")
            & service.tokenize("current_project")
        )
        * service.key_match_weight
    )

    assert score > basic_score


def test_excludes_unrelated_memories(monkeypatch):

    patch_memories(
        monkeypatch,
        sample_memories(),
    )

    results = (
        retrieval_module.memory_retrieval_service
        .retrieve_relevant_memories(
            "What programming language do I prefer for backend development?"
        )
    )

    result_keys = {
        memory["memory_key"]
        for memory in results
    }

    assert "backend_language_preference" in result_keys
    assert "favorite_color" not in result_keys


def test_handles_punctuation_and_snake_case():

    service = retrieval_module.MemoryRetrievalService()

    assert service.tokenize(
        "My backend_language preference!"
    ) == {
        "backend",
        "language",
        "preference",
    }


def test_respects_result_limit(monkeypatch):

    patch_memories(
        monkeypatch,
        sample_memories(),
    )

    results = (
        retrieval_module.memory_retrieval_service
        .retrieve_relevant_memories(
            "Tell me about my project and backend language",
            limit=1,
        )
    )

    assert len(results) <= 1


def test_rejects_invalid_query():

    service = retrieval_module.MemoryRetrievalService()

    with pytest.raises(ValueError):
        service.retrieve_relevant_memories("   ")

    with pytest.raises(ValueError):
        service.retrieve_relevant_memories(None)


def test_rejects_invalid_limit(monkeypatch):

    patch_memories(
        monkeypatch,
        sample_memories(),
    )

    service = retrieval_module.MemoryRetrievalService()

    with pytest.raises(ValueError):
        service.retrieve_relevant_memories(
            "backend language",
            limit="five",
        )

    with pytest.raises(ValueError):
        service.retrieve_relevant_memories(
            "backend language",
            limit=True,
        )

