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


def test_normalizes_relevance_score_between_zero_and_one_hundred():

    service = retrieval_module.MemoryRetrievalService()

    score = service.normalize_relevance_score(
        "current project",
        14,
    )

    assert 0 <= score <= 100


def test_zero_relevance_normalizes_to_zero():

    service = retrieval_module.MemoryRetrievalService()

    assert service.normalize_relevance_score(
        "current project",
        0,
    ) == 0.0


def test_combined_score_uses_seventy_five_twenty_five_weights():

    service = retrieval_module.MemoryRetrievalService()

    score = service.calculate_combined_score(
        normalized_relevance=80,
        importance=60,
    )

    assert score == 75.0


def test_retrieval_adds_importance_and_combined_scores(
    monkeypatch,
):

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

    result = results[0]

    assert "relevance_score" in result
    assert "normalized_relevance_score" in result
    assert "importance_score" in result
    assert "importance_label" in result
    assert "combined_score" in result

    assert 0 <= result["normalized_relevance_score"] <= 100
    assert 0 <= result["importance_score"] <= 100
    assert isinstance(result["importance_label"], str)

    expected_combined = round(
        result["normalized_relevance_score"] * 0.75
        + result["importance_score"] * 0.25,
        2,
    )

    assert result["combined_score"] == expected_combined


def test_results_are_sorted_by_combined_score(monkeypatch):

    patch_memories(
        monkeypatch,
        sample_memories(),
    )

    results = (
        retrieval_module.memory_retrieval_service
        .retrieve_relevant_memories(
            "Tell me about my current project and backend language",
            limit=10,
        )
    )

    combined_scores = [
        result["combined_score"]
        for result in results
    ]

    assert combined_scores == sorted(
        combined_scores,
        reverse=True,
    )


def test_retrieval_preserves_raw_relevance_score(monkeypatch):

    memories = sample_memories()
    patch_memories(monkeypatch, memories)

    service = retrieval_module.MemoryRetrievalService()

    results = service.retrieve_relevant_memories(
        "Tell me about my current project"
    )

    assert results

    for result in results:

        expected_score = service.calculate_score(
            "Tell me about my current project",
            result,
        )

        assert result["relevance_score"] == expected_score
