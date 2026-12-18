
import json

import httpx
import pytest

import app.services.memory_intelligence_service as intelligence_module

from app.core.config import settings
from app.services.memory_service import (
    initialize_memory,
    get_long_term_memories,
)

from app.services.memory_intelligence_service import (
    MemoryIntelligenceService,
)


@pytest.fixture
def intelligence_environment(tmp_path, monkeypatch):

    database = tmp_path / "test_memory_intelligence.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()

    return MemoryIntelligenceService()


class FakeResponse:

    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "message": {
                "content": self.content,
            }
        }


class FakeClient:

    def __init__(self, response):
        self.response = response

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def post(self, url, json):
        return self.response


def mock_ollama(monkeypatch, content):

    response = FakeResponse(content)

    monkeypatch.setattr(
        intelligence_module.httpx,
        "Client",
        lambda timeout: FakeClient(response),
    )


def sample_memories():

    return [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Python",
        },
        {
            "id": 2,
            "category": "preference",
            "memory_key": "preferred_backend_language",
            "memory_value": " python ",
        },
        {
            "id": 3,
            "category": "project",
            "memory_key": "current_project",
            "memory_value": "NOVARA_AI",
        },
    ]


def test_detects_exact_duplicates(
    intelligence_environment,
):

    result = intelligence_environment.analyze_memories(
        sample_memories(),
        use_semantic=False,
    )

    assert result["status"] == "deterministic_only"
    assert result["comparison_count"] == 1

    comparison = result["comparisons"][0]

    assert comparison["relation"] == "exact_duplicate"
    assert comparison["confidence"] == 1.0
    assert comparison["source"] == "deterministic"
    assert comparison["auto_consolidation_eligible"] is True


def test_detects_same_key_conflicts(
    intelligence_environment,
):

    memories = [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Python",
        },
        {
            "id": 2,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Java",
        },
    ]

    result = intelligence_environment.analyze_memories(
        memories,
        use_semantic=False,
    )

    assert result["comparison_count"] == 1

    comparison = result["comparisons"][0]

    assert comparison["relation"] == "conflict"
    assert comparison["confidence"] == 1.0
    assert comparison["auto_consolidation_eligible"] is False


def test_does_not_compare_different_categories(
    intelligence_environment,
):

    memories = [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "favorite_language",
            "memory_value": "Python",
        },
        {
            "id": 2,
            "category": "skill",
            "memory_key": "programming_skill",
            "memory_value": "Python",
        },
    ]

    result = intelligence_environment.analyze_memories(
        memories,
        use_semantic=False,
    )

    assert result["comparisons"] == []
    assert result["comparison_count"] == 0


def test_semantic_duplicate_with_high_confidence_is_eligible(
    intelligence_environment,
    monkeypatch,
):

    memories = [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Python",
        },
        {
            "id": 2,
            "category": "preference",
            "memory_key": "preferred_backend_language",
            "memory_value": "I prefer Python for backend development",
        },
    ]

    mock_ollama(
        monkeypatch,
        json.dumps({
            "analyses": [
                {
                    "left_id": 1,
                    "right_id": 2,
                    "relation": "duplicate",
                    "confidence": 0.99,
                    "reason": "Both describe the same backend language preference.",
                    "subject_match": True,
                    "same_context": True,
                    "same_scope": True,
                    "temporal_update": False,
                    "superseded": False,
                    "context_ambiguous": False,
                }
            ]
        }),
    )

    result = intelligence_environment.analyze_memories(
        memories,
        use_semantic=True,
    )

    assert result["status"] == "complete"
    assert result["semantic_pairs_analyzed"] == 1

    comparison = result["comparisons"][0]

    assert comparison["relation"] == "semantic_duplicate"
    assert comparison["confidence"] == 0.99
    assert comparison["auto_consolidation_eligible"] is True


def test_semantic_duplicate_below_threshold_is_not_eligible(
    intelligence_environment,
    monkeypatch,
):

    memories = [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Python",
        },
        {
            "id": 2,
            "category": "preference",
            "memory_key": "preferred_backend_language",
            "memory_value": "Python backend development",
        },
    ]

    mock_ollama(
        monkeypatch,
        json.dumps({
            "analyses": [
                {
                    "left_id": 1,
                    "right_id": 2,
                    "relation": "duplicate",
                    "confidence": 0.90,
                    "reason": "Possibly equivalent.",
                }
            ]
        }),
    )

    result = intelligence_environment.analyze_memories(
        memories,
        use_semantic=True,
    )

    comparison = result["comparisons"][0]

    assert comparison["relation"] == "semantic_duplicate"
    assert comparison["auto_consolidation_eligible"] is False


def test_semantic_conflict_is_never_eligible(
    intelligence_environment,
    monkeypatch,
):

    memories = [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Python",
        },
        {
            "id": 2,
            "category": "preference",
            "memory_key": "preferred_backend_language",
            "memory_value": "Java",
        },
    ]

    mock_ollama(
        monkeypatch,
        json.dumps({
            "analyses": [
                {
                    "left_id": 1,
                    "right_id": 2,
                    "relation": "conflict",
                    "confidence": 0.99,
                    "reason": "Different backend language preferences.",
                }
            ]
        }),
    )

    result = intelligence_environment.analyze_memories(
        memories,
        use_semantic=True,
    )

    comparison = result["comparisons"][0]

    assert comparison["relation"] == "conflict"
    assert comparison["auto_consolidation_eligible"] is False


def test_ollama_cannot_return_unrequested_memory_ids(
    intelligence_environment,
    monkeypatch,
):

    memories = [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Python",
        },
        {
            "id": 2,
            "category": "preference",
            "memory_key": "preferred_backend_language",
            "memory_value": "Python backend",
        },
    ]

    mock_ollama(
        monkeypatch,
        json.dumps({
            "analyses": [
                {
                    "left_id": 1,
                    "right_id": 999,
                    "relation": "duplicate",
                    "confidence": 1.0,
                    "reason": "Unrequested memory.",
                }
            ]
        }),
    )

    result = intelligence_environment.analyze_memories(
        memories,
        use_semantic=True,
    )

    assert result["status"] == "partial"
    assert result["comparisons"] == []
    assert result["semantic_pairs_unclassified"] == 1


def test_rejects_invalid_memory_records(
    intelligence_environment,
):

    with pytest.raises(ValueError):
        intelligence_environment.analyze_memories(
            [{"category": "preference"}],
            use_semantic=False,
        )


def test_rejects_duplicate_memory_ids(
    intelligence_environment,
):

    memories = [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Python",
        },
        {
            "id": 1,
            "category": "preference",
            "memory_key": "frontend_language",
            "memory_value": "JavaScript",
        },
    ]

    with pytest.raises(ValueError):
        intelligence_environment.analyze_memories(
            memories,
            use_semantic=False,
        )


def test_rejects_invalid_semantic_confidence(
    intelligence_environment,
    monkeypatch,
):

    memories = [
        {
            "id": 1,
            "category": "preference",
            "memory_key": "backend_language",
            "memory_value": "Python",
        },
        {
            "id": 2,
            "category": "preference",
            "memory_key": "preferred_backend_language",
            "memory_value": "Python backend",
        },
    ]

    mock_ollama(
        monkeypatch,
        json.dumps({
            "analyses": [
                {
                    "left_id": 1,
                    "right_id": 2,
                    "relation": "duplicate",
                    "confidence": 1.5,
                    "reason": "Invalid confidence.",
                }
            ]
        }),
    )

    result = intelligence_environment.analyze_memories(
        memories,
        use_semantic=True,
    )

    assert result["status"] == "partial"
    assert result["comparisons"] == []


def test_ollama_failure_preserves_deterministic_results(
    intelligence_environment,
    monkeypatch,
):

    class FailedClient:

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def post(self, url, json):
            raise httpx.ConnectError(
                "Ollama is unavailable."
            )

    monkeypatch.setattr(
        intelligence_module.httpx,
        "Client",
        lambda timeout: FailedClient(),
    )

    memories = sample_memories()

    # Add a different preference memory.
    # This ensures semantic analysis is actually requested.
    memories.append({
        "id": 4,
        "category": "preference",
        "memory_key": "coding_style",
        "memory_value": "Prefers readable and maintainable code",
    })

    result = intelligence_environment.analyze_memories(
        memories,
        use_semantic=True,
    )

    assert result["status"] == "partial"

    # The deterministic duplicate must remain available.
    assert result["comparison_count"] == 1

    assert (
        result["comparisons"][0]["relation"]
        == "exact_duplicate"
    )

    assert (
        result["comparisons"][0]["source"]
        == "deterministic"
    )

    # Semantic analysis was requested but failed.
    assert result["semantic_pairs_requested"] > 0
    assert result["semantic_pairs_analyzed"] == 0

    # No automatic consolidation should be performed.
    assert result["auto_consolidation_eligible"] == 1

def test_analysis_does_not_modify_database(
    intelligence_environment,
):

    before = get_long_term_memories()

    intelligence_environment.analyze_memories(
        sample_memories(),
        use_semantic=False,
    )

    after = get_long_term_memories()

    assert before == after


def test_rejects_invalid_semantic_option(
    intelligence_environment,
):

    with pytest.raises(ValueError):
        intelligence_environment.analyze_memories(
            sample_memories(),
            use_semantic="yes",
        )

