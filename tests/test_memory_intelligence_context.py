import json

import app.services.memory_intelligence_service as intelligence_module

from app.services.memory_intelligence_service import (
    MemoryIntelligenceService,
)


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


def mock_ollama(monkeypatch, analyses):
    response = FakeResponse(
        json.dumps({"analyses": analyses})
    )

    monkeypatch.setattr(
        intelligence_module.httpx,
        "Client",
        lambda timeout: FakeClient(response),
    )


def make_memories():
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
            "memory_value": "I prefer Python for backend development",
        },
    ]


def make_analysis(**overrides):
    result = {
        "left_id": 1,
        "right_id": 2,
        "relation": "duplicate",
        "confidence": 0.99,
        "reason": "Both memories describe the same preference.",
        "subject_match": True,
        "same_context": True,
        "same_scope": True,
        "temporal_update": False,
        "superseded": False,
        "context_ambiguous": False,
    }

    result.update(overrides)
    return result


def test_confirmed_contextual_duplicate_is_eligible(
    tmp_path,
    monkeypatch,
):
    service = MemoryIntelligenceService()

    mock_ollama(
        monkeypatch,
        [make_analysis()],
    )

    result = service.analyze_memories(
        make_memories(),
        use_semantic=True,
    )

    comparison = result["comparisons"][0]

    assert comparison["relation"] == "semantic_duplicate"
    assert comparison["subject_match"] is True
    assert comparison["same_context"] is True
    assert comparison["same_scope"] is True
    assert comparison["context_ambiguous"] is False
    assert comparison["auto_consolidation_eligible"] is True


def test_missing_context_signals_block_consolidation(
    monkeypatch,
):
    service = MemoryIntelligenceService()

    mock_ollama(
        monkeypatch,
        [
            {
                "left_id": 1,
                "right_id": 2,
                "relation": "duplicate",
                "confidence": 0.999,
                "reason": "Very similar wording.",
            }
        ],
    )

    result = service.analyze_memories(
        make_memories(),
        use_semantic=True,
    )

    comparison = result["comparisons"][0]

    assert comparison["context_ambiguous"] is True
    assert comparison["subject_match"] is None
    assert comparison["same_context"] is None
    assert comparison["same_scope"] is None
    assert comparison["auto_consolidation_eligible"] is False


def test_temporal_update_blocks_consolidation(
    monkeypatch,
):
    service = MemoryIntelligenceService()

    mock_ollama(
        monkeypatch,
        [
            make_analysis(
                temporal_update=True,
                superseded=True,
            )
        ],
    )

    result = service.analyze_memories(
        make_memories(),
        use_semantic=True,
    )

    comparison = result["comparisons"][0]

    assert comparison["temporal_update"] is True
    assert comparison["superseded"] is True
    assert comparison["context_ambiguous"] is True
    assert comparison["auto_consolidation_eligible"] is False


def test_different_scope_blocks_consolidation(
    monkeypatch,
):
    service = MemoryIntelligenceService()

    mock_ollama(
        monkeypatch,
        [
            make_analysis(
                same_scope=False,
            )
        ],
    )

    result = service.analyze_memories(
        make_memories(),
        use_semantic=True,
    )

    comparison = result["comparisons"][0]

    assert comparison["same_scope"] is False
    assert comparison["context_ambiguous"] is True
    assert comparison["auto_consolidation_eligible"] is False


def test_different_subject_blocks_consolidation(
    monkeypatch,
):
    service = MemoryIntelligenceService()

    mock_ollama(
        monkeypatch,
        [
            make_analysis(
                subject_match=False,
            )
        ],
    )

    result = service.analyze_memories(
        make_memories(),
        use_semantic=True,
    )

    comparison = result["comparisons"][0]

    assert comparison["subject_match"] is False
    assert comparison["context_ambiguous"] is True
    assert comparison["auto_consolidation_eligible"] is False


def test_non_boolean_context_signals_are_rejected(
    monkeypatch,
):
    service = MemoryIntelligenceService()

    mock_ollama(
        monkeypatch,
        [
            make_analysis(
                subject_match="yes",
                same_context=1,
                same_scope="true",
                context_ambiguous=False,
            )
        ],
    )

    result = service.analyze_memories(
        make_memories(),
        use_semantic=True,
    )

    comparison = result["comparisons"][0]

    assert comparison["subject_match"] is None
    assert comparison["same_context"] is None
    assert comparison["same_scope"] is None
    assert comparison["context_ambiguous"] is True
    assert comparison["auto_consolidation_eligible"] is False


def test_deterministic_conflict_is_marked_context_ambiguous():
    service = MemoryIntelligenceService()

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

    result = service.analyze_memories(
        memories,
        use_semantic=False,
    )

    comparison = result["comparisons"][0]

    assert comparison["relation"] == "conflict"
    assert comparison["context_ambiguous"] is True
    assert comparison["temporal_update"] is False
    assert comparison["auto_consolidation_eligible"] is False


def test_exact_duplicate_does_not_claim_context_equivalence():
    service = MemoryIntelligenceService()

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
            "memory_key": "project_language",
            "memory_value": "Python",
        },
    ]

    result = service.analyze_memories(
        memories,
        use_semantic=False,
    )

    comparison = result["comparisons"][0]

    assert comparison["relation"] == "exact_duplicate"
    assert comparison["context_ambiguous"] is True
    assert comparison["same_scope"] is None


def test_contextual_analysis_does_not_modify_input_memories(
    monkeypatch,
):
    service = MemoryIntelligenceService()
    memories = make_memories()
    original = json.dumps(memories, sort_keys=True)

    mock_ollama(
        monkeypatch,
        [make_analysis()],
    )

    service.analyze_memories(
        memories,
        use_semantic=True,
    )

    assert json.dumps(memories, sort_keys=True) == original
