
import json

import httpx
import pytest

import app.services.memory_extraction_service as extraction_module

from app.core.config import settings
from app.services.memory_extraction_service import (
    MemoryExtractionService,
)
from app.services.memory_service import (
    initialize_memory,
    get_long_term_memories,
    save_long_term_memory,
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


@pytest.fixture
def extraction_environment(tmp_path, monkeypatch):

    database = tmp_path / "test_memory_extraction.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()

    return MemoryExtractionService()


def mock_ollama(monkeypatch, content):

    response = FakeResponse(content)

    monkeypatch.setattr(
        extraction_module.httpx,
        "Client",
        lambda timeout: FakeClient(response),
    )


def test_extracts_valid_memory(
    extraction_environment,
    monkeypatch,
):

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "project",
                    "memory_key": "current_project",
                    "memory_value": "NOVARA_AI",
                    "operation": "remember",
                }
            ]
        }),
    )

    memories = extraction_environment.extract_memories(
        "My current project is NOVARA_AI."
    )

    assert memories == [
        {
            "category": "project",
            "memory_key": "current_project",
            "memory_value": "NOVARA_AI",
        }
    ]


def test_rejects_invalid_categories(
    extraction_environment,
    monkeypatch,
):

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "invalid_category",
                    "memory_key": "current_project",
                    "memory_value": "NOVARA_AI",
                }
            ]
        }),
    )

    memories = extraction_environment.extract_memories(
        "My project is NOVARA_AI."
    )

    assert memories == []


def test_filters_duplicate_keys_and_values(
    extraction_environment,
    monkeypatch,
):

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Python",
                },
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Java",
                },
                {
                    "category": "preference",
                    "memory_key": "preferred_language",
                    "memory_value": " python ",
                },
            ]
        }),
    )

    memories = extraction_environment.extract_memories(
        "I prefer Python for backend development."
    )

    assert len(memories) == 1
    assert memories[0]["memory_key"] == "backend_language"
    assert memories[0]["memory_value"] == "Python"


def test_rejects_empty_and_malformed_values(
    extraction_environment,
    monkeypatch,
):

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "fact",
                    "memory_key": "empty_value",
                    "memory_value": "   ",
                },
                {
                    "category": "fact",
                    "memory_key": "symbols_only",
                    "memory_value": "!!!",
                },
                {
                    "category": "fact",
                    "memory_key": "invalid key",
                    "memory_value": "Some useful information",
                },
                {
                    "category": "fact",
                    "memory_key": "valid_fact",
                    "memory_value": "I use Python.",
                },
            ]
        }),
    )

    memories = extraction_environment.extract_memories(
        "I use Python."
    )

    assert len(memories) == 1
    assert memories[0]["memory_key"] == "valid_fact"


def test_rejects_invalid_json(
    extraction_environment,
    monkeypatch,
):

    mock_ollama(
        monkeypatch,
        "This is not valid JSON",
    )

    with pytest.raises(RuntimeError, match="invalid memory JSON"):

        extraction_environment.extract_memories(
            "My project is NOVARA_AI."
        )


def test_handles_ollama_http_failure(
    extraction_environment,
    monkeypatch,
):

    class FailedClient:

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            return False

        def post(self, url, json):
            raise httpx.ConnectError(
                "Ollama connection failed."
            )

    monkeypatch.setattr(
        extraction_module.httpx,
        "Client",
        lambda timeout: FailedClient(),
    )

    with pytest.raises(RuntimeError, match="Check Ollama"):

        extraction_environment.extract_memories(
            "My project is NOVARA_AI."
        )


def test_saves_extracted_memory(
    extraction_environment,
    monkeypatch,
):

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "project",
                    "memory_key": "current_project",
                    "memory_value": "NOVARA_AI",
                    "operation": "remember",
                }
            ]
        }),
    )

    results = extraction_environment.extract_and_save(
        "My current project is NOVARA_AI."
    )

    assert len(results) == 1
    assert results[0]["storage_status"] == "inserted"

    memories = get_long_term_memories(
        category="project"
    )

    assert len(memories) == 1
    assert memories[0]["memory_value"] == "NOVARA_AI"


def test_reports_duplicate_storage(
    extraction_environment,
    monkeypatch,
):

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Python",
                }
            ]
        }),
    )

    first_result = extraction_environment.extract_and_save(
        "I prefer Python."
    )

    second_result = extraction_environment.extract_and_save(
        "I still prefer Python."
    )

    assert first_result[0]["storage_status"] == "inserted"
    assert second_result[0]["storage_status"] == "unchanged"

    memories = get_long_term_memories(
        category="preference"
    )

    assert len(memories) == 1


def test_does_not_overwrite_existing_memory_without_correction(
    extraction_environment,
    monkeypatch,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Java",
                    "operation": "remember",
                }
            ]
        }),
    )

    results = extraction_environment.extract_and_save(
        "I also use Java."
    )

    assert results[0]["storage_status"] == "conflict"

    memories = get_long_term_memories(
        category="preference"
    )

    assert len(memories) == 1
    assert memories[0]["memory_value"] == "Python"


def test_corrects_existing_memory_with_explicit_correction(
    extraction_environment,
    monkeypatch,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Java",
                    "operation": "correct",
                }
            ]
        }),
    )

    results = extraction_environment.extract_and_save(
        "Correction: I prefer Java, not Python."
    )

    assert len(results) == 1
    assert results[0]["operation"] == "correct"
    assert results[0]["storage_status"] == "updated"

    memories = get_long_term_memories(
        category="preference"
    )

    assert len(memories) == 1
    assert memories[0]["memory_value"] == "Java"


def test_model_cannot_trigger_correction_without_user_cue(
    extraction_environment,
    monkeypatch,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Java",
                    "operation": "correct",
                }
            ]
        }),
    )

    results = extraction_environment.extract_and_save(
        "I also use Java."
    )

    assert len(results) == 1
    assert "operation" not in results[0]
    assert results[0]["storage_status"] == "conflict"

    memories = get_long_term_memories(
        category="preference"
    )

    assert len(memories) == 1
    assert memories[0]["memory_value"] == "Python"


def test_correction_handles_old_and_new_values_from_ollama(
    extraction_environment,
    monkeypatch,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "python",
                    "operation": "correct",
                },
                {
                    "category": "preference",
                    "memory_key": "preferred_backend_language",
                    "memory_value": "java",
                    "operation": "remember",
                },
            ]
        }),
    )

    results = extraction_environment.extract_and_save(
        "Correction: I now prefer Java for backend development, not Python."
    )

    assert len(results) == 2

    assert results[0]["storage_status"] == "unchanged"
    assert results[1]["storage_status"] == "updated"

    memories = get_long_term_memories(
        category="preference"
    )

    assert len(memories) == 1
    assert memories[0]["memory_key"] == "backend_language"
    assert memories[0]["memory_value"] == "java"


def test_correction_updates_single_existing_memory_with_new_key(
    extraction_environment,
    monkeypatch,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "preferred_backend_language",
                    "memory_value": "Java",
                    "operation": "remember",
                }
            ]
        }),
    )

    results = extraction_environment.extract_and_save(
        "Correction: I prefer Java instead of Python."
    )

    assert len(results) == 1
    assert results[0]["storage_status"] == "updated"

    memories = get_long_term_memories(
        category="preference"
    )

    assert len(memories) == 1
    assert memories[0]["memory_key"] == "backend_language"
    assert memories[0]["memory_value"] == "Java"


def test_ambiguous_correction_does_not_modify_existing_memories(
    extraction_environment,
    monkeypatch,
):

    save_long_term_memory(
        category="preference",
        memory_key="backend_language",
        memory_value="Python",
    )

    save_long_term_memory(
        category="preference",
        memory_key="frontend_language",
        memory_value="JavaScript",
    )

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "preferred_language",
                    "memory_value": "Java",
                    "operation": "correct",
                }
            ]
        }),
    )

    results = extraction_environment.extract_and_save(
        "Correction: I prefer Java instead."
    )

    assert len(results) == 1
    assert results[0]["storage_status"] == "conflict"

    memories = get_long_term_memories(
        category="preference"
    )

    stored_values = {
        memory["memory_key"]: memory["memory_value"]
        for memory in memories
    }

    assert stored_values == {
        "backend_language": "Python",
        "frontend_language": "JavaScript",
    }


def test_correction_does_not_insert_when_target_is_missing(
    extraction_environment,
    monkeypatch,
):

    mock_ollama(
        monkeypatch,
        json.dumps({
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Java",
                    "operation": "correct",
                }
            ]
        }),
    )

    results = extraction_environment.extract_and_save(
        "Correction: I prefer Java instead of Python."
    )

    assert len(results) == 1
    assert results[0]["storage_status"] == "not_found"

    memories = get_long_term_memories(
        category="preference"
    )

    assert memories == []

