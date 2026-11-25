import json

import pytest

import app.services.memory_extraction_service as extraction_module

from app.core.config import settings
from app.services.memory_extraction_service import MemoryExtractionService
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
        return {"message": {"content": self.content}}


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
    database = tmp_path / "test_memory_quality.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()
    return MemoryExtractionService()


def mock_ollama(monkeypatch, memories):
    response = FakeResponse(
        json.dumps({"memories": memories})
    )

    monkeypatch.setattr(
        extraction_module.httpx,
        "Client",
        lambda timeout: FakeClient(response),
    )


def test_duplicate_value_with_different_key_is_not_inserted(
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
        [
            {
                "category": "preference",
                "memory_key": "preferred_programming_language",
                "memory_value": " python ",
                "operation": "remember",
            }
        ],
    )

    results = extraction_environment.extract_and_save(
        "My preferred programming language is Python."
    )

    assert results[0]["storage_status"] == "unchanged"

    memories = get_long_term_memories(category="preference")

    assert len(memories) == 1
    assert memories[0]["memory_key"] == "backend_language"


def test_actually_alone_does_not_authorize_correction(
    extraction_environment,
):
    assert (
        extraction_environment._has_explicit_correction_intent(
            "Actually, I also use Java."
        )
        is False
    )


def test_explicit_correction_phrase_is_recognized(
    extraction_environment,
):
    assert (
        extraction_environment._has_explicit_correction_intent(
            "Correction: I now prefer Java."
        )
        is True
    )


@pytest.mark.parametrize(
    "value",
    [
        "yes",
        "no",
        "okay",
        "thanks",
        "nothing",
        "something",
        "not sure",
        "testing",
    ],
)
def test_rejects_low_quality_memory_values(
    extraction_environment,
    monkeypatch,
    value,
):
    mock_ollama(
        monkeypatch,
        [
            {
                "category": "fact",
                "memory_key": "some_fact",
                "memory_value": value,
            }
        ],
    )

    results = extraction_environment.extract_memories(
        "Here is some information."
    )

    assert results == []


@pytest.mark.parametrize(
    "value",
    [
        "password=mysecretpassword",
        "api_key=abc123",
        "secret_key=privatevalue",
        "Bearer abc.def.ghi",
        "sk-abcdefghijklmnop",
    ],
)
def test_rejects_secret_like_memory_values(
    extraction_environment,
    monkeypatch,
    value,
):
    mock_ollama(
        monkeypatch,
        [
            {
                "category": "fact",
                "memory_key": "secret_value",
                "memory_value": value,
            }
        ],
    )

    results = extraction_environment.extract_memories(
        "Remember this information."
    )

    assert results == []


def test_keeps_valid_short_technical_values(
    extraction_environment,
    monkeypatch,
):
    mock_ollama(
        monkeypatch,
        [
            {
                "category": "skill",
                "memory_key": "primary_language",
                "memory_value": "C",
            },
            {
                "category": "project",
                "memory_key": "current_project",
                "memory_value": "AI",
            },
            {
                "category": "skill",
                "memory_key": "backend_language",
                "memory_value": "Python",
            },
        ],
    )

    results = extraction_environment.extract_memories(
        "I work with C, AI, and Python."
    )

    assert len(results) == 3
    assert {item["memory_value"] for item in results} == {
        "C",
        "AI",
        "Python",
    }
