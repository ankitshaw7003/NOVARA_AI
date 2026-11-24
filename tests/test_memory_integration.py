
import json

import pytest

import app.services.memory_extraction_service as extraction_module

from app.core.config import settings
from app.services.ai_service import NOVARAAI
from app.services.memory_service import (
    get_long_term_memories,
    initialize_memory,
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
def isolated_memory_database(tmp_path, monkeypatch):

    database = tmp_path / "memory_integration.db"

    monkeypatch.setattr(
        settings,
        "DATABASE_PATH",
        str(database),
    )

    initialize_memory()

    return database


def test_saved_memory_is_injected_into_new_session(
    isolated_memory_database,
):

    ai = NOVARAAI()

    try:

        result = save_long_term_memory(
            category="preference",
            memory_key="backend_language",
            memory_value="Python",
            source="conversation",
        )

        assert result == "inserted"

        messages = ai.build_messages(
            user_message=(
                "What programming language do I prefer "
                "for backend development?"
            ),
            session_id="new_integration_session",
        )

        memory_messages = [
            message
            for message in messages
            if (
                message["role"] == "system"
                and message["content"].startswith(
                    "RELEVANT LONG-TERM MEMORY REFERENCE DATA:"
                )
            )
        ]

        assert len(memory_messages) == 1
        assert '"key": "backend_language"' in memory_messages[0]["content"]
        assert '"value": "Python"' in memory_messages[0]["content"]

    finally:
        ai.shutdown_memory_executor(wait=True)


def test_unrelated_memory_is_not_injected(
    isolated_memory_database,
):

    ai = NOVARAAI()

    try:

        save_long_term_memory(
            category="fact",
            memory_key="favorite_color",
            memory_value="Blue",
            source="conversation",
        )

        messages = ai.build_messages(
            user_message="Explain how Python decorators work.",
            session_id="unrelated_memory_session",
        )

        memory_messages = [
            message
            for message in messages
            if (
                message["role"] == "system"
                and message["content"].startswith(
                    "RELEVANT LONG-TERM MEMORY REFERENCE DATA:"
                )
            )
        ]

        assert memory_messages == []

    finally:
        ai.shutdown_memory_executor(wait=True)


def test_background_extraction_saves_memory_for_new_session(
    isolated_memory_database,
    monkeypatch,
):

    extracted_json = json.dumps({
        "memories": [
            {
                "category": "project",
                "memory_key": "current_project",
                "memory_value": "NOVARA_AI",
                "operation": "remember",
            }
        ]
    })

    fake_response = FakeResponse(extracted_json)

    monkeypatch.setattr(
        extraction_module.httpx,
        "Client",
        lambda timeout: FakeClient(fake_response),
    )

    ai = NOVARAAI()

    try:

        monkeypatch.setattr(ai, "provider", "local")

        monkeypatch.setattr(
            ai,
            "local_response",
            lambda messages: "That sounds like an interesting project!",
        )

        result = ai.chat(
            "My current project is NOVARA_AI.",
            session_id="first_session",
        )

        assert result["response"] == (
            "That sounds like an interesting project!"
        )

        ai.shutdown_memory_executor(wait=True)

        messages = ai.build_messages(
            user_message="Tell me about my current project.",
            session_id="second_session",
        )

        memory_messages = [
            message
            for message in messages
            if (
                message["role"] == "system"
                and message["content"].startswith(
                    "RELEVANT LONG-TERM MEMORY REFERENCE DATA:"
                )
            )
        ]

        assert len(memory_messages) == 1
        assert '"key": "current_project"' in memory_messages[0]["content"]
        assert '"value": "NOVARA_AI"' in memory_messages[0]["content"]

    finally:
        ai.shutdown_memory_executor(wait=True)


def test_chat_correction_replaces_old_memory_value(
    isolated_memory_database,
    monkeypatch,
):

    extraction_responses = [
        {
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Python",
                    "operation": "remember",
                }
            ]
        },
        {
            "memories": [
                {
                    "category": "preference",
                    "memory_key": "backend_language",
                    "memory_value": "Python",
                    "operation": "correct",
                },
                {
                    "category": "preference",
                    "memory_key": "preferred_backend_language",
                    "memory_value": "Java",
                    "operation": "correct",
                },
            ]
        },
    ]

    def fake_client_factory(timeout):

        if not extraction_responses:
            raise AssertionError(
                "Unexpected additional extraction request."
            )

        response_data = extraction_responses.pop(0)

        return FakeClient(
            FakeResponse(json.dumps(response_data))
        )

    monkeypatch.setattr(
        extraction_module.httpx,
        "Client",
        fake_client_factory,
    )

    ai = NOVARAAI()

    try:

        monkeypatch.setattr(ai, "provider", "local")

        monkeypatch.setattr(
            ai,
            "local_response",
            lambda messages: "Understood. I can help with that.",
        )

        first_result = ai.chat(
            "I prefer Python for backend development.",
            session_id="preference_session",
        )

        assert first_result["response"]

        second_result = ai.chat(
            "Correction: I now prefer Java for backend development, not Python.",
            session_id="correction_session",
        )

        assert second_result["response"]

        # Wait until both background extraction jobs finish.
        ai.shutdown_memory_executor(wait=True)

        memories = get_long_term_memories(
            category="preference",
            limit=50,
        )

        assert len(memories) == 1

        assert memories[0]["memory_key"] == "backend_language"
        assert memories[0]["memory_value"] == "Java"
        assert memories[0]["source"] == "user_correction"

        # Verify that a new session receives the corrected value.
        messages = ai.build_messages(
            user_message=(
                "What programming language do I prefer "
                "for backend development?"
            ),
            session_id="final_verification_session",
        )

        memory_messages = [
            message
            for message in messages
            if (
                message["role"] == "system"
                and message["content"].startswith(
                    "RELEVANT LONG-TERM MEMORY REFERENCE DATA:"
                )
            )
        ]

        assert len(memory_messages) == 1

        context = memory_messages[0]["content"]

        assert '"value": "Java"' in context
        assert '"value": "Python"' not in context

        assert extraction_responses == []

    finally:
        ai.shutdown_memory_executor(wait=True)

