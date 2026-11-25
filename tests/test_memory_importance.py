import pytest

from app.services.memory_importance_service import (
    MemoryImportanceService,
)


@pytest.fixture
def importance_service():
    return MemoryImportanceService()


def make_memory(category, key, value):
    return {
        "category": category,
        "memory_key": key,
        "memory_value": value,
    }


def test_goal_has_high_base_importance(importance_service):
    memory = make_memory(
        "goal",
        "career_goal",
        "Become an AI engineer",
    )

    assert importance_service.calculate_importance(memory) == 78


def test_project_has_expected_base_importance(importance_service):
    memory = make_memory(
        "project",
        "current_project",
        "NOVARA_AI",
    )

    assert importance_service.calculate_importance(memory) == 72


def test_preference_has_expected_base_importance(importance_service):
    memory = make_memory(
        "preference",
        "backend_language",
        "Python",
    )

    assert importance_service.calculate_importance(memory) == 68


def test_skill_has_expected_base_importance(importance_service):
    memory = make_memory(
        "skill",
        "primary_skill",
        "Machine learning",
    )

    assert importance_service.calculate_importance(memory) == 68


def test_fact_has_expected_base_importance(importance_service):
    memory = make_memory(
        "fact",
        "favorite_color",
        "Blue",
    )

    assert importance_service.calculate_importance(memory) == 50


def test_stability_indicator_increases_importance(
    importance_service,
):
    memory = make_memory(
        "fact",
        "career_information",
        "My long-term career direction is AI engineering",
    )

    assert importance_service.calculate_importance(memory) == 58


def test_explicit_importance_increases_score(
    importance_service,
):
    memory = make_memory(
        "goal",
        "career_goal",
        "My important goal is becoming an AI engineer",
    )

    assert importance_service.calculate_importance(memory) == 90


def test_temporary_information_reduces_score(
    importance_service,
):
    memory = make_memory(
        "goal",
        "temporary_goal",
        "Finish this task tomorrow",
    )

    assert importance_service.calculate_importance(memory) == 53


def test_combined_signals_are_capped_at_100(
    importance_service,
):
    memory = make_memory(
        "goal",
        "important_long_term_goal",
        "My most important long-term career goal",
    )

    assert importance_service.calculate_importance(memory) == 98


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (0, "low"),
        (34, "low"),
        (35, "medium"),
        (59, "medium"),
        (60, "high"),
        (84, "high"),
        (85, "critical"),
        (100, "critical"),
    ],
)
def test_importance_labels(
    importance_service,
    score,
    expected,
):
    assert (
        importance_service.get_importance_label(score)
        == expected
    )


def test_evaluate_memory_preserves_original_fields(
    importance_service,
):
    memory = make_memory(
        "project",
        "current_project",
        "NOVARA_AI",
    )

    result = importance_service.evaluate_memory(memory)

    assert result["category"] == "project"
    assert result["memory_key"] == "current_project"
    assert result["memory_value"] == "NOVARA_AI"
    assert result["importance_score"] == 72
    assert result["importance_label"] == "high"

    assert "importance_score" not in memory


@pytest.mark.parametrize(
    "memory",
    [
        None,
        [],
        "invalid",
        {},
        {"category": ""},
        {"category": 123},
        {
            "category": "project",
            "memory_key": 123,
            "memory_value": "NOVARA_AI",
        },
        {
            "category": "project",
            "memory_key": "current_project",
            "memory_value": None,
        },
    ],
)
def test_invalid_memory_records_are_rejected(
    importance_service,
    memory,
):
    with pytest.raises(ValueError):
        importance_service.calculate_importance(memory)


@pytest.mark.parametrize(
    "score",
    [
        -1,
        101,
        1.5,
        True,
        "80",
    ],
)
def test_invalid_importance_scores_are_rejected(
    importance_service,
    score,
):
    with pytest.raises(ValueError):
        importance_service.get_importance_label(score)
