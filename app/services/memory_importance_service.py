import re


CATEGORY_BASE_SCORES = {
    "goal": 78,
    "project": 72,
    "preference": 68,
    "skill": 68,
    "fact": 50,
}

STABILITY_INDICATORS = {
    "long term",
    "long-term",
    "career",
    "primary",
    "permanent",
    "always",
    "ongoing",
    "main",
    "core",
    "professional",
    "preferred",
    "lifelong",
}

EXPLICIT_IMPORTANCE_INDICATORS = {
    "important",
    "very important",
    "critical",
    "essential",
    "priority",
    "must remember",
    "remember this",
    "most important",
}

TEMPORARY_INDICATORS = {
    "temporary",
    "temporarily",
    "one time",
    "one-time",
    "today only",
    "tonight",
    "this afternoon",
    "this evening",
    "tomorrow",
    "next week",
    "for a few days",
    "short term",
    "short-term",
}

LABEL_THRESHOLDS = (
    (85, "critical"),
    (60, "high"),
    (35, "medium"),
    (0, "low"),
)


class MemoryImportanceService:
    """
    Deterministic importance scoring for long-term memories.

    This service does not modify memory records or the database.
    It evaluates the information already present in a memory.
    """

    def __init__(self):
        self.stability_bonus = 8
        self.explicit_importance_bonus = 12
        self.temporary_penalty = 25
        self.maximum_score = 100
        self.minimum_score = 0

    @staticmethod
    def _normalize_text(value: str) -> str:
        value = value.replace("_", " ")
        value = value.replace("-", " ")
        value = re.sub(r"\s+", " ", value)
        return value.strip().casefold()

    @staticmethod
    def _contains_indicator(text: str, indicators: set[str]) -> bool:
        normalized = MemoryImportanceService._normalize_text(text)

        return any(
            indicator in normalized
            for indicator in indicators
        )

    @staticmethod
    def _validate_memory(memory: dict) -> None:
        if not isinstance(memory, dict):
            raise ValueError("Memory must be a dictionary.")

        category = memory.get("category")

        if not isinstance(category, str) or not category.strip():
            raise ValueError("Memory category is required.")

        memory_key = memory.get("memory_key", "")
        memory_value = memory.get("memory_value", "")

        if not isinstance(memory_key, str):
            raise ValueError("Memory key must be a string.")

        if not isinstance(memory_value, str):
            raise ValueError("Memory value must be a string.")

    def calculate_importance(self, memory: dict) -> int:
        self._validate_memory(memory)

        category = memory["category"].strip().casefold()

        score = CATEGORY_BASE_SCORES.get(category, 50)

        # Evaluate importance using the actual memory content.
        # Database keys are technical identifiers and should not
        # independently increase importance scores.
        memory_text = memory.get("memory_value", "")

        if self._contains_indicator(
            memory_text,
            STABILITY_INDICATORS,
        ):
            score += self.stability_bonus

        if self._contains_indicator(
            memory_text,
            EXPLICIT_IMPORTANCE_INDICATORS,
        ):
            score += self.explicit_importance_bonus

        if self._contains_indicator(
            memory_text,
            TEMPORARY_INDICATORS,
        ):
            score -= self.temporary_penalty

        return max(
            self.minimum_score,
            min(score, self.maximum_score),
        )

    @staticmethod
    def get_importance_label(score: int) -> str:
        if isinstance(score, bool) or not isinstance(score, int):
            raise ValueError("Importance score must be an integer.")

        if not 0 <= score <= 100:
            raise ValueError("Importance score must be between 0 and 100.")

        for threshold, label in LABEL_THRESHOLDS:
            if score >= threshold:
                return label

        return "low"

    def evaluate_memory(self, memory: dict) -> dict:
        score = self.calculate_importance(memory)

        result = dict(memory)
        result["importance_score"] = score
        result["importance_label"] = self.get_importance_label(score)

        return result


memory_importance_service = MemoryImportanceService()
