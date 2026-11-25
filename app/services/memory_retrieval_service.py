import re

from app.services.memory_service import get_long_term_memories
from app.services.memory_importance_service import (
    memory_importance_service,
)


STOP_WORDS = {
    "a", "an", "the", "is", "am", "are", "was", "were",
    "be", "been", "being", "i", "me", "my", "mine",
    "you", "your", "yours", "we", "our", "they", "their",
    "he", "she", "it", "this", "that", "these", "those",
    "to", "of", "in", "on", "at", "for", "from", "with",
    "and", "or", "but", "as", "by", "about", "into",
    "what", "which", "who", "when", "where", "why", "how",
    "do", "does", "did", "can", "could", "would", "should",
    "will", "shall", "have", "has", "had",
    "tell", "show", "please", "help",
}


class MemoryRetrievalService:

    def __init__(self):

        self.maximum_candidates = 200
        self.default_result_limit = 5
        self.maximum_result_limit = 20
        self.minimum_score = 2

        self.value_match_weight = 3
        self.key_match_weight = 4
        self.category_match_weight = 1

        self.key_phrase_bonus = 6
        self.value_phrase_bonus = 5

        self.relevance_weight = 0.75
        self.importance_weight = 0.25

    @staticmethod
    def _token_list(text: str) -> list[str]:

        if not isinstance(text, str):
            return []

        text = text.replace("_", " ")

        words = re.findall(
            r"[a-zA-Z0-9]+",
            text.lower(),
        )

        return [
            word
            for word in words
            if word not in STOP_WORDS
            and len(word) > 1
        ]

    @classmethod
    def tokenize(cls, text: str) -> set[str]:

        return set(cls._token_list(text))

    @classmethod
    def _contains_phrase(
        cls,
        phrase_source: str,
        target_source: str,
    ) -> bool:

        phrase_words = cls._token_list(phrase_source)
        target_words = cls._token_list(target_source)

        if not phrase_words or len(phrase_words) < 2:
            return False

        phrase_length = len(phrase_words)

        for index in range(
            len(target_words) - phrase_length + 1
        ):

            if (
                target_words[index:index + phrase_length]
                == phrase_words
            ):
                return True

        return False

    def calculate_score(
        self,
        query: str,
        memory: dict,
    ) -> int:

        query_words = self.tokenize(query)

        if not query_words or not isinstance(memory, dict):
            return 0

        category = memory.get("category", "")
        memory_key = memory.get("memory_key", "")
        memory_value = memory.get("memory_value", "")

        if not all(
            isinstance(value, str)
            for value in (
                category,
                memory_key,
                memory_value,
            )
        ):
            return 0

        key_words = self.tokenize(memory_key)
        value_words = self.tokenize(memory_value)
        category_words = self.tokenize(category)

        score = 0

        score += (
            len(query_words & value_words)
            * self.value_match_weight
        )

        score += (
            len(query_words & key_words)
            * self.key_match_weight
        )

        score += (
            len(query_words & category_words)
            * self.category_match_weight
        )

        if (
            len(key_words) >= 2
            and key_words.issubset(query_words)
        ):
            score += self.key_phrase_bonus

        if self._contains_phrase(query, memory_value):
            score += self.value_phrase_bonus

        return score

    def normalize_relevance_score(
        self,
        query: str,
        raw_score: int,
    ) -> float:

        query_words = self.tokenize(query)

        if not query_words or raw_score <= 0:
            return 0.0

        maximum_possible_score = (
            len(query_words)
            * (
                self.value_match_weight
                + self.key_match_weight
                + self.category_match_weight
            )
            + self.key_phrase_bonus
            + self.value_phrase_bonus
        )

        if maximum_possible_score <= 0:
            return 0.0

        normalized_score = (
            raw_score / maximum_possible_score
        ) * 100

        return round(
            min(100.0, normalized_score),
            2,
        )

    def calculate_combined_score(
        self,
        normalized_relevance: float,
        importance: int,
    ) -> float:

        combined_score = (
            normalized_relevance * self.relevance_weight
            + importance * self.importance_weight
        )

        return round(
            combined_score,
            2,
        )

    def retrieve_relevant_memories(
        self,
        query: str,
        limit: int | None = None,
    ) -> list[dict]:

        if not isinstance(query, str):
            raise ValueError(
                "Search query must be a string."
            )

        query = query.strip()

        if not query:
            raise ValueError(
                "Search query cannot be empty."
            )

        if len(query) > 10000:
            raise ValueError(
                "Search query is too long."
            )

        if limit is None:
            limit = self.default_result_limit

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError(
                "Limit must be an integer."
            )

        limit = max(
            1,
            min(limit, self.maximum_result_limit),
        )

        memories = get_long_term_memories(
            limit=self.maximum_candidates,
        )

        ranked_memories = []

        for memory in memories:

            if not isinstance(memory, dict):
                continue

            raw_relevance = self.calculate_score(
                query,
                memory,
            )

            if raw_relevance < self.minimum_score:
                continue

            normalized_relevance = (
                self.normalize_relevance_score(
                    query,
                    raw_relevance,
                )
            )

            importance_score = (
                memory_importance_service.calculate_importance(
                    memory
                )
            )

            importance_label = (
                memory_importance_service.get_importance_label(
                    importance_score
                )
            )

            combined_score = self.calculate_combined_score(
                normalized_relevance,
                importance_score,
            )

            # Work on a copy. Never modify the database record.
            result = dict(memory)

            # Preserve the original raw relevance score.
            result["relevance_score"] = raw_relevance

            # Additional ranking information.
            result["normalized_relevance_score"] = (
                normalized_relevance
            )
            result["importance_score"] = importance_score
            result["importance_label"] = importance_label
            result["combined_score"] = combined_score

            ranked_memories.append(result)

        ranked_memories.sort(
            key=lambda item: (
                item["combined_score"],
                item["normalized_relevance_score"],
                item["relevance_score"],
                item.get("updated_at", ""),
                item.get("id", 0),
            ),
            reverse=True,
        )

        return ranked_memories[:limit]


memory_retrieval_service = MemoryRetrievalService()
