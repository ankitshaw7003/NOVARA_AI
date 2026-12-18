
import logging
import re
import threading

from app.services.memory_intelligence_service import memory_intelligence_service
from app.services.memory_service import (
    delete_long_term_memories,
    get_long_term_memories,
    validate_session_id,
)


logger = logging.getLogger(__name__)


class MemoryManagementService:
    """
    Handles explicit long-term memory management requests.

    Supported operations:
    - Retrieve memories.
    - Request category deletion.
    - Request complete memory deletion.
    - Confirm or cancel pending deletion.

    Pending confirmations are isolated by session.
    """

    INTELLIGENCE_PATTERNS = [
        r"\\baudit my memories\\b",
        r"\\banalyze my memories\\b",
        r"\\banalyse my memories\\b",
        r"\\breview my memories\\b",
        r"\\bcheck my memories for duplicates\\b",
        r"\\bfind duplicate memories\\b",
        r"\\bfind conflicting memories\\b",
        r"\\bcheck memory conflicts\\b",
        r"\\bmemory intelligence report\\b",
    ]

    RETRIEVAL_PATTERNS = [
        r"\bwhat do you remember about me\b",
        r"\bwhat do you know about me\b",
        r"\bshow me my memories\b",
        r"\bshow my memories\b",
        r"\blist my memories\b",
        r"\brecall my memories\b",
        r"\bwhat have you remembered\b",
    ]

    DELETE_ALL_PATTERNS = [
        r"\bforget everything you remember\b",
        r"\bforget everything about me\b",
        r"\bdelete all my memories\b",
        r"\bdelete all memories\b",
        r"\bclear all long[- ]term memories\b",
        r"\bremove all my memories\b",
        r"\bforget all my memories\b",
    ]

    DELETE_CATEGORY_PATTERNS = [
        r"\bforget my (.+?) memories\b",
        r"\bdelete my (.+?) memories\b",
        r"\bremove my (.+?) memories\b",
        r"\bforget my (.+?) preferences\b",
        r"\bdelete my (.+?) preferences\b",
        r"\bremove my (.+?) preferences\b",
    ]

    CATEGORY_ALIASES = {
        "preference": "preference",
        "preferences": "preference",
        "programming preference": "preference",
        "programming preferences": "preference",
        "project": "project",
        "projects": "project",
        "goal": "goal",
        "goals": "goal",
        "skill": "skill",
        "skills": "skill",
        "fact": "fact",
        "facts": "fact",
    }

    YES_PATTERNS = {
        "yes",
        "yes confirm",
        "confirm",
        "confirm deletion",
        "delete",
        "proceed",
        "i confirm",
        "yes delete",
    }

    NO_PATTERNS = {
        "no",
        "cancel",
        "no cancel",
        "do not delete",
        "don't delete",
        "keep them",
        "keep my memories",
        "stop",
    }

    def __init__(self):

        self._pending_deletions = {}
        self._lock = threading.RLock()

    @staticmethod
    def _normalize_message(message: str) -> str:

        if not isinstance(message, str):
            raise ValueError("Message must be a string.")

        return " ".join(message.strip().lower().split())

    @staticmethod
    def _matches_any(message: str, patterns: list[str]) -> bool:

        return any(
            re.search(pattern, message, re.IGNORECASE)
            for pattern in patterns
        )

    def _detect_category(self, message: str):

        for alias, category in sorted(
            self.CATEGORY_ALIASES.items(),
            key=lambda item: len(item[0]),
            reverse=True,
        ):

            if alias in message:
                return category

        return None

    def _create_confirmation(
        self,
        session_id: str,
        operation: str,
        category: str | None = None,
    ):

        pending = {
            "operation": operation,
            "category": category,
        }

        with self._lock:
            self._pending_deletions[session_id] = pending

        if operation == "delete_all":

            message = (
                "You requested deletion of all your long-term "
                "memories. This cannot be undone. "
                "Please confirm by replying YES or cancel by "
                "replying NO."
            )

        else:

            message = (
                f"You requested deletion of all memories "
                f"in the '{category}' category. "
                "This cannot be undone. "
                "Please confirm by replying YES or cancel by "
                "replying NO."
            )

        return {
            "status": "confirmation_required",
            "operation": operation,
            "category": category,
            "message": message,
        }

    def _execute_deletion(self, pending: dict):

        operation = pending["operation"]
        category = pending.get("category")

        if operation == "delete_all":

            deleted_count = delete_long_term_memories()

        elif operation == "delete_category":

            deleted_count = delete_long_term_memories(
                category=category,
            )

        else:

            raise ValueError("Unsupported deletion operation.")

        logger.info(
            "Memory deletion completed: operation=%s "
            "category=%s deleted_count=%s",
            operation,
            category,
            deleted_count,
        )

        return {
            "status": "completed",
            "operation": operation,
            "category": category,
            "deleted_count": deleted_count,
            "message": (
                f"Successfully deleted {deleted_count} "
                "long-term memories."
            ),
        }

    def handle_confirmation(
        self,
        user_message: str,
        session_id: str = "default",
    ):
        message = self._normalize_message(user_message)
        session_id = validate_session_id(session_id)

        with self._lock:
            pending = self._pending_deletions.get(session_id)

            if pending is None:
                return {
                    "status": "no_pending_confirmation",
                    "message": "There is no pending memory deletion.",
                }

            if message in self.NO_PATTERNS:
                self._pending_deletions.pop(session_id, None)

                return {
                    "status": "cancelled",
                    "message": "Memory deletion has been cancelled.",
                }

            if message not in self.YES_PATTERNS:
                return None

            # Keep the pending request until deletion succeeds.
            result = self._execute_deletion(pending)

            self._pending_deletions.pop(session_id, None)

            return result

    @staticmethod
    def _format_intelligence_report(result):
        comparisons = result.get("comparisons", [])

        exact_duplicates = [
            item for item in comparisons
            if item.get("relation") == "exact_duplicate"
        ]

        semantic_duplicates = [
            item for item in comparisons
            if item.get("relation") == "semantic_duplicate"
        ]

        conflicts = [
            item for item in comparisons
            if item.get("relation") == "conflict"
        ]

        lines = [
            "NOVARA memory intelligence report",
            f"Memories analyzed: {result.get('memory_count', 0)}",
            f"Exact duplicate pairs: {len(exact_duplicates)}",
            f"Semantic duplicate candidates: {len(semantic_duplicates)}",
            f"Conflicting memory pairs: {len(conflicts)}",
            f"Analysis status: {result.get('status', 'unknown')}",
        ]

        findings = exact_duplicates + semantic_duplicates + conflicts

        if findings:
            lines.append("")
            lines.append("Findings:")

            for item in findings[:25]:
                lines.append(
                    f"- {item.get('relation')}: "
                    f"{item.get('left_key')} = "
                    f"{item.get('left_value')} | "
                    f"{item.get('right_key')} = "
                    f"{item.get('right_value')} "
                    f"(confidence {item.get('confidence', 0):.2f})"
                )
        else:
            lines.append("")
            lines.append("No duplicates or conflicts were detected.")

        lines.append("")
        lines.append(
            "This audit is read-only. No memories were changed or deleted."
        )

        return "\\n".join(lines)

    def process_request(
        self,
        user_message: str,
        session_id: str = "default",
    ):
        message = self._normalize_message(user_message)
        session_id = validate_session_id(session_id)

        if not message:
            raise ValueError("Message cannot be empty.")

        if len(message) > 10000:
            raise ValueError("Message is too long.")

        with self._lock:
            has_pending = session_id in self._pending_deletions

        if has_pending:
            if (
                message in self.YES_PATTERNS
                or message in self.NO_PATTERNS
            ):
                return self.handle_confirmation(
                    message,
                    session_id,
                )

            # Clearly conversational questions should reach the AI.
            conversational_starts = (
                "what ",
                "what's ",
                "whats ",
                "who ",
                "where ",
                "when ",
                "why ",
                "how ",
                "explain ",
                "tell me ",
                "can you ",
                "could you ",
                "help me ",
            )

            if message.endswith("?") or message.startswith(
                conversational_starts
            ):
                return {
                    "status": "not_a_memory_management_request",
                    "message": (
                        "This message does not match a supported "
                        "memory management operation."
                    ),
                }

            return {
                "status": "confirmation_required",
                "message": (
                    "Please reply YES to confirm deletion "
                    "or NO to cancel it."
                ),
            }

        if self._matches_any(
            message,
            self.DELETE_ALL_PATTERNS,
        ):
            return self._create_confirmation(
                session_id=session_id,
                operation="delete_all",
            )

        if self._matches_any(
            message,
            self.DELETE_CATEGORY_PATTERNS,
        ):
            category = self._detect_category(message)

            if category is None:
                return {
                    "status": "clarification_required",
                    "message": (
                        "Which memory category would you like "
                        "to delete: preferences, projects, "
                        "goals, skills, or facts?"
                    ),
                }

            return self._create_confirmation(
                session_id=session_id,
                operation="delete_category",
                category=category,
            )

        if self._matches_any(
            message,
            self.RETRIEVAL_PATTERNS,
        ):
            memories = get_long_term_memories(limit=200)

            return {
                "status": "retrieved",
                "memories": memories,
                "count": len(memories),
                "message": (
                    f"I found {len(memories)} "
                    "stored long-term memories."
                ),
            }

        return {
            "status": "not_a_memory_management_request",
            "message": (
                "This message does not match a supported "
                "memory management operation."
            ),
        }


memory_management_service = MemoryManagementService()
