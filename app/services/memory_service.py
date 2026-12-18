import sqlite3
from contextlib import contextmanager

from app.core.config import settings


@contextmanager
def get_connection():
    connection = sqlite3.connect(
        settings.database_file,
        timeout=10,
    )
    connection.row_factory = sqlite3.Row

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_memory():
    with get_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL
                    CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                session_id TEXT NOT NULL DEFAULT 'default'
            )
            """
        )

        columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(conversations)"
            ).fetchall()
        }

        if "session_id" not in columns:
            connection.execute(
                """
                ALTER TABLE conversations
                ADD COLUMN session_id TEXT NOT NULL DEFAULT 'default'
                """
            )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_conversations_session_id
            ON conversations(session_id, id)
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS long_term_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL,
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'conversation',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(category, memory_key)
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_long_term_memory_category
            ON long_term_memories(category)
            """
        )

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS memory_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                memory_key TEXT NOT NULL,
                previous_value TEXT NOT NULL,
                new_value TEXT NOT NULL,
                change_reason TEXT NOT NULL,
                changed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_memory_history_memory_id
            ON memory_history(memory_id, id)
            """
        )


def validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str):
        raise ValueError("Invalid session ID.")

    session_id = session_id.strip()

    if not session_id or len(session_id) > 64:
        raise ValueError(
            "Session ID must contain 1-64 characters."
        )

    return session_id


def normalize_memory_value(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Memory value must be a string.")

    return " ".join(value.split()).casefold()


def save_message(
    role: str,
    content: str,
    session_id: str = "default",
):
    if role not in {"user", "assistant"}:
        raise ValueError("Invalid conversation role")

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Message cannot be empty")

    session_id = validate_session_id(session_id)

    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO conversations (
                role,
                content,
                session_id
            )
            VALUES (?, ?, ?)
            """,
            (role, content, session_id),
        )


def get_recent_messages(
    limit: int | None = None,
    session_id: str = "default",
):
    if limit is None:
        limit = settings.MEMORY_LIMIT

    limit = max(1, min(limit, 100))
    session_id = validate_session_id(session_id)

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT role, content
            FROM conversations
            WHERE session_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()

    return [
        {
            "role": row["role"],
            "content": row["content"],
        }
        for row in reversed(rows)
    ]


def clear_memory(session_id: str | None = None):
    with get_connection() as connection:
        if session_id is None:
            connection.execute(
                "DELETE FROM conversations"
            )
        else:
            session_id = validate_session_id(session_id)

            connection.execute(
                """
                DELETE FROM conversations
                WHERE session_id = ?
                """,
                (session_id,),
            )


def _validate_memory_fields(
    category,
    memory_key,
    memory_value,
    source,
):
    fields = (
        ("category", category, 50),
        ("memory key", memory_key, 100),
        ("memory value", memory_value, 2000),
        ("source", source, 100),
    )

    for name, value, maximum in fields:
        if not isinstance(value, str):
            raise ValueError(f"Invalid {name}.")

        if not value.strip() or len(value.strip()) > maximum:
            raise ValueError(f"Invalid {name}.")

    return (
        category.strip().lower(),
        memory_key.strip(),
        memory_value.strip(),
        source.strip(),
    )


def save_long_term_memory(
    category: str,
    memory_key: str,
    memory_value: str,
    source: str = "conversation",
):
    category, memory_key, memory_value, source = (
        _validate_memory_fields(
            category,
            memory_key,
            memory_value,
            source,
        )
    )

    normalized_value = normalize_memory_value(
        memory_value
    )

    with get_connection() as connection:
        existing_key = connection.execute(
            """
            SELECT memory_value
            FROM long_term_memories
            WHERE category = ?
              AND memory_key = ?
            """,
            (category, memory_key),
        ).fetchone()

        if existing_key is not None:
            existing_normalized = normalize_memory_value(
                existing_key["memory_value"]
            )

            if existing_normalized == normalized_value:
                return "unchanged"

            # A normal save must never overwrite an existing
            # memory. Explicit correction uses a separate method.
            return "conflict"

        existing_memories = connection.execute(
            """
            SELECT memory_value
            FROM long_term_memories
            WHERE category = ?
            """,
            (category,),
        ).fetchall()

        for row in existing_memories:
            if (
                normalize_memory_value(row["memory_value"])
                == normalized_value
            ):
                return "duplicate"

        connection.execute(
            """
            INSERT INTO long_term_memories (
                category,
                memory_key,
                memory_value,
                source
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                category,
                memory_key,
                memory_value,
                source,
            ),
        )

        return "inserted"


def correct_long_term_memory(
    category: str,
    memory_key: str,
    new_value: str,
    source: str = "user_correction",
    change_reason: str = "explicit_user_correction",
):
    if not isinstance(category, str):
        raise ValueError("Invalid memory category.")

    if not isinstance(memory_key, str):
        raise ValueError("Invalid memory key.")

    if not isinstance(new_value, str):
        raise ValueError("Invalid memory value.")

    if not isinstance(source, str):
        raise ValueError("Invalid memory source.")

    if not isinstance(change_reason, str):
        raise ValueError("Invalid change reason.")

    category = category.strip().lower()
    memory_key = memory_key.strip()
    new_value = new_value.strip()
    source = source.strip()
    change_reason = change_reason.strip()

    if not category or len(category) > 50:
        raise ValueError("Invalid memory category.")

    if not memory_key or len(memory_key) > 100:
        raise ValueError("Invalid memory key.")

    if not new_value or len(new_value) > 2000:
        raise ValueError("Invalid memory value.")

    if not source or len(source) > 100:
        raise ValueError("Invalid memory source.")

    if not change_reason or len(change_reason) > 200:
        raise ValueError("Invalid change reason.")

    with get_connection() as connection:
        existing = connection.execute(
            """
            SELECT id, memory_value
            FROM long_term_memories
            WHERE category = ?
              AND memory_key = ?
            """,
            (category, memory_key),
        ).fetchone()

        if existing is None:
            return "not_found"

        previous_value = existing["memory_value"]

        if (
            normalize_memory_value(previous_value)
            == normalize_memory_value(new_value)
        ):
            return "unchanged"

        # Record the old and new values in the same transaction
        # as the correction.
        connection.execute(
            """
            INSERT INTO memory_history (
                memory_id,
                category,
                memory_key,
                previous_value,
                new_value,
                change_reason
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                existing["id"],
                category,
                memory_key,
                previous_value,
                new_value,
                change_reason,
            ),
        )

        connection.execute(
            """
            UPDATE long_term_memories
            SET
                memory_value = ?,
                source = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE id = ?
            """,
            (
                new_value,
                source,
                existing["id"],
            ),
        )

        return "updated"


def get_memory_history(
    memory_id: int,
    limit: int = 100,
):
    if isinstance(memory_id, bool) or not isinstance(memory_id, int):
        raise ValueError("Memory ID must be an integer.")

    if memory_id <= 0:
        raise ValueError("Invalid memory ID.")

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Invalid history limit.")

    if limit <= 0:
        raise ValueError("History limit must be positive.")

    limit = min(limit, 500)

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                memory_id,
                category,
                memory_key,
                previous_value,
                new_value,
                change_reason,
                changed_at
            FROM memory_history
            WHERE memory_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (memory_id, limit),
        ).fetchall()

    return [dict(row) for row in rows]


def get_all_memory_history(limit: int = 200):
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Invalid history limit.")

    if limit <= 0:
        raise ValueError("History limit must be positive.")

    limit = min(limit, 500)

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                memory_id,
                category,
                memory_key,
                previous_value,
                new_value,
                change_reason,
                changed_at
            FROM memory_history
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [dict(row) for row in rows]


def get_long_term_memories(
    category: str | None = None,
    limit: int = 50,
):
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Invalid memory limit.")

    if limit <= 0:
        raise ValueError("Memory limit must be positive.")

    limit = min(limit, 200)

    with get_connection() as connection:
        if category is None:
            rows = connection.execute(
                """
                SELECT
                    id,
                    category,
                    memory_key,
                    memory_value,
                    source,
                    created_at,
                    updated_at
                FROM long_term_memories
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        else:
            if not isinstance(category, str):
                raise ValueError("Invalid category.")

            category = category.strip().lower()

            if not category:
                raise ValueError("Category cannot be empty.")

            rows = connection.execute(
                """
                SELECT
                    id,
                    category,
                    memory_key,
                    memory_value,
                    source,
                    created_at,
                    updated_at
                FROM long_term_memories
                WHERE category = ?
                ORDER BY updated_at DESC, id DESC
                LIMIT ?
                """,
                (category, limit),
            ).fetchall()

    return [dict(row) for row in rows]


def search_long_term_memories(
    query: str,
    limit: int = 10,
):
    if not isinstance(query, str):
        raise ValueError("Invalid search query.")

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if len(query) > 200:
        raise ValueError("Search query is too long.")

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ValueError("Invalid search limit.")

    if limit <= 0:
        raise ValueError("Search limit must be positive.")

    limit = min(limit, 100)
    search_pattern = f"%{query}%"

    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT
                id,
                category,
                memory_key,
                memory_value,
                source,
                created_at,
                updated_at
            FROM long_term_memories
            WHERE memory_key LIKE ?
               OR memory_value LIKE ?
               OR category LIKE ?
            ORDER BY updated_at DESC, id DESC
            LIMIT ?
            """,
            (
                search_pattern,
                search_pattern,
                search_pattern,
                limit,
            ),
        ).fetchall()

    return [dict(row) for row in rows]


def _record_memory_deletion(
    connection,
    memory,
    change_reason: str,
):
    """
    Append a deletion event to memory history.

    An empty new_value marks deletion. The original memory data
    remains available in the audit record after the row is removed.
    This helper must be called inside the deletion transaction.
    """
    connection.execute(
        """
        INSERT INTO memory_history (
            memory_id,
            category,
            memory_key,
            previous_value,
            new_value,
            change_reason
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            memory["id"],
            memory["category"],
            memory["memory_key"],
            memory["memory_value"],
            "",
            change_reason,
        ),
    )


def delete_long_term_memory(memory_id: int):
    if isinstance(memory_id, bool) or not isinstance(memory_id, int):
        raise ValueError("Memory ID must be an integer.")

    if memory_id <= 0:
        raise ValueError("Invalid memory ID.")

    with get_connection() as connection:
        memory = connection.execute(
            """
            SELECT id, category, memory_key, memory_value
            FROM long_term_memories
            WHERE id = ?
            """,
            (memory_id,),
        ).fetchone()

        if memory is None:
            return False

        _record_memory_deletion(
            connection,
            memory,
            "user_deletion",
        )

        cursor = connection.execute(
            """
            DELETE FROM long_term_memories
            WHERE id = ?
            """,
            (memory_id,),
        )

        return cursor.rowcount > 0


def delete_long_term_memories(
    category: str | None = None,
):
    if category is not None:
        if not isinstance(category, str):
            raise ValueError("Invalid memory category.")

        category = category.strip().lower()

        if not category or len(category) > 50:
            raise ValueError("Invalid memory category.")

    with get_connection() as connection:
        if category is None:
            memories = connection.execute(
                """
                SELECT id, category, memory_key, memory_value
                FROM long_term_memories
                ORDER BY id ASC
                """
            ).fetchall()

            change_reason = "user_delete_all"
        else:
            memories = connection.execute(
                """
                SELECT id, category, memory_key, memory_value
                FROM long_term_memories
                WHERE category = ?
                ORDER BY id ASC
                """,
                (category,),
            ).fetchall()

            change_reason = "user_category_deletion"

        for memory in memories:
            _record_memory_deletion(
                connection,
                memory,
                change_reason,
            )

        if category is None:
            cursor = connection.execute(
                "DELETE FROM long_term_memories"
            )
        else:
            cursor = connection.execute(
                """
                DELETE FROM long_term_memories
                WHERE category = ?
                """,
                (category,),
            )

        return cursor.rowcount


def consolidate_exact_duplicates(
    category: str | None = None,
    dry_run: bool = True,
):
    """
    Find exact normalized duplicates.

    Dry-run is the default and is read-only. When apply is
    explicitly requested, the oldest memory ID is retained and
    duplicate rows are deleted with audit records in the same
    transaction.

    This operation does not merge different values or keys.
    """
    if not isinstance(dry_run, bool):
        raise ValueError("dry_run must be a boolean.")

    if category is not None:
        if not isinstance(category, str):
            raise ValueError("Invalid category.")

        category = category.strip().lower()

        if not category or len(category) > 50:
            raise ValueError("Invalid category.")

    with get_connection() as connection:
        if category is None:
            rows = connection.execute(
                """
                SELECT id, category, memory_key, memory_value
                FROM long_term_memories
                ORDER BY id ASC
                """
            ).fetchall()
        else:
            rows = connection.execute(
                """
                SELECT id, category, memory_key, memory_value
                FROM long_term_memories
                WHERE category = ?
                ORDER BY id ASC
                """,
                (category,),
            ).fetchall()

        groups = {}

        for row in rows:
            identity = (
                row["category"],
                normalize_memory_value(row["memory_value"]),
            )
            groups.setdefault(identity, []).append(dict(row))

        duplicate_groups = [
            records
            for records in groups.values()
            if len(records) > 1
        ]

        report = []
        deleted_count = 0

        for records in duplicate_groups:
            keeper = records[0]
            duplicates = records[1:]

            report.append({
                "category": keeper["category"],
                "normalized_value": normalize_memory_value(
                    keeper["memory_value"]
                ),
                "keeper": keeper,
                "duplicates": duplicates,
            })

            if not dry_run:
                for duplicate in duplicates:
                    _record_memory_deletion(
                        connection,
                        duplicate,
                        "exact_duplicate_consolidation",
                    )

                    cursor = connection.execute(
                        """
                        DELETE FROM long_term_memories
                        WHERE id = ?
                        """,
                        (duplicate["id"],),
                    )

                    if cursor.rowcount != 1:
                        raise RuntimeError(
                            "Duplicate memory changed during "
                            "consolidation; transaction aborted."
                        )

                    deleted_count += 1

        return {
            "dry_run": dry_run,
            "duplicate_groups": report,
            "groups_found": len(report),
            "deleted_count": deleted_count,
        }
