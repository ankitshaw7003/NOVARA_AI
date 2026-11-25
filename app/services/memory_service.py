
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


def save_long_term_memory(
    category: str,
    memory_key: str,
    memory_value: str,
    source: str = "conversation",
):

    if not isinstance(category, str):
        raise ValueError("Invalid memory category.")

    if not isinstance(memory_key, str):
        raise ValueError("Invalid memory key.")

    if not isinstance(memory_value, str):
        raise ValueError("Invalid memory value.")

    if not isinstance(source, str):
        raise ValueError("Invalid memory source.")

    category = category.strip().lower()
    memory_key = memory_key.strip()
    memory_value = memory_value.strip()
    source = source.strip()

    if not category or len(category) > 50:
        raise ValueError(
            "Category must contain 1-50 characters."
        )

    if not memory_key or len(memory_key) > 100:
        raise ValueError(
            "Memory key must contain 1-100 characters."
        )

    if not memory_value or len(memory_value) > 2000:
        raise ValueError(
            "Memory value must contain 1-2000 characters."
        )

    if not source or len(source) > 100:
        raise ValueError(
            "Source must contain 1-100 characters."
        )

    normalized_value = normalize_memory_value(
        memory_value
    )

    with get_connection() as connection:

        existing_key = connection.execute(
            """
            SELECT id, memory_value
            FROM long_term_memories
            WHERE category = ?
              AND memory_key = ?
            """,
            (
                category,
                memory_key,
            ),
        ).fetchone()

        if existing_key is not None:

            existing_normalized = normalize_memory_value(
                existing_key["memory_value"]
            )

            if existing_normalized == normalized_value:
                return "unchanged"

            duplicate = connection.execute(
                """
                SELECT id
                FROM long_term_memories
                WHERE category = ?
                  AND memory_key != ?
                """,
                (
                    category,
                    memory_key,
                ),
            ).fetchall()

            if any(
                normalize_memory_value(row["memory_value"])
                == normalized_value
                for row in duplicate
            ):
                return "duplicate"

            connection.execute(
                """
                UPDATE long_term_memories
                SET
                    memory_value = ?,
                    source = ?,
                    updated_at = CURRENT_TIMESTAMP
                WHERE category = ?
                  AND memory_key = ?
                """,
                (
                    memory_value,
                    source,
                    category,
                    memory_key,
                ),
            )

            return "updated"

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
):

    if not isinstance(category, str):
        raise ValueError("Invalid memory category.")

    if not isinstance(memory_key, str):
        raise ValueError("Invalid memory key.")

    if not isinstance(new_value, str):
        raise ValueError("Invalid memory value.")

    if not isinstance(source, str):
        raise ValueError("Invalid memory source.")

    category = category.strip().lower()
    memory_key = memory_key.strip()
    new_value = new_value.strip()
    source = source.strip()

    if not category or len(category) > 50:
        raise ValueError("Invalid memory category.")

    if not memory_key or len(memory_key) > 100:
        raise ValueError("Invalid memory key.")

    if not new_value or len(new_value) > 2000:
        raise ValueError("Invalid memory value.")

    if not source or len(source) > 100:
        raise ValueError("Invalid memory source.")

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

        if (
            normalize_memory_value(existing["memory_value"])
            == normalize_memory_value(new_value)
        ):
            return "unchanged"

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


def get_long_term_memories(
    category: str | None = None,
    limit: int = 50,
):

    limit = max(1, min(limit, 200))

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

    return [
        dict(row)
        for row in rows
    ]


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

    limit = max(1, min(limit, 100))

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

    return [
        dict(row)
        for row in rows
    ]


def delete_long_term_memory(memory_id: int):

    if isinstance(memory_id, bool) or not isinstance(memory_id, int):
        raise ValueError("Memory ID must be an integer.")

    if memory_id <= 0:
        raise ValueError("Invalid memory ID.")

    with get_connection() as connection:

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
    """
    Delete long-term memories.

    category=None deletes all long-term memories.
    A category deletes only memories in that category.

    Returns:
        int: Number of deleted memories.
    """

    if category is not None:

        if not isinstance(category, str):
            raise ValueError("Invalid memory category.")

        category = category.strip().lower()

        if not category or len(category) > 50:
            raise ValueError("Invalid memory category.")

    with get_connection() as connection:

        if category is None:

            cursor = connection.execute(
                """
                DELETE FROM long_term_memories
                """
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

