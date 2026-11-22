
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

                created_at TIMESTAMP
                    DEFAULT CURRENT_TIMESTAMP
            )
            """
        )


def save_message(role: str, content: str):

    if role not in {"user", "assistant"}:
        raise ValueError("Invalid conversation role")

    if not content.strip():
        raise ValueError("Message cannot be empty")

    with get_connection() as connection:

        connection.execute(
            """
            INSERT INTO conversations (role, content)
            VALUES (?, ?)
            """,
            (role, content),
        )


def get_recent_messages(limit: int | None = None):

    if limit is None:
        limit = settings.MEMORY_LIMIT

    limit = max(1, min(limit, 100))

    with get_connection() as connection:

        rows = connection.execute(
            """
            SELECT role, content
            FROM conversations
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "role": row["role"],
            "content": row["content"],
        }
        for row in reversed(rows)
    ]


def clear_memory():

    with get_connection() as connection:

        connection.execute(
            "DELETE FROM conversations"
        )

