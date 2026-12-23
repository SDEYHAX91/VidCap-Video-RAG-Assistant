"""Persistent meeting history backed by Turso."""

import os
from datetime import datetime

import streamlit as st
import turso_serverless


def _secret(name: str) -> str | None:
    value = os.getenv(name)
    if value:
        return value
    try:
        return st.secrets[name]
    except (KeyError, FileNotFoundError):
        return None


@st.cache_resource
def get_connection():
    url = _secret("TURSO_DATABASE_URL")
    token = _secret("TURSO_AUTH_TOKEN")
    if not url or not token:
        raise RuntimeError("Turso credentials are missing. Set TURSO_DATABASE_URL and TURSO_AUTH_TOKEN.")
    return turso_serverless.connect(url, auth_token=token)


def initialize_database() -> None:
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            created TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS user_history (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL REFERENCES users(id),
            created TEXT NOT NULL,
            title TEXT NOT NULL,
            transcript TEXT NOT NULL,
            summary TEXT NOT NULL,
            action_items TEXT NOT NULL,
            key_decisions TEXT NOT NULL,
            open_questions TEXT NOT NULL
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_history_user ON user_history (user_id, created)")
    columns = {row[1] for row in conn.execute("PRAGMA table_info(users)").fetchall()}
    for column in ("name", "password_hash"):
        if column not in columns:
            conn.execute(f"ALTER TABLE users ADD COLUMN {column} TEXT")
    _migrate_old_table(conn)
    conn.execute("DROP TABLE IF EXISTS meeting_sessions_backup")
    conn.commit()


def _migrate_old_table(conn) -> None:
    """Copy rows from the old meeting_sessions table once, then drop it."""
    old = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meeting_sessions'"
    ).fetchone()
    if not old:
        return
    conn.execute("""
        INSERT OR IGNORE INTO users (id, created)
        SELECT owner, MIN(created) FROM meeting_sessions GROUP BY owner
    """)
    conn.execute("""
        INSERT OR IGNORE INTO user_history
            (id, user_id, created, title, transcript, summary,
             action_items, key_decisions, open_questions)
        SELECT id, owner, created, title, transcript, summary,
               action_items, key_decisions, open_questions
        FROM meeting_sessions
    """)
    conn.execute("DROP TABLE meeting_sessions")


def register_user(owner: str) -> None:
    """Add the user if new. Call this right after login."""
    conn = get_connection()
    conn.execute(
        "INSERT OR IGNORE INTO users (id, created) VALUES (?, ?)",
        (owner, datetime.now().isoformat()),
    )
    conn.commit()


def get_user(email: str) -> dict | None:
    row = get_connection().execute(
        "SELECT name, password_hash FROM users WHERE id = ?", (email,)
    ).fetchone()
    return {"name": row[0], "password_hash": row[1]} if row else None


def create_user(email: str, name: str, password_hash: str) -> bool:
    """Create an account. Returns False if the email already has a password."""
    register_user(email)
    conn = get_connection()
    conn.execute(
        "UPDATE users SET name = ?, password_hash = ? WHERE id = ? AND password_hash IS NULL",
        (name, password_hash, email),
    )
    conn.commit()
    return get_user(email)["password_hash"] == password_hash


def count_users() -> int:
    return get_connection().execute("SELECT COUNT(*) FROM users").fetchone()[0]


def list_sessions(owner: str) -> list[dict]:
    rows = get_connection().execute(
        """SELECT id, created, title, transcript, summary, action_items,
                  key_decisions, open_questions
           FROM user_history WHERE user_id = ? ORDER BY created DESC""",
        (owner,),
    ).fetchall()
    result = []
    for row in rows:
        result.append({
            "id": row[0], "created": datetime.fromisoformat(row[1]), "title": row[2],
            "transcript": row[3], "summary": row[4], "action_items": row[5],
            "key_decisions": row[6], "open_questions": row[7], "rag_chain": None,
        })
    return result


def save_session(owner: str, session: dict) -> None:
    register_user(owner)
    conn = get_connection()
    conn.execute(
        """INSERT INTO user_history
           (id, user_id, created, title, transcript, summary, action_items, key_decisions, open_questions)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
               created = excluded.created, title = excluded.title,
               transcript = excluded.transcript, summary = excluded.summary,
               action_items = excluded.action_items, key_decisions = excluded.key_decisions,
               open_questions = excluded.open_questions
           WHERE user_history.user_id = excluded.user_id""",
        (session["id"], owner, session["created"].isoformat(), session["title"],
         session["transcript"], session["summary"], session["action_items"],
         session["key_decisions"], session["open_questions"]),
    )
    conn.commit()


def delete_session(owner: str, session_id: str) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM user_history WHERE user_id = ? AND id = ?", (owner, session_id))
    conn.commit()


def clear_sessions(owner: str) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM user_history WHERE user_id = ?", (owner,))
    conn.commit()
