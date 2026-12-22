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
        CREATE TABLE IF NOT EXISTS meeting_sessions (
            id TEXT PRIMARY KEY,
            owner TEXT NOT NULL,
            created TEXT NOT NULL,
            title TEXT NOT NULL,
            transcript TEXT NOT NULL,
            summary TEXT NOT NULL,
            action_items TEXT NOT NULL,
            key_decisions TEXT NOT NULL,
            open_questions TEXT NOT NULL
        )
    """)
    conn.commit()


def list_sessions(owner: str) -> list[dict]:
    rows = get_connection().execute(
        """SELECT id, created, title, transcript, summary, action_items,
                  key_decisions, open_questions
           FROM meeting_sessions WHERE owner = ? ORDER BY created DESC""",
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
    conn = get_connection()
    conn.execute(
        """INSERT OR REPLACE INTO meeting_sessions
           (id, owner, created, title, transcript, summary, action_items, key_decisions, open_questions)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (session["id"], owner, session["created"].isoformat(), session["title"],
         session["transcript"], session["summary"], session["action_items"],
         session["key_decisions"], session["open_questions"]),
    )
    conn.commit()


def delete_session(owner: str, session_id: str) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM meeting_sessions WHERE owner = ? AND id = ?", (owner, session_id))
    conn.commit()


def clear_sessions(owner: str) -> None:
    conn = get_connection()
    conn.execute("DELETE FROM meeting_sessions WHERE owner = ?", (owner,))
    conn.commit()
