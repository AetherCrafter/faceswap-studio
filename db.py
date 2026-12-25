#!/usr/bin/env python3
"""
Local SQLite persistence for FaceSwap Studio Telegram Bot.

Security:
  - Stored under `data/faceswap.db` (ignored by .gitignore — never pushed to GitHub)
  - Directory chmod 0700, DB file chmod 0600
  - All queries use parameterized placeholders (`?`)
"""

import os
import sqlite3
import time
from typing import Any, Dict, Optional

APP_DATA_DIR = os.environ.get("FACESWAP_DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(APP_DATA_DIR, "data")
DB_PATH = os.environ.get("FACESWAP_DB_PATH", os.path.join(DB_DIR, "faceswap.db"))


def _secure_paths() -> None:
    os.makedirs(DB_DIR, exist_ok=True)
    try:
        os.chmod(DB_DIR, 0o700)
    except OSError:
        pass


def _connect() -> sqlite3.Connection:
    _secure_paths()
    conn = sqlite3.connect(DB_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        os.chmod(DB_PATH, 0o600)
    except OSError:
        pass
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS user_prefs (
                user_id INTEGER PRIMARY KEY,
                selected_face TEXT,
                model_name TEXT NOT NULL,
                enhancer_name TEXT NOT NULL,
                swap_all INTEGER NOT NULL DEFAULT 0,
                use_occlusion INTEGER NOT NULL DEFAULT 1,
                updated_at REAL NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS job_history (
                job_id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                kind TEXT NOT NULL,
                filename TEXT NOT NULL,
                source_face TEXT,
                model_name TEXT NOT NULL,
                status TEXT NOT NULL,
                elapsed TEXT,
                created_at REAL NOT NULL
            )
            """
        )
        conn.commit()


def load_user_prefs(user_id: int) -> Optional[Dict[str, Any]]:
    with _connect() as conn:
        row = conn.execute(
            "SELECT selected_face, model_name, enhancer_name, swap_all, use_occlusion "
            "FROM user_prefs WHERE user_id = ?",
            (int(user_id),),
        ).fetchone()
    if row is None:
        return None
    return {
        "selected_face": row["selected_face"],
        "model_name": row["model_name"],
        "enhancer_name": row["enhancer_name"],
        "swap_all": bool(row["swap_all"]),
        "use_occlusion": bool(row["use_occlusion"]),
    }


def save_user_prefs(
    user_id: int,
    selected_face: Optional[str],
    model_name: str,
    enhancer_name: str,
    swap_all: bool,
    use_occlusion: bool,
) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO user_prefs (
                user_id, selected_face, model_name, enhancer_name,
                swap_all, use_occlusion, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                selected_face = excluded.selected_face,
                model_name = excluded.model_name,
                enhancer_name = excluded.enhancer_name,
                swap_all = excluded.swap_all,
                use_occlusion = excluded.use_occlusion,
                updated_at = excluded.updated_at
            """,
            (
                int(user_id),
                selected_face,
                model_name,
                enhancer_name,
                1 if swap_all else 0,
                1 if use_occlusion else 0,
                time.time(),
            ),
        )
        conn.commit()


def log_job(
    job_id: str,
    user_id: int,
    kind: str,
    filename: str,
    source_face: Optional[str],
    model_name: str,
    status: str,
    elapsed: str = "",
) -> None:
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO job_history (
                job_id, user_id, kind, filename, source_face,
                model_name, status, elapsed, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                status = excluded.status,
                elapsed = excluded.elapsed
            """,
            (
                job_id,
                int(user_id),
                kind,
                filename,
                source_face,
                model_name,
                status,
                elapsed,
                time.time(),
            ),
        )
        conn.commit()
