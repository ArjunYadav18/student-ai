"""SQLite connection management and schema initialization."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import get_settings
from app.db.schema import SCHEMA_SQL


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and dict-like rows."""
    target = Path(db_path) if db_path is not None else get_settings().sqlite_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def db_session(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager yielding a transactional SQLite connection."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> Path:
    """Initialize all Annex C and supporting tables idempotently (with additive migrations)."""
    target = Path(db_path) if db_path is not None else get_settings().sqlite_path
    with db_session(target) as conn:
        conn.executescript(SCHEMA_SQL)
        # Idempotent additive migration for pre-existing Phase 1 DBs lacking sources.file_sha256
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(sources)").fetchall()}
        if "file_sha256" not in cols:
            conn.execute("ALTER TABLE sources ADD COLUMN file_sha256 TEXT NOT NULL DEFAULT ''")
    return target
