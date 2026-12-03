from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DB_PATH = DATA / "alpr.db"

for sub in ("videos", "uploads", "media/crops", "media/snapshots", "media/annotated"):
    (DATA / sub).mkdir(parents=True, exist_ok=True)

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    kind         TEXT NOT NULL,
    source       TEXT,
    title        TEXT,
    status       TEXT NOT NULL DEFAULT 'queued',
    progress     REAL NOT NULL DEFAULT 0,
    message      TEXT,
    video_path   TEXT,
    annotated_file TEXT,
    duration     REAL,
    interval     REAL,
    max_duration REAL,
    frames_total INTEGER DEFAULT 0,
    frames_done  INTEGER DEFAULT 0,
    detections   INTEGER DEFAULT 0,
    error        TEXT,
    created_at   TEXT NOT NULL,
    started_at   TEXT,
    finished_at  TEXT
);

CREATE TABLE IF NOT EXISTS detections (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id        TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    plate         TEXT NOT NULL,
    plate_format  TEXT,
    confidence    REAL NOT NULL,
    votes         INTEGER NOT NULL DEFAULT 1,
    first_seen    REAL DEFAULT 0,
    last_seen     REAL DEFAULT 0,
    bbox          TEXT,
    crop_file     TEXT,
    snapshot_file TEXT,
    note          TEXT DEFAULT '',
    reviewed      INTEGER NOT NULL DEFAULT 0,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS allowlist (
    plate      TEXT PRIMARY KEY,
    label      TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_det_plate ON detections(plate);
CREATE INDEX IF NOT EXISTS idx_det_job ON detections(job_id);
CREATE INDEX IF NOT EXISTS idx_det_created ON detections(created_at);
"""


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def query(sql: str, params: tuple = ()) -> list[dict]:
    with db() as conn:
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def one(sql: str, params: tuple = ()) -> dict | None:
    rows = query(sql, params)
    return rows[0] if rows else None


def execute(sql: str, params: tuple = ()) -> int:
    with db() as conn:
        cur = conn.execute(sql, params)
        return int(cur.lastrowid or 0)


def init_db() -> None:
    with db() as conn:
        conn.executescript(SCHEMA)
