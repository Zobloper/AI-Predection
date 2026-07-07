"""SQLite storage. We cache each face embedding alongside its score so that
retraining is instant (no need to re-run face detection on the whole library)."""
from __future__ import annotations
import sqlite3
import time

import numpy as np

from . import config


def _conn():
    c = sqlite3.connect(config.DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with _conn() as c:
        c.execute(
            """
            CREATE TABLE IF NOT EXISTS ratings (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                filename   TEXT,
                source     TEXT,            -- 'admin' | 'public' | 'pretrain'
                score      REAL NOT NULL,
                sex        TEXT,
                age        INTEGER,
                embedding  BLOB NOT NULL,   -- float32[512]
                created_at REAL NOT NULL
            )
            """
        )


def add_rating(filename: str, source: str, score: float,
               sex: str, age: int, embedding: np.ndarray):
    emb = np.asarray(embedding, dtype=np.float32).tobytes()
    with _conn() as c:
        c.execute(
            "INSERT INTO ratings (filename, source, score, sex, age, embedding, created_at)"
            " VALUES (?,?,?,?,?,?,?)",
            (filename, source, float(score), sex, int(age), emb, time.time()),
        )


def get_training_data() -> tuple[np.ndarray, np.ndarray]:
    """Return (X embeddings [N,512], y scores [N])."""
    with _conn() as c:
        rows = c.execute("SELECT score, embedding FROM ratings").fetchall()
    if not rows:
        return np.zeros((0, config.EMBED_DIM), np.float32), np.zeros((0,), np.float32)
    X = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
    y = np.array([r["score"] for r in rows], dtype=np.float32)
    return X, y


def count_ratings() -> int:
    with _conn() as c:
        return c.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]


def recent_ratings(limit: int = 20):
    with _conn() as c:
        rows = c.execute(
            "SELECT filename, source, score, sex, age, created_at"
            " FROM ratings ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    return [dict(r) for r in rows]
