"""Durable, local counts for completed memory searches."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)


def _utc_now(now: datetime | None) -> datetime:
    value = now if now is not None else datetime.now(timezone.utc)
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("usage timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


def _timestamp(value: datetime) -> str:
    return value.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _display_timestamp(value: str | None) -> str | None:
    if value is None:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).isoformat(timespec="auto").replace("+00:00", "Z")


def _initialize(conn: sqlite3.Connection, now: datetime) -> None:
    """Create only our tables; corpus rebuilds leave them untouched."""
    conn.execute("""
        CREATE TABLE IF NOT EXISTS usage_summary (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            tracking_started_at TEXT NOT NULL,
            searches_total INTEGER NOT NULL DEFAULT 0,
            searches_with_results INTEGER NOT NULL DEFAULT 0,
            searches_without_results INTEGER NOT NULL DEFAULT 0,
            last_search_at TEXT,
            last_retrieval_at TEXT,
            bucket_anchor_date TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS usage_daily (
            date TEXT PRIMARY KEY,
            searches INTEGER NOT NULL
        )
    """)
    conn.execute(
        "INSERT OR IGNORE INTO usage_summary (id, tracking_started_at, bucket_anchor_date) VALUES (1, ?, ?)",
        (_timestamp(now), now.date().isoformat()),
    )


def _initialized(conn: sqlite3.Connection) -> bool:
    return conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'usage_summary'"
    ).fetchone() is not None


def record_search(db_path: Path, has_results: bool, now: datetime | None = None) -> None:
    """Atomically count one successfully completed MCP search."""
    completed = _utc_now(now)
    stamp = _timestamp(completed)
    day = completed.date().isoformat()
    with closing(sqlite3.connect(db_path, timeout=5.0)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if not _initialized(conn):
            _initialize(conn, completed)
        anchor = conn.execute("SELECT bucket_anchor_date FROM usage_summary WHERE id = 1").fetchone()[0]
        anchor = max(anchor, day)
        conn.execute("""
            UPDATE usage_summary SET
                searches_total = searches_total + 1,
                searches_with_results = searches_with_results + ?,
                searches_without_results = searches_without_results + ?,
                last_search_at = MAX(COALESCE(last_search_at, ''), ?),
                last_retrieval_at = CASE WHEN ? THEN MAX(COALESCE(last_retrieval_at, ''), ?) ELSE last_retrieval_at END,
                bucket_anchor_date = ?
            WHERE id = 1
        """, (int(has_results), int(not has_results), stamp, int(has_results), stamp, anchor))
        cutoff = (datetime.fromisoformat(anchor).date() - timedelta(days=29)).isoformat()
        if day >= cutoff:
            conn.execute("""
                INSERT INTO usage_daily (date, searches) VALUES (?, 1)
                ON CONFLICT(date) DO UPDATE SET searches = searches + 1
            """, (day,))
        conn.execute("DELETE FROM usage_daily WHERE date < ?", (cutoff,))


def get_usage_stats(db_path: Path, now: datetime | None = None) -> dict:
    """Read totals and daily counts in one snapshot, migrating on first use."""
    snapshot = _utc_now(now)
    today = snapshot.date()
    start = today - timedelta(days=29)
    with closing(sqlite3.connect(db_path, timeout=5.0)) as conn, conn:
        conn.row_factory = sqlite3.Row
        if not _initialized(conn):
            conn.execute("BEGIN IMMEDIATE")
            _initialize(conn, snapshot)
        else:
            conn.execute("BEGIN")
        summary = conn.execute("SELECT * FROM usage_summary WHERE id = 1").fetchone()
        daily = dict(conn.execute("SELECT date, searches FROM usage_daily"))
        # Only idle databases need cleanup here. End the read transaction before
        # taking a write lock so a concurrent search cannot cause a lock upgrade.
        if daily and min(daily) < start.isoformat():
            conn.commit()
            try:
                conn.execute("PRAGMA busy_timeout = 100")
                conn.execute("BEGIN IMMEDIATE")
                conn.execute("DELETE FROM usage_daily WHERE date < ?", (start.isoformat(),))
                conn.execute(
                    "UPDATE usage_summary SET bucket_anchor_date = MAX(bucket_anchor_date, ?) WHERE id = 1",
                    (today.isoformat(),),
                )
                conn.commit()
            except sqlite3.OperationalError:
                if conn.in_transaction:
                    conn.rollback()
                logger.warning(
                    "Skipping opportunistic usage_daily cleanup on busy or read-only database",
                    exc_info=True,
                )

    dates = [(start + timedelta(days=offset)).isoformat() for offset in range(30)]
    days = [{"date": day, "searches": daily.get(day, 0)} for day in dates]
    counts = [item["searches"] for item in days]
    return {
        "tracking_started_at": _display_timestamp(summary["tracking_started_at"]),
        "searches_total": summary["searches_total"],
        "searches_with_results": summary["searches_with_results"],
        "searches_without_results": summary["searches_without_results"],
        "last_search_at": _display_timestamp(summary["last_search_at"]),
        "last_retrieval_at": _display_timestamp(summary["last_retrieval_at"]),
        "searches_last_7_days": sum(counts[-7:]),
        "searches_prior_7_days": sum(counts[-14:-7]),
        "searches_last_30_days": sum(counts),
        "daily_searches": days,
    }
