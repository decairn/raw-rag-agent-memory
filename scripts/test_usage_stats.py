"""Usage counters on disposable SQLite databases."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import sqlite3

from ingest import build_database
import usage_stats
from usage_stats import get_usage_stats, record_search


UTC = timezone.utc


def at(day: int, hour: int = 0) -> datetime:
    return datetime(2026, 12, day, hour, tzinfo=UTC)


def test_cold_init_and_completed_outcomes(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    initial = get_usage_stats(db, at(1))
    assert initial["tracking_started_at"] == "2026-12-01T00:00:00Z"
    assert initial["searches_total"] == 0
    assert initial["last_search_at"] is None
    assert initial["last_retrieval_at"] is None
    assert len(initial["daily_searches"]) == 30
    assert all(day["searches"] == 0 for day in initial["daily_searches"])

    record_search(db, True, at(1, 1))
    record_search(db, False, at(1, 2))
    current = get_usage_stats(db, at(1, 3))
    assert (current["searches_total"], current["searches_with_results"], current["searches_without_results"]) == (2, 1, 1)
    assert current["last_search_at"] == "2026-12-01T02:00:00Z"
    assert current["last_retrieval_at"] == "2026-12-01T01:00:00Z"
    assert current["searches_last_7_days"] == 2
    assert current["searches_prior_7_days"] == 0
    assert current["searches_last_30_days"] == 2
    assert get_usage_stats(db, at(1, 3)) == current


def test_concurrent_out_of_order_completions_and_read_without_writer_lock(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    get_usage_stats(db, at(1))
    completions = [(at(4, i % 24), i % 3 == 0) for i in range(48)]
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(lambda item: record_search(db, item[1], item[0]), reversed(completions)))
    stats = get_usage_stats(db, at(5))
    assert (stats["searches_total"], stats["searches_with_results"], stats["searches_without_results"]) == (48, 16, 32)
    assert stats["last_search_at"] == "2026-12-04T23:00:00Z"
    assert stats["last_retrieval_at"] == "2026-12-04T21:00:00Z"
    with sqlite3.connect(db, timeout=0.1) as writer:
        writer.execute("BEGIN IMMEDIATE")
        assert get_usage_stats(db, at(5))["searches_total"] == 48


def test_rollover_inactivity_and_bounded_buckets(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    start = datetime(2026, 1, 1, 23, 59, tzinfo=UTC)
    for offset in range(40):
        record_search(db, offset % 2 == 0, start + timedelta(days=offset))
    # A delayed completion updates lifetime totals but cannot resurrect expired buckets.
    record_search(db, False, start)
    current = get_usage_stats(db, start + timedelta(days=39))
    assert current["searches_total"] == 41
    assert current["searches_last_7_days"] == 7
    assert current["searches_prior_7_days"] == 7
    assert current["searches_last_30_days"] == 30
    assert len(current["daily_searches"]) == 30
    assert current["daily_searches"][0]["date"] == "2026-01-11"
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM usage_daily").fetchone()[0] <= 30
    later = get_usage_stats(db, start + timedelta(days=100))
    assert later["searches_total"] == 41
    assert later["searches_last_30_days"] == 0
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM usage_daily").fetchone()[0] == 0


def test_issue_example_uses_disjoint_weeks_including_today(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    counts = [0, 1, 2, 0, 4, 2, 1, 0, 3, 0, 1, 1, 2, 0, 1, 2,
              1, 2, 0, 3, 1, 2, 1, 2, 3, 0, 4, 1, 3, 2]
    for offset, count in enumerate(counts):
        for _ in range(count):
            record_search(db, True, at(15) - timedelta(days=29 - offset))
    stats = get_usage_stats(db, at(15, 18))
    assert [day["searches"] for day in stats["daily_searches"]] == counts
    assert stats["searches_last_7_days"] == 15
    assert stats["searches_prior_7_days"] == 10
    assert stats["searches_last_30_days"] == 45


def test_counters_survive_rebuild(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    build_database(db_path=db, init_empty=True, skip_embeddings=True)
    record_search(db, True, at(1))
    build_database(db_path=db, init_empty=True, skip_embeddings=True)
    stats = get_usage_stats(db, at(2))
    assert stats["tracking_started_at"] == "2026-12-01T00:00:00Z"
    assert stats["searches_total"] == 1
    assert stats["last_retrieval_at"] == "2026-12-01T00:00:00Z"


def test_utc_midnight_and_out_of_order_timestamp_precision(tmp_path: Path) -> None:
    db = tmp_path / "memory.db"
    just_before = datetime(2026, 12, 1, 23, 59, 59, 123456, tzinfo=UTC)
    just_after = datetime(2026, 12, 2, 0, 0, 0, 654321, tzinfo=UTC)
    record_search(db, False, just_after)
    record_search(db, True, just_before)
    stats = get_usage_stats(db, just_after)
    assert stats["last_search_at"] == "2026-12-02T00:00:00.654321Z"
    assert stats["last_retrieval_at"] == "2026-12-01T23:59:59.123456Z"
    assert stats["daily_searches"][-2:] == [
        {"date": "2026-12-01", "searches": 1},
        {"date": "2026-12-02", "searches": 1},
    ]


def test_expired_bucket_cleanup_skips_when_database_is_write_locked(tmp_path: Path, caplog) -> None:
    db = tmp_path / "memory.db"
    record_search(db, True, at(1))
    later = at(1) + timedelta(days=40)

    with caplog.at_level(logging.WARNING, logger="usage_stats"):
        with closing(sqlite3.connect(db, timeout=0.1)) as writer:
            writer.execute("BEGIN IMMEDIATE")
            stats = get_usage_stats(db, later)
            writer.rollback()

    assert stats["searches_total"] == 1
    assert stats["searches_last_30_days"] == 0
    assert len(stats["daily_searches"]) == 30
    assert all(day["searches"] == 0 for day in stats["daily_searches"])
    assert any(record.levelno == logging.WARNING for record in caplog.records)

    refreshed = get_usage_stats(db, later)
    assert refreshed == stats
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM usage_daily").fetchone()[0] == 0


def test_expired_bucket_cleanup_skips_when_database_is_read_only(tmp_path: Path, monkeypatch, caplog) -> None:
    db = tmp_path / "memory.db"
    record_search(db, True, at(1))
    later = at(1) + timedelta(days=40)
    real_connect = sqlite3.connect

    def connect_read_only(path, *args, **kwargs):
        return real_connect(f"{Path(path).resolve().as_uri()}?mode=ro", *args, uri=True, **kwargs)

    monkeypatch.setattr(usage_stats.sqlite3, "connect", connect_read_only)
    with caplog.at_level(logging.WARNING, logger="usage_stats"):
        stats = get_usage_stats(db, later)

    assert stats["searches_total"] == 1
    assert stats["searches_last_30_days"] == 0
    assert len(stats["daily_searches"]) == 30
    assert all(day["searches"] == 0 for day in stats["daily_searches"])
    assert any(record.levelno == logging.WARNING for record in caplog.records)
    with closing(real_connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM usage_daily").fetchone()[0] == 1
