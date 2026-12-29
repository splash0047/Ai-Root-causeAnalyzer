"""Exercise concurrent writers, duplicate retries and cold restore on a disposable DB."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import tempfile
import time


def main(root, batches, workers, size):
    dbfile = root / "live.db"
    key = secrets.token_hex(32)
    os.environ.update(
        APP_ENV="test",
        DATABASE_URL=f"sqlite:///{dbfile}",
        RCA_SNAPSHOT_DIR=str(root),
        RCA_REQUIRE_RESTORE="0",
        RCA_VAULT_KEY=key,
    )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.database import Base, SessionLocal, engine, snapshots
    from app.ops.engine import record
    from app.recovery import Snapshots

    Base.metadata.create_all(engine)
    assert snapshots is not None
    now = time.time()

    def submit(n):
        rows = [
            dict(
                at=now,
                service=f"cart-{n % workers}",
                key="timeout",
                message="timed out",
            )
            for _ in range(size)
        ]
        started = time.perf_counter()
        with SessionLocal() as db:
            result = record(db, "events", rows, str(n))
        return result["accepted"], time.perf_counter() - started

    start = time.perf_counter()
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(submit, list(range(batches)) * 2))
    duration = time.perf_counter() - start
    assert sum(x[0] for x in results) == size * batches and snapshots.check()
    recovered = root / "restored.db"
    Snapshots(root, recovered, key).restore(require_existing=True)
    with sqlite3.connect(recovered) as conn:
        events = conn.execute("SELECT count(*) FROM ops_events").fetchone()[0]
        counts = conn.execute(
            "SELECT count(*),sum(count) FROM ops_incidents"
        ).fetchone()
        assert events == size * batches and counts == (min(batches, workers), events)
    engine.dispose()
    latency = sorted(x[1] for x in results if x[0])
    print(
        json.dumps(
            dict(
                workers=workers,
                accepted=events,
                duplicates=events,
                recovered=events,
                writes=snapshots.generation,
                seconds=round(duration, 2),
                unique_events_per_second=round(events / duration, 1),
                write_p95_ms=round(
                    latency[math.ceil(0.95 * len(latency)) - 1] * 1000, 1
                ),
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--size", type=int, default=25)
    args = parser.parse_args()
    if not (
        1 <= args.workers <= 16 and 1 <= args.size <= 250 and 1 <= args.batches <= 200
    ):
        parser.error("Use 1–16 workers, 1–250 events and 1–200 batches.")
    with tempfile.TemporaryDirectory() as root:
        main(Path(root), **vars(args))
