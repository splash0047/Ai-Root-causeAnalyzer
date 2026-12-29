"""CI-only test for independent concurrent processes on a disposable local PostgreSQL database."""

import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def submit(i):
    from app.database import SessionLocal
    from app.ops.engine import record

    with SessionLocal() as db:
        return record(
            db,
            "events",
            [dict(service="ci-load", key="memory", message="OOMKilled")],
            str(i),
        )["accepted"]


if __name__ == "__main__":
    if os.getenv("GITHUB_ACTIONS") != "true":
        raise SystemExit("Disposable CI database required")
    os.environ.update(
        APP_ENV="production",
        RCA_API_KEY="fixture-only-disposable-ci-key-000000",
        DATABASE_URL="postgresql://postgres:fixture@127.0.0.1:5432/rootcause_ci",
        RCA_SNAPSHOT_DIR="",
    )
    from app.database import engine, Base, SessionLocal
    from app.ops.models import Incident, Event

    assert engine.dialect.name == "postgresql"
    Base.metadata.create_all(engine)
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(submit, [i // 2 for i in range(80)]))
    with SessionLocal() as db:
        assert sum(results) == 40 and db.query(Event).count() == 40
        assert db.query(Incident).one().count == 40
    print("Four processes, 40 events, 40 retries, one incident.")
