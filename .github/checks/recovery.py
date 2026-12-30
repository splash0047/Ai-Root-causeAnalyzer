"""Run inside the built container, with a private disposable mount and no network."""

import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

phase = sys.argv[-1]
if phase not in {"legacy", "import", "restart"}:
    with tempfile.TemporaryDirectory() as folder:
        env = dict(
            os.environ, RCA_SNAPSHOT_DIR=folder, RCA_API_KEY=secrets.token_urlsafe(40)
        )
        for step in ("legacy", "import", "restart"):
            subprocess.run([sys.executable, __file__, step], check=True, env=env)
    print("Cold restore and data verification passed.")
elif phase == "legacy":
    os.environ.update(
        DATABASE_URL="sqlite:///" + os.environ["RCA_SNAPSHOT_DIR"] + "/seed.db"
    )
    from app.main import app
    from app.database import SessionLocal, PredictionLog
    from app.ops.models import Setting

    with SessionLocal() as db:
        db.add(Setting(name="sentinel", value="saved"))
        db.add(PredictionLog(id=41, input_features={"score": 2}, prediction=0.9))
        db.commit()
else:
    from app.hosted import cluster

    with cluster() as folder:
        os.environ.update(
            RCA_HOSTED_PG="1",
            RCA_PG_SOCKET=folder,
            RCA_REQUIRE_RESTORE="1",
            DATABASE_URL=f"postgresql://rootcause@/rootcause?host={folder}",
        )
        from app.main import app
        from app.database import SessionLocal, PredictionLog, snapshots, engine
        from app.ops.models import Setting
        from fastapi.testclient import TestClient
        from sqlalchemy import text
        import time

        headers = {"Authorization": "Bearer " + os.environ["RCA_API_KEY"]}
        with TestClient(app) as client, SessionLocal() as db:
            for n in range(30):
                h = client.get("/health")
                if h.status_code == 200:
                    break
                time.sleep(0.2)
            assert h.status_code == 200 and h.json()["database"] == "postgresql"
            assert snapshots.restored and snapshots.check()
            assert db.scalar(text("SHOW listen_addresses")) == ""
            assert db.scalar(text("SHOW is_superuser")) == "off"
            assert db.get(Setting, "sentinel").value == "saved"
            assert db.get(PredictionLog, 41).input_features == {"score": 2}
            if phase == "import":
                row = PredictionLog(input_features={}, prediction=0.3)
                db.add(row)
                db.commit()
                assert row.id == 42
            else:
                assert db.get(PredictionLog, 42).prediction == 0.3
            preview = client.post("/ops/verify", json={}, headers=headers)
            assert preview.json()["trace_basis"] == "linked"
            assert preview.json()["duplicates"] == 3

            def bearer(token):
                return {"Authorization": "Bearer " + token}

            def provision(slot, action):
                result = client.post(
                    f"/ops/workspaces/{slot}/{action}", headers=headers
                )
                assert result.status_code == 200
                return result.json()

            def overview(token):
                response = client.get("/ops/overview", headers=bearer(token))
                assert response.status_code == 200
                return response.json()

            if phase == "import":
                alpha = provision("alpha", "enable")
                beta = provision("beta", "enable")
                assert not overview(alpha["rct"])["workspaces"]
                assert (
                    client.post(
                        "/ops/workspaces/beta/rotate", headers=bearer(alpha["rct"])
                    ).status_code
                    == 401
                )
                assert (
                    client.get("/ops/feed", headers=bearer(alpha["rci"])).status_code
                    == 401
                )
                assert (
                    client.post(
                        "/hooks/events", headers=bearer(alpha["rct"]), json={}
                    ).status_code
                    == 401
                )
                for team in (alpha, beta):
                    sender = {**bearer(team["rci"]), "Idempotency-Key": "same"}
                    event = {
                        "service": "checkout",
                        "message": "connection pool exhausted",
                    }
                    for expected in (1, 0):
                        result = client.post(
                            "/hooks/events", headers=sender, json=event
                        )
                        assert result.json()["accepted"] == expected
                ident = overview(alpha["rct"])["incidents"][0]["id"]
                assert (
                    client.get(
                        "/ops/incidents/" + ident, headers=bearer(beta["rct"])
                    ).status_code
                    == 404
                )
                assert (
                    client.get("/ops/incidents/" + ident, headers=headers).status_code
                    == 404
                )
                assert not overview(os.environ["RCA_API_KEY"])["incidents"]
                from concurrent.futures import ThreadPoolExecutor
                from time import perf_counter

                def push(n):
                    before = perf_counter()
                    result = client.post(
                        "/hooks/events",
                        headers={
                            **bearer(beta["rci"]),
                            "Idempotency-Key": "load-" + str(n),
                        },
                        json={
                            "events": [
                                dict(
                                    service="bench",
                                    message="queue timeout",
                                    key="queue",
                                )
                                for _ in range(25)
                            ]
                        },
                    )
                    assert result.status_code == 200
                    return result.json()["accepted"], perf_counter() - before

                start = perf_counter()
                with ThreadPoolExecutor(8) as pool:
                    outcomes = list(pool.map(push, list(range(40)) * 2))
                duration = perf_counter() - start
                assert sum(count for count, _ in outcomes) == 1000
                assert sorted(
                    r["count"] for r in overview(beta["rct"])["incidents"]
                ) == [1, 1000]
                print(
                    "HTTP replay: 8 clients, 1000 unique events and 1000 retries",
                    round(duration, 2),
                    "s; request p95",
                    round(sorted(t for _, t in outcomes)[75], 3),
                    "s",
                )
                provision("beta", "disable")
                assert (
                    client.get("/ops/feed", headers=bearer(beta["rct"])).status_code
                    == 401
                )
                assert (
                    client.post(
                        "/hooks/events", headers=bearer(beta["rci"]), json=event
                    ).status_code
                    == 401
                )
            else:
                beta = provision("beta", "enable")
                assert sorted(
                    r["count"] for r in overview(beta["rct"])["incidents"]
                ) == [1, 1000]
                rotated = provision("alpha", "rotate")
                assert overview(rotated["rct"])["incidents"][0]["count"] == 1
                assert not overview(os.environ["RCA_API_KEY"])["incidents"]
                print(
                    "Two team schemas, retry, sender separation, revocation and cold restore passed."
                )
            print(phase, "verified", snapshots.generation)
        engine.dispose()
