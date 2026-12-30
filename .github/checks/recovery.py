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
            print(phase, "verified", snapshots.generation)
        engine.dispose()
