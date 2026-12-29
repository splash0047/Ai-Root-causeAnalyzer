"""Run offline, controlled RCA cases against the real incident store and ranker."""

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

# Each row specifies a hidden injected fault, then what the service actually reported.
# Some faults intentionally have ambiguous or insufficient telemetry.
FAULTS = [
    ("pool", "QueuePool limit reached during checkout"),
    ("query", "statement timeout while fetching orders"),
    ("memory", "Worker terminated, OOMKilled"),
    ("config", "Missing required environment variable API_URL"),
    (
        "dependency",
        "Connection refused, retrying\nConnected successfully\nModuleNotFoundError: redis",
    ),
    ("dns", "TimeoutError: client\nCaused by: UnknownHostException"),
    ("contract", "Invalid response schema on the payments API"),
    ("disk", "write failed, ENOSPC"),
    ("container", "CrashLoopBackOff"),
    ("connection", "ECONNREFUSED localhost"),
    ("access", "Resource not accessible by integration"),
    ("lockfile", "ERR_PNPM_OUTDATED_LOCKFILE"),
    ("query", "Too many connections\nSlow query on orders"),
    ("memory", "Process exited with status 137"),
    ("config", "HTTP 502"),
]
# No incident should be created for these provider events.
HEALTHY = [
    (
        "docker",
        {"Action": "die", "Actor": {"Attributes": {"name": "cron", "exitCode": "0"}}},
    ),
    ("docker", {"Action": "start"}),
    ("kubernetes", {"type": "Normal", "reason": "Started"}),
    ("cloudwatch", {"detail": {"state": {"value": "INSUFFICIENT_DATA"}}}),
    ("netlify", {"state": "building"}),
    ("vercel", {"type": "deployment.created", "payload": {}}),
]


def percentiles(values):
    ordered = sorted(values)
    return {
        f"p{p}_ms": round(ordered[math.ceil(len(values) * p / 100) - 1] * 1000, 3)
        for p in (50, 95)
    }


def stress_matrix(db, now):
    """Repeated synthetic variants, scored separately from the original fixtures."""
    from app.ops.engine import evidence, record
    from app.ops.models import Incident

    faults = FAULTS + [
        ("saturation", "high CPU"),
        ("access", "EACCES on open"),
        ("dependency", "ImportError: plugin"),
        ("build", "error TS1234: type mismatch"),
        ("timeout", "deadline exceeded"),
    ]
    formats = {
        "plain": "{}",
        "timestamp": "2025-06-12T12:03:00Z ERROR {}",
        "retry": "Retry 2 of 3\n{}\nRetry limit reached",
        "wrapper": "Request failed\nCaused by: {}",
        "shutdown": "{}\nWorker stopped\nCleanup completed",
        "repetition": "{0}\n{0}\n{0}",
        "span": "span=submit status=error peer=backend description={}",
        "transient": "ECONNREFUSED\nConnected successfully\n{}",
        "downstream": "{}\nGateway timed out",
        "stack": "{}\n  at handleRequest (src/server.js:18:7)",
    }
    summary = {}
    for i, (name, template) in enumerate(formats.items()):
        scores = {"cases": len(faults), "top1": 0, "top3": 0, "inconclusive": 0}
        for j, (expected, message) in enumerate(faults):
            service = f"matrix-{i}-{j}"
            row = {
                "service": service,
                "at": now - 10,
                "message": template.format(message),
                "key": "probe",
            }
            ident = record(db, "events", [row], service)["incidents"][0]
            detail = evidence(db, db.get(Incident, ident))
            ranked = [entry["code"] for entry in detail["hypotheses"]]
            scores["top1"] += ranked[0] == expected
            scores["top3"] += expected in ranked[:3]
            scores["inconclusive"] += ranked[0] == "unknown"
        summary[name] = scores
    return {
        "total": {key: sum(row[key] for row in summary.values()) for key in scores},
        "by_format": summary,
    }


def evaluate(directory):
    # Isolate the evaluation before importing the application configuration.
    os.environ["DATABASE_URL"] = f"sqlite:///{directory}/cases.db"
    os.environ["APP_ENV"] = "test"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.database import Base, SessionLocal, engine
    from app.ops.engine import evidence, record
    from app.ops.models import Incident
    from app.ops.signals import normalize

    Base.metadata.create_all(engine)
    cases, detection, diagnosis = [], [], []
    now = time.time()
    with SessionLocal() as db:
        for n, (expected, observed) in enumerate(FAULTS):
            rows = [
                {
                    "service": f"fixture-{n}",
                    "message": observed,
                    "at": now - 10,
                    "key": "probe",
                }
            ]
            start = time.perf_counter()
            ident = record(db, "events", rows, f"case-{n}")["incidents"][0]
            detected = time.perf_counter()
            detail = evidence(db, db.get(Incident, ident))
            diagnosis.append(time.perf_counter() - detected)
            detection.append(detected - start)
            ranked = [x["code"] for x in detail["hypotheses"]]
            cases.append({"expected": expected, "ranked": ranked})

        false_alerts = 0
        for n, (source, payload) in enumerate(HEALTHY):
            result = record(
                db, source, list(normalize(source, payload)), f"control-{n}"
            )
            false_alerts += bool(result["incidents"])

        # Reproduce a failure cascade, replay it, and verify key-specific recovery.
        batch = [
            {"service": "checkout", "kind": "deploy", "release": "v2", "at": now - 90},
            {
                "service": "database",
                "span": "db",
                "parent": "request",
                "trace": "probe",
                "at": now - 35,
                "message": "too many connections",
            },
            {
                "service": "checkout",
                "trace": "probe",
                "key": "slow",
                "span": "request",
                "at": now - 30,
                "message": "timed out",
            },
        ]
        result = record(db, "events", batch, "cascade")
        ident = result["incidents"][-1]
        duplicate = record(db, "events", batch, "cascade")["duplicates"]
        item = db.get(Incident, ident)
        ranked = [h["code"] for h in evidence(db, item)["hypotheses"]]
        cases.append({"expected": "upstream", "ranked": ranked})
        for key in ("unrelated", "slow"):
            recovery = {
                "service": "checkout",
                "kind": "recovery",
                "key": key,
                "at": now,
            }
            record(db, "events", [recovery], f"recovery-{key}")
            assert bool(item.verified) == (key == "slow")
        recovery_seconds = round(item.closed - item.opened)
        matrix = stress_matrix(db, now)
    engine.dispose()
    top1 = sum(c["expected"] == c["ranked"][0] for c in cases)
    top3 = sum(c["expected"] in c["ranked"][:3] for c in cases)
    unknown = sum(c["ranked"][0] == "unknown" for c in cases)
    print(
        json.dumps(
            {
                "controlled_faults": len(cases),
                "synthetic_variants": matrix,
                "top1": top1,
                "top3": top3,
                "inconclusive": unknown,
                "negative_controls": len(HEALTHY),
                "false_alerts": false_alerts,
                "duplicates_ignored": duplicate,
                "simulated_recovery_seconds": recovery_seconds,
                "local_record": percentiles(detection),
                "local_evidence": percentiles(diagnosis),
                "misses": [c for c in cases if c["expected"] != c["ranked"][0]],
            },
            indent=2,
        )
    )
    assert top1 >= 13 and top3 >= 14 and false_alerts == 0
    totals = matrix["total"]
    assert totals["cases"] == 200 and totals["top1"] >= 169 and totals["top3"] >= 180
    assert ranked[:3] == ["upstream", "timeout", "release"]
    assert duplicate == 3 and recovery_seconds == 30
    assert all(case["ranked"] == ["unknown"] for case in cases[-3:-1]), (
        "Bare symptoms need more evidence"
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="rca-cases-") as folder:
        evaluate(folder)
