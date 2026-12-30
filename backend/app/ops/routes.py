"""Authenticated operator endpoints and source-isolated event receivers."""

import logging
import hmac
import json
import time
import secrets
import os
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import func
from pydantic import BaseModel, Field
from typing import Literal
from app.config import settings
from app.database import get_db, snapshots
from .models import Event, Incident, Setting, Task
from .engine import CAUSE_OPTIONS, first_alert_scores, lock, record, brief, evidence, channels, queue_notice, revision
from .signals import SOURCES, normalize, digest
from .github import app_config, save, load, router as github_router

# Signed storage URLs and notification destinations must not enter request logs.
logging.getLogger("httpx").setLevel(logging.WARNING)
from .workspace import router as workspace_router
from .insights import router as insights_router, runbooks

from .teams import router as team_router, registry

router = APIRouter()
router.include_router(team_router)
router.include_router(insights_router)
router.include_router(workspace_router)
router.include_router(github_router)


def reject():
    raise HTTPException(401, "Invalid or missing integration authorization.")


def authenticate(db, source, headers, body):
    if db.info.get("team"):
        if source != "events":
            reject()
        return  # The guard validated this workspace's dedicated sender key.
    if source not in SOURCES:
        raise HTTPException(404, "Unknown source")
    if source == "github":
        key = app_config(db).get("webhook_secret")
        if not key:
            reject()
        expected = "sha256=" + hmac.digest(key.encode(), body, "sha256").hex()
        if not secrets.compare_digest(
            expected.encode(), headers.get("x-hub-signature-256", "").encode()
        ):
            reject()
        return
    if source == "sentry":
        key = os.getenv("SENTRY_CLIENT_SECRET") or load(db, "ingest-sentry").get(
            "token"
        )
        if not key:
            reject()
        if not secrets.compare_digest(
            hmac.digest(key.encode(), body, "sha256").hex().encode(),
            headers.get("sentry-hook-signature", "").encode(),
        ):
            reject()
        return
    key = load(db, "ingest-" + source).get("token")
    if not key or not secrets.compare_digest(
        ("Bearer " + key).encode(), headers.get("authorization", "").encode()
    ):
        reject()


def github_event(db, p, headers, delivery):
    event = headers.get("x-github-event")
    if event == "ping":
        return {"status": "connected"}
    if event not in ("workflow_job", "deployment_status"):
        return {"accepted": 0}
    repo = p["repository"]["full_name"]
    if event == "deployment_status":
        status = p["deployment_status"]
        if status.get("state") != "success":
            return {"accepted": 0}
        return record(
            db,
            "github",
            [
                dict(
                    service=repo,
                    kind="deploy",
                    at=status["created_at"],
                    release=p["deployment"]["sha"],
                    environment=p["deployment"].get("environment"),
                )
            ],
            delivery,
        )
    j = p["workflow_job"]
    if (
        p["action"] != "completed"
        or j["conclusion"] not in ("failure", "timed_out")
        or j.get("workflow_name") == "Rootcause monitor"
    ):
        return {"accepted": 0}
    job = str(int(j["id"]))
    task_id = "job-" + job
    with lock:
        if db.get(Task, task_id) or db.get(Event, digest("github:" + task_id + ":0")):
            return {"duplicates": 1}
        db.add(
            Task(
                id=task_id,
                kind="github",
                data=dict(
                    repo=repo,
                    job=job,
                    run=str(int(j["run_id"])) if j.get("run_id") else "",
                    repo_id=int(p["repository"]["id"]),
                    installation=int(p["installation"]["id"]),
                    sha=j["head_sha"],
                    at=j.get("completed_at"),
                ),
            )
        )
        db.commit()
    return {"queued": 1}


def receive(source, body, headers, db):
    authenticate(db, source, headers, body)
    try:
        p = json.loads(body)
        if not isinstance(p, dict):
            raise ValueError()
        delivery = headers.get("idempotency-key") or digest(body.decode())
        if headers.get("x-rootcause-check") == "1" and source not in (
            "sentry",
            "github",
        ):
            return {"authenticated": True, "source": source}
        if source == "github":
            return github_event(db, p, headers, delivery)
        rows = []
        for row in normalize(source, p):
            limit = 2048 if source in ("logs", "traces", "metrics") else 250
            if len(rows) >= limit:
                raise HTTPException(
                    413, f"Split the batch into at most {limit} signals per request."
                )
            rows.append(row)
        # Release the connection used for authentication before waiting on the writer.
        db.rollback()
        outcome = record(db, source, rows, delivery)
        if source in ("logs", "metrics", "traces") and not rows:
            db.merge(Setting(name="receipt-" + source, updated=time.time(), value="ok"))
            db.commit()
        if source in ("logs", "traces", "metrics"):
            return {}
        return outcome
    except (
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
        RecursionError,
        IndexError,
    ):
        raise HTTPException(
            422,
            "Invalid event envelope. Check source, timestamp, fields and service name.",
        ) from None


@router.post("/hooks/{source}")
@router.post("/v1/{source}")
async def ingest(source: str, request: Request, db=Depends(get_db)):
    from starlette.concurrency import run_in_threadpool

    return await run_in_threadpool(
        receive, source, await request.body(), request.headers, db
    )


@router.post("/ops/integrations/{source}/rotate")
def rotate(source: str, db=Depends(get_db)):
    if source not in SOURCES - {"github", "sentry"}:
        raise HTTPException(400, "This source uses provider credentials.")
    token = secrets.token_urlsafe(36)
    save(db, "ingest-" + source, {"token": token})
    return {"token": token}


@router.post("/ops/integrations/{source}/revoke")
def revoke(source: str, db=Depends(get_db)):
    if source not in SOURCES - {"github"}:
        raise HTTPException(400, "Unknown source")
    db.query(Setting).filter_by(name="ingest-" + source).delete()
    db.commit()
    return {"revoked": True}


class SentrySecret(BaseModel):
    secret: str = Field(min_length=16, max_length=300)


@router.post("/ops/sentry")
def sentry(body: SentrySecret, db=Depends(get_db)):
    save(db, "ingest-sentry", {"token": body.secret})
    return {"configured": True}


class Policy(BaseModel):
    channels: list[str] = Field(max_length=6)
    critical_only: bool = True
    cooldown: int = Field(30, ge=1, le=1440)


@router.post("/ops/notifications")
def policy(body: Policy, db=Depends(get_db)):
    if set(body.channels) - set(channels()):
        raise HTTPException(
            400, "Configure destinations in the server secret store first."
        )
    db.merge(Setting(name="notifications", value=body.model_dump_json()))
    db.commit()
    return body


@router.get("/ops/overview")
def overview(request: Request, db=Depends(get_db)):
    now = time.time()
    open_count = db.query(Incident).filter(Incident.closed.is_(None)).count()
    critical = (
        db.query(Incident)
        .filter(Incident.closed.is_(None), Incident.severity == "critical")
        .count()
    )
    mttr = (
        db.query(func.avg(Incident.closed - Incident.opened))
        .filter(Incident.verified == 1, Incident.closed > now - 30 * 86400)
        .scalar()
    )
    rows = (
        db.query(Incident)
        .order_by(Incident.closed.is_(None).desc(), Incident.last.desc())
        .limit(100)
        .all()
    )
    seen = dict(
        db.query(Event.source, func.max(Event.received)).group_by(Event.source).all()
    )
    for stamp in db.query(Setting).filter(Setting.name.like("receipt-%")):
        source = stamp.name[8:]
        seen[source] = max(stamp.updated, seen.get(source, 0))
    active = {
        r.name[7:] for r in db.query(Setting).filter(Setting.name.like("ingest-%"))
    }
    if os.getenv("SENTRY_CLIENT_SECRET"):
        active.add("sentry")
    if db.get(Setting, "github") or os.getenv("GITHUB_APP_ID"):
        active.add("github")
    services = (
        db.query(Event.service, func.max(Event.received), func.count(Event.uid))
        .group_by(Event.service)
        .order_by(func.max(Event.received).desc())
        .limit(100)
        .all()
    )
    config = db.get(Setting, "notifications")
    if db.info.get("team"):
        active = {"events"}
    return {
        "workspaces": registry(db) if request.state.actor["role"] == "owner" else [],
        "actor": request.state.actor,
        "uptime_probes": list(request.app.state.uptime_probes)
        if request.state.actor["role"] == "owner"
        else [],
        "members": [
            json.loads(m.value)
            for m in db.query(Setting).filter(Setting.name.like("member-%"))
        ]
        if request.state.actor["role"] == "owner"
        else [],
        "open": open_count,
        "critical": critical,
        "mttr": mttr,
        "first_alert": first_alert_scores(
            db.query(Incident)
            .filter(Incident.closed.between(now - 30 * 86400, now))
            .order_by(Incident.closed.desc())
            .limit(100)
        ),
        "recovery": {
            "restored": snapshots.restored,
            "version": snapshots.generation,
            "verified": snapshots.last_verified,
            "failed": snapshots.failed,
        }
        if snapshots
        else None,
        "storage": "Encrypted recovery snapshots"
        if snapshots
        else "SQLite · use a persistent volume on restart"
        if settings.DATABASE_URL.startswith("sqlite")
        else "PostgreSQL",
        "incidents": [brief(r) for r in rows],
        "services": [dict(name=s, last=t, events=n) for s, t, n in services],
        "sources": [
            dict(name=s, configured=s in active, last=seen.get(s))
            for s in sorted(SOURCES)
        ],
        "channels": [] if db.info.get("team") else channels(),
        "explanation_enabled": not db.info.get("team") and bool(settings.OPENAI_API_KEY),
        "policy": json.loads(config.value)
        if config
        else Policy(channels=[]).model_dump(),
        "queue": db.query(Task).filter(Task.attempts < 4).count(),
        "dead": [
            dict(id=t.id, kind=t.kind)
            for t in db.query(Task).filter(Task.attempts >= 4).limit(20)
        ],
        "failed": db.query(Task).filter(Task.attempts >= 4).count(),
    }


def lookup(db, ident):
    row = db.get(Incident, ident)
    if not row:
        raise HTTPException(404, "Incident not found.")
    return row


@router.get("/ops/incidents/{ident}")
def detail(ident: str, db=Depends(get_db)):
    row = lookup(db, ident)
    result = evidence(db, row)
    result["cause_options"] = CAUSE_OPTIONS
    result["runbooks"] = [
        book for book in runbooks(db) if book["service"] == row.service
    ]
    return result


@router.post("/ops/tasks/{task_id}/retry")
def retry(task_id: str, db=Depends(get_db)):
    count = (
        db.query(Task)
        .filter(Task.id == task_id, Task.attempts >= 4, Task.due <= time.time())
        .update({Task.attempts: 0, Task.due: time.time()})
    )
    if not count:
        raise HTTPException(409, "Job still running or already retried.")
    db.commit()
    return {"queued": True}


class Edit(BaseModel):
    revision: str
    owner: str = Field("", max_length=100)
    state: Literal["open", "investigating", "resolved"]
    resolution: str = Field("", max_length=600)
    verified: bool = False
    confirmed_cause: str | None = Field(None, max_length=32)


@router.post("/ops/incidents/{ident}")
def edit(ident: str, body: Edit, request: Request, db=Depends(get_db)):
    if body.confirmed_cause and (not body.verified or body.confirmed_cause not in CAUSE_OPTIONS):
        raise HTTPException(422, "Choose a valid cause after verifying recovery.")
    if body.verified and (body.state != "resolved" or not body.resolution.strip()):
        raise HTTPException(
            422, "Describe the resolution and confirm recovery before verification."
        )
    with lock:
        row = lookup(db, ident)
        if body.revision != revision(row):
            raise HTTPException(
                409, "This incident changed. Refresh the incident before saving."
            )
        if (
            row.closed
            and body.state != "resolved"
            and db.query(Incident)
            .filter(Incident.fingerprint == row.fingerprint, Incident.closed.is_(None))
            .count()
        ):
            raise HTTPException(409, "A newer incident is active.")
        from .signals import envelope

        prior = row.data.get("confirmed_cause", "")
        cause = prior if body.confirmed_cause is None else body.confirmed_cause
        if not body.verified:
            cause = ""
        event_id = secrets.token_hex(24)
        change = dict(
            actor=request.state.actor["login"],
            before={
                "state": row.state,
                "owner": row.owner,
                "resolution": row.resolution,
                "confirmed_cause": prior,
            },
            state=body.state,
            owner=body.owner.strip(),
            resolution=body.resolution.strip(),
            verified=body.verified,
            confirmed_cause=cause,
        )
        row.data = {
            **row.data,
            "edit_id": event_id,
            "auto_recovery": False,
            "confirmed_cause": cause,
            "confirmed_at": (time.time() if cause != prior else row.data.get("confirmed_at", 0)) if cause else 0,
        }
        note = envelope(dict(service=row.service, environment=row.data["environment"]))
        db.add(
            Event(
                uid=event_id,
                source="operator",
                incident=ident,
                service=row.service,
                trace="",
                at=note["at"],
                data={**note, "kind": "edit", "change": change},
            )
        )
        row.owner = body.owner.strip()
        row.resolution = body.resolution.strip()
        row.verified = int(body.verified)
        if not row.closed and body.state == "resolved":
            row.closed = max(time.time(), row.last)
            queue_notice(db, row, "resolved")
        if body.state != "resolved":
            row.closed = None
        row.state = body.state
        db.commit()
        return detail(ident, db)


@router.post("/ops/verify")
def verify(db=Depends(get_db)):
    """Exercise the real incident path and roll it back with no notifications."""
    now = time.time()
    trace = secrets.token_hex(12)
    base = dict(trace=trace, environment="verification", key=trace)
    rows = [
        dict(base, service="checkout", at=now - 120, kind="deploy", release="v2"),
        dict(
            base,
            service="storage",
            span="db",
            parent="request",
            at=now - 8,
            message="connection pool exhausted",
        ),
        dict(base, service="checkout", span="request", at=now - 4, message="timed out"),
    ]
    with lock:
        try:
            outcome = record(db, "events", rows, trace, commit=False)
            duplicate = record(db, "events", rows, trace, commit=False)
            result = evidence(db, lookup(db, outcome["incidents"][-1]))
            result["duplicates"] = duplicate["duplicates"]
            return result
        finally:
            db.rollback()


def explain_categories(categories):
    # Only constants from our own rule catalog can cross the provider boundary.
    from openai import OpenAI

    with OpenAI(api_key=settings.OPENAI_API_KEY, timeout=12, max_retries=0) as client:
        result = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Give an on-call engineer one concise explanation and one test "
                        "to distinguish these ranked hypotheses. Use under 100 words. "
                        "Never assert causality, invent measurements, or give commands."
                    ),
                },
                {"role": "user", "content": json.dumps(categories)},
            ],
            max_tokens=220,
        )
        return result.choices[0].message.content.strip()[:1200]


@router.post("/ops/incidents/{ident}/explain")
def explain(ident: str, db=Depends(get_db)):
    if not settings.OPENAI_API_KEY:
        raise HTTPException(503, "Optional explanations are disabled.")
    item = detail(ident, db)
    categories = [(h["title"], h["strength"]) for h in item["hypotheses"]]
    if item["hypotheses"][0]["code"] == "unknown":
        raise HTTPException(
            422, "Collect a recognized signal before requesting an explanation."
        )
    try:
        return {"explanation": explain_categories(categories)}
    except Exception:
        raise HTTPException(
            502, "Explanation unavailable. Use the ranked evidence."
        ) from None


@router.post("/ops/integrations/{source}/check")
def check_source(source: str, db=Depends(get_db)):
    from .github import app_token, gh

    if source not in SOURCES:
        raise HTTPException(404, "Unknown provider.")
    if source == "github":
        config = app_config(db)
        if not config:
            reject()
        gh("/app", app_token(config))
        return {
            "message": "GitHub accepted the app credentials. Check repository delivery separately."
        }
    if source == "sentry":
        secret = os.getenv("SENTRY_CLIENT_SECRET") or load(db, "ingest-sentry").get(
            "token"
        )
        if not secret:
            reject()
        headers = {
            "sentry-hook-signature": hmac.digest(secret.encode(), b"{}", "sha256").hex()
        }
    else:
        headers = {
            "authorization": "Bearer " + load(db, "ingest-" + source).get("token", "")
        }
    authenticate(db, source, headers, b"{}")
    last = db.query(func.max(Event.received)).filter(Event.source == source).scalar()
    return {
        "message": "Receiver credentials validated locally. "
        + (
            "At least one signal was recorded."
            if last
            else "Waiting for the first signal from your sender."
        )
    }


@router.post("/hooks/slack/commands")
async def slack(request: Request, db=Depends(get_db)):
    from urllib.parse import parse_qs
    from .chat import reply

    secret = os.getenv("SLACK_SIGNING_SECRET", "")
    stamp = request.headers.get("x-slack-request-timestamp", "")
    body = await request.body()
    if (
        not secret
        or not stamp.isdigit()
        or len(stamp) > 12
        or abs(int(stamp) - time.time()) > 300
    ):
        reject()
    signature = (
        "v0="
        + hmac.digest(
            secret.encode(), b"v0:" + stamp.encode() + b":" + body, "sha256"
        ).hex()
    )
    if not secrets.compare_digest(
        signature.encode(), request.headers.get("x-slack-signature", "").encode()
    ):
        reject()
    args = parse_qs(body.decode("utf-8", "replace"))
    team = args.get("team_id", [""])[0]
    user = args.get("user_id", [""])[0]
    if (
        not team
        or not user
        or team != os.getenv("SLACK_TEAM_ID")
        or user not in os.getenv("SLACK_USER_IDS", "").split(",")
    ):
        reject()
    query = args.get("text", [""])[0].strip()
    from starlette.concurrency import run_in_threadpool

    return {
        "response_type": "ephemeral",
        "text": await run_in_threadpool(reply, db, query),
    }


@router.post("/hooks/teams/commands")
async def teams(request: Request, db=Depends(get_db)):
    """Teams outgoing webhook scoped to one tenant, team and channel."""
    import base64
    import re
    from .chat import reply
    from .signals import stamp
    from starlette.concurrency import run_in_threadpool

    body = await request.body()
    try:
        key = base64.b64decode(os.getenv("TEAMS_SIGNING_KEY", ""), validate=True)
        signature = base64.b64encode(hmac.digest(key, body, "sha256"))
        supplied = request.headers.get("authorization", "").split()
        if (
            len(key) < 16
            or len(supplied) != 2
            or supplied[0].lower() != "hmac"
            or not secrets.compare_digest(signature, supplied[1].encode())
        ):
            reject()
        msg = json.loads(body)
        data = msg["channelData"]
        ids = {
            "TEAMS_TENANT_ID": data["tenant"]["id"],
            "TEAMS_TEAM_ID": data["team"]["id"],
            "TEAMS_CHANNEL_ID": data["channel"]["id"],
        }
        user = msg["from"]["aadObjectId"]
        if (
            any(not v or v != os.getenv(k) for k, v in ids.items())
            or not user
            or user not in os.getenv("TEAMS_USER_IDS", "").split(",")
            or msg["type"] != "message"
            or not msg["timestamp"]
            or not abs(stamp(msg["timestamp"]) - time.time()) <= 300
        ):
            reject()
        query = re.sub(r"^\s*<at>[^<]*</at>\s*", "", msg["text"], flags=re.I).strip()
    except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
        reject()
    return {
        "type": "message",
        "textFormat": "plain",
        "text": await run_in_threadpool(reply, db, query),
    }
