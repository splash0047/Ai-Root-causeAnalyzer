"""Bounded team workspaces. Resolve an opaque key before choosing a schema."""

from hashlib import sha256
import json
import re
import secrets

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.schema import CreateSchema
from app.database import Base, SessionLocal, engine, get_db
from .models import Setting
from .engine import lock

router = APIRouter()
SLOTS = ("alpha", "beta", "gamma")


def fingerprint(key):
    return sha256(key.encode()).hexdigest()


def registry(db):
    if engine.dialect.name != "postgresql":
        return []
    result = []
    for slot in SLOTS:
        row = db.get(Setting, "workspace-" + slot)
        result.append(
            dict(
                slot=slot,
                enabled=bool(row and json.loads(row.value)),
                created=bool(row),
            )
        )
    return result


@router.post("/ops/workspaces/{slot}/{action}")
def manage(slot: str, action: str, response: Response, db=Depends(get_db)):
    if (
        slot not in SLOTS
        or action not in {"enable", "rotate", "disable"}
        or engine.dialect.name != "postgresql"
    ):
        raise HTTPException(404, "Unsupported workspace")
    with lock:
        name = "workspace-" + slot
        row = db.get(Setting, name)
        if bool(row and json.loads(row.value)) != (action != "enable"):
            raise HTTPException(409, "Refresh the workspace list.")
        if row is None:
            schema = "team_" + slot
            connection = db.connection()
            connection.execute(CreateSchema(schema))
            # Run DDL via an explicitly scoped connection, then restore its options.
            connection.execution_options(schema_translate_map={None: schema})
            try:
                Base.metadata.create_all(
                    connection,
                    tables=[
                        t
                        for t in Base.metadata.sorted_tables
                        if t.name.startswith("ops_")
                    ],
                )
            finally:
                connection.execution_options(schema_translate_map=None)
        keys = (
            {}
            if action == "disable"
            else {
                kind: f"{kind}_{slot}_" + secrets.token_urlsafe(32)
                for kind in ("rct", "rci")
            }
        )
        db.merge(
            Setting(
                name=name,
                value=json.dumps({k: fingerprint(v) for k, v in keys.items()}),
            )
        )
        db.commit()
        response.headers["Cache-Control"] = "no-store"
        return keys


def resolve(token, path, method):
    if engine.dialect.name != "postgresql":
        return
    match = re.fullmatch(r"(rct|rci)_(alpha|beta|gamma)_[A-Za-z0-9_-]{43}", token)
    if not match:
        return
    kind, slot = match.groups()
    # Sender keys can only deliver events. Responders cannot administer the deployment.
    if kind == "rci":
        if method != "POST" or path != "/hooks/events":
            return
    elif not (
        (method == "GET" and path in ("/ops/overview", "/ops/feed"))
        or (
            method in ("GET", "POST")
            and re.fullmatch("/ops/incidents/[a-f0-9]{32}", path)
        )
        or (method == "POST" and path == "/ops/verify")
    ):
        return
    with SessionLocal() as db:
        row = db.get(Setting, "workspace-" + slot)
        if row and secrets.compare_digest(
            json.loads(row.value).get(kind, ""), fingerprint(token)
        ):
            return slot
