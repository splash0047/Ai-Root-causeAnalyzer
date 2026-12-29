"""Invite-only, per-installation accounts and portable incident archives."""

import json
import re
import secrets
import time
from typing import Literal

from cryptography.fernet import InvalidToken
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.database import SessionLocal, get_db
from .engine import lock
from .github import app_config, gh, vault, user_identity, SITE
from .models import Event, Incident, Setting, Task
from .signals import digest

router = APIRouter()


def authorize(token, path, method):
    if not token.startswith("rca_"):
        return
    with SessionLocal() as db:
        session = db.get(Setting, "session-" + digest(token))
        if not session or session.updated < time.time() - 8 * 3600:
            return
        grant = db.get(Setting, session.value)
        if not grant:
            return
        actor = json.loads(grant.value)
        read = method == "GET" and (
            path in ("/ops/overview", "/ops/feed")
            or re.fullmatch(r"/ops/incidents/[a-f0-9]{32}", path)
        )
        write = method == "POST" and (
            path in ("/ops/logout", "/ops/verify")
            or (
                actor["role"] == "responder"
                and re.fullmatch(r"/ops/incidents/[a-f0-9]{32}", path)
            )
        )
        if read or write:
            return actor


class Grant(BaseModel):
    login: str = Field(pattern=r"^[A-Za-z0-9-]{1,39}$")
    role: Literal["viewer", "responder"]


@router.post("/ops/members")
def grant(body: Grant, db=Depends(get_db)):
    user = gh("/users/" + body.login)
    uid = str(int(user["id"]))
    db.merge(
        Setting(
            name="member-" + uid,
            value=json.dumps(dict(login=user["login"], id=uid, role=body.role)),
        )
    )
    db.commit()
    return {"saved": True}


@router.post("/ops/members/{uid}/remove")
def remove(uid: int, db=Depends(get_db)):
    name = f"member-{uid}"
    db.query(Setting).filter(
        Setting.name.like("session-%"), Setting.value == name
    ).delete(synchronize_session=False)
    db.query(Setting).filter_by(name=name).delete()
    db.commit()
    return {"removed": True}


@router.post("/auth/github/start")
def begin(db=Depends(get_db)):
    conf = app_config(db)
    if not conf.get("client_id"):
        raise HTTPException(
            409, "The owner needs to register a GitHub App in Integrations first."
        )
    state = secrets.token_urlsafe(32)
    # A short-lived, encrypted challenge remains with the initiating browser.
    return dict(
        state=state,
        challenge=vault().encrypt(("login:" + state).encode()).decode(),
        client=conf["client_id"],
        redirect=SITE,
    )


class Login(BaseModel):
    state: str = Field(pattern=r"^[a-zA-Z0-9_-]{32,60}$")
    code: str = Field(pattern=r"^[a-zA-Z0-9_-]{4,256}$")
    challenge: str = Field(max_length=400)


@router.post("/auth/github/finish")
def finish(body: Login, db=Depends(get_db)):
    try:
        if (
            vault().decrypt(body.challenge.encode(), ttl=600)
            != ("login:" + body.state).encode()
        ):
            raise InvalidToken
    except InvalidToken:
        raise HTTPException(400, "Login expired. Try signing in again.") from None
    user, _ = user_identity(app_config(db), body.code)
    name = "member-" + str(int(user["id"]))
    if not db.get(Setting, name):
        raise HTTPException(403, "Ask the workspace owner for a GitHub invitation.")
    db.query(Setting).filter(
        Setting.name.like("session-%"), Setting.updated < time.time() - 8 * 3600
    ).delete(synchronize_session=False)
    token = "rca_" + secrets.token_urlsafe(36)
    db.add(Setting(name="session-" + digest(token), value=name))
    db.commit()
    return {"token": token}


from fastapi import Request


@router.post("/ops/logout")
def logout(request: Request, db=Depends(get_db)):
    token = request.headers["authorization"].removeprefix("Bearer ")
    db.query(Setting).filter_by(name="session-" + digest(token)).delete()
    db.commit()
    return {"signed_out": True}


def snapshot(db, model):
    rows = db.query(model).limit(12001).all()
    if len(rows) > 12000:
        raise HTTPException(413, "Use a database backup for this workspace.")
    return [
        {col.name: getattr(row, col.name) for col in model.__table__.columns}
        for row in rows
    ]


@router.post("/ops/archive")
def archive(db=Depends(get_db)):
    with lock:
        data = dict(
            format="rootcause-1",
            incidents=snapshot(db, Incident),
            events=snapshot(db, Event),
            watermarks={
                r.name: r.updated
                for r in db.query(Setting).filter(Setting.name.like("closed-%"))
            },
        )
    token = vault().encrypt(json.dumps(data).encode()).decode()
    if len(token) > 2000000:
        raise HTTPException(413, "Use a database backup for archives above 2 MB.")
    return {"archive": token}


class Archive(BaseModel):
    archive: str = Field(max_length=2000000)


@router.post("/ops/restore")
def restore(body: Archive, db=Depends(get_db)):
    try:
        data = json.loads(vault().decrypt(body.archive.encode()))
        if not isinstance(data, dict) or data.get("format") != "rootcause-1":
            raise InvalidToken
    except (ValueError, InvalidToken):
        raise HTTPException(
            400, "Archive invalid or belongs to a different workspace key."
        ) from None
    with lock:
        if any(db.query(model).first() for model in [Incident, Event, Task]):
            raise HTTPException(
                409, "Restore requires an empty workspace with no queued deliveries."
            )
        for model, field in [(Incident, "incidents"), (Event, "events")]:
            db.add_all(model(**row) for row in data[field])
        for key, stamp in data["watermarks"].items():
            db.merge(Setting(name=key, updated=stamp, value="restored"))
        db.commit()
    return {"restored": len(data["incidents"])}
