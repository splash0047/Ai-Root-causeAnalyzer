"""GitHub App onboarding for the authenticated operator of a single workspace."""

import base64
import json
import os
import secrets
import time
import re
import httpx
import jwt
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from app.config import settings
from app.database import get_db
from .models import Setting

router = APIRouter(prefix="/ops/github")
SITE = os.getenv("RCA_SITE_URL", "https://splash0047.github.io/Ai-Root-causeAnalyzer/")
API = os.getenv("RCA_PUBLIC_URL", "https://splash0047-rca-backend.hf.space")
GITHUB = "https://api.github.com"


def vault():
    key = os.getenv("RCA_VAULT_KEY") or settings.API_KEY
    if len(key) < 32:
        raise HTTPException(
            503,
            "Configure a workspace secret of at least 32 characters before connecting providers.",
        )
    derived = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=b"rootcause/integrations/v1",
    ).derive(key.encode())
    return Fernet(base64.urlsafe_b64encode(derived))


def save(db, name, data):
    blob = vault().encrypt(json.dumps(data).encode()).decode()
    db.merge(Setting(name=name, value=blob, updated=time.time()))
    db.commit()


def load(db, name):
    row = db.get(Setting, name)
    if row is None:
        return {}
    try:
        return json.loads(vault().decrypt(row.value))
    except InvalidToken:
        raise HTTPException(
            503, "Reconnect the provider after workspace secret rotation."
        ) from None


def app_config(db):
    if os.getenv("GITHUB_APP_ID"):
        return {
            "id": os.getenv("GITHUB_APP_ID"),
            "slug": os.getenv("GITHUB_APP_SLUG"),
            "pem": os.getenv("GITHUB_APP_PRIVATE_KEY", "").replace("\\n", "\n"),
            "webhook_secret": os.getenv("GITHUB_WEBHOOK_SECRET"),
            "client_id": os.getenv("GITHUB_CLIENT_ID"),
            "client_secret": os.getenv("GITHUB_CLIENT_SECRET"),
        }
    return load(db, "github")


def gh(path, token=None, body=None):
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    try:
        r = httpx.request(
            "GET" if body is None else "POST",
            GITHUB + path,
            headers=headers,
            json=body,
            timeout=12,
            follow_redirects=False,
        )
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError):
        raise HTTPException(
            502, "GitHub request failed. Check app permissions and installation."
        ) from None


def app_token(config):
    now = int(time.time())
    try:
        return jwt.encode(
            {"iat": now - 60, "exp": now + 480, "iss": str(config["id"])},
            config["pem"],
            algorithm="RS256",
        )
    except (ValueError, KeyError, jwt.PyJWTError):
        raise HTTPException(503, "Check the GitHub App signing key.") from None


def installation_token(config, install, repo_id=None):
    body = {"permissions": {"actions": "read", "contents": "read"}}
    if repo_id:
        body["repository_ids"] = [int(repo_id)]
    return gh(
        f"/app/installations/{int(install)}/access_tokens", app_token(config), body
    )["token"]


@router.get("/status")
def status(db=Depends(get_db)):
    config = app_config(db)
    return {
        "slug": config.get("slug"),
        "configured": bool(config),
        "webhook": API + "/hooks/github",
    }


@router.post("/start")
def start(db=Depends(get_db)):
    config = app_config(db)
    db.query(Setting).filter(
        Setting.name.like("github-state-%"), Setting.updated < time.time() - 600
    ).delete(synchronize_session=False)
    state = secrets.token_urlsafe(32)
    mode = "login" if config else "register"
    save(db, "github-state-" + state, {"mode": mode, "expires": time.time() + 600})
    if config:
        if not config.get("client_id"):
            raise HTTPException(
                503, "Configure the GitHub App client ID and client secret."
            )
        return {
            "mode": mode,
            "state": state,
            "client": config["client_id"],
            "redirect": SITE,
        }
    return {
        "mode": mode,
        "state": state,
        "manifest": {
            "name": "Rootcause-" + secrets.token_hex(5),
            "url": SITE,
            "redirect_url": SITE,
            "callback_urls": [SITE],
            "hook_attributes": {"url": API + "/hooks/github", "active": True},
            "public": False,
            "default_events": ["workflow_job", "deployment_status"],
            "default_permissions": {
                "actions": "read",
                "contents": "read",
                "deployments": "read",
                "metadata": "read",
            },
        },
    }


class Callback(BaseModel):
    state: str = Field(pattern=r"^[A-Za-z0-9_-]{32,60}$")
    code: str = Field(pattern=r"^[a-zA-Z0-9_-]{4,256}$")


@router.post("/finish")
def finish(body: Callback, db=Depends(get_db)):
    key = "github-state-" + body.state
    state = load(db, key)
    if (
        state.get("expires", 0) < time.time()
        or db.query(Setting).filter_by(name=key).delete() != 1
    ):
        raise HTTPException(400, "Sign-in expired. Start again.")
    db.commit()
    if state["mode"] == "register":
        if app_config(db):
            raise HTTPException(409, "An app is already registered.")
        config = gh(f"/app-manifests/{body.code}/conversions", body={})
        save(
            db,
            "github",
            {
                k: config[k]
                for k in (
                    "id",
                    "slug",
                    "pem",
                    "client_id",
                    "client_secret",
                    "webhook_secret",
                )
            },
        )
        return {"slug": config["slug"]}
    config = app_config(db)
    user, token = user_identity(config, body.code)
    repos = []
    for item in gh("/user/installations?per_page=100", token)["installations"]:
        if str(item["app_id"]) != str(config["id"]):
            continue
        selection = gh(
            f"/user/installations/{int(item['id'])}/repositories?per_page=100", token
        )
        repos.extend(r["full_name"] for r in selection["repositories"])
    return {"login": user["login"], "repositories": repos}


def job_evidence(db, data):
    config = app_config(db)
    repo = data["repo"]
    if not re.fullmatch(r"[\w-]+/[\w.-]+", repo):
        raise ValueError("Bad repository")
    token = installation_token(config, data["installation"], data["repo_id"])
    path = f"/repos/{repo}/actions/jobs/{int(data['job'])}"
    job = gh(path, token)
    step = next(
        (
            s
            for s in job.get("steps", [])
            if s.get("conclusion") in ("failure", "timed_out")
        ),
        {},
    )
    # Metadata and raw logs remain transient. Do not forward auth on storage redirects.
    text = ""
    with httpx.Client(timeout=18, follow_redirects=False) as client:
        response = client.get(
            GITHUB + path + "/logs", headers={"Authorization": "Bearer " + token}
        )
        if response.status_code != 302:
            raise ValueError("Log redirect unavailable")
        target = httpx.URL(response.headers["location"])
        if (
            target.scheme != "https"
            or not target.host.endswith(
                (
                    ".blob.core.windows.net",
                    ".actions.githubusercontent.com",
                    ".githubusercontent.com",
                )
            )
            or target.userinfo
        ):
            raise ValueError("Unexpected storage")
        with client.stream("GET", target) as log:
            log.raise_for_status()
            tail = bytearray()
            for chunk in log.iter_bytes(65536):
                tail.extend(chunk)
                if len(tail) > 8 * 1024 * 1024:
                    break
            text = tail.decode("utf-8", "replace")
    if step.get("started_at") and step.get("completed_at"):
        lo, hi = step["started_at"][:19], step["completed_at"][:19]
        text = "\n".join(
            line
            for line in text.splitlines()
            if lo <= line[:19] <= hi or not re.match(r"^\d{4}-\d\d-\d\dT", line)
        )
    return text, step.get("number")


def user_identity(config, code):
    try:
        response = httpx.post(
            "https://github.com/login/oauth/access_token",
            headers={"Accept": "application/json"},
            data={
                "client_id": config["client_id"],
                "client_secret": config["client_secret"],
                "code": code,
                "redirect_uri": SITE,
            },
            timeout=12,
        )
        response.raise_for_status()
        token = response.json()["access_token"]
    except (httpx.HTTPError, KeyError, ValueError):
        raise HTTPException(401, "GitHub sign-in failed.") from None
    user = gh("/user", token)
    return user, token
