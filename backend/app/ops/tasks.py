"""Bounded single-workspace worker. Delivery is opt-in and at least once."""

import asyncio
import os
import time
import smtplib
from email.message import EmailMessage
import httpx
from app.database import SessionLocal
from .engine import record, brief
from .models import Task, Incident
from .github import SITE, job_evidence


def notify(incident, data):
    channel = data["channel"]
    title = f"Rootcause · {data['state']} · {incident.severity} · {incident.service}"
    text = f"{title}\n{brief(incident)['title']}\n{SITE}#incidents/{incident.id}"
    if channel == "email":
        message = EmailMessage()
        message["Subject"] = title
        message["From"] = os.environ["SMTP_FROM"]
        message["To"] = os.environ["RCA_NOTIFY_EMAIL"]
        message.set_content(text)
        with smtplib.SMTP_SSL(
            os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "465")), timeout=10
        ) as server:
            if os.getenv("SMTP_USER"):
                server.login(os.environ["SMTP_USER"], os.environ["SMTP_PASSWORD"])
            server.send_message(message)
        return
    auth = None
    headers = {}
    if channel == "github":
        url = "https://api.github.com/repos/" + os.environ["RCA_ISSUE_REPO"] + "/issues"
        headers = {"Authorization": "Bearer " + os.environ["RCA_ISSUE_TOKEN"]}
        payload = {"title": title, "body": text}
    elif channel == "jira":
        url = os.environ["JIRA_BASE_URL"].rstrip("/") + "/rest/api/2/issue"
        auth = (os.environ["JIRA_USER"], os.environ["JIRA_TOKEN"])
        payload = {
            "fields": {
                "project": {"key": os.environ["JIRA_PROJECT"]},
                "issuetype": {"name": "Task"},
                "summary": title,
                "description": text,
            }
        }
    else:
        url = os.environ[channel.upper() + "_WEBHOOK_URL"]
        payload = (
            {"content": text, "allowed_mentions": {"parse": []}}
            if channel == "discord"
            else {"text": text}
        )
    if not url.startswith("https://"):
        raise ValueError("HTTPS required")
    httpx.post(
        url,
        json=payload,
        headers=headers,
        auth=auth,
        timeout=12,
        follow_redirects=False,
    ).raise_for_status()


def drain_one():
    with SessionLocal() as db:
        now = time.time()
        task = (
            db.query(Task)
            .filter(Task.due <= now, Task.attempts < 4)
            .order_by(Task.due)
            .first()
        )
        if not task:
            return False
        claimed = (
            db.query(Task)
            .filter(Task.id == task.id, Task.due <= now)
            .update(
                {Task.due: now + 180, Task.attempts: Task.attempts + 1},
                synchronize_session=False,
            )
        )
        db.commit()
        if not claimed:
            return False
        try:
            if task.kind == "github":
                data = task.data
                try:
                    text, step = job_evidence(db, data)
                except Exception:
                    if task.attempts < 4:
                        raise
                    text, step = "", None
                record(
                    db,
                    "github",
                    [
                        dict(
                            service=data["repo"],
                            job=data["job"],
                            run=data.get("run"),
                            release=data["sha"],
                            step=step,
                            message=text,
                            at=data.get("at"),
                        )
                    ],
                    task.id,
                )
            elif task.kind == "notify":
                row = db.get(Incident, task.data["incident"])
                if row:
                    notify(row, task.data)
            db.delete(task)
            db.commit()
        except Exception:
            db.rollback()
            task.due = time.time() + 15 * 2**task.attempts
            db.commit()
        return True


async def worker():
    while True:
        try:
            worked = await asyncio.to_thread(drain_one)
        except Exception:
            worked = False
        await asyncio.sleep(0.2 if worked else 5)
