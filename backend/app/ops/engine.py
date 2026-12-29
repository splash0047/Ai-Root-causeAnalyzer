"""One transactional timeline per service and failure fingerprint."""

import time
import uuid
import os
import threading
import json
from .models import Incident, Event, Task, Setting
from .signals import CODES, digest, envelope

lock = threading.RLock()
CHANNELS = ("slack", "teams", "discord", "email", "jira", "github")


def channels():
    required = {
        "slack": ["SLACK_WEBHOOK_URL"],
        "teams": ["TEAMS_WEBHOOK_URL"],
        "discord": ["DISCORD_WEBHOOK_URL"],
        "email": ["SMTP_HOST", "SMTP_FROM", "RCA_NOTIFY_EMAIL"],
        "jira": ["JIRA_BASE_URL", "JIRA_USER", "JIRA_TOKEN", "JIRA_PROJECT"],
        "github": ["RCA_ISSUE_REPO", "RCA_ISSUE_TOKEN"],
    }
    return [name for name, keys in required.items() if all(os.getenv(k) for k in keys)]


def queue_notice(db, incident, state):
    if incident.data.get("environment") == "verification":
        return
    policy = db.get(Setting, "notifications")
    if not policy:
        return
    config = json.loads(policy.value)
    if config["critical_only"] and incident.severity != "critical":
        return
    for channel in config["channels"]:
        if channel not in channels():
            continue
        # Coalesce repeat notifications across short reopenings, independent of retries.
        key = f"{channel}:{state}:{incident.fingerprint}"
        prior = db.get(Setting, key)
        if prior and prior.updated > time.time() - config["cooldown"] * 60:
            continue
        db.merge(Setting(name=key, value="sent", updated=time.time()))
        db.add(
            Task(
                id=uuid.uuid4().hex,
                kind="notify",
                data={"channel": channel, "incident": incident.id, "state": state},
            )
        )


def record(db, source, rows, delivery, *, commit=True):
    ids = []
    accepted = 0
    with lock:
        try:
            for i, row in enumerate(rows):
                uid = digest(f"{source}:{delivery}:{i}")
                if db.get(Event, uid):
                    continue
                e = envelope(row)
                service = e["service"]
                identity = e["key"] or (
                    e["codes"][0] if e["codes"] else e["component"] or source
                )
                fingerprint = digest(json.dumps([service, e["environment"], identity]))
                previous = (
                    db.query(Incident)
                    .filter_by(fingerprint=fingerprint)
                    .order_by(Incident.last.desc())
                    .first()
                )
                incident = None
                if e["kind"] == "error":
                    if previous and previous.closed and previous.closed >= e["at"]:
                        incident = previous
                    elif previous and not previous.closed:
                        incident = previous
                        incident.last = max(incident.last, e["at"])
                        incident.opened = min(incident.opened, e["at"])
                        incident.count += 1
                        if (
                            e["severity"] == "critical"
                            and incident.severity != "critical"
                        ):
                            incident.severity = "critical"
                            queue_notice(db, incident, "escalated")
                    else:
                        incident = Incident(
                            id=uuid.uuid4().hex,
                            service=service,
                            fingerprint=fingerprint,
                            severity=e["severity"],
                            opened=e["at"],
                            last=e["at"],
                            data=e,
                        )
                        db.add(incident)
                        queue_notice(db, incident, "opened")
                elif (
                    e["kind"] == "recovery"
                    and e["key"]
                    and previous
                    and not previous.closed
                    and e["at"] >= previous.last
                ):
                    incident = previous
                    incident.closed = e["at"]
                    incident.state = "resolved"
                    incident.verified = 1
                    incident.resolution = ""
                    queue_notice(db, incident, "resolved")
                db.add(
                    Event(
                        uid=uid,
                        source=source,
                        service=service,
                        trace=e["trace"],
                        at=e["at"],
                        incident=incident.id if incident else None,
                        data=e,
                    )
                )
                if incident:
                    ids.append(incident.id)
                db.flush()
                accepted += 1
            if commit:
                db.commit()
        except Exception:
            db.rollback()
            raise
    return {
        "accepted": accepted,
        "duplicates": len(rows) - accepted,
        "incidents": list(dict.fromkeys(ids)),
    }


def brief(row):
    data = row.data
    code = next(iter(data["codes"]), "unknown")
    return dict(
        id=row.id,
        service=row.service,
        environment=data["environment"],
        title=CODES[code][0],
        severity=row.severity,
        state=row.state,
        opened=row.opened,
        last=row.last,
        closed=row.closed,
        count=row.count,
        owner=row.owner,
        verified=bool(row.verified),
        resolution=row.resolution,
    )


def evidence(db, incident):
    data = incident.data
    start = incident.opened

    def related(row):
        return row.data["environment"] == data["environment"]

    observed = (
        db.query(Event)
        .filter_by(incident=incident.id)
        .order_by(Event.at.desc())
        .limit(100)
        .all()
    )
    deploys = (
        db.query(Event)
        .filter(
            Event.service == incident.service, Event.at.between(start - 3600, start)
        )
        .order_by(Event.at.desc())
        .limit(200)
        .all()
    )
    deployment = next(
        (e for e in deploys if related(e) and e.data["kind"] == "deploy"), None
    )
    trace = []
    if data["trace"]:
        trace = [
            e
            for e in db.query(Event)
            .filter(
                Event.trace == data["trace"], Event.at.between(start - 300, start + 300)
            )
            .order_by(Event.at)
            .limit(100)
            if related(e)
        ]
    upstream = next(
        (
            e
            for e in trace
            if e.at < start
            and e.service != incident.service
            and e.data["kind"] == "error"
        ),
        None,
    )
    history = (
        db.query(Incident)
        .filter(
            Incident.fingerprint == incident.fingerprint,
            Incident.closed < start,
            Incident.verified == 1,
            Incident.resolution != "",
        )
        .order_by(Incident.closed.desc())
        .limit(3)
        .all()
    )
    hypotheses = []

    def add(code, reason, strength):
        title, advice = CODES[code]
        hypotheses.append(
            dict(code=code, title=title, reason=reason, strength=strength, check=advice)
        )

    if upstream:
        add(
            "upstream",
            f"{upstream.service} signaled an error {round(start - upstream.at, 2)} s earlier on this trace.",
            "Same trace",
        )
    signals = {}
    for e in observed:
        for c in e.data["codes"]:
            signals[c] = signals.get(c, 0) + 1
    for code, count in sorted(signals.items(), key=lambda x: -x[1])[:3]:
        add(
            code,
            f"Observed in {count} of the latest {len(observed)} related events.",
            "Repeated symptom" if count > 1 else "Single symptom",
        )
    if deployment:
        add(
            "release",
            f"Release {deployment.data['release'] or 'unknown'} preceded the first failure by {int(start - deployment.at)} s. Verify against the previous release.",
            "Time correlation",
        )
    if not hypotheses:
        add(
            "unknown",
            "No recognized signature or supporting event.",
            "Limited evidence",
        )
    timeline = {
        e.uid: e for e in observed + trace + ([deployment] if deployment else [])
    }
    return {
        **brief(incident),
        "hypotheses": hypotheses,
        "history": [brief(h) for h in history],
        "timeline": [
            dict(
                at=e.at,
                service=e.service,
                source=e.source,
                kind=e.data["kind"],
                release=e.data["release"],
                component=e.data["component"],
                step=e.data["step"],
                job=e.data["job"],
                run=e.data.get("run", ""),
                metric=e.data["metric"],
                value=e.data["value"],
                signal=CODES[e.data["codes"][0]][0] if e.data["codes"] else "",
            )
            for e in sorted(timeline.values(), key=lambda e: e.at)
        ],
        "trace": data["trace"],
        "release": data["release"],
    }
