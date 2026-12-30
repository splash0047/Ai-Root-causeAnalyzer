"""One transactional timeline per service and failure fingerprint."""

import time
import uuid
import os
import threading
import json
from .dependencies import dependency
from .models import Incident, Event, Task, Setting
from .signals import CODES, digest, envelope

CAUSE_OPTIONS = {
    code: title for code, (title, _) in CODES.items()
    if code not in {"unknown", "upstream"}
}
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


def revision(row):
    return digest(
        json.dumps(
            [
                row.id,
                row.owner,
                row.state,
                row.resolution,
                row.closed,
                row.verified,
                row.data.get("edit_id"),
            ]
        )
    )


def record(db, source, rows, delivery, *, commit=True):
    ids = []
    accepted = 0
    with lock:
        try:
            # Coordinate writers to a shared PostgreSQL database, including other processes.
            if db.get_bind().dialect.name == "postgresql":
                from sqlalchemy import text
                db.execute(text("SELECT pg_advisory_xact_lock(7281031)"))
            keys = [digest(f"{source}:{delivery}:{i}") for i in range(len(rows))]
            known = set()
            for offset in range(0, len(keys), 500):
                known.update(
                    uid
                    for (uid,) in db.query(Event.uid).filter(
                        Event.uid.in_(keys[offset : offset + 500])
                    )
                )
            latest = {}
            for uid, row in zip(keys, rows):
                if uid in known:
                    continue
                e = envelope(row)
                service = e["service"]
                identity = e["key"] or (
                    e["codes"][0] if e["codes"] else e["component"] or source
                )
                fingerprint = digest(json.dumps([service, e["environment"], identity]))
                # Save watermarks even if an earlier failure has yet to arrive.
                marker = "closed-" + fingerprint
                if e["kind"] == "recovery" and e["key"]:
                    prior = db.get(Setting, marker)
                    if not prior or prior.updated < e["at"]:
                        db.merge(Setting(name=marker, updated=e["at"], value=uid))
                if fingerprint not in latest:
                    latest[fingerprint] = (
                        db.query(Incident)
                        .filter_by(fingerprint=fingerprint)
                        .order_by(Incident.last.desc())
                        .first()
                    )
                previous = latest[fingerprint]
                incident = None
                if e["kind"] == "sample":
                    if source != "metrics":
                        raise ValueError("Unexpected sample")
                    if (
                        previous
                        and not previous.closed
                        and e["at"]
                        > max(previous.last, previous.data.get("sample_at", 0))
                    ):
                        streak = (
                            previous.data.get("healthy_count", 0) + 1
                            if e["healthy"]
                            else 0
                        )
                        previous.data = {
                            **previous.data,
                            "healthy_count": streak,
                            "sample_at": e["at"],
                        }
                        if streak >= 3:
                            e["kind"] = "recovery"
                if e["kind"] == "error":
                    watermark = db.get(Setting, marker) if e["key"] else None
                    if (
                        watermark
                        and e["at"] <= watermark.updated
                        and (not previous or previous.opened > e["at"])
                    ):
                        # This observation belongs to an already recovered interval.
                        db.add(
                            Event(
                                uid=uid,
                                source=source,
                                service=service,
                                trace=e["trace"],
                                at=e["at"],
                                data=e,
                            )
                        )
                        db.flush()
                        accepted += 1
                        continue
                    if previous and previous.closed and previous.closed >= e["at"]:
                        incident = previous
                    elif previous and not previous.closed:
                        incident = previous
                        incident.last = max(incident.last, e["at"])
                        incident.opened = min(incident.opened, e["at"])
                        incident.count += 1
                        if e["codes"] and not incident.data["codes"]:
                            incident.data = {**incident.data, "codes": e["codes"]}
                        if e["metric"] and e["at"] >= incident.data.get("sample_at", 0):
                            incident.data = {
                                **incident.data,
                                "healthy_count": 0,
                                "sample_at": e["at"],
                            }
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
                            # Preserve the first received prediction, even an abstention.
                            data={**e, "initial_codes": list(e["codes"])},
                        )
                        latest[fingerprint] = incident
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
                    incident.data = {**incident.data, "auto_recovery": True}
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
            if commit and accepted:
                db.commit()
        except Exception:
            db.rollback()
            raise
    return {
        "accepted": accepted,
        "duplicates": len(rows) - accepted,
        "incidents": list(dict.fromkeys(ids)),
    }


def first_alert_scores(rows):
    """Prospective signature score. Never re-run the latest rules on past alerts."""
    eligible = [
        r for r in rows
        if r.data.get("environment") == "production"
        and "initial_codes" in r.data and r.closed and r.state == "resolved"
    ]
    labeled = [
        (r.data["initial_codes"], r.data["confirmed_cause"]) for r in eligible
        if r.verified and r.data.get("confirmed_cause") in CAUSE_OPTIONS
        and not r.data.get("auto_recovery")
    ]
    return {
        "eligible": len(eligible),
        "reviewed": len(labeled),
        "correct": sum(label in codes[:1] for codes, label in labeled),
        "top3": sum(label in codes[:3] for codes, label in labeled),
        "abstained": sum(not codes for codes, _ in labeled),
    }


def brief(row):
    data = row.data
    code = next(iter(data["codes"]), "unknown")
    return dict(
        id=row.id,
        revision=revision(row),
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
        confirmed_cause=data.get("confirmed_cause", "") if row.verified else "",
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
    anchors = {}
    for evt in observed:
        if evt.trace and evt.data["kind"] == "error":
            anchors.setdefault(evt.trace, evt.at)
    if anchors:
        trace = [
            e
            for e in db.query(Event)
            .filter(
                Event.trace.in_(anchors),
                Event.at.between(
                    min(anchors.values()) - 300, max(anchors.values()) + 300
                ),
            )
            .order_by(Event.at.desc())
            .limit(500)
            if related(e) and abs(anchors[e.trace] - e.at) <= 300
        ]
    upstream, anchor, path = dependency(observed, trace)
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
            f"{upstream.service} signaled an error {round(anchor.at - upstream.at, 2)} s earlier. "
            + (
                "Call path: " + " → ".join(e.service for e in path)
                if path
                else "Timing only. No verified span path."
            ),
            "Linked spans" if path else "Same trace",
        )
        hypotheses[-1].update(
            event_id=upstream.uid, anchor_id=anchor.uid, path=[e.uid for e in path]
        )
    observed_errors = [e for e in observed if e.data["kind"] == "error"]
    signals = {}
    for e in observed_errors:
        for c in e.data["codes"]:
            signals[c] = signals.get(c, 0) + 1
    for code, count in sorted(signals.items(), key=lambda x: -x[1])[:3]:
        add(
            code,
            f"Observed in {count} of the latest {len(observed_errors)} related failures.",
            "Repeated symptom" if count > 1 else "Single symptom",
        )
    if upstream and not path and signals:
        hypotheses.append(hypotheses.pop(0))
    if deployment and "release" not in {h["code"] for h in hypotheses}:
        add(
            "release",
            f"Release {deployment.data['release'] or 'unknown'} preceded the first failure by {int(start - deployment.at)} s. Verify against the previous release.",
            "Time correlation",
        )
    # An explicit recurring alert key is essential. Two generic "unknown"
    # incidents or a pair of automatic recoveries cannot establish a precedent.
    if not hypotheses and data.get("key") and observed_errors:
        precedents = [
            h for h in history
            if h.closed >= start - 90 * 86400 and h.data.get("key") == data["key"]
            and h.data.get("environment") == data["environment"]
            and h.data.get("confirmed_cause") in CAUSE_OPTIONS
            and not h.data.get("auto_recovery")
            and 0 < h.data.get("confirmed_at", 0) < start
        ]
        labels = {h.data["confirmed_cause"] for h in precedents}
        if len(precedents) >= 2 and len(labels) == 1:
            add(
                labels.pop(),
                f"Operators confirmed this cause in {len(precedents)} recent incidents with "
                "the same alert key. Check whether it applies again. The current cause is unverified.",
                "Historical lead",
            )
            hypotheses[-1]["history_ids"] = [h.id for h in precedents]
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
        "trace_basis": "linked" if path else "timing" if upstream else "unlinked",
        "history": [brief(h) for h in history],
        "timeline": [
            dict(
                id=e.uid,
                trace=e.trace,
                span=e.data.get("span"),
                parent=e.data.get("parent"),
                change=e.data.get("change"),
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
        "trace": upstream.trace if upstream else data["trace"],
        "release": data["release"],
    }
