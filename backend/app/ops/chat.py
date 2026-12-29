"""Read-only incident queries. Never include raw messages, runbooks or resolution notes."""

import re
from .models import Incident
from .engine import brief, evidence
from .github import SITE


def reply(db, query):
    terms = query.lower().split()
    if not terms or terms in (["open"], ["list"], ["what", "is", "open?"]):
        rows = (
            db.query(Incident)
            .filter(Incident.closed.is_(None))
            .order_by(Incident.last.desc())
            .limit(5)
        )
        return (
            "\n".join(f"{r.service} · {brief(r)['title']} · {r.id}" for r in rows)
            or "No open incidents."
        )
    ident = next((word for word in terms if re.fullmatch("[0-9a-f]{32}", word)), None)
    target = db.get(Incident, ident) if ident else None
    if not target:
        return (
            "Try open, why <incident ID>, timeline <incident ID> or next <incident ID>."
        )
    report = evidence(db, target)
    lead = report["hypotheses"][0]
    if "timeline" in terms:
        from datetime import datetime, timezone

        body = "\n".join(
            datetime.fromtimestamp(e["at"], timezone.utc).strftime("%H:%M:%S UTC")
            + f" · {e['service']} · {e['signal'] or e['kind']}"
            for e in report["timeline"][-5:]
        )
    elif "next" in terms or "check" in terms:
        body = lead["check"]
    else:
        body = (
            f"{lead['title']} · {lead['strength']}\n{lead['reason']}\n{lead['check']}"
        )
    return f"{target.service} · {target.state}\n{body[:1000]}\n{SITE}#incidents/{target.id}"
