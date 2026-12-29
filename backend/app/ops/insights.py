"""Bounded, metadata-only workspace views. No raw logs or model requests."""

import json
import math
import time
import secrets
from collections import defaultdict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.database import get_db
from .engine import brief
from .models import Incident, Event, Setting
from .signals import CODES, THRESHOLDS

router = APIRouter()


class Runbook(BaseModel):
    service: str = Field(pattern=r"^[A-Za-z0-9_./:@-]{1,120}$")
    title: str = Field(min_length=3, max_length=100)
    text: str = Field(min_length=5, max_length=1500)


@router.post("/ops/runbooks")
def add_runbook(body: Runbook, db=Depends(get_db)):
    if db.query(Setting).filter(Setting.name.like("book-%")).count() >= 100:
        raise HTTPException(409, "Remove an obsolete runbook before adding another.")
    data = dict(id=secrets.token_hex(12), **body.model_dump())
    db.add(Setting(name="book-" + data["id"], value=json.dumps(data)))
    db.commit()
    return data


@router.post("/ops/runbooks/{ident}/remove")
def remove_book(ident: str, db=Depends(get_db)):
    db.query(Setting).filter_by(name="book-" + ident).delete()
    db.commit()
    return {"removed": True}


def runbooks(db):
    return [
        json.loads(row.value)
        for row in db.query(Setting)
        .filter(Setting.name.like("book-%"))
        .order_by(Setting.updated.desc())
        .limit(100)
    ]


def projections(rows, now):
    grouped = defaultdict(dict)
    for event in rows:
        v = event.data
        if (
            event.at < now - 3600
            or event.at > now
            or v["metric"] not in THRESHOLDS
            or event.source != "metrics"
        ):
            continue
        grouped[(event.service, v["environment"], v["metric"])][event.at] = v["value"]
    for (service, env, metric), values in grouped.items():
        points = sorted(values.items())[-6:]
        if (
            len(points) < 5
            or now - points[-1][0] > 300
            or points[-1][0] - points[0][0] < 60
        ):
            continue
        t, value = points[-1]
        limit = THRESHOLDS[metric]
        if value >= limit or not all(b[1] > a[1] for a, b in zip(points, points[1:])):
            continue
        slope = (value - points[0][1]) / (t - points[0][0])
        eta = (limit - value) / slope
        if eta <= 1800:
            yield dict(
                service=service,
                environment=env,
                metric=metric,
                reading=value,
                limit=limit,
                minutes=math.ceil(eta / 60),
                samples=len(points),
            )


@router.get("/ops/feed")
def feed(db=Depends(get_db)):
    events = db.query(Event).order_by(Event.at.desc()).limit(500).all()
    fixes = (
        db.query(Incident)
        .filter(
            Incident.verified == 1,
            Incident.closed.isnot(None),
            Incident.resolution != "",
        )
        .order_by(Incident.closed.desc())
        .limit(100)
    )
    return dict(
        runbooks=runbooks(db),
        history=[brief(r) for r in fixes],
        trends=list(projections(events, time.time())),
        events=[
            dict(
                id=e.uid,
                source=e.source,
                service=e.service,
                environment=e.data["environment"],
                at=e.at,
                kind=e.data["kind"],
                incident=e.incident,
                trace=e.trace,
                span=e.data.get("span"),
                parent=e.data.get("parent"),
                release=e.data["release"],
                metric=e.data["metric"],
                value=e.data["value"],
                signal=CODES[e.data["codes"][0]][0] if e.data["codes"] else "",
            )
            for e in events
        ],
    )
