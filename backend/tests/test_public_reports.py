import pytest
from scripts.evaluate_public import evaluate, fingerprint, inputs
from app.ops.signals import rank


def test_separate_alerts_from_resolution():
    item = dict(
        id="example",
        incident_updates=[
            dict(
                status="resolved",
                body="Upstream provider outage",
                created_at="2026-11-01T12:00:00Z",
            ),
            dict(
                status="investigating",
                body="Service errors",
                created_at="2026-11-01T11:00:00Z",
            ),
        ],
    )
    case = dict(id=item["id"], expected="provider", sha256=fingerprint(inputs(item)))
    scores = evaluate([case], [item])["summary"]
    assert scores["investigation"]["abstained"] == 1
    assert scores["retrospective"]["top1"] == 1
    item["incident_updates"][0]["body"] = "changed"
    with pytest.raises(ValueError):
        evaluate([case], [item])


def test_do_not_invent_investigation():
    assert not inputs(
        dict(
            incident_updates=[dict(status="resolved", body="Outage", created_at="2026")]
        )
    )["investigation"]
    assert rank("We ruled out a network failure.") == []
    assert rank("ENETUNREACH") == ["network"]
    assert rank("Database write stall") == ["database"]
