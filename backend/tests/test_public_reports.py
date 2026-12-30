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


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Request timed out due to a database write stall", "database"),
        ("TimeoutError. Root cause: NodeNotReady", "host"),
        ("Error rates rose after a configuration change", "config"),
        ("HTTP 503 caused by upstream provider outage", "provider"),
        ("HTTP 504 errors during a traffic spike", "saturation"),
        ("Pool full caused downstream requests to time out", "pool"),
        ("SQLSTATE 53300", "pool"),
        ("Connection refused. Caused by: ENETUNREACH", "network"),
        ("No DNS failure, but the connection pool is full", "pool"),
        ("DNS failure ruled out. Bad rollout caused errors", "release"),
        ("No space left on device", "disk"),
    ],
)
def test_explicit_causes_and_domain_signals(text, expected):
    assert rank(text)[0] == expected


@pytest.mark.parametrize(
    "text",
    [
        "Operations are degraded. Investigating.",
        "No upstream provider failure detected",
        "No evidence of a network disruption.",
        "We performed a routing change successfully",
        "A traffic spike hit our demo with no problems.",
        "The network failure was ruled out.",
    ],
)
def test_avoid_unsupported_causes(text):
    assert rank(text) == []


@pytest.mark.parametrize(
    "text, code",
    [
        ("Notification job blocked by an expensive SQL query", "query"),
        ("Revert of the latest deployment is underway", "release"),
        ("Clients exhausted the connection pool", "pool"),
        ("Worker consumed almost all the available memory", "memory"),
        ("Traffic saturated our shared network link", "network"),
        ("We are adding alerts for storage throttling.", None),
        ("We will review recent memory leaks.", None),
    ],
)
def test_narrative_evidence(text, code):
    assert rank(text) == ([code] if code else [])
