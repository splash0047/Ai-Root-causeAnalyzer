import json
import hmac
import time
import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.config import settings
from app.database import SessionLocal
from app.ops.models import Incident, Event, Task, Setting
from app.ops import github, tasks
from app.ops.signals import normalize, envelope


@pytest.fixture
def admin(monkeypatch):
    monkeypatch.setattr(
        settings, "API_KEY", "fixture-only-not-a-secret-long-enough-to-test"
    )
    for name in [
        "GITHUB_APP_ID",
        "SENTRY_CLIENT_SECRET",
        "SLACK_WEBHOOK_URL",
        "RCA_VAULT_KEY",
    ]:
        monkeypatch.delenv(name, raising=False)
    with SessionLocal() as db:
        for model in (Event, Incident, Task, Setting):
            db.query(model).delete()
        db.commit()
    return TestClient(app, headers={"authorization": "Bearer " + settings.API_KEY})


def credential(client, source):
    r = client.post("/ops/integrations/" + source + "/rotate")
    assert r.status_code == 200, r.text
    assert "no-store" in r.headers["cache-control"]
    return {"authorization": "Bearer " + r.json()["token"]}


def test_isolated_tokens_and_replay(admin):
    public = TestClient(app)
    assert public.get("/ops/overview").status_code == 401
    c = credential(admin, "events")
    body = {
        "service": "api",
        "message": "timeout after secret=do-not-save Connection refused",
    }
    assert public.post("/hooks/events", json=body).status_code == 401
    assert public.post("/hooks/docker", json=body, headers=c).status_code == 401
    assert public.get("/ops/overview", headers=c).status_code == 401
    result = public.post("/hooks/events", json=body, headers=c)
    assert result.json()["accepted"] == 1, result.text
    assert public.post("/hooks/events", json=body, headers=c).json()["duplicates"] == 1
    assert (
        public.post(
            "/hooks/events", headers=c, json={"events": [{"service": "other"}, {}]}
        ).status_code
        == 422
    )
    assert admin.get("/ops/overview").json()["open"] == 1
    with SessionLocal() as db:
        assert "do-not-save" not in str(db.query(Event).first().data)
        assert c["authorization"][7:] not in db.get(Setting, "ingest-events").value
    credential(admin, "events")
    assert public.post("/hooks/events", json=body, headers=c).status_code == 401
    assert (
        public.post("/hooks/events", content=b"x" * 2100000, headers=c).status_code
        == 413
    )


def test_timeline_recovery_and_prior_fix(admin):
    headers = credential(admin, "events")
    now = time.time()
    rows = [
        {"service": "cart", "at": now - 30, "kind": "deploy", "release": "v2"},
        {
            "service": "db",
            "trace": "abc",
            "at": now - 3,
            "message": "connection pool exhausted",
        },
        {
            "service": "cart",
            "trace": "abc",
            "at": now - 2,
            "key": "slow",
            "message": "timed out",
        },
        {"service": "cart", "at": now - 1, "key": "slow", "message": "timed out"},
    ]
    result = admin.post("/hooks/events", headers=headers, json={"events": rows}).json()
    path = "/ops/incidents/" + result["incidents"][-1]
    data = admin.get(path).json()
    assert data["count"] == 2
    assert data["hypotheses"][0]["code"] == "timeout"
    assert data["hypotheses"][1]["strength"] == "Same trace"
    assert data["timeline"][0]["release"] == "v2"
    assert (
        admin.post(path, json={"state": "resolved", "verified": True}).status_code
        == 422
    )
    assert (
        admin.post(
            path,
            json={
                "state": "resolved",
                "verified": True,
                "revision": data["revision"],
                "resolution": "Removed leaked connections",
            },
        ).status_code
        == 200
    )
    other = admin.post(
        "/hooks/events",
        headers=headers,
        json={"service": "cart", "key": "slow", "message": "timed out"},
    ).json()
    detail = admin.get("/ops/incidents/" + other["incidents"][0]).json()
    assert detail["history"][0]["resolution"] == "Removed leaked connections"
    admin.post(
        "/hooks/events",
        headers=headers,
        json={"service": "cart", "kind": "recovery", "key": "slow"},
    )
    assert admin.get("/ops/overview").json()["open"] == 1


def test_otlp_sources_and_lower_severity(admin):
    for source, prefix, field, item in [
        (
            "logs",
            "Logs",
            "logRecords",
            {"body": {"stringValue": "ECONNREFUSED"}, "severityNumber": 17},
        ),
        (
            "traces",
            "Spans",
            "spans",
            {"status": {"code": 2, "message": "Permission denied"}, "traceId": "a1"},
        ),
        (
            "metrics",
            "Metrics",
            "metrics",
            {
                "name": "system.cpu.utilization",
                "gauge": {"dataPoints": [{"asDouble": 0.98}]},
            },
        ),
    ]:
        payload = {
            "resource" + prefix: [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "server"}}
                        ]
                    },
                    "scope" + prefix: [{field: [item]}],
                }
            ]
        }
        h = credential(admin, source)
        assert admin.post("/v1/" + source, json=payload, headers=h).json() == {}
        if source == "logs":
            item["severityNumber"] = 9
            assert admin.post("/v1/logs", json=payload, headers=h).json() == {}
    assert admin.get("/ops/overview").json()["open"] == 3


@pytest.mark.parametrize(
    "source,payload,expected",
    [
        (
            "kubernetes",
            {
                "involvedObject": {"name": "api"},
                "type": "Warning",
                "reason": "CrashLoopBackOff",
            },
            "container",
        ),
        (
            "docker",
            {"Action": "oom", "Actor": {"Attributes": {"name": "api"}}},
            "memory",
        ),
        (
            "cloudwatch",
            {
                "detail": {
                    "alarmName": "api",
                    "state": {"value": "ALARM", "reason": "High CPU"},
                }
            },
            "saturation",
        ),
        ("postgresql", {"service": "db", "message": "statement timeout"}, "query"),
        ("mongodb", {"service": "db", "msg": "Slow operation"}, "query"),
        (
            "grafana",
            {
                "alerts": [
                    {
                        "labels": {"alertname": "down", "service": "x"},
                        "annotations": {"summary": "connection refused"},
                    }
                ]
            },
            "connection",
        ),
        (
            "alerts",
            {
                "alerts": [
                    {
                        "labels": {"alertname": "down", "job": "x"},
                        "annotations": {"summary": "slow query"},
                    }
                ]
            },
            "query",
        ),
        (
            "vercel",
            {
                "type": "deployment.ready",
                "payload": {"project": {"name": "x"}, "deployment": {"id": "1"}},
            },
            "deploy",
        ),
        ("netlify", {"name": "test", "state": "ready", "commit_ref": "abc"}, "deploy"),
        ("deploy", {"service": "api", "release": "v2"}, "deploy"),
    ],
)
def test_normalizers(source, payload, expected):
    event = envelope(next(normalize(source, payload)))
    assert expected in [event["kind"], *event["codes"]]


def test_signed_sentry_and_github(admin, monkeypatch):
    secret = "sentry-example-long-secret"
    admin.post("/ops/sentry", json={"secret": secret})
    data = json.dumps(
        {
            "data": {
                "issue": {
                    "id": "42",
                    "project": {"slug": "app"},
                    "title": "TypeError: bad input",
                }
            }
        }
    ).encode()
    assert admin.post("/hooks/sentry", content=data).status_code == 401
    headers = {
        "sentry-hook-signature": hmac.digest(secret.encode(), data, "sha256").hex()
    }
    assert (
        admin.post("/hooks/sentry", headers=headers, content=data).json()["accepted"]
        == 1
    )
    monkeypatch.setenv("GITHUB_APP_ID", "1")
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", secret)
    data = json.dumps(
        {
            "action": "completed",
            "repository": {"full_name": "team/api", "id": 3},
            "installation": {"id": 7},
            "workflow_job": {"id": 13, "conclusion": "failure", "head_sha": "abc123"},
        }
    ).encode()
    headers = {
        "x-github-event": "workflow_job",
        "x-hub-signature-256": "sha256="
        + hmac.digest(secret.encode(), data, "sha256").hex(),
    }
    assert (
        admin.post("/hooks/github", content=data + b" ", headers=headers).status_code
        == 401
    )
    assert admin.post("/hooks/github", content=data, headers=headers).json() == {
        "queued": 1
    }
    monkeypatch.setattr(
        tasks,
        "job_evidence",
        lambda *_: ("Connected successfully\nModuleNotFoundError: package", 4),
    )
    assert tasks.drain_one()
    assert admin.post("/hooks/github", content=data, headers=headers).json() == {
        "duplicates": 1
    }
    assert (
        admin.get("/ops/overview").json()["incidents"][0]["title"]
        == "Dependency unavailable"
    )


def test_app_registration_state_single_use(admin, monkeypatch):
    setup = admin.post("/ops/github/start").json()
    assert setup["manifest"]["default_permissions"]["actions"] == "read"
    monkeypatch.setattr(
        github,
        "gh",
        lambda *args, **kwargs: dict(
            id=123,
            slug="example",
            pem="test",
            webhook_secret="test",
            client_id="id",
            client_secret="test",
        ),
    )
    response = {"state": setup["state"], "code": "one-time"}
    assert admin.post("/ops/github/finish", json=response).json() == {"slug": "example"}
    assert admin.post("/ops/github/finish", json=response).status_code == 400
    assert "pem" not in admin.get("/ops/github/status").text


def test_notifications_are_opt_in_and_coalesced(admin, monkeypatch):
    monkeypatch.setenv("SLACK_WEBHOOK_URL", "https://example.invalid/test")
    auth = credential(admin, "events")
    assert admin.get("/ops/overview").json()["policy"]["channels"] == []
    assert (
        admin.post("/ops/notifications", json={"channels": ["slack"]}).status_code
        == 200
    )
    for at in [1, 2]:
        admin.post(
            "/hooks/events",
            headers=auth,
            json={
                "service": "worker",
                "message": "OOMKilled",
                "severity": "critical",
                "at": at,
            },
        )
    called = []
    monkeypatch.setattr(
        tasks, "notify", lambda incident, options: called.append(options["state"])
    )
    assert tasks.drain_one()
    assert called == ["opened"]
    assert not tasks.drain_one()


def test_verification_is_isolated(admin):
    result = admin.post("/ops/verify", json={}).json()
    assert result["duplicates"] == 3 and len(result["timeline"]) == 3
    assert result["hypotheses"][0]["strength"] == "Linked spans"
    assert admin.get("/ops/overview").json()["incidents"] == []


def test_operations_requires_workspace_key(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "")
    assert TestClient(app).get("/ops/overview").status_code == 503


def test_private_fields_never_enter_explanation(admin, monkeypatch):
    headers = credential(admin, "events")
    event = {
        "service": "private-service",
        "component": "private-file",
        "message": "OOMKilled private-text",
    }
    ident = admin.post("/hooks/events", headers=headers, json=event).json()[
        "incidents"
    ][0]
    path = f"/ops/incidents/{ident}/explain"
    assert admin.post(path).status_code == 503
    monkeypatch.setattr(settings, "OPENAI_API_KEY", "test")
    seen = []
    monkeypatch.setattr(
        "app.ops.routes.explain_categories",
        lambda categories: seen.extend(categories) or "Check memory",
    )
    assert admin.post(path).json() == {"explanation": "Check memory"}
    assert seen == [("Memory exhausted", "Single symptom")]


def test_stale_edit_and_out_of_order_recovery(admin):
    h = credential(admin, "events")
    now = time.time()

    def emit(at, kind):
        return admin.post(
            "/hooks/events",
            headers=h,
            json=dict(service="orders", key="k", kind=kind, at=now + at),
        ).json()

    emit(-10, "recovery")
    emit(-20, "error")
    assert admin.get("/ops/overview").json()["open"] == 0
    path = "/ops/incidents/" + emit(-7, "error")["incidents"][0]
    old = admin.get(path).json()
    changed = admin.post(
        path,
        json=dict(
            revision=old["revision"],
            state="investigating",
            resolution="Reverted deploy",
        ),
    ).json()
    emit(-2, "recovery")
    final = admin.get(path).json()
    assert final["resolution"] == "Reverted deploy" and final["verified"]
    assert any(e["change"] for e in final["timeline"])
    assert (
        admin.post(
            path, json=dict(revision=changed["revision"], state="open")
        ).status_code
        == 409
    )


def test_later_trace_and_cause(admin):
    h = credential(admin, "events")
    now = time.time()
    rows = [
        dict(service="cart", trace="one", at=now - 50, key="slow", message="HTTP 502"),
        dict(service="db", trace="two", at=now - 20, message="too many connections"),
        dict(service="cart", trace="two", at=now - 15, key="slow", message="timed out"),
    ]
    ids = admin.post("/hooks/events", headers=h, json={"events": rows}).json()[
        "incidents"
    ]
    d = admin.get("/ops/incidents/" + ids[0]).json()
    assert d["trace"] == "two" and d["hypotheses"][1]["code"] == "upstream"
    assert d["trace_basis"] == "timing"
    assert d["title"] != "Cause undetermined"


def test_otlp_large_batch_and_sustained_recovery(admin):
    h = credential(admin, "metrics")
    values = [0.96] * 251 + [0.3, 0.2, 0.1]

    def send(start, end):
        points = [
            {"asDouble": values[i], "timeUnixNano": str((1700000000 + i) * 10**9)}
            for i in range(start, end)
        ]
        payload = {
            "resourceMetrics": [
                {
                    "resource": {
                        "attributes": [
                            {"key": "service.name", "value": {"stringValue": "db"}}
                        ]
                    },
                    "scopeMetrics": [
                        {
                            "metrics": [
                                {
                                    "name": "system.cpu.utilization",
                                    "gauge": {"dataPoints": points},
                                }
                            ]
                        }
                    ],
                }
            ]
        }
        assert admin.post("/v1/metrics", headers=h, json=payload).status_code == 200

    send(0, 253)
    incident = admin.get("/ops/overview").json()["incidents"][0]
    assert incident["count"] == 251 and incident["state"] == "open"
    send(253, 254)
    assert admin.get("/ops/overview").json()["open"] == 0


def test_retain_and_retry_failed_fetch(admin, monkeypatch):
    with SessionLocal() as db:
        db.add(
            Task(
                id="job-400",
                kind="github",
                attempts=3,
                data=dict(repo="org/project", job="400", sha="abc"),
            )
        )
        db.commit()

    def fail(*args):
        raise ValueError("simulated outage")

    monkeypatch.setattr(tasks, "job_evidence", fail)
    assert tasks.drain_one()
    assert admin.get("/ops/overview").json()["failed"] == 1
    assert admin.post("/ops/tasks/job-400/retry").status_code == 200
    monkeypatch.setattr(tasks, "job_evidence", lambda *_: ("OOMKilled", 1))
    assert tasks.drain_one()
    assert admin.get("/ops/overview").json()["incidents"][0]["environment"] == "ci"


def test_invited_access_revoke_and_restore(admin, monkeypatch):
    from app.ops import workspace

    credentials = credential(admin, "events")
    event = dict(service="orders", message="OOMKilled", key="mem")
    ident = admin.post("/hooks/events", headers=credentials, json=event).json()[
        "incidents"
    ][0]
    snapshot = admin.post("/ops/archive").json()
    assert ident not in snapshot["archive"]
    assert admin.post("/ops/restore", json=snapshot).status_code == 409
    assert admin.post("/ops/restore", json={"archive": "bad"}).status_code == 400
    with SessionLocal() as db:
        db.query(Incident).delete()
        db.query(Event).delete()
        db.commit()
    assert admin.post("/ops/restore", json=snapshot).json()["restored"] == 1
    member = TestClient(app)
    monkeypatch.setattr(workspace, "app_config", lambda db: {"client_id": "id"})
    user = {"login": "fixture", "id": 123}
    monkeypatch.setattr(workspace, "gh", lambda path: user)
    monkeypatch.setattr(workspace, "user_identity", lambda *args: (user, "ignored"))

    def login():
        result = member.post("/auth/github/start").json()
        return member.post("/auth/github/finish", json={**result, "code": "mockcode"})

    assert login().status_code == 403
    assert (
        admin.post(
            "/ops/members", json=dict(login="fixture", role="viewer")
        ).status_code
        == 200
    )
    member.headers["Authorization"] = "Bearer " + login().json()["token"]
    member.head("/health", headers={"user-agent": "UptimeRobot/2.0"})
    assert admin.get("/ops/overview").json()["uptime_probes"][-1]["method"] == "HEAD"
    view = member.get("/ops/overview").json()
    assert view["actor"]["role"] == "viewer"
    assert view["uptime_probes"] == []
    app.state.uptime_probes.clear()
    path = "/ops/incidents/" + ident
    edit_body = {
        "state": "investigating",
        "revision": member.get(path).json()["revision"],
        "owner": "test",
    }
    for url in (
        path,
        "/ops/archive",
        "/ops/members",
        "/ops/notifications",
        "/ops/integrations/events/rotate",
        "/rca",
    ):
        assert member.post(url, json=edit_body).status_code == 401
    admin.post("/ops/members", json=dict(login="fixture", role="responder"))
    reply = member.post(path, json=edit_body)
    assert reply.status_code == 200, reply.text
    assert reply.json()["owner"] == "test"
    assert admin.post("/ops/members/123/remove").status_code == 200
    assert member.get("/ops/overview").status_code == 401


def test_receiver_history_and_projection(admin):
    h = credential(admin, "metrics")
    assert admin.post("/ops/integrations/metrics/check").status_code == 200
    now = time.time() - 4
    points = [
        dict(asDouble=v, timeUnixNano=str(int((now - i * 30) * 1e9)))
        for i, v in enumerate([0.83, 0.79, 0.75, 0.71, 0.67])
    ]
    body = {
        "resourceMetrics": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "cart"}}
                    ]
                },
                "scopeMetrics": [
                    {
                        "metrics": [
                            {
                                "name": "system.cpu.utilization",
                                "gauge": {"dataPoints": points},
                            }
                        ]
                    }
                ],
            }
        ]
    }
    admin.post("/v1/metrics", json=body, headers=h)
    result = admin.get("/ops/feed").json()
    assert len(result["events"]) == 5 and len(result["trends"]) == 1
    assert result["trends"][0]["minutes"] == 1
    assert admin.get("/ops/overview").json()["open"] == 0
    for name in ("cart", "storage"):
        admin.post(
            "/ops/runbooks",
            json=dict(title="Known issue", service=name, text="Review capacity"),
        )
    credentials = credential(admin, "events")
    row = admin.post(
        "/hooks/events",
        headers=credentials,
        json=dict(service="cart", message="OOMKilled"),
    ).json()
    info = admin.get("/ops/incidents/" + row["incidents"][0]).json()
    assert [r["service"] for r in info["runbooks"]] == ["cart"]


def test_slack_signature_and_membership(admin, monkeypatch):
    monkeypatch.setenv("SLACK_TEAM_ID", "team")
    monkeypatch.setenv("SLACK_USER_IDS", "member")
    monkeypatch.setenv("SLACK_SIGNING_SECRET", "fixture")

    def command(user, age):
        t = str(int(time.time()) - age)
        content = f"team_id=team&user_id={user}&text=open"
        signature = (
            "v0="
            + hmac.digest(b"fixture", f"v0:{t}:{content}".encode(), "sha256").hex()
        )
        return TestClient(app).post(
            "/hooks/slack/commands",
            content=content,
            headers={"X-Slack-Request-Timestamp": t, "X-Slack-Signature": signature},
        )

    assert command("other", 0).status_code == 401
    assert command("member", 400).status_code == 401
    assert command("member", 0).json()["response_type"] == "ephemeral"


@pytest.mark.parametrize(
    "channel,suffix", [("github", "/12/comments"), ("jira", "/TEAM-12/comment")]
)
def test_ticket_is_reused(admin, monkeypatch, channel, suffix):
    from unittest.mock import MagicMock

    env = dict(
        RCA_ISSUE_REPO="owner/repo",
        RCA_ISSUE_TOKEN="fixture",
        JIRA_USER="fixture",
        JIRA_TOKEN="fixture",
        JIRA_PROJECT="TEAM",
        JIRA_BASE_URL="https://example.invalid",
    )
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    send = MagicMock()
    send.return_value.raise_for_status.return_value.json.return_value = {
        "number": 12,
        "key": "TEAM-12",
    }
    h = credential(admin, "events")
    monkeypatch.setattr(tasks.httpx, "post", send)
    admin.post(
        "/ops/notifications", json={"channels": [channel], "critical_only": False}
    )
    for kind in ("error", "recovery"):
        admin.post(
            "/hooks/events",
            headers=h,
            json=dict(service="web", key="k", kind=kind, message="Error"),
        )
        assert tasks.drain_one()
    assert len(send.call_args_list) == 2 and send.call_args.args[0].endswith(suffix)


@pytest.mark.parametrize(
    "case",
    [
        "sibling",
        "nested",
        "missing",
        "cycle",
        "collision",
        "later",
        "staging",
        "reversed",
    ],
)
def test_branch_ranking(admin, case):
    h = credential(admin, "events")
    now = time.time()
    rows = [
        dict(
            service="db",
            span="db",
            parent="cart",
            message="too many connections",
            at=now - 6,
        ),
        dict(
            service="analytics",
            span="other",
            parent="gateway",
            message="ECONNREFUSED",
            at=now - 3,
        ),
        dict(
            service="checkout",
            span="cart",
            parent="gateway",
            message="timed out",
            at=now - 1,
        ),
    ]
    if case == "nested":
        rows[0]["parent"] = "sql"
        rows.append(
            dict(
                service="proxy",
                span="sql",
                parent="cart",
                at=now - 4,
                message="HTTP 502",
            )
        )
    if case == "missing":
        rows[0]["parent"] = "missing"
    if case == "cycle":
        rows[2]["parent"] = "db"
    if case == "collision":
        rows[1]["span"] = "db"
    if case == "later":
        rows[0]["at"] = now
    if case == "staging":
        rows[0]["environment"] = "staging"
    if case == "reversed":
        rows.reverse()
    result = admin.post(
        "/hooks/events",
        headers=h,
        json={"events": [dict(e, trace="abc") for e in rows]},
    )
    assert result.status_code == 200
    ident = next(
        x["id"]
        for x in admin.get("/ops/overview").json()["incidents"]
        if x["service"] == "checkout"
    )
    report = admin.get("/ops/incidents/" + ident).json()
    top = report["hypotheses"][0]
    if case in {"nested", "sibling", "reversed"}:
        assert top["code"] == "upstream" and top["reason"].startswith("db ")
        assert len(top["path"]) == (3 if case == "nested" else 2)
        assert top["event_id"] == top["path"][-1]
    else:
        assert report["trace_basis"] == "unlinked"
        assert top["code"] == "timeout"


def test_teams_queries_are_scoped_to_sender_and_channel(admin, monkeypatch):
    import base64

    user = "fixture"
    signing = b"example-teams-signing-secret"
    monkeypatch.setenv("TEAMS_SIGNING_KEY", base64.b64encode(signing).decode())
    monkeypatch.setenv("TEAMS_USER_IDS", user)
    for key in ("tenant", "team", "channel"):
        monkeypatch.setenv("TEAMS_" + key.upper() + "_ID", key)
    url = "/hooks/teams/commands"
    client = TestClient(app)
    assert client.post(url, json={}).status_code == 401

    def post(query, channel="channel", age=0):
        body = json.dumps(
            {
                "type": "message",
                "text": "<at>RCA</at> " + query,
                "timestamp": time.time() - age,
                "from": {"aadObjectId": user},
                "channelData": {
                    "tenant": {"id": "tenant"},
                    "team": {"id": "team"},
                    "channel": {"id": channel},
                },
            }
        ).encode()
        sig = base64.b64encode(hmac.digest(signing, body, "sha256")).decode()
        return client.post(url, content=body, headers={"Authorization": "HMAC " + sig})

    assert post("open", "other").status_code == 401
    assert post("open", age=420).status_code == 401
    assert post("open").json()["text"] == "No open incidents."
    result = admin.post(
        "/hooks/events",
        headers=credential(admin, "events"),
        json={"service": "orders", "message": "OOMKilled private sample"},
    )
    ident = result.json()["incidents"][0]
    assert ident in post("open").json()["text"]
    assert "Memory exhausted" in post("why " + ident).json()["text"]
    assert "UTC" in post("timeline " + ident).json()["text"]
    assert "private sample" not in post("next " + ident).json()["text"]


@pytest.mark.parametrize(
    "second, expected", [("pool", "pool"), ("cache", "unknown"), ("", "unknown")]
)
def test_operator_confirmed_history(admin, second, expected):
    headers = credential(admin, "events")

    def incident(message="Job stopped", key="alert", environment="production"):
        event = dict(
            service="worker", message=message, key=key, environment=environment
        )
        result = admin.post(
            "/hooks/events",
            headers={**headers, "Idempotency-Key": str(time.time_ns())},
            json=event,
        )
        assert result.status_code == 200, result.text
        path = "/ops/incidents/" + result.json()["incidents"][0]
        return path, admin.get(path).json()

    previous = []
    for cause in ("pool", second):
        path, detail = incident()
        assert detail["hypotheses"][0]["code"] == "unknown"
        assert "unknown" not in detail["cause_options"]
        form = dict(
            revision=detail["revision"],
            state="resolved",
            verified=True,
            resolution="Verified after replay",
            confirmed_cause=cause,
        )
        for invalid in (
            {"confirmed_cause": "bogus"},
            {"verified": False, "confirmed_cause": "pool"},
        ):
            assert admin.post(path, json={**form, **invalid}).status_code == 422
        assert admin.post(path, json=form).status_code == 200
        assert admin.get(path).json()["confirmed_cause"] == cause
        previous.append(detail["id"])

    path, current = incident()
    hint = current["hypotheses"][0]
    assert hint["code"] == expected
    assert not current["verified"] and not current["confirmed_cause"]
    if expected == "pool":
        assert hint["history_ids"] == previous[::-1]
        assert hint["strength"] == "Historical lead"
        for other in (incident(key="other"), incident(environment="staging")):
            assert other[1]["hypotheses"][0]["code"] == "unknown"
        # A correction saved after the current alert cannot be used to explain it.
        with SessionLocal() as db:
            row = db.get(Incident, previous[0])
            old = row.data
            for patch in (
                {"confirmed_at": time.time() + 60},
                {"auto_recovery": True},
                {"key": ""},
            ):
                row.data = {**old, **patch}
                db.commit()
                assert admin.get(path).json()["hypotheses"][0]["code"] == "unknown"
            row.data = old
            db.commit()
        assert incident("ENOSPC")[1]["hypotheses"][0]["code"] == "disk"
        assert admin.get(path).json()["hypotheses"][0]["code"] == "disk"


def test_first_alert_scores_preserve_abstentions_and_exclude_staging(admin):
    headers = credential(admin, "events")

    def send(key, msg, env="production"):
        result = admin.post(
            "/hooks/events",
            headers=headers,
            json=dict(service="cart", key=key, message=msg, environment=env),
        )
        return "/ops/incidents/" + result.json()["incidents"][0]

    def close(path):
        r = admin.post(
            path,
            json=dict(
                revision=admin.get(path).json()["revision"],
                state="resolved",
                verified=True,
                resolution="Verified after replay",
                confirmed_cause="pool",
            ),
        )
        assert r.status_code == 200

    first = send("a", "no details")
    assert send("a", "pool full") == first
    close(first)
    close(send("b", "pool full"))
    close(send("c", "pool full", "staging"))
    close(send("d", "network disruption"))
    score = admin.get("/ops/overview").json()["first_alert"]
    assert score == dict(eligible=3, reviewed=3, correct=1, top3=1, abstained=1)
    assert (
        admin.post(
            first,
            json=dict(
                revision=admin.get(first).json()["revision"], state="investigating"
            ),
        ).status_code
        == 200
    )
    assert not admin.get(first).json()["confirmed_cause"]
    assert admin.get("/ops/overview").json()["first_alert"]["reviewed"] == 2
