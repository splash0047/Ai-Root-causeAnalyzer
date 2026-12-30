"""Translate provider payloads to an allowlisted incident envelope."""

from datetime import datetime, timezone
import math
import hashlib
import re
import time
from .failures import INFRASTRUCTURE

# Each rule includes a concrete check. Do not copy arbitrary log text to notifications.
RULES = INFRASTRUCTURE + [
    ("storage",r"^(?:Writable private volume not confirmed|Expected recovery volume has no snapshots|Snapshot read-back failed)","Storage verification failed","Check mount and backup visibility before writing."),
    ("binary",r"push was rejected because it contains binary files","Remote rejected binary files","Deploy runtime sources only or use supported large-file storage."),
    (
        "pool",
        r"connection pool (?:exhausted|timeout)|too many connections|QueuePool limit|remaining connection slots|ran out of (?:available )?(?:database )?connections|database connections.{0,55}(?:fill up|exhausted|saturated)",
        "Database connection pool saturated",
        "Compare pool occupancy with the database limit and inspect connection release paths.",
    ),
    (
        "query",
        r"slow query|statement timeout|slow operation|lock wait timeout",
        "Slow database operation",
        "Compare query duration and locks with a healthy window. Review the query plan and affected indexes.",
    ),
    (
        "config",
        r"missing (?:required )?(?:environment variable|config)|KeyError: ['\"]?[A-Z_]{3,}|configuration error|incompatible (?:settings|configuration)|configuration change.{0,70}(?:incompatible|invalid)|(?:problem|failure) loading (?:the )?settings",
        "Missing or incompatible configuration",
        "Compare the required variable names with the last healthy deployment and validate startup configuration.",
    ),
    (
        "contract",
        r"schema mismatch|unexpected field|breaking api|validationerror|invalid response schema",
        "API contract mismatch",
        "Replay the failing request against the previous API version and validate its response schema.",
    ),
    (
        "memory",
        r"OOMKilled|out of memory|memory limit exceeded|outofmemoryerror",
        "Memory exhausted",
        "Check the container memory limit, peak usage and batch concurrency.",
    ),
    (
        "lockfile",
        r"package.json and package-lock.json.*in sync|ERR_PNPM_OUTDATED_LOCKFILE|lockfile would have been modified",
        "Lockfile out of sync",
        "Regenerate the lockfile with the project package manager and verify a clean install.",
    ),
    (
        "dependency",
        r"ModuleNotFoundError|cannot find module|ERR_MODULE_NOT_FOUND|no matching distribution|ImportError:|Could not resolve dependency|npm (?:error|ERR!) code ERESOLVE",
        "Dependency unavailable",
        "Check the lockfile, dependency installation and runtime version.",
    ),
    (
        "dns",
        r"ENOTFOUND|UnknownHostException|EAI_AGAIN|could not resolve host|DNS (?:resolution failed|failure|outage|overload)|overloaded (?:the )?(?:internal )?DNS",
        "DNS lookup failed",
        "Verify DNS from the caller and compare service discovery records.",
    ),
    (
        "connection",
        r"ECONNREFUSED|ConnectionRefusedError|connection refused|database unavailable",
        "Connection refused",
        "Check dependency readiness, listener and target port from the failing service.",
    ),
    (
        "container",
        r"CrashLoopBackOff|BackOff restarting|imagepullbackoff|container died",
        "Container restart or image failure",
        "Inspect the previous exit reason, startup probe, image tag and recent configuration changes.",
    ),
    (
        "access",
        r"permission denied|access denied|unauthorized|forbidden|EACCES|PermissionError:|Resource not accessible by integration|fatal: Authentication failed|authentication (?:issue|failure|failed)|invalid credentials|session renewal failed",
        "Access denied",
        "Compare the workload identity and required permissions with the last working release.",
    ),
    (
        "disk",
        r"ENOSPC|no space left on device",
        "Disk exhausted",
        "Review volume usage and retention, then verify free space.",
    ),
    (
        "binary",
        r"rejected because it contains binary files",
        "Unsupported binary in deployment",
        "Review the pushed history and restrict deployment to runtime files.",
    ),
    (
        "build",
        r"SyntaxError|compilation failed|error TS\d+|AssertionError|IndentationError:|Tests failed:|build failed",
        "Build or test failure",
        "Reproduce the first failed test or compiler diagnostic in the same environment.",
    ),
    (
        "timeout",
        r"ETIMEDOUT|timed out|TimeoutError|deadline exceeded|high latency",
        "Dependency timeout",
        "Trace the slowest downstream span and compare latency with the configured deadline.",
    ),
    (
        "saturation",
        r"high cpu|cpu saturation|resource saturation|memory pressure|infrastructure saturation|overload(?:ed|ing) (?:available )?(?:processing capacity|the service)|traffic (?:that )?overwhelmed|reached (?:its |the )?capacity limit",
        "Resource saturation",
        "Check request load, throttling and available capacity before increasing limits.",
    ),
    (
        "application",
        r"TypeError:|NullPointerException|ReferenceError:",
        "Unexpected application value",
        "Inspect the caller contract and check for missing fields in the failing release.",
    ),
]
CODES = {k: (title, advice) for k, _, title, advice in RULES}
CODES.update(
    unknown=(
        "Cause undetermined",
        "Check source telemetry and correlate with a recent change.",
    ),
    release=(
        "Recent deployment",
        "Compare the previous release and verify rollback safety.",
    ),
    upstream=(
        "Earlier error on the same trace",
        "Inspect the earlier failing service and its dependencies.",
    ),
)
MATCHES = [(k, re.compile(pattern, re.I)) for k, pattern, _, _ in RULES]
SOURCES = {
    "events",
    "sentry",
    "logs",
    "traces",
    "metrics",
    "alerts",
    "grafana",
    "deploy",
    "github",
    "docker",
    "kubernetes",
    "cloudwatch",
    "vercel",
    "netlify",
    "postgresql",
    "mongodb",
}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def tag(value, default=""):
    value = str(value or "")
    return value if re.fullmatch(r"[a-zA-Z0-9_./:@-]{1,120}", value) else default


def stamp(value):
    if value is None:
        return time.time()
    if str(value).replace(".", "", 1).isdigit():
        n = float(value)
        return n / 1e9 if n > 1e17 else n / 1000 if n > 1e11 else n
    d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return d.replace(tzinfo=d.tzinfo or timezone.utc).timestamp()


def rank(message):
    found = {}
    for line in str(message)[-200000:].splitlines():
        # A report may contain several observations and retrospective mitigations.
        # Keep a negated symptom from overriding an actual failure.
        line = re.sub(r"\b(?:no (?:evidence|signs) of|ruled out|did not (?:observe|detect)) [^.;\n]{1,120}", "", line, flags=re.I)
        if re.search(
            r"connection restored|connected successfully|retry succeeded", line, re.I
        ):
            for code in ("dns", "connection", "timeout"):
                found.pop(code, None)
            continue
        if re.search(r"will retry|retrying|##\[warning\]", line, re.I):
            continue
        if "##[error]Process completed" in line:
            break
        for k, pattern in MATCHES:
            if pattern.search(line[:4096]):
                weight = (
                    4
                    if "caused by:" in line.lower()
                    else 1
                    if k in ("timeout", "application", "container")
                    else 2
                )
                found[k] = max(weight, found.get(k, 0))
                break
    return sorted(found, key=found.get, reverse=True)[:3]


def attrs(node):
    return {
        a["key"]: next(iter(a.get("value", {}).values()), None)
        for a in node.get("attributes", [])
    }


def envelope(row):
    service = tag(row.get("service"))
    if not service:
        raise ValueError("Missing service")
    kind = row.get("kind", "error")
    if kind not in ("error", "recovery", "deploy", "sample"):
        raise ValueError("Invalid event type")
    at = stamp(row.get("at"))
    if not 0 < at <= time.time() + 300:
        raise ValueError("Invalid time")
    if row.get("value") is not None and not math.isfinite(float(row["value"])):
        raise ValueError("Non-finite value")
    codes = rank(row.get("message", "")) if kind == "error" else []
    return dict(
        service=service,
        at=at,
        kind=kind,
        codes=codes,
        trace=tag(row.get("trace"))[:100],
        span=tag(row.get("span")),
        parent=tag(row.get("parent")),
        healthy=row.get("healthy") is True,
        environment=tag(row.get("environment"), "production"),
        release=tag(row.get("release")),
        component=tag(row.get("component")),
        key=tag(row.get("key")),
        job=tag(row.get("job")),
        run=tag(row.get("run")),
        severity="critical"
        if str(row.get("severity", "")).lower() in ("critical", "fatal", "p1", "page")
        else "high",
        step=tag(row.get("step")),
        metric=tag(row.get("metric")),
        value=float(row["value"]) if row.get("value") is not None else None,
    )


THRESHOLDS = {
    "system.cpu.utilization": 0.90,
    "container.memory.utilization": 0.90,
    "db.client.connections.usage_ratio": 0.90,
    "http.server.error_ratio": 0.05,
}


def otlp(source, payload):
    resource, scope, field = {
        "logs": ("resourceLogs", "scopeLogs", "logRecords"),
        "traces": ("resourceSpans", "scopeSpans", "spans"),
        "metrics": ("resourceMetrics", "scopeMetrics", "metrics"),
    }[source]
    for block in payload[resource]:
        labels = attrs(block["resource"])
        base = dict(
            service=labels.get("service.name"),
            environment=labels.get("deployment.environment.name")
            or labels.get("deployment.environment"),
            release=labels.get("service.version"),
        )
        for group in block[scope]:
            for item in group[field]:
                if source == "metrics":
                    name = item["name"]
                    threshold = THRESHOLDS.get(name)
                    if threshold is None:
                        continue
                    for point in item.get("gauge", {}).get("dataPoints", []):
                        value = float(point.get("asDouble", point.get("asInt")))
                        if not 0 <= value <= 1:
                            raise ValueError("Expected a ratio")
                        if value < threshold:
                            yield dict(
                                **base,
                                kind="sample",
                                metric=name,
                                key=name,
                                value=value,
                                at=point.get("timeUnixNano"),
                                healthy=value < threshold * 0.9,
                            )
                        if value >= threshold:
                            yield dict(
                                **base,
                                message="connection pool exhausted"
                                if name.startswith("db.")
                                else "resource saturation"
                                if not name.startswith("http")
                                else "HTTP error rate",
                                at=point.get("timeUnixNano"),
                                metric=name,
                                value=value,
                                key=name,
                            )
                    continue
                fields = attrs(item)
                status = item.get("status", {})
                if source == "traces" and int(status.get("code", 0)) != 2:
                    continue
                if (
                    source == "logs"
                    and int(item.get("severityNumber", 0)) < 17
                    and item.get("severityText", "").upper() not in ("FATAL", "ERROR")
                ):
                    continue
                messages = [
                    item.get("body", {}).get("stringValue", ""),
                    status.get("message", ""),
                    fields.get("exception.type", ""),
                    fields.get("exception.message", ""),
                ]
                for event in item.get("events", []):
                    exc = attrs(event)
                    messages.extend(
                        [
                            exc.get("exception.type", ""),
                            exc.get("exception.message", ""),
                        ]
                    )
                yield dict(
                    **base,
                    message=" ".join(map(str, messages)),
                    trace=item.get("traceId"),
                    span=item.get("spanId"),
                    parent=item.get("parentSpanId"),
                    at=item.get("timeUnixNano") or item.get("endTimeUnixNano"),
                    component=fields.get("code.file.path")
                    or fields.get("code.filepath"),
                    severity=item.get("severityText"),
                )


def normalize(source, p):
    if source in ("logs", "metrics", "traces"):
        yield from otlp(source, p)
        return
    if source == "events":
        yield from p["events"] if "events" in p else [p]
        return
    if source in ("alerts", "grafana"):
        for a in p["alerts"]:
            labels = a["labels"]
            name = labels.get("alertname", "")
            yield dict(
                service=labels.get("service") or labels.get("job"),
                environment=labels.get("environment"),
                message=name + " " + str(a.get("annotations", {})),
                key=a.get("fingerprint") or digest(name),
                severity=labels.get("severity"),
                kind="recovery" if a.get("status") == "resolved" else "error",
                at=a.get("endsAt")
                if a.get("status") == "resolved"
                else a.get("startsAt"),
            )
        return
    if source == "sentry":
        data = p["data"]
        issue = data.get("issue") or data.get("event")
        if not issue:
            return
        project = issue.get("project") or {}
        release = issue.get("release")
        yield dict(
            service=project.get("slug") if isinstance(project, dict) else project,
            environment=issue.get("environment"),
            message=issue.get("title", "") + " " + str(issue.get("metadata", "")),
            key=issue.get("id"),
            release=release.get("version") if isinstance(release, dict) else release,
            severity=issue.get("level"),
            kind="recovery" if p.get("action") == "resolved" else "error",
        )
        return
    if source == "docker":
        if (
            p.get("Action") == "die"
            and str(p["Actor"]["Attributes"].get("exitCode")) == "0"
        ):
            return
        if p.get("Action") not in ("oom", "die", "kill", "restart"):
            return
        yield dict(
            service=p["Actor"]["Attributes"]["name"],
            at=p.get("time"),
            message="OOMKilled" if p["Action"] == "oom" else "container died",
        )
        return
    if source == "kubernetes":
        if p.get("type") != "Warning":
            return
        yield dict(
            service=p["involvedObject"]["name"],
            environment=p["involvedObject"].get("namespace"),
            message=p.get("reason", "") + " " + p.get("message", ""),
            at=p.get("lastTimestamp"),
        )
        return
    if source == "cloudwatch":
        d = p["detail"]
        if d["state"]["value"] not in ("OK", "ALARM"):
            return
        yield dict(
            service=d["alarmName"],
            message=d["alarmName"] + " " + d["state"].get("reason", ""),
            at=p.get("time"),
            kind="recovery" if d["state"]["value"] == "OK" else "error",
            key=d["alarmName"],
        )
        return
    if source == "vercel":
        d = p["payload"]
        if p["type"] not in (
            "deployment.succeeded",
            "deployment.ready",
            "deployment.error",
        ):
            return
        yield dict(
            service=d["project"]["name"],
            release=d["deployment"]["id"],
            kind="error" if p["type"] == "deployment.error" else "deploy",
            message="build failed",
        )
        return
    if source == "netlify":
        if p["state"] in ("ready", "error"):
            yield dict(
                service=p["name"],
                release=p.get("commit_ref"),
                kind="deploy" if p["state"] == "ready" else "error",
                message=p.get("error_message"),
            )
        return
    if source in ("postgresql", "mongodb"):
        yield dict(
            service=p["service"],
            message=p.get("message") or p.get("msg"),
            component=p.get("component"),
            environment=p.get("environment"),
            at=p.get("timestamp"),
        )
        return
    if source == "deploy":
        yield dict(p, kind="deploy")
        return
    raise ValueError("Unsupported source")
