# Operations handbook

[Open Operations](https://splash0047.github.io/Ai-Root-causeAnalyzer/#incidents) · [Public investigation tools](guide.md) · [Server configuration](../backend/.env.example)

## Verify the workspace

Open **Operations** with the workspace key. Select **Run verification** to exercise ingestion, replay protection and diagnosis using a simulated checkout failure. The server rolls back the three events and suppresses outbound notifications. A successful run shows an earlier storage failure on the same trace, the checkout timeout and a preceding release. It does not test any external account.

For a new installation, follow the [local setup](guide.md). Set a random server-side `RCA_API_KEY` of at least 32 characters, the frontend origin in `CORS_ORIGINS`, the frontend URL including its trailing slash in `RCA_SITE_URL`, and the public backend origin in `RCA_PUBLIC_URL`. Build the frontend with `VITE_API_BASE_URL` pointing at that origin. Keep private keys out of browser builds and source control.

This is a single operator workspace. Anyone with the workspace key can manage all incidents and integrations. GitHub sign-in authorizes repository discovery inside that workspace. Deploy separate instances for independent tenants.

## Connect GitHub

1. Open **Integrations → Register GitHub App**. Allow the popup and review the private app manifest on GitHub. The manifest requests read access to Actions, metadata, deployments and contents. Registration needs a GitHub account with permission to create the app.
2. Choose **Select repositories**. Grant access to the repositories you intend to watch. Choose **Sign in with GitHub** to check access. The picker reads the first 100 installations and up to 100 repositories per installation.
3. Inspect the webhook delivery for a completed failed or timed-out job. A signed job event queues an investigation. The worker fetches up to about 8 MiB of the job log with a short-lived installation credential and examines the failed step. After repeated retrieval failures the result can be inconclusive. Successful deployment statuses can supply release context when environment and service match.
4. To stop delivery, remove the repository or uninstall the app on GitHub. For an existing app, set the six `GITHUB_*` variables in the server secret store. Use the exact site URL as the callback and the API origin plus `/hooks/github` as the signed webhook. Subscribe to `workflow_job` and `deployment_status`.

This path processes raw job logs temporarily on your backend. For repositories that must keep logs inside GitHub, use the [Actions runner workflow](guide.md#continuous-github-monitoring) instead. **Compare with last pass** in the GitHub Actions view looks for an earlier success on the same workflow, branch and repository among 50 successes. It summarizes up to 30 changed files. Private comparisons also need Contents read. Changes are leads for investigation.

## Forward app events

Select **Integrations → Custom events → Generate source token**. Store the token with your sender. Rotation invalidates the previous token immediately. Use a different credential for each source type. GitHub and Sentry use signed requests instead.

The following example writes a real incident. Run it against a test instance. Supply the API origin in `RCA_API` and the custom events token in `EVENTS_TOKEN`. A retry must reuse its idempotency key.

```sh
curl --fail-with-body "$RCA_API/hooks/events" \
  -H "Authorization: Bearer $EVENTS_TOKEN" \
  -H "Idempotency-Key: staging-orders-101" \
  -H "Content-Type: application/json" \
  -d '{"service":"orders","environment":"staging","key":"pool","trace":"request-101","message":"connection pool exhausted","component":"db/session.py","severity":"high"}'
```

Send a second event with a fresh delivery ID, the same service, environment and key, and `"kind":"recovery"` only after recovery. A stale recovery cannot close a newer failure. Supply `at` as an ISO timestamp or Unix seconds, milliseconds or nanoseconds. Omitted timestamps use receipt time. Omitted environments default to production. The default event kind is error. Send failures only through the custom endpoint. Use a stable incident key and a unique delivery ID per occurrence.

Each JSON request accepts up to 2 MiB and 250 signals. Custom batches use `{"events":[...]}`. Without an idempotency key, identical bodies are deduplicated, so include an event timestamp. Use short identifiers made of letters, digits, underscores, hyphens, dots, slashes, @ and colons. Redact data before forwarding. The backend stores identifiers, timings and classified findings. Operator notes and exported reports can carry sensitive context.

## Supported inputs

Endpoints receive pushed data. Configure the sender or a relay that validates the original provider signature and adds the source bearer credential. A relay is required when a sender cannot provide the header or expected fields. No infrastructure is automatically discovered.

| Endpoint | Payload and scope |
| --- | --- |
| `/hooks/github` | Signed GitHub App workflow job and deployment status events |
| `/hooks/sentry` | Signed Sentry issue or event with project slug, title and issue ID. Set the internal integration client secret in the UI or server. A server secret takes precedence and must be removed there to revoke it |
| `/hooks/events`, `/hooks/deploy` | Custom event envelope or deployment including service, environment and release |
| `/v1/logs`, `/v1/traces` | OTLP/HTTP uncompressed JSON with resource `service.name`. Error and fatal logs, or spans with numeric status code 2. Include trace IDs for correlation |
| `/v1/metrics` | OTLP JSON ratio gauges. CPU and container memory utilization and DB connection usage ratio trigger at 0.90. HTTP server error ratio triggers at 0.05. See [exact metric names](../backend/app/ops/signals.py) |
| `/hooks/alerts`, `/hooks/grafana` | Alertmanager or Grafana grouped alerts, labels including service or job and a stable fingerprint for recovery |
| `/hooks/docker`, `/hooks/kubernetes` | Forward Engine OOM, kill, restart or abnormal exit events, or Kubernetes Warning events with an involved object |
| `/hooks/mongodb`, `/hooks/postgresql` | Filter for errors or slow operations upstream. Add service and message or msg to each structured log |
| `/hooks/cloudwatch` | EventBridge alarm state change in ALARM or OK, forwarded with the source credential |
| `/hooks/vercel`, `/hooks/netlify` | Forward deployment ready and error events through an authenticated relay. Check the [payload examples](../backend/tests/test_operations.py) |

## Triage and recovery

The queue refreshes every 30 seconds while visible and lists up to 100 recent incidents, open first. **Services** shows the latest receipt per service. A configured credential alone cannot confirm delivery. Verify the first event after setup.

Rootcause groups by service, environment and an explicit key or inferred category. The timeline considers up to 100 recent linked observations, an earlier failure on the same trace within five minutes and a release in the previous hour. A correlation needs independent confirmation. Compare with a healthy request, assign an owner, document the change and verify recovery. Up to three previous verified resolutions with notes are shown for a repeat failure.

**Export plan** prepares a Markdown investigation and pull request checklist. A human reviews the change, runs the regression test and approves deployment. No repository changes are made by this feature. Set `OPENAI_API_KEY` only if optional explanations are desired. The **Explain these signals** button sends fixed categories and evidence labels on demand. The ranking itself is deterministic and works offline.

## Delivery and persistence

Configure the destination on the server, then explicitly enable it under **Settings**. Check channel visibility before enabling. Messages include service, severity, category and an authenticated incident link. Jira and GitHub Issues create new records for eligible transitions.

| Channel | Server variables |
| --- | --- |
| Slack, Teams, Discord | `SLACK_WEBHOOK_URL`, `TEAMS_WEBHOOK_URL` or `DISCORD_WEBHOOK_URL`. Teams needs a webhook that accepts a text field |
| Email | `SMTP_HOST`, `SMTP_FROM`, `RCA_NOTIFY_EMAIL` and optional `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_PORT` for implicit TLS |
| GitHub Issues | `RCA_ISSUE_REPO` as owner/repository and a separate `RCA_ISSUE_TOKEN` with issue write access |
| Jira | `JIRA_BASE_URL`, `JIRA_PROJECT`, `JIRA_USER` and `JIRA_TOKEN`. The project must accept Task issues |

The default filter is critical only, with a 30-minute cooldown per incident fingerprint, state and destination. The SQL queue uses a single in-process worker and up to four attempts. Retried delivery can duplicate outbound messages. Inspect exhausted jobs in Settings and verify provider configuration.

For real workloads use an always-on backend, a backed-up PostgreSQL `DATABASE_URL` and a stable independent `RCA_VAULT_KEY` of at least 32 characters. Without it the workspace key protects stored credentials. Changing the encryption key requires reconnecting providers. Local SQLite data can disappear on a host rebuild. Run one application process, limit ingress at the edge and establish a retention policy before ingesting production telemetry. There is no automatic data expiry or multi-tenant isolation.

## Reproduce the evaluation

From the project root with backend dependencies installed, run `python backend/scripts/evaluate_incidents.py`. It creates a disposable database, measures record and evidence lookup durations separately, and checks duplicate delivery and key-specific recovery. Timings exclude network transit and provider delays. The 30-second recovery interval is injected.

The fixture suite contains 16 controlled faults and six negative controls. One slow-query fixture also reports connection saturation and ranks the query second. Exit 137 and HTTP 502 alone are deliberately inconclusive. Use independently labeled incidents from your own environment before estimating production accuracy.
