# Operations handbook

[Open Operations](https://splash0047.github.io/Ai-Root-causeAnalyzer/#incidents) · [Public investigation tools](guide.md) · [Server configuration](../backend/.env.example)

## Verify the workspace

Open **Operations** with the workspace key. Select **Run verification** to exercise ingestion, replay protection and diagnosis using a simulated checkout failure. The server rolls back the three events and suppresses outbound notifications. A successful run shows an earlier storage failure on the same trace, the checkout timeout and a preceding release. It does not test any external account.

For a new installation, follow the [local setup](guide.md). Set a random server-side `RCA_API_KEY` of at least 32 characters, the frontend origin in `CORS_ORIGINS`, the frontend URL including its trailing slash in `RCA_SITE_URL`, and the public backend origin in `RCA_PUBLIC_URL`. Build the frontend with `VITE_API_BASE_URL` pointing at that origin. Keep private keys out of browser builds and source control.

### Invite teammates

Keep the workspace key with the owner. Register a GitHub App, then open **Settings → Team access** and grant a GitHub username the viewer or responder role. Invited users select **Sign in with GitHub** on the workspace sign-in screen. The server binds access to the numeric GitHub identity. Sessions expire after eight hours and removing a member revokes their sessions.

Viewers can inspect incidents and activity and run the temporary verification exercise. Responders can also update incidents. The owner manages integrations, runbooks, access, delivery and backups. All members can see shared incident information. Deploy separate instances for independent tenants.

## Connect GitHub

1. Open **Integrations → Register GitHub App**. Allow the popup and review the private app manifest on GitHub. The manifest requests read access to Actions, metadata, deployments and contents. Registration needs a GitHub account with permission to create the app.
2. Continue to repository selection in the popup. If it closes, choose **Select repositories**. Grant access to the repositories you intend to watch. Choose **Sign in with GitHub** to check access. The picker reads the first 100 installations and up to 100 repositories per installation.
3. Inspect the webhook delivery for a completed failed or timed-out job. A signed job event queues an investigation. The worker fetches up to about 8 MiB of the job log with a short-lived installation credential and examines the failed step. If log retrieval exhausts retries, check the failed job in Settings and retry after correcting access. Successful deployment statuses can supply release context when environment and service match.
4. To stop delivery, remove the repository or uninstall the app on GitHub. For an existing app, set the six `GITHUB_*` variables in the server secret store. Use the exact site URL as the callback and the API origin plus `/hooks/github` as the signed webhook. Subscribe to `workflow_job` and `deployment_status`.

This path processes raw job logs temporarily on your backend. For repositories that must keep logs inside GitHub, use the [Actions runner workflow](guide.md#continuous-github-monitoring) instead. **Compare with last pass** in the GitHub Actions view looks for an earlier success on the same workflow, branch and repository among 50 successes. It lists up to ten commit subjects from the comparison response and summarizes up to 30 changed files. Private comparisons also need Contents read. Changes are leads for investigation.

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

Each JSON request accepts up to 2 MiB. OTLP logs, traces and metrics allow 2,048 signals per request. Other receivers allow 250. Custom batches use `{"events":[...]}`. Without an idempotency key, identical bodies are deduplicated, so include an event timestamp. Use short identifiers made of letters, digits, underscores, hyphens, dots, slashes, @ and colons. Redact data before forwarding. The backend stores identifiers, timings and classified findings. Operator notes and exported reports can carry sensitive context.

To identify dependencies, send a unique `span` for each observed error, a shared `trace` and the caller’s span ID as `parent`. For example, give checkout the span `request` and its database error the span `db` with parent `request`. Use the same environment and supply the actual event times. The ranker looks for failing descendants within five minutes before the symptom. The graph reflects observed errors. Successful calls and missing spans can leave gaps. Review the incident timeline, replay it and compare any previous verified resolutions before taking action.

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

**Activity** filters recent events and deployments. Select a trace to narrow the timeline. Rising metric projections use a short trend of at least five readings. Treat the projection as a reason to check capacity. Three consecutive healthy readings below 90% of the configured trigger threshold clear an active metric alert.

**Knowledge** lets the owner add a runbook for an exact service name. Check verified fixes and the linked evidence when asking the assistant about a repeat failure. An integration check tests local configuration. Confirm end-to-end delivery with a real provider event.

When editing through the API, send the current incident `revision` with the complete owner, state, resolution and verification fields. On HTTP 409, reload the latest incident and reconcile edits before retrying.

**Export plan** prepares a Markdown investigation and pull request checklist. A human reviews the change, runs the regression test and approves deployment. No repository changes are made by this feature. Set `OPENAI_API_KEY` only if optional explanations are desired. The **Explain these signals** button sends fixed categories and evidence labels on demand. The ranking itself is deterministic and works offline.

## Review a repair

1. Open **Ask Rootcause → Prepare a repair**. Pick a local folder, search by path and open a small file, or paste a repository-relative path and the complete file with secrets removed. File selection and import matching run in the browser. The editor accepts up to 6,000 characters. Use at most 2,200 characters to request a model suggestion.
2. Type a replacement or enable the on-device model and choose **Suggest change**. Add a regression test manually or select **Generate test**. Check the full diff and confirm your review to download. JavaScript and JSON syntax checks cannot verify the proposed behavior. The editor never runs the code.
3. Inspect the patch locally, check it with `git apply --check rootcause.patch`, and apply only the intended changes in an isolated checkout. Reproduce the failure, verify the fix and run the full suite. For the automated draft, include a standalone Node 22 regression test at `repair-tests/rootcause.test.mjs`. The runner uses a read-only checkout without network, credentials or installed project packages. Test locally with `bash monitor/sandbox.sh /path/to/exported-tree` on a clean export without .git. For other runtimes, use your own test runner and open a manual draft. Push the reviewed commit to a branch named `repair/...` in the same repository.
4. Wait for the **CI Pipeline** push run to succeed. Under **Actions → Open reviewed repair draft**, run from the default branch, enter the repair branch and its full 40-character commit SHA, and confirm approval. The workflow runs the [offline test](../monitor/sandbox.sh) against the reviewed revision and checks the branch tip and CI result before requesting a draft PR. Recheck the PR head before merging. No automatic merge or deployment is performed by this workflow.

The repository must allow GitHub Actions to create pull requests. In another repository, install [the draft workflow](../.github/workflows/review-repair.yml) and [runner](../monitor/sandbox.sh) and configure your own `ci.yml` to run on pushes to `repair/**`. Keep the branch under trusted control. You can also open the draft manually.

## Delivery and persistence

Configure the destination on the server, then explicitly enable it under **Settings**. Check channel visibility before enabling. Messages include service, severity, category and an authenticated incident link. Jira and GitHub Issues create a ticket on the first eligible transition. Later eligible transitions add comments to the linked ticket.

| Channel | Server variables |
| --- | --- |
| Slack, Teams, Discord | `SLACK_WEBHOOK_URL`, `TEAMS_WEBHOOK_URL` or `DISCORD_WEBHOOK_URL`. Teams needs a webhook that accepts a text field |
| Email | `SMTP_HOST`, `SMTP_FROM`, `RCA_NOTIFY_EMAIL` and optional `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_PORT` for implicit TLS |
| GitHub Issues | `RCA_ISSUE_REPO` as owner/repository and a separate `RCA_ISSUE_TOKEN` with issue write access |
| Jira | `JIRA_BASE_URL`, `JIRA_PROJECT`, `JIRA_USER` and `JIRA_TOKEN`. The project must accept Task issues |

For read-only Slack queries, point a slash command at `POST /hooks/slack/commands`. Set `SLACK_SIGNING_SECRET`, `SLACK_TEAM_ID` and a comma-separated allowlist of `SLACK_USER_IDS` without spaces. Use `/rootcause open` for up to five recent open incidents or `/rootcause <incident-id>` for one diagnosis. Access to the web workspace is separate.

For Teams, configure an outgoing webhook at `POST /hooks/teams/commands`. Store its base64 secret in `TEAMS_SIGNING_KEY`. Set `TEAMS_TENANT_ID`, `TEAMS_TEAM_ID`, `TEAMS_CHANNEL_ID` and comma-separated `TEAMS_USER_IDS` using the allowed users’ Entra object IDs. Only use a channel where everyone may see the replies. This endpoint requires the signed message to arrive within five minutes. The outgoing webhook is separate from the notification destination.

Both integrations support `open`, `why <id>`, `timeline <id>` and `next <id>`. Use the full incident ID. Replies omit raw logs and private notes. Verify access with a permitted account before relying on either integration.

The default filter is critical only, with a 30-minute cooldown per incident fingerprint, state and destination. The SQL queue uses a single in-process worker and up to four attempts. Retried delivery can duplicate outbound messages. Inspect exhausted jobs in Settings and verify provider configuration.

## Team workspaces

On PostgreSQL an owner can open **Operations → Settings → Separate team workspaces**. Choose one of three slots. Creating a workspace issues two keys once. Store them in a password manager. Only key digests are stored.

- Open Operations with the responder key to read team events, run verification, assign incidents and record resolutions.
- Send custom events to `POST /hooks/events` with the sender key in the bearer header. The service determines the schema from the credential. The client cannot pick a schema with a header or query parameter.
- **Rotate keys** replaces both credentials. **Disable** blocks new requests with those keys and keeps the team's data. Reopen only for that same team. Reopening exposes the existing history to the new key holder.

Each team has separate PostgreSQL tables. Provider-specific integrations, notification routing, GitHub membership, the model lab and owner exports remain in the main workspace. All schemas use a common process, database role, storage budget, backup key and recovery archive. The owner can issue fresh credentials for any team. Use separate deployments for mutually untrusted organizations or separate retention requirements.

## Isolated workspaces

Run one [Compose project](../compose.workspace.yml) per team on your own Docker host. Set unique `RCA_API_KEY`, `RCA_VAULT_KEY` and URL-safe `RCA_DB_PASSWORD` values of at least 32 random characters in a protected environment file outside the repository. Keep the vault key stable. Set unused `RCA_BACKEND_PORT` and `RCA_FRONTEND_PORT` values, for example 8100 and 5100.

```sh
docker compose --env-file /secure/team-a.env -p team-a -f compose.workspace.yml up --build -d
```

Open the frontend on localhost at the chosen port. Repeat with a different project name, file, ports and credentials for each workspace. Each stack has a dedicated PostgreSQL volume and loopback-only web ports. Schedule backups, test restores and set external HTTPS origins before enabling remote webhooks. Keep the host and Docker administrators trusted. This is deployment-level isolation. For lighter isolation on one server see [team workspaces](#team-workspaces).

## Independent uptime alerts

The [public status page](https://splash0047.github.io/Ai-Root-causeAnalyzer/#status) refreshes every minute while visible. It uses `/health?history=true` for hourly counts. These are requests identified by their user agent. A process restart clears the counters and an outage can prevent a request from arriving. Use the external monitor’s history to measure availability.


Both `HEAD` and `GET` on `/health` report the same readiness status. The owner's authenticated `/ops/overview` includes `uptime_probes` with the latest 384 requests identifying as UptimeRobot (Unix seconds, method and status). This in-memory list resets on restart. User agents can be spoofed. Check the provider dashboard for confirmed availability and alert delivery.

1. In **Operations → Settings → Uptime monitoring**, select **Copy health URL**. The public target is `https://splash0047-rca-backend.hf.space/health`. Never include a workspace key.
2. Open [UptimeRobot setup](https://dashboard.uptimerobot.com/sign-up) and paste the address in **Website to monitor**. Complete registration and email confirmation. Existing users can [sign in](https://dashboard.uptimerobot.com/login) and add an HTTP monitor.
3. Select a five-minute interval and verify the first successful check in UptimeRobot. This monitor operates separately from GitHub Actions. A green response from Rootcause alone does not establish whether this external monitor is running.

The hosted API returns HTTP 503 when the model is unavailable, the snapshot is stale or failing, or the delivery worker stops reporting. A healthy response is HTTP 200. Both responses disable caching. A probe measures readiness at a moment in time and cannot guarantee that every webhook arrived.

## Hosted recovery

The hosted backend starts a private PostgreSQL 17 cluster in the existing Space. The database listens only on a Unix socket in a private directory. The application role has no superuser privileges. Live files are ephemeral. After each workspace commit the application runs `pg_dump`, compresses and encrypts the archive, and verifies its contents on the private bucket before returning success. Startup uses `pg_restore` in a single transaction against an empty cluster. This is a single-host configuration without automatic failover or point-in-time recovery.

The original migration copied all seven legacy tables, checked row counts, reset generated IDs and left the encrypted SQLite images untouched. Production now requires a PostgreSQL archive. Never redeploy an old SQLite-only release against this mount. To recover, preserve `pg-initialized`, `pg-0.rca` and `pg-1.rca` (one slot may be absent just after migration). Use a copy of the mount and the original vault key to rehearse recovery with a compatible release before routing traffic. Compare the version, key records and queue. Never run two writers on one bucket.

- Open **Operations → Settings → Incident backup** to check the version, last verification and startup recovery state. The [public health endpoint](https://splash0047-rca-backend.hf.space/health) exposes readiness, worker activity and storage status without customer data.
- [GitHub Actions](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/availability.yml) checks these signals and anonymous access rejection at minutes 26 and 56 UTC each hour. It also checks that the expected revision is serving after backend deployments. A cold start gets retries. Failed checks trigger the repository monitor. Review failed runs in Actions and enable GitHub workflow failure notifications in your account. [Check timer activity](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/availability.yml?query=event%3Aschedule) separately from successful deploy checks. [The public browser test](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/live-workspace.yml) exercises the sample and API after Pages deployments and on a six-hour schedule. Its logs warn about a gap longer than two hours in the primary timer. Both use the same scheduler.
- The free Space remains subject to [sleep](https://huggingface.co/docs/huggingface_hub/guides/manage-spaces). [GitHub schedules](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) can be delayed or disabled after 60 days of public repository inactivity. Check the latest run date and re-enable the workflow in Actions if necessary. The GitHub workflow-run integration can diagnose CI failures while the Space is unavailable. Other senders need their own retry queue.
- If storage fails after a local commit, the request can return HTTP 503. The worker retries the snapshot. Keep the instance running and retry the same delivery ID after recovery. Providers without retries can lose events during outages. Inspect pending deliveries before resending outbound notifications.
- For a new hosted deployment, mount an empty private directory at `RCA_SNAPSHOT_DIR`, set `RCA_HOSTED_PG=1` and supply a stable independent `RCA_VAULT_KEY` of at least 32 characters and a separate `RCA_API_KEY`. Only during first initialization leave `RCA_REQUIRE_RESTORE` and `RCA_REQUIRE_PG_ARCHIVE` unset. Confirm the archive and enable both flags. Never rotate the recovery key without migrating snapshots and encrypted settings.
- If startup fails, check the mount, original key, generation marker and both files before changing anything. Preserve a private copy of all three files. A missing or corrupted committed generation requires operator recovery. Avoid initializing an empty store over the original volume. The two snapshots share the same failure domain.
- The uncompressed archive limit is 64 MiB across all schemas. Plan migration before reaching the limit. If a commit exceeds the cap the process may hold data that could not be archived. Preserve the running instance, export data and resolve capacity before restarting. Local development retains SQLite by default.

For an independent copy, the owner can use **Settings → Download encrypted backup** before a rebuild. The archive covers incidents, notes, events and recovery timestamps up to an encrypted size of 2 MB. Keep a separate copy of runbooks and configuration. Integrations, accounts, pending deliveries, runbooks and model lab data are excluded. Restore requires the same vault key and an empty incident store without pending deliveries. A sleeping host cannot continuously process events.

For sustained ingestion, keep the database outside the application failure domain, use managed backups and establish retention limits. With an external PostgreSQL `DATABASE_URL` leave `RCA_HOSTED_PG` unset and use the database provider’s backup and restore process. No automatic data expiry is configured.

## Reproduce the evaluation

From the project root with backend dependencies installed, run `python backend/scripts/evaluate_incidents.py`. It creates a disposable database, measures record and evidence lookup durations separately, and checks duplicate delivery and key-specific recovery. Timings exclude network transit and provider delays. The 30-second recovery interval is injected.

The fixture suite contains 16 controlled faults and six negative controls. One slow-query fixture also reports connection saturation and ranks the query second. Exit 137 and HTTP 502 alone are deliberately inconclusive. Use independently labeled incidents from your own environment before estimating production accuracy.
