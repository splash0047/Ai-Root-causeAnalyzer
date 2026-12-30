---
title: Rootcause Model Lab
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Rootcause

**Find where a failure started and verify recovery.** Rootcause links errors across services, checks recent deployments and ranks explanations with evidence. Its public tools also investigate GitHub Actions failures and model accuracy regressions.

[**Open the live app ↗**](https://splash0047.github.io/Ai-Root-causeAnalyzer/) · [Service status](https://splash0047.github.io/Ai-Root-causeAnalyzer/#status) · [Incident workspace](https://splash0047.github.io/Ai-Root-causeAnalyzer/#incidents) · [Connect services](docs/operations.md) · [Setup and API guide](docs/guide.md) · [Engineering review](docs/engineering-review.md) · [CI runs](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/ci.yml)

![Rootcause dashboard showing the checkout timeline, simulated service signals and a likely cause](docs/screenshots/incident-home.jpg)

The homepage is an interactive example. Select a timeline event or change the chart window to explore simulated readings. Choose **Start investigation** to work with your own data.

## Try it in a minute

1. Open [Ask Rootcause](https://splash0047.github.io/Ai-Root-causeAnalyzer/#ask) and pick **What caused this failure?** No sign-in is required for sample incidents.
2. Use **Incident replay** to step through the evidence and see which service calls were observed. Ask what to check next, then export a postmortem.
3. For your own data, open the assistant from an incident, an application trace or a dataset report. Use [Prepare a repair](docs/operations.md#review-a-repair) to review a proposed patch and regression test.

**AI is optional.** The assistant can retrieve evidence with no model download. For generated suggestions, enable the browser model on supported devices or load Qwen2.5 0.5B Instruct (about 491 MB, cached when possible). Inference runs locally without a paid API key. Verify suggestions against the cited observations.

![Live Ask Rootcause checkout sample with linked evidence for the database saturation and timeout](docs/screenshots/ask.png)

### Explore a model regression

Open **Investigate → Datasets → Checkout fraud**. In this synthetic example, accuracy falls from **96.8% to 88.8%** across two batches of 800 predictions. The share of mobile traffic stays at 25%, but mobile errors rise from **7 to 71 out of 200**. That narrows the next investigation to the mobile prediction path, even though the input distributions look stable.

![Rootcause report showing the accuracy drop and a 32 percentage point increase in mobile errors](docs/screenshots/report.png)

## From alert to verified recovery

A checkout request times out. The same trace shows a storage error four seconds earlier. Rootcause surfaces that earlier failure alongside the release and the timeout, so an engineer can check database saturation before changing a client deadline.

![Operations showing ranked evidence for a controlled checkout failure](docs/screenshots/incident.png)

This screenshot shows **Run verification** in a production build with a disposable test database. The exercise rolls back its events. [Operations](docs/operations.md) requires an owner key or a GitHub account invited by the owner. Public investigation tools work without it.

## What you can investigate

| Starting point | How to use it | Evidence you get |
| --- | --- | --- |
| Incident assistant | Ask follow-up questions about one investigation | Evidence links, service runbooks, next checks and an exportable postmortem |
| Activity and trends | Filter recent signals, traces and deployments | Event order and projections for sustained metric increases |
| Team response | Invite GitHub viewers and responders, then record verified fixes | Shared runbooks, encrypted incident exports and optional signed Slack and Teams queries |
| Production incidents | Forward signed GitHub App or Sentry events, OTLP JSON, grouped alerts or deployment events | Linked timeline, ranked hypotheses, repeated symptoms and previous verified fixes |
| Incident response | Assign an owner, review evidence, export a repair checklist and verify recovery | Resolution history, 30-day mean recovery time and optional notifications or tickets |
| Continuous monitoring | Connect a public or private GitHub repository and install the workflow once | Automatic failure analysis, a likely cause, log location and next check, even with the browser closed |
| GitHub Actions | Open a run or job URL in the inspector | Failed jobs, first failing steps, available error annotations and links to GitHub |
| Application logs | Paste a sanitized Python, Node.js or Java trace | A likely exception, line number, nearby stack frame and a suggested next check |
| Google Sheets or Excel | Copy a range with headers and paste it into either dataset | A comparison without creating an export |
| JSON API | Enter a public HTTPS endpoint that allows browser access | One snapshot per request, with row and column counts |
| Model outputs | Mix CSV, TSV, JSON, spreadsheet ranges and API snapshots | Schema changes, blank rates, distribution shifts, possible unit errors and group-level regressions |
| CI or scheduled batch jobs | Run the Node CLI on two files | A JSON report and separate exit codes for stable, review, limited evidence and invalid input |
| Model lab | Use the optional authenticated Python service | Synthetic failure simulation, SHAP diagnostics, substitution tests, benchmarks, ablations and diagnosis history |

## Automatic GitHub investigations

Open **GitHub Actions → Use this project → Connect repository** in the [live app](https://splash0047.github.io/Ai-Root-causeAnalyzer/) to see recent failures. The [monitor](.github/workflows/rootcause.yml) watches this project’s CI, Pages deployment and backend sync.

For your own repository, select **Private repository** if needed and use a fine-grained token scoped to that repository with **Actions read**. Choose the workflows to monitor and commit the generated file once. The dashboard token stays in browser memory and goes only to GitHub. Each diagnosis runs on a GitHub runner with its own short-lived read-only credential.

The [analyzer](monitor/analyze.mjs) inspects failed job logs, publishes a GitHub run summary and retains a structured report for up to 14 days. The dashboard links to the original job and the investigation. Raw log lines stay on GitHub. [Setup, limits and troubleshooting](docs/guide.md#continuous-github-monitoring)

The monitor distinguishes an installed workflow from a verified report and flags missing recent coverage. **Compare with last pass** links commit subjects and highlights source, configuration and dependency changes. Private comparisons require Contents read. The separate [GitHub App](docs/operations.md#connect-github) can send signed events directly to the backend for centralized triage.

## Inside the app

These screenshots were captured in Chromium from the production build. Select a view to expand it.

<details>
<summary><strong>Dataset comparison</strong> · Mix sources, swap batches and check suggested label mappings</summary>

![Dataset workspace with baseline and current inputs, paste and API controls, and three examples](docs/screenshots/workspace.png)

</details>

<details>
<summary><strong>GitHub Actions</strong> · Locate the failed step in a real CI run</summary>

[This repository’s CI run](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/runs/36147329912) had two successful jobs and one failed Compose check. GitHub supplied only an exit code for that failure. Rootcause links to the job so the engineer can inspect the underlying log.

![GitHub Actions inspector isolating step three in the compose-smoke job](docs/screenshots/actions.png)

</details>

<details>
<summary><strong>Error logs</strong> · Find the connection failure behind a checkout error</summary>

![Built-in Python trace example showing a refused connection at checkout/client.py line 48](docs/screenshots/trace.png)

</details>

## Architecture

### Incident response

```mermaid
flowchart TD
    Providers["GitHub App and Sentry"] --> Signed["Validate signatures"]
    Senders["Telemetry and release senders"] --> Tokens["Check source tokens"]
    Signed --> Normalize["Classify and deduplicate"]
    Tokens --> Normalize
    Normalize --> Store["PostgreSQL 17 team schemas"]
    Store -->|Dump, encrypt and verify| Bucket["Private storage bucket"]
    Bucket -->|Restore on startup| Store
    Watch["Scheduled GitHub check"] --> Health["Worker, storage and API readiness"]
    Store --> Evidence["Trace and release correlation"]
    Evidence --> Workspace["Authenticated Operations UI"]
    Workspace -->|Verify recovery| Store
    Workspace --> Chat["Evidence and runbooks in the browser"]
    Chat --> Model["Optional local language model"]
    Chat --> Draft["Postmortem and repair review"]
    Store --> Queue["Delivery queue"]
    Queue --> Channels["Opt-in alerts and tickets"]
```

### Browser investigation and model lab

```mermaid
flowchart TD
    Files["Files or pasted cells"] --> Worker
    API["Public JSON endpoint"] -->|One snapshot| Worker
    Build["Failed workflow"] -->|Completion event| Monitor["GitHub runner"]
    Monitor -->|Summary and report| GitHub["GitHub Actions API"]
    GitHub -->|Read-only access| Inspector
    Status["GitHub Status"] -->|Actions outage window| Inspector
    subgraph Browser["React workspace on GitHub Pages"]
        Worker["Web Worker"] --> Engine["Batch comparison engine"]
        Engine --> Report["Filterable report"]
        Report -->|User saves| Storage["Browser storage or JSON export"]
        Inspector["Repository monitor and run inspector"]
        Trace["Pasted trace"] --> Logs["Local stack trace reader"]
        Lab["Model lab"]
    end
    CLI["Node CLI"] -.->|Reuses| Engine
    Lab -->|Bearer token over HTTPS| Backend["FastAPI on Hugging Face Spaces"]
    Backend --> Model["XGBoost and SHAP"]
    Backend --> History["SQLAlchemy history"]
```

- **Frontend** uses React, Vite, shadcn/ui, Radix, Tailwind CSS, Geist, Lucide, React Dropzone and Sonner. A [Web Worker](frontend/src/analysis/worker.js) keeps parsing and comparison off the UI thread.
- **Diagnostics** use a [shared comparison engine](frontend/src/analysis/compare.js) for the browser and CLI. Numeric features use two-sample Kolmogorov–Smirnov distance. Categories use total variation. The report separates input drift from changes in prediction errors and shows label coverage. Search, filter, save, reopen or export findings.
- **Data handling** keeps imported datasets and pasted logs out of the model lab. Public connectors call the selected service directly. Saved reports can include sensitive category names and group statistics. Review them before sharing.
- **Deployment** uses GitHub Actions for tests, a Docker Compose smoke check, Pages deployment and backend synchronization. The [health endpoint](https://splash0047-rca-backend.hf.space/health) reports model readiness.

## Evaluation

| Controlled incident check | Result |
| --- | --- |
| Expected cause ranked first | 13 of 16 |
| Expected cause in the first three | 14 of 16 |
| Inconclusive due to missing context | 2 of 16 |
| False alerts on healthy control events | 0 of 6 |
| Replayed deliveries ignored | 3 of 3 |

A separate stress test repeats 20 fault descriptions across ten log formats and noise conditions. The expected cause ranked first in **170 of 200** variants and in the top three in **180 of 200**. The ranker returned an inconclusive result for 18. The inputs overlap by design. This test measures the incident ranker, independently of the optional language model.

Run [the evaluation](backend/scripts/evaluate_incidents.py) with `python backend/scripts/evaluate_incidents.py`. CI checks the fixture results and verified recovery. These small, synthetic cases measure regressions in the implementation. Production accuracy needs independently labeled incidents.

### Model regression check

The [Wine regression test](backend/scripts/check_csv_regression.py) trains a classifier on 78 records and scores the same 100 held-out rows twice. Multiplying one input, alcohol, by 100 drops accuracy from **95% to 33%**. Rootcause flags only that field and identifies the 100× scaling factor. Reversing the scale reduces the distribution distance from **1.0 to 0.0**.

This controlled test verifies a known injected fault. Real incidents require confirmation against the upstream transformation, release or service logs. [Decision rules and limitations](docs/guide.md#interpreting-a-report) explain the thresholds and sample sizes.

### Evidence and recovery checks

- The ranker follows parent and child span IDs to distinguish a failed dependency from a sibling on the same trace. The assistant cites the selected event. Timing alone is weak evidence. [Send trace data](docs/operations.md#forward-app-events).
- [Three historical Actions failures](frontend/test/historical.test.js) exercise the log classifier against sanitized excerpts. These known failures supplement the synthetic evaluation. They cannot estimate accuracy on unseen incidents.
- A [local storage exercise](backend/scripts/check_ingestion.py) with eight writers accepted 3,000 events, ignored 3,000 retries and recovered 3,000 events from an encrypted snapshot. Reproduce with `python backend/scripts/check_ingestion.py --workers 8 --batches 60 --size 50`. This excludes HTTP, external storage and provider latency.
- CI checks PostgreSQL retries across four processes, starts the Compose demo and exercises the status page, repair review and incident preview in Chrome. [Self-host an isolated workspace](docs/operations.md#isolated-workspaces).

### Production incident evaluation

[Replay 126 public GitHub reports](docs/public-evaluation.md) across three cohorts. On 49 reports held out from rule development, the engine matched **9 of 47** available investigation records, gave one wrong first choice and abstained on 37. The previous version had the same early result. Final report matches rose from **7 to 10 of 49**. Final explanations often reveal the answer, so these scores are reported separately.

For a workspace-specific check, resolve an incident, verify recovery and optionally select the confirmed cause. **First alert accuracy** compares the original prediction with that choice. If two recent confirmations agree on the same alert key, service and environment, a recurrence without direct evidence can suggest a next check and cite the earlier fixes. [How the workspace learns from reviews](docs/public-evaluation.md#workspace-feedback).

The repository monitor checks for overlapping GitHub Actions disruptions without sending repository names or credentials to GitHub Status. Overlap is a lead to investigate.

## Hosting limits

[Live readiness](https://splash0047-rca-backend.hf.space/health) · [Availability checks](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/availability.yml) · [Recovery guide](docs/operations.md#hosted-recovery)

The hosted deployment uses GitHub Pages, a free Hugging Face Space and a private storage bucket. It verifies encrypted snapshots after commits and restores the database before startup. UptimeRobot targets the health endpoint every five minutes. Additional GitHub checks are scheduled twice an hour and may be delayed. The status page counts requests observed by the current process. Missing observations remain unknown. GitHub workflow failures trigger the separate repository monitor.

PostgreSQL 17 runs privately alongside FastAPI. Three optional [team workspaces](docs/operations.md#team-workspaces) share the host and a 64 MiB uncompressed backup limit. A delayed schedule, cold start or provider outage can interrupt ingestion. Senders should retry deliveries with the same ID. There is no guaranteed uptime. Use an independently hosted database and an always-on worker for high-volume or time-critical monitoring.

## Run locally

Use Node.js 22.12 or newer and npm.

```sh
git clone https://github.com/splash0047/Ai-Root-causeAnalyzer.git
cd Ai-Root-causeAnalyzer/frontend
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173). To run the same comparison in a pipeline, pass the two input files and optional prediction and label columns.

```sh
node compare.mjs baseline.json current.tsv predicted actual > report.json
```

Run `npm test`, `npm run lint` and `npm run build` in `frontend`. See the [operator guide](docs/guide.md) for source limits, CLI exit codes, Docker setup, Python tests, API authentication and deployment.
