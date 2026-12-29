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

**Investigate a drop in model accuracy, a failed GitHub Actions build or an application exception.** Rootcause brings the relevant evidence into one browser workspace so an engineer can decide what to check next.

[**Open the live app ↗**](https://splash0047.github.io/Ai-Root-causeAnalyzer/) · [Setup and API guide](docs/guide.md) · [Engineering review](docs/engineering-review.md) · [CI runs](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/ci.yml)

## Try it in a minute

Open **Investigate → Datasets → Checkout fraud**. In this synthetic example, accuracy falls from **96.8% to 88.8%** across two batches of 800 predictions. The share of mobile traffic stays at 25%, but mobile errors rise from **7 to 71 out of 200**. That narrows the next investigation to the mobile prediction path, even though the input distributions look stable.

![Rootcause report showing the accuracy drop and a 32 percentage point increase in mobile errors](docs/screenshots/report.png)

## What you can investigate

| Starting point | How to use it | Evidence you get |
| --- | --- | --- |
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

```mermaid
flowchart TD
    Files["Files or pasted cells"] --> Worker
    API["Public JSON endpoint"] -->|One snapshot| Worker
    Build["Failed workflow"] -->|Completion event| Monitor["GitHub runner"]
    Monitor -->|Summary and report| GitHub["GitHub Actions API"]
    GitHub -->|Read-only access| Inspector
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

## Reproducible regression check

The [Wine regression test](backend/scripts/check_csv_regression.py) trains a classifier on 78 records and scores the same 100 held-out rows twice. Multiplying one input, alcohol, by 100 drops accuracy from **95% to 33%**. Rootcause flags only that field and identifies the 100× scaling factor. Reversing the scale reduces the distribution distance from **1.0 to 0.0**.

This controlled test verifies a known injected fault. Real incidents require confirmation against the upstream transformation, release or service logs. [Decision rules and limitations](docs/guide.md#interpreting-a-report) explain the thresholds and sample sizes.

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
