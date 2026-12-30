# Rootcause operator guide

[Project overview](../README.md) · [Live workspace](https://splash0047.github.io/Ai-Root-causeAnalyzer/)

## Import data without a CSV

Use **Paste data or connect API** under either dataset. Sources can differ between the two sides.

- **Spreadsheet** accepts a tab-separated range from Google Sheets or Excel. Include headers. Dates and formatted numbers arrive as displayed text, so use consistent formats across windows.
- **JSON** accepts a nonempty array of flat objects, either directly or inside `data` or `results`. Missing keys and nulls become blanks. Use unique field names and quote long IDs. Nested objects and arrays must be flattened first.
- **API URL** fetches one response from a public HTTPS endpoint. Use a direct JSON URL that allows cross-origin requests from the workspace. The browser omits credentials, rejects redirects and stops each request after 15 seconds or 10 MiB. Pagination is manual. Check row counts before comparing. Never enter credentials or signed links.
- **Files** accept UTF-8 CSV, TSV or JSON using the same limits. The CLI selects the parser by extension.

```json
[
  {"region":"west","latency_ms":145,"predicted":"late","actual":"on_time"},
  {"region":"east","latency_ms":92,"predicted":"on_time","actual":"on_time"}
]
```

## Incident response

See the [Operations handbook](operations.md) for GitHub App installation, telemetry and release events, service health, incident review and notification setup. Operations requires an authenticated backend. The public investigation tools run independently.

## Continuous GitHub monitoring

1. Go to **Investigate → GitHub Actions**. Enter a GitHub.com repository as `owner/repo`. For private access select **Private repository** and create a [fine-grained token](https://github.com/settings/personal-access-tokens/new) with a short expiry, only the target repository and **Actions → Read-only**. Organization approval may be required. Enter it only in the app’s password field. Never commit a personal token.
2. Select **Connect repository**. Choose active workflows by name, download `rootcause.yml` and review it. Use **Upload on GitHub** to add the file under `.github/workflows/` on the default branch through your normal review process. You need permission to edit workflows. The dashboard itself has read-only access.
3. After merge, refresh the dashboard. The first run checks the most recent failed workflow in the repository, even if it predates installation. Future runs inspect failures from the selected workflows. Successful builds skip the analysis job. Update the list in the YAML if workflows are added or renamed.
4. In GitHub, open **Actions → Rootcause monitor** for the summary and JSON artifact. To reanalyze a specific run, choose **Run workflow** on the default branch and enter the numeric run ID. To stop automatic analysis, disable that workflow in GitHub. **Disconnect** clears the browser session without disabling the installed workflow.

The browser requests repository metadata, jobs and report metadata directly from GitHub. It keeps the credential in memory and refreshes the feed every minute for authenticated connections or every ten minutes for public access while the tab is visible. No personal token is required by the runner. A dashboard connection alone does not install monitoring. Restrictive organization policies may require approval for the pinned public Rootcause and upload-artifact actions. GitHub Actions minutes and storage limits apply.

The runner uses a job-scoped `GITHUB_TOKEN` with Actions read permission. It never checks out the failing branch or executes its code. The analyzer checks up to 500 jobs for the triggering attempt, examines the first 10 failures and scans up to 8 MiB per job. Signed log downloads use HTTPS without forwarding the GitHub token. Reports contain numeric identifiers, step and log locations, fixed diagnosis categories and recommended checks. They omit raw logs, exception payloads and job names.

The dashboard displays up to eight recent failed runs and matches attempts against the latest 100 monitor runs and 100 artifacts. Report artifacts expire after 14 days or earlier under repository policy. The GitHub summary may still be available after expiry. A disabled monitor, unavailable log, interrupted job or missing artifact can leave a run without a diagnosis. A matching signature suggests a cause and needs verification. Monitoring covers GitHub Actions failures. Application errors outside CI require a separate source.

## Inspect software failures

Choose **GitHub Actions → Inspect one workflow run**. Paste a public run or job link, or connect first for a private run. The inspector reads up to 100 jobs from the run and checks the first page of annotations for up to five failed or blocked jobs. It displays the first failed step for each job when available. GitHub rate limits and log retention apply. A job link selects the containing run. The job page provides the full log subject to GitHub access.

For optional local analysis, paste one sanitized excerpt into **Error logs**. Use up to 100,000 characters. The reader prefers the deepest explicit `Caused by` line, then a known symptom, then a generic exception. It looks for a nearby stack frame and suggests a check. Mixed logs can match unrelated messages. Use **Clear log** to remove the excerpt from the tab. The app never saves logs as reports.

## Run the workspace

Use Node 22.12+ and npm.

```sh
git clone https://github.com/splash0047/Ai-Root-causeAnalyzer.git
cd Ai-Root-causeAnalyzer/frontend
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173). Choose a synthetic example or import a healthy baseline and a current batch. Align the populations and time windows before interpreting differences. Rows do not need to match. Blue marks the baseline and teal marks the current batch. Swap the files if the order is wrong. The workspace suggests prediction and label columns when it recognizes a single pair. Check the selections, or use **Clear columns** for a data-only comparison. Search by column name and filter input flags separately from group error spikes.

```csv
channel,amount,latency_ms,predicted,actual
web,24.00,137,accept,accept
mobile,41.50,234,decline,accept
```

- **CSV format.** Use comma-separated UTF-8, one unique header per column and consistent row widths. Each file supports 10 MiB, 50,000 rows, 100 columns and one million cells, with up to 1,024 characters per cell. Trimmed empty strings count as missing. Other strings such as NA are literal values.
- **Classes.** Use case-sensitive class names or integer IDs in both windows. Convert probabilities to classes with the same threshold before export. Rows with either value missing are excluded from accuracy. Check coverage before interpreting a change.
- **Privacy.** The browser retains inputs in worker memory until cleared or reloaded. Saving a report explicitly writes aggregates, file and column names, group values and numeric boundaries to local storage on this origin. Exports may include sensitive categories. Remove IDs and sensitive columns before use. Delete saved reports in Reports. Local storage is shared with other scripts on the same origin and has a browser-specific quota.
- **Deployment.** Serve the contents of `frontend/dist` after `npm run build`. The browser workspace needs no database or API. A static build shows Operations and Model lab only if you supply a public `VITE_API_BASE_URL` at build time. Set the matching GitHub Actions secret to enable it on Pages. Never put an API key in a Vite variable.

## Run on a schedule or in CI

From `frontend`, pass baseline and current files followed by the optional prediction and actual column names.

```sh
node compare.mjs before.csv after.csv predicted actual > report.json
```

| Exit | Meaning |
| --- | --- |
| 0 | Stable under the configured checks |
| 1 | Invalid input or execution failure. See stderr |
| 2 | Review at least one input flag, group spike or accuracy regression |
| 3 | Limited evidence with no review trigger |

### Interpreting a report

| Signal | Default rule | First investigation |
| --- | --- | --- |
| Contract | Added, removed, newly populated or empty column, or inferred type change | Compare producer and consumer schemas |
| Missing data | Blank rate up at least 5 percentage points | Check joins, delayed partitions and missing keys |
| Numeric shift | Two-sample KS distance at least 0.20 | Inspect quartiles, units and feature transforms |
| Category shift | Total variation distance at least 0.20 | Compare population mix and category mappings |
| Scored coverage | Less than 80% in either batch limits evidence. A decrease of at least 10 percentage points triggers review | Check label delays, missing predictions and join failures |
| Accuracy | Drop of at least 5 percentage points | Verify class mapping, label coverage and model release |
| Group error | Error increase at least 10 points beyond any batch-wide increase, with 20 scored rows per group per file | Review errors within the group and rerun the previous model on those rows |

Distribution checks exclude blanks and require 30 observed values on each side. All finite decimal values imply a numeric field. Numeric IDs can therefore look continuous. Category comparisons skip more than 50 distinct values or more than a fifth of the smaller nonblank sample. Numeric groups use the baseline quartiles. Group error spikes are reported separately from input changes. Groups can overlap.

For shifted numeric fields, the engine checks factors of 10, 100 and 1,000 in both directions. A hint requires three quartile ratios within 5% of the factor, a residual KS distance below 0.20 and a reduction of at least 0.15. The engine leaves the source untouched. Recheck the upstream transformation before deploying a fix.

These thresholds are screening heuristics. Sampling noise, repeated comparisons, seasonality, class imbalance and incomplete labels can distort results. Confirm hypotheses independently. These checks have no calibrated probability of causation. Use the [event receivers](operations.md#supported-inputs) for ongoing service monitoring.

### Reproduce a unit error

After installing both sets of dependencies, run `python backend/scripts/check_csv_regression.py` from the repository root. It trains a logistic classifier on 78 Wine records, predicts the same held-out 100 rows twice and multiplies the alcohol input by 100 in the second pass. In a local run, accuracy fell from 95% to 33%. Only alcohol triggered an input flag. Reversing the scaling reduced its KS distance from 1 to 0. This controlled regression check uses an injected failure. It does not measure field diagnostic accuracy.

## Optional model lab

From the repository root, run `docker compose up --build` for the local development configuration. Compose binds the API and frontend to loopback, stores SQLite in a named volume and explicitly selects development mode. Alternatively use Python 3.10–3.12 and start the API in a second terminal.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt pytest
python model/train_baseline.py
cd backend
uvicorn app.main:app --port 8000
```

The lab simulates six data failures, tests median or zero substitutions, benchmarks the engine, runs ablations and reviews stored API diagnoses. Its synthetic classifier has no validation for lending decisions. The weighted score is an uncalibrated diagnostic signal. Positive predictions are the subset used for sensitivity tests. A prediction flip measures sensitivity only.

| Endpoint | Scope |
| --- | --- |
| GET /health | Public readiness information. Check status and model_loaded |
| POST /ingest | Store model outputs, optional labels, anomaly score and batch metadata. New records omit raw features |
| GET /metrics | Accuracy, F1 and anomaly summaries over labeled predictions from the last 1–720 hours |
| POST /rca | Analyze and save a loan-model diagnosis in lightweight or deep mode |
| GET /rca/history | Latest 1–100 diagnoses, optionally filtered by severity |
| POST /feedback | Record a review without changing runtime weights |
| GET /eval/metrics/eval | Review agreement and score buckets |
| POST /simulate, /simulate/fix | Generate a failure or measure sensitivity to a substitution |
| POST /benchmark/demo, /ablation | Synthetic experiments. Ablation reports top-three hits over twelve injected scenarios for each of four configurations |

The lab API expects up to 1,000 records with exactly these numeric or null fields. Optional actuals must contain one integer 0 or 1 per row. Use [the development API docs](http://localhost:8000/docs) for examples.

```text
age, income, credit_score, loan_amount, employment_years, num_credit_lines,
debt_to_income, has_mortgage, loan_purpose_encoded
```

### Before deploying the backend

- The standalone Docker image defaults to `APP_ENV=production`. Set a random `RCA_API_KEY` of at least 32 characters in the server secret store **before deploying**, including on Hugging Face Spaces if using the repository sync workflow. Without it the production process refuses to start. Use `Authorization: Bearer <key>` for the model lab. Health is public. Ingest endpoints validate source credentials and GitHub login follows its own flow. The lab UI accepts the key in memory. POST requests are limited to 2 MiB.
- Set `CORS_ORIGINS` to the exact allowed frontend origins and `DATABASE_URL` to a persistent SQLAlchemy database. Configured PostgreSQL failure stops startup in production. Existing SQL data is unchanged, including historical raw inputs. Plan retention and backups separately.
- Use a TLS gateway with request throttling and concurrency limits. The owner key grants full access to the primary workspace and model lab. Give responders separate [team workspaces](operations.md#team-workspaces) on PostgreSQL. Use independent stacks for stronger isolation. Long-running ablations consume worker resources.
- Optional `GEMINI_API_KEY`, `OPENAI_API_KEY` and `PINECONE_API_KEY` enable third-party processing of lab diagnostic context. Configure `PINECONE_INDEX_NAME` with integrated inference on `diagnosis_text`. Keep these unset unless that transfer is appropriate. See [configuration](../backend/.env.example).

## Verification

```sh
python model/train_baseline.py
(cd backend && python -m pytest tests -q)
(cd frontend && npm ci && npm test && npm run lint && npm run build)
python backend/scripts/check_csv_regression.py
```

The [engineering review](engineering-review.md) describes failure cases and regression coverage. Older architecture diagrams, UI mockups, planning documents and archived synthetic benchmark results describe the original prototype.
