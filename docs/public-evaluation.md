# What can an incident report tell us?

The engine identified the assigned cause from investigation messages in **9 of 47** held-out cases. It made one incorrect first choice and returned no category in 37 cases. The earlier version had the same result. With the final explanations available, first-choice matches improved from **7 to 10 of 49**, with one extra wrong first choice. The change helps extract an explanation from some reports. Evidence for an improvement during live outages is still missing.

## How to reproduce

The [replay](../backend/scripts/evaluate_public.py) needs Python 3.10+ and a network connection. Run from the project root or inspect [GitHub Actions](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/public-evaluation.yml).

```sh
for cohort in holdout additional incidents; do
  python backend/scripts/evaluate_public.py --cohort "$cohort"
done
```

The evaluator retrieves individual reports from [GitHub Status](https://www.githubstatus.com/history), checks the incident ID and hashes the input text. If the provider edits a report the run stops for review. Each manifest stores identifiers, dates, category labels, rationales and hashes. The comparison uses the same messages for both versions. To reproduce the baseline, run the evaluator in a separate checkout with the three manifests and evaluator copied onto [3dde649](https://github.com/splash0047/Ai-Root-causeAnalyzer/tree/3dde649db1b56c7374aba4eefc1320ab9f9d7704).

## Results

| Cohort | Stage | Available | Missing | Previous first | New first | New top 3 | Wrong first | Abstained |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [July–August](../backend/scripts/github_holdout.json) · held out | Investigation | 47 | 2 | 9 | 9 | 9 | 1 | 37 |
| July–August | Final | 49 | 0 | 7 | 10 | 11 | 3 | 36 |
| [September–October](../backend/scripts/github_additional.json) · development | Investigation | 32 | 1 | 2 | 5 | 5 | 1 | 26 |
| September–October | Final | 33 | 0 | 8 | 30 | 31 | 2 | 1 |
| [October–December](../backend/scripts/github_incidents.json) · development | Investigation | 41 | 3 | 4 | 7 | 8 | 5 | 29 |
| October–December | Final | 44 | 0 | 22 | 37 | 40 | 3 | 4 |

- **Investigation** combines all updates marked investigating in publication order. This can include late mitigations or edits. It excludes titles, expected labels, monitoring updates and the final explanation.
- **Final** uses only the last resolved update. It may state the cause directly.
- **Scoring** uses one broad category per report assigned from the published outcome. A reviewer could reasonably select a different link in a failure chain. Missing text is excluded from the denominator. Abstentions remain in it. A wrong first choice can still appear in the top three.
- **Limits** include a single source, repeated incident types, a single labeling pass, and retrospective sampling. Public incident summaries lack the private telemetry available to responders. The benchmark scores the text ranker alone. The assistant, trace links and historical suggestions are outside its scope.

The original 44 came from a 50-report feed after excluding six unpublished, overlapping or out-of-scope entries. The next 37 non-overlapping records yielded 33 usable outcomes after excluding one unconfirmed impact, two unspecified infrastructure issues and one combined-report pointer. Both sets informed rule changes. The last 53 records were collected separately. The July–August rules were frozen before those outcomes were reviewed. Two combined-report pointers and two duplicate accounts of certificate outages were excluded before scoring. Separate outages with similar mechanisms remain in the sample. The published set should be treated as a regression check in future work.

## Workspace feedback

Resolve an incident and verify recovery with a note. If the cause is established, select it in **Confirmed cause**. Otherwise leave the choice blank. Reopening removes the confirmation. The system stores categories and timestamps in the workspace. No external inference service is involved.

- **First alert accuracy** uses the first received error for new incidents. A later event cannot replace the original prediction, even if it was empty. The window covers the latest 100 closures in 30 days and includes only production incidents with recorded predictions. The displayed denominator counts reviewed incidents, including abstentions. Review coverage is shown separately. Unreviewed cases can bias this score.
- **Historical lead** requires an explicit alert key and matching service and environment in the same workspace. Of the three most recent verified resolutions with notes, at least two must carry the same category confirmed before this incident and within the prior 90 days. Conflicting eligible confirmations suppress the lead. Automatic recoveries do not vote. Direct signals, a trace link or a recent deployment take precedence.
- The assistant cites the qualifying previous resolutions. A suggestion never verifies a new cause automatically. Operators can confirm an unrelated cause.

## Held-out cases

Each link opens the provider report. An arrow shows a changed first choice from baseline to current. A dash means the ranker abstained. The two entries marked missing have no investigation text. The label `other` keeps unsupported failure types in the denominator.

| Date and report | Assigned cause | Basis | Investigation | Final |
|---|---|---|---|---|
| [2026-08-31 · 7fxts6gmq5gr](https://www.githubstatus.com/incidents/7fxts6gmq5gr) | provider | Model vendor degradation | — | provider |
| [2026-08-26 · 5bn0vk444m1w](https://www.githubstatus.com/incidents/5bn0vk444m1w) | saturation | Concentrated workload delayed storage | — | — |
| [2026-08-27 · tx9qn4khd664](https://www.githubstatus.com/incidents/tx9qn4khd664) | provider | Model service failure outside platform | provider | — |
| [2026-08-26 · kfspvrz14xr0](https://www.githubstatus.com/incidents/kfspvrz14xr0) | timeout | Repository partition stopped responding in time | — | saturation → — |
| [2026-08-26 · y1t7p9fzrlj2](https://www.githubstatus.com/incidents/y1t7p9fzrlj2) | saturation | Write load exceeded primary throughput | — | — |
| [2026-08-24 · lyppgxbq1nyk](https://www.githubstatus.com/incidents/lyppgxbq1nyk) | io | Device failure on runner assignment node | — | — |
| [2026-08-24 · wt3hjqcrczfg](https://www.githubstatus.com/incidents/wt3hjqcrczfg) | provider | External model degraded | provider | — |
| [2026-08-21 · wms44hv62t3p](https://www.githubstatus.com/incidents/wms44hv62t3p) | config | Load balancer change activated defect | missing | — |
| [2026-08-20 · bhbcjn4n3jzp](https://www.githubstatus.com/incidents/bhbcjn4n3jzp) | database | Cloud database lost regional availability | — | database → — |
| [2026-08-18 · gx7js8bd0jpz](https://www.githubstatus.com/incidents/gx7js8bd0jpz) | access | New certificate was never activated | — | — |
| [2026-08-17 · zkxwbgr0cnmx](https://www.githubstatus.com/incidents/zkxwbgr0cnmx) | application | Retry bug amplified client demand | access | network → config |
| [2026-08-13 · pf25whpq58hh](https://www.githubstatus.com/incidents/pf25whpq58hh) | config | Temporary setting left in place | — | — |
| [2026-08-13 · 24t8gsgqx2qb](https://www.githubstatus.com/incidents/24t8gsgqx2qb) | provider | Model vendor unavailable | provider | — |
| [2026-08-13 · k8vbzwqjkxzn](https://www.githubstatus.com/incidents/k8vbzwqjkxzn) | saturation | Deletion workload overwhelmed shared database | — | — |
| [2026-08-12 · lsvy8xsf0gxv](https://www.githubstatus.com/incidents/lsvy8xsf0gxv) | saturation | Unusual traffic overwhelmed request handlers | — | — |
| [2026-08-12 · 76t89hbfb09h](https://www.githubstatus.com/incidents/76t89hbfb09h) | database | Migration dropped indexes still in use | — | — |
| [2026-08-11 · vm1w8zq95wkt](https://www.githubstatus.com/incidents/vm1w8zq95wkt) | saturation | Resource contention at one site | — | — |
| [2026-08-10 · 1t7x65n7kvt1](https://www.githubstatus.com/incidents/1t7x65n7kvt1) | release | Publishing change broke model discovery | — | — |
| [2026-08-10 · s19bth7wzkf7](https://www.githubstatus.com/incidents/s19bth7wzkf7) | release | JavaScript rollout broke token form | — | — |
| [2026-08-06 · qcvjkzcs7j74](https://www.githubstatus.com/incidents/qcvjkzcs7j74) | release | Pod replacement during deployment | — | — |
| [2026-08-06 · 1xqvzyv99skw](https://www.githubstatus.com/incidents/1xqvzyv99skw) | config | Configuration reduced deployment capacity | — | — → config |
| [2026-08-05 · 9wzhl5jr80jt](https://www.githubstatus.com/incidents/9wzhl5jr80jt) | config | Rate limits applied too broadly | — | — |
| [2026-08-03 · 7s119p1yxttr](https://www.githubstatus.com/incidents/7s119p1yxttr) | saturation | Increased polling exceeded lookup quota | — | — |
| [2026-08-01 · sj1tzyrx599x](https://www.githubstatus.com/incidents/sj1tzyrx599x) | provider | External model degradation | provider | — → provider |
| [2026-08-01 · kk183dslzdzd](https://www.githubstatus.com/incidents/kk183dslzdzd) | provider | External model failure | provider | provider |
| [2026-07-30 · 9tpgqq1h4bs7](https://www.githubstatus.com/incidents/9tpgqq1h4bs7) | provider | External model failure | provider | provider |
| [2026-07-29 · dsrfymph7my0](https://www.githubstatus.com/incidents/dsrfymph7my0) | provider | External model degradation | — | — → provider |
| [2026-07-29 · 75g5xmzptjqb](https://www.githubstatus.com/incidents/75g5xmzptjqb) | memory | Insufficiently sized workers exhausted memory | — | memory → saturation |
| [2026-07-27 · fmmsrcg5x638](https://www.githubstatus.com/incidents/fmmsrcg5x638) | host | Isolated unhealthy server group | — | — |
| [2026-07-25 · vv9vvksmj4s9](https://www.githubstatus.com/incidents/vv9vvksmj4s9) | provider | External model failure | provider | provider |
| [2026-07-25 · s65j9gslmfm8](https://www.githubstatus.com/incidents/s65j9gslmfm8) | cache | Redis region degraded during maintenance | — | — |
| [2026-07-24 · jxd617hfwfq8](https://www.githubstatus.com/incidents/jxd617hfwfq8) | database | Schema backfill affected pull requests | — | — |
| [2026-07-24 · yjysg0xrl67m](https://www.githubstatus.com/incidents/yjysg0xrl67m) | network | Loss of paths between zones | — | — |
| [2026-07-24 · 594m87r8sw13](https://www.githubstatus.com/incidents/594m87r8sw13) | release | Traffic protection update affected legitimate requests | missing | — → release |
| [2026-07-23 · zq3c1jst2vkq](https://www.githubstatus.com/incidents/zq3c1jst2vkq) | host | Worker never returned from maintenance | — | — |
| [2026-07-22 · 20frdtvv3yg6](https://www.githubstatus.com/incidents/20frdtvv3yg6) | other | Unhealthy provisioning dependency | — | — |
| [2026-07-21 · g40zcbvchny4](https://www.githubstatus.com/incidents/g40zcbvchny4) | access | Changed SSH validation rejected keys | access | access → — |
| [2026-07-20 · fd7j2mw8xw94](https://www.githubstatus.com/incidents/fd7j2mw8xw94) | provider | External model failure | — | — |
| [2026-07-19 · 8vfyvq16hzh9](https://www.githubstatus.com/incidents/8vfyvq16hzh9) | access | Expired certificate prevented runner connections | — | — → access |
| [2026-07-16 · gxycch3076xk](https://www.githubstatus.com/incidents/gxycch3076xk) | release | Infrastructure change misclassified healthy backends | — | — |
| [2026-07-16 · 0f6hndclsk21](https://www.githubstatus.com/incidents/0f6hndclsk21) | provider | External inference degradation | provider | — → provider |
| [2026-07-16 · d35pngcy6sb9](https://www.githubstatus.com/incidents/d35pngcy6sb9) | provider | External search dependency failed | — | — |
| [2026-07-14 · ydpk76bj34z8](https://www.githubstatus.com/incidents/ydpk76bj34z8) | release | Webhook pipeline rollout lost records | — | — |
| [2026-07-14 · dfpfsngcwywf](https://www.githubstatus.com/incidents/dfpfsngcwywf) | saturation | Abusive demand consumed available capacity | — | — |
| [2026-07-13 · q27ttsnp0x4g](https://www.githubstatus.com/incidents/q27ttsnp0x4g) | config | Stale thresholds scaled service down | — | — → release |
| [2026-07-09 · cstx3v63mklm](https://www.githubstatus.com/incidents/cstx3v63mklm) | other | Provisioning dependency unhealthy | — | — |
| [2026-07-07 · fz9sdc2q008p](https://www.githubstatus.com/incidents/fz9sdc2q008p) | release | Recent change produced downstream errors | — | — |
| [2026-07-02 · 5bnwwg9tzd4q](https://www.githubstatus.com/incidents/5bnwwg9tzd4q) | saturation | Demand exceeded processing capacity | — | — |
| [2026-07-01 · rl7f90w0n0gq](https://www.githubstatus.com/incidents/rl7f90w0n0gq) | cache | Cached entitlement persisted across month boundary | — | — |
