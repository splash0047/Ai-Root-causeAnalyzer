# What can public incident updates tell us?

Rootcause replays public reports from [GitHub Status](https://www.githubstatus.com/history). The [manifest](../backend/scripts/github_incidents.json) contains identifiers, dates, analyst-assigned categories, short rationales and content hashes. The [replay script](../backend/scripts/evaluate_public.py) retrieves the original records by ID. Run it from the repository root with Python 3.10 or later, or use the [GitHub Actions replay](https://github.com/splash0047/Ai-Root-causeAnalyzer/actions/workflows/public-evaluation.yml).

```sh
python backend/scripts/evaluate_public.py
```

## Method

The snapshot spans October 30 to December 18, 2026. Of the 50 records available when sampled, six were omitted for an unpublished explanation, overlapping or repeated incidents, or scope. This is a convenience sample of one provider. One reviewer assigned a broad failure category from the provider explanation. A different reviewer might choose another link in a failure chain.

- **Investigation** uses only the text of updates marked investigating, in publication order. Later edits to these records are possible. The evaluator excludes the incident title, affected component list, expected label, mitigation and resolution fields. Three records lack investigating messages.
- **Retrospective** classifies the final resolved text, which can state the answer. This measures category extraction from a report. It cannot establish whether the cause could have been discovered during the incident.
- The first 26 reports informed rule development. Another 18 were scored after the rules were written. The additional set is small and was labeled by the same reviewer. All results include abstentions in the denominator when text exists. Missing inputs are excluded. Changed text stops the replay.

| Cohort | Investigation matches | No early diagnosis | Final report matches | No final diagnosis |
|---|---:|---:|---:|---:|
| Development | 2/23 | 18 | 17/26 | 6 |
| Additional | 2/18 | 16 | 5/18 | 10 |
| Combined | 4/41 | 34 | 22/44 | 16 |

These are public production narratives. There is no access to private telemetry, ground-truth traces or operator timelines. The low early coverage is a reason to collect spans, resource metrics and deployment signals before recommending a fix. Cases such as a failed host or a suspected configuration change may not map to a supported signature.

## Case audit

The first result shown is the highest-ranked signature. A dash means the ranker abstained. Dates below use the source record creation date.

| Report | Reviewer category | Early | Final |
|---|---|---|---|
| [2026-12-18 · clgx3d626whl](https://www.githubstatus.com/incidents/clgx3d626whl) | release | missing | — |
| [2026-12-17 · 0vblkkm11jp4](https://www.githubstatus.com/incidents/0vblkkm11jp4) | database | missing | database |
| [2026-12-16 · d3qyz0m9fr1n](https://www.githubstatus.com/incidents/d3qyz0m9fr1n) | access | — | access |
| [2026-12-13 · 3frb6d8ttxj6](https://www.githubstatus.com/incidents/3frb6d8ttxj6) | database | — | database |
| [2026-12-10 · t1q0vzcsl87y](https://www.githubstatus.com/incidents/t1q0vzcsl87y) | config | — | config |
| [2026-12-10 · 07jlls0lbzmr](https://www.githubstatus.com/incidents/07jlls0lbzmr) | release | — | — |
| [2026-12-10 · b88q5hs9vljn](https://www.githubstatus.com/incidents/b88q5hs9vljn) | dns | missing | network |
| [2026-12-07 · 53t083fsgv4t](https://www.githubstatus.com/incidents/53t083fsgv4t) | pool | — | pool |
| [2026-12-04 · v78mpshn6902](https://www.githubstatus.com/incidents/v78mpshn6902) | network | — | timeout |
| [2026-12-03 · 1hp0szvgfvx1](https://www.githubstatus.com/incidents/1hp0szvgfvx1) | provider | — | — |
| [2026-12-02 · 121bhnw0ptrb](https://www.githubstatus.com/incidents/121bhnw0ptrb) | saturation | — | — |
| [2026-12-02 · 4vb3myg6142y](https://www.githubstatus.com/incidents/4vb3myg6142y) | provider | — | provider |
| [2026-12-01 · r2ffm5ty5sfc](https://www.githubstatus.com/incidents/r2ffm5ty5sfc) | pool | — | pool |
| [2026-12-01 · 6j7gctcffjyj](https://www.githubstatus.com/incidents/6j7gctcffjyj) | config | — | — |
| [2026-12-01 · q0dkk20h8d4g](https://www.githubstatus.com/incidents/q0dkk20h8d4g) | network | — | network |
| [2026-11-29 · 0fj57jwq889s](https://www.githubstatus.com/incidents/0fj57jwq889s) | cache | — | cache |
| [2026-11-25 · m0wvf9pt3l0l](https://www.githubstatus.com/incidents/m0wvf9pt3l0l) | saturation | — | saturation |
| [2026-11-25 · qn8mfv6q5hlx](https://www.githubstatus.com/incidents/qn8mfv6q5hlx) | database | — | database |
| [2026-11-25 · 189rrqcfhc75](https://www.githubstatus.com/incidents/189rrqcfhc75) | saturation | provider | saturation |
| [2026-11-25 · m0wx9qml7yjh](https://www.githubstatus.com/incidents/m0wx9qml7yjh) | config | — | config |
| [2026-11-24 · d56dzxzzlw0b](https://www.githubstatus.com/incidents/d56dzxzzlw0b) | saturation | provider | saturation |
| [2026-11-19 · m310qbkfm3ww](https://www.githubstatus.com/incidents/m310qbkfm3ww) | access | — | — |
| [2026-11-19 · gp7nhc88bwv9](https://www.githubstatus.com/incidents/gp7nhc88bwv9) | provider | provider | provider |
| [2026-11-18 · 891rm8181xdf](https://www.githubstatus.com/incidents/891rm8181xdf) | config | provider | provider |
| [2026-11-16 · 2zfqmghmg3s3](https://www.githubstatus.com/incidents/2zfqmghmg3s3) | io | — | io |
| [2026-11-13 · 51drrqvsv66g](https://www.githubstatus.com/incidents/51drrqvsv66g) | provider | provider | provider |
| [2026-11-12 · gl7yhd7jx00v](https://www.githubstatus.com/incidents/gl7yhd7jx00v) | database | — | timeout |
| [2026-11-11 · dvy0t3mvh1lg](https://www.githubstatus.com/incidents/dvy0t3mvh1lg) | database | — | database |
| [2026-11-10 · hnf21m9jkl3c](https://www.githubstatus.com/incidents/hnf21m9jkl3c) | saturation | — | — |
| [2026-11-09 · 6jm5k16vyhfg](https://www.githubstatus.com/incidents/6jm5k16vyhfg) | provider | provider | — |
| [2026-11-09 · tp8cghg7tlc4](https://www.githubstatus.com/incidents/tp8cghg7tlc4) | database | — | — |
| [2026-11-09 · xxb3l2bm76dr](https://www.githubstatus.com/incidents/xxb3l2bm76dr) | host | — | — |
| [2026-11-09 · c9px7cw2ghrs](https://www.githubstatus.com/incidents/c9px7cw2ghrs) | saturation | — | timeout |
| [2026-11-08 · pyynvrm1vskw](https://www.githubstatus.com/incidents/pyynvrm1vskw) | saturation | — | saturation |
| [2026-11-05 · pfbmpxxfq1cy](https://www.githubstatus.com/incidents/pfbmpxxfq1cy) | database | — | database |
| [2026-11-05 · t89g2q1800fr](https://www.githubstatus.com/incidents/t89g2q1800fr) | saturation | — | saturation |
| [2026-11-04 · xr3myzj7ms51](https://www.githubstatus.com/incidents/xr3myzj7ms51) | config | — | — |
| [2026-11-04 · smtdswd1h2w4](https://www.githubstatus.com/incidents/smtdswd1h2w4) | pool | — | — |
| [2026-11-04 · tc28c0wzrnpz](https://www.githubstatus.com/incidents/tc28c0wzrnpz) | saturation | — | — |
| [2026-11-03 · 13b6lyl8d7bz](https://www.githubstatus.com/incidents/13b6lyl8d7bz) | network | — | — |
| [2026-11-03 · rxlj89wpk7px](https://www.githubstatus.com/incidents/rxlj89wpk7px) | saturation | — | access |
| [2026-11-02 · db4x8hh362t8](https://www.githubstatus.com/incidents/db4x8hh362t8) | provider | provider | provider |
| [2026-10-30 · lyyfm7j4pkgl](https://www.githubstatus.com/incidents/lyyfm7j4pkgl) | network | — | — |
| [2026-10-30 · pwxsjgnvrk6b](https://www.githubstatus.com/incidents/pwxsjgnvrk6b) | network | — | — |
