# Engineering review

The original system coupled diagnosis to a synthetic nine-field loan classifier. The main workflow now reads existing model exports. A separate lab preserves the XGBoost experiments.

| Original failure | Change | Verification |
| --- | --- | --- |
| No way to investigate an existing model's exports | Shared browser worker and CLI engine with schema, distribution, coverage and group checks | CSV tests and the Wine integration check |
| An unlabeled batch could be described as performing within bounds | Unknown performance is explicit. Missing labels force uncertainty | Unlabeled drift regression test |
| Concurrent drift and accuracy loss could fall through to a healthy diagnosis without a positive substitution test | Report each observed signal independently | Lightweight combined-signal regression test |
| Predictions used zero-filled inputs while explanations used missing values | Consistent input preparation after checking the original data | Missing-value simulation and engine tests |
| Prediction drift used baseline labels in place of predictions | Compare model outputs from the same classifier in both windows | Lab initialization uses the reference feature matrix |
| Hash iteration and global RNG state affected repeatability | Order candidate features by observed shift and use per-call generators | Ordered candidates test and repeatable synthetic scenarios |
| Rejected feedback changed process-local weights for other requests | Separate feedback storage from fixed runtime policy | Repeated rejection regression test |
| API accepted unbounded history limits and saved raw input features | Key enforcement in production, bounded bodies, strict feature validation and no new raw feature retention | Guard, invalid payload and ingestion tests |
| Metrics loaded all ORM rows including input JSON | SQL aggregates and bounded history queries | Metrics and review tests |
| Blocking CPU and provider calls ran on the async event loop | Synchronous FastAPI handlers use the thread pool, and provider calls have timeout settings | Local API and browser smoke tests |

Outstanding work for a shared deployment includes per-user authorization, migration and retention policies, load tests, queued experiments, and independent incident evaluation. External providers, managed PostgreSQL and container hosting need deployment-specific checks.
