---
title: Rootcause Model Lab
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Rootcause Model Lab

[Open Rootcause](https://splash0047.github.io/Ai-Root-causeAnalyzer/) · [API guide](https://github.com/splash0047/Ai-Root-causeAnalyzer/blob/main/docs/guide.md#optional-model-lab) · [Source](https://github.com/splash0047/Ai-Root-causeAnalyzer)

This Space runs incident intake, investigation, background deliveries and optional XGBoost and SHAP experiments. It restores encrypted snapshots from a private bucket at startup. Read the [monitoring and recovery guide](https://github.com/splash0047/Ai-Root-causeAnalyzer/blob/main/docs/operations.md#hosted-recovery) for service limits. The public [health endpoint](https://splash0047-rca-backend.hf.space/health) reports readiness. Experiments and history require a workspace key.

The browser workspace handles dataset comparisons, GitHub Actions inspection and stack traces independently. Those inputs stay outside this service.
