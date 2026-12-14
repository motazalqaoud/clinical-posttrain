# Changelog

## 0.1.0 (2026-12-13)

- QA converters (MedMCQA, MedQA, PubMedQA, clinical-eval format) and `fetch`.
- Pipeline: English filter; manifests record only the size and hash of the topic list.
- SFT, DPO and GRPO stages with TRL: fixed example order, GRPO rollout log, at least
  `min_checkpoints` saves per stage, global steps across stages.
- Cost check against a hard cap before any paid run; `plan` command.
- Checkpoint scoring with clinical-eval, once or in watch mode.
- Paired step-to-step alerts, noise table, eval mix, regression trace.
- Streaming contamination check before and after decontamination; data card.
- Markdown report and self-contained HTML dashboard.
- Offline smoke run on a tiny random model, run in CI.

## 0.0.1 (2026-12-09)

- Data pipeline, n-gram contamination check, checkpoint alerts.
