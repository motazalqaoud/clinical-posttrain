# Changelog

## 0.5.0 (2026-12-16)

- Experiment v3b: rejection-sampled 7B reasoning traces, SFT, then GRPO with a reward
  that requires reasoning and a KL penalty. Reasoning kept; accuracy within noise.
- Experiment v4: the v2b recipe on Qwen2.5-7B-Instruct with LoRA, data-parallel on two
  GPUs. Training stages are safe to run under `accelerate launch`.
- Streaming PubMed corpus pipeline: baseline download (spread sampling), language,
  notice, topic and length filters, exact and MinHash near deduplication, 13-gram
  decontamination, versioned shards and data card, with a PMID ground-truth check.
- docs/report.md: the write-up of every run.

## 0.4.0 (2026-12-14)

- v2b repeated with a second training seed: MedQA +0.024 (seed 1) vs +0.040 (seed 0);
  mean +0.032, CI -0.002 to +0.053. MedMCQA dev +0.044 in both seeds. Results report both.
- Experiment v3: reasoning GRPO with vLLM generation, final-answer and format rewards.
  Small real gains, but the model learned to drop its reasoning.
- Intermediate checkpoint weights are deleted after scoring (`--keep-checkpoints` keeps them).

## 0.3.0 (2026-12-14)

- Experiment v2: MedQA training questions added; GRPO at 5e-6 on 4,000 prompts; two arms.
  v2b (SFT then GRPO) raises held-out MedQA from 0.483 to 0.522 (paired CI +0.006 to +0.061).
- Decontamination can ignore n-grams shared by many eval items (stock exam phrasing).

## 0.2.0 (2026-12-14)

- Experiment v1 results: SFT then GRPO of Qwen2.5-1.5B-Instruct on decontaminated
  MedMCQA train, 22 checkpoints scored on three eval sets; one traced regression.
- Experiment driver and Slurm scripts; answers allowed 16 new tokens.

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
