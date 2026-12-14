# Configs

- `data.yaml`: data pipeline settings (length, language, n-gram size, split).
- `sft.yaml`, `dpo.yaml`, `grpo.yaml`: the real training stages. TODOs: base model,
  parameter count, compute cap and GPU price. A paid run refuses to start until the cap
  is set; `clinical-posttrain plan <config>` shows steps, checkpoints and cost first.
- `evals/`: clinical-eval configs used to score every checkpoint; `eval-system.yaml`
  for how checkpoints are decoded.
- `smoke/`: a complete offline run on a tiny random model (CPU, about a minute).
- `exclude_topics.local.yaml`: private topic list, not committed. `clinical-posttrain
  data` reads it by default; manifests and data cards record only its size and hash.
