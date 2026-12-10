# clinical-posttrain

Post-train a small open model on public medical QA (SFT, then DPO or GRPO), evaluate
every checkpoint, and find out which evals can be trusted during training.

The questions this project answers:

- **Noise.** How much does each eval move between seeds and between resamples of its
  items, and what is the smallest change it can detect?
- **Eval mix.** Which evals agree, which are redundant, which saturate, and what is the
  smallest subset that predicts the full score?
- **Regressions.** When a score drops between checkpoints, is it the data, the training
  step, or eval noise?
- **Contamination.** How much of each public test set overlaps the training corpus,
  before and after decontamination?

Checkpoint scores come from [clinical-eval](https://github.com/motazalqaoud/clinical-eval),
so every number carries an interval and a detectable difference.

> Status: early development (v0.0.1). Working and tested: the data pipeline (filter,
> dedup, decontaminate, deterministic split, SHA-256 manifest), the n-gram
> contamination check, and checkpoint alerts that fire only when a drop is larger than
> the eval's detectable difference. Next: corpus and base model choice (licence checks
> first), then the SFT stage.

## Install

```bash
git clone https://github.com/motazalqaoud/clinical-posttrain && cd clinical-posttrain
pip install -e ".[dev]"          # pipeline, checks, tests
pip install -e ".[train,eval]"   # on a GPU machine
pytest
```

## Use

```bash
# Build a versioned training set, decontaminated against the eval sets
clinical-posttrain data corpus.jsonl --eval medqa_test.jsonl pubmedqa_test.jsonl \
  --config configs/data.yaml --out data/processed/v1

# How much of each eval set overlaps a corpus
clinical-posttrain contamination corpus.jsonl --eval medqa_test.jsonl

# Drops between checkpoints that are larger than eval noise
clinical-posttrain alerts runs/<run>/evals --fail
```

## Scope

Public data and open models only, about 1 to 3B parameters. No pretraining, no
clinical deployment claims, no credentialed datasets.

## License

MIT
