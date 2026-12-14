# clinical-posttrain

[![ci](https://github.com/motazalqaoud/clinical-posttrain/actions/workflows/ci.yml/badge.svg)](https://github.com/motazalqaoud/clinical-posttrain/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)

Post-train a small open model on public medical QA (SFT, then DPO or GRPO), evaluate
every checkpoint, and find out which evals can be trusted during training.

The questions this project answers:

- **Noise.** How much does each eval move between seeds and between resamples of its
  items, and what is the smallest change it can detect from one checkpoint to the next?
- **Eval mix.** Which evals agree, which are redundant, which saturate, and what is the
  smallest subset that predicts the full score?
- **Regressions.** When a score drops between checkpoints, is it the data, the training
  step, or eval noise?
- **Contamination.** How much of each public test set overlaps the training corpus,
  before and after decontamination?

Checkpoint scores come from [clinical-eval](https://github.com/motazalqaoud/clinical-eval),
so every number carries an interval, a seed spread and a detectable difference.

> Status: v0.1.0. The whole loop is written and tested end to end on a tiny offline
> model: data pipeline, SFT, DPO and GRPO stages, checkpoint scoring (once or while
> training runs), noise and eval-mix analysis, paired regression alerts with a trace to
> the training data, contamination before and after, data card and dashboard. Next:
> the base model and corpus (licence checks first), then the first real run.

## How it fits together

```
public QA sets ──qa──> common format ──data──> filtered, deduplicated, decontaminated,
                                               split, hashed  (manifest.json, data card)
                                                   │
                         ┌──────── train sft ──────┤
                         │   train dpo / grpo      │   every stage saves >= 10 checkpoints
                         ▼                         │   and logs what it trained on
runs/<run>/<stage>/checkpoint-<step> ──eval──> runs/<run>/evals/<step>/<eval>/results.json
                                                   │
                                     report: noise, eval mix, alerts, traces, dashboard
```

## Install

```bash
git clone https://github.com/motazalqaoud/clinical-posttrain && cd clinical-posttrain
pip install -e ".[dev]"                # pipeline, analysis, tests
pip install -e ".[dev,train,eval]"     # training and checkpoint scoring (GPU machine)
pytest -m "not slow"                   # fast tests
pytest -m slow                         # the whole loop on a tiny model, CPU, ~1 min
```

## Try the whole loop offline

A tiny random model, a word-level tokenizer and synthetic questions; no downloads, no
GPU. The numbers mean nothing about medicine; they show the machinery works.

```bash
clinical-posttrain smoke-setup --out smoke
clinical-posttrain qa smoke/data/qa_train.jsonl --format mcqa --with-text --out smoke/qa_text.jsonl
clinical-posttrain data smoke/qa_text.jsonl --eval smoke/data/eval_mcqa.jsonl \
  --config configs/smoke/data.yaml --out smoke/processed
for s in sft dpo grpo; do clinical-posttrain train configs/smoke/$s.yaml; done
clinical-posttrain eval runs/smoke --evals configs/smoke/eval.yaml configs/smoke/eval-half.yaml \
  --system configs/smoke/system.yaml
open runs/smoke/report/dashboard.html     # and runs/smoke/report/report.md
```

![Dashboard from the offline smoke run](docs/smoke-dashboard.png)

*The dashboard from the smoke run: score and 95% interval at every checkpoint across
SFT, DPO and GRPO. The red point is a drop larger than the paired detectable difference,
caught at the switch to DPO. Tiny random model, synthetic data: the numbers carry no
medical meaning.*

## The real run

**1. Data.** Download each licence-checked set, convert it, and build the training
split decontaminated against every eval set:

```bash
clinical-posttrain fetch <hf-dataset-id> --split train --out data/raw/medmcqa_train.jsonl
clinical-posttrain qa data/raw/medmcqa_train.jsonl --format medmcqa --with-text \
  --out data/interim/medmcqa_train.jsonl
clinical-posttrain qa data/raw/medqa_test.jsonl --format medqa --out data/evals/medqa_test.jsonl
clinical-posttrain data data/interim/medmcqa_train.jsonl --eval data/evals/*.jsonl \
  --config configs/data.yaml --out data/processed/qa-v1
clinical-posttrain contamination data/interim/medmcqa_train.jsonl --eval data/evals/*.jsonl \
  --after data/processed/qa-v1/train.jsonl --out runs/v1/contamination.json
clinical-posttrain data-card data/processed/qa-v1/manifest.json --name clinical-qa-v1 \
  --contamination runs/v1/contamination.json --out data/processed/qa-v1/README.md
```

Converters exist for MedMCQA, MedQA, PubMedQA and the clinical-eval format. Topic
exclusions are read from `configs/exclude_topics.local.yaml` (not committed); the
manifest and data card record only how many terms there were and how many records they
removed.

**2. Training.** Fill the TODOs in `configs/sft.yaml` and `configs/grpo.yaml` (or
`dpo.yaml`), check the plan, then train:

```bash
clinical-posttrain plan configs/sft.yaml      # steps, checkpoint cadence, cost vs the cap
clinical-posttrain train configs/sft.yaml
clinical-posttrain train configs/grpo.yaml    # starts from the SFT model (model: stage:sft)
```

A paid run will not start without `budget.cap_usd` and a GPU price in the config (or
`local: true` for your own GPU). SFT and DPO read a pre-shuffled order front to back and
write it to `data_order.jsonl`, so the examples behind any step are known; GRPO writes
every scored completion with its step to `rollouts.jsonl`.

**3. Evals during training.** In a second terminal while training runs:

```bash
clinical-posttrain eval runs/v1 --evals configs/evals/*.yaml --system configs/eval-system.yaml --watch
```

Each new checkpoint is scored on every eval (loaded once per checkpoint), and
`runs/v1/report/dashboard.html` refreshes itself. Step 0 is the starting model; steps
continue across stages.

**4. Findings.**

```bash
clinical-posttrain alerts runs/v1/evals --fail          # drops beyond paired eval noise
clinical-posttrain trace runs/v1 medqa 1200 1300        # is it noise, where, what was trained
clinical-posttrain report runs/v1                       # report.md, analysis.json, dashboard.html
```

## Reproduce experiment v1

`experiments/v1/run.py` produces every result in one run on one GPU: data and
contamination report, baselines (Qwen2.5 0.5B, 1.5B and 7B Instruct and a random
guesser on MedQA, PubMedQA and MedMCQA dev), SFT then GRPO of Qwen2.5-1.5B-Instruct on
decontaminated MedMCQA train, every checkpoint scored on all three sets, the report and
a results table. It adapts to the GPU (bf16 or fp16, LoRA under 30 GB) and skips steps
already done if restarted.

```bash
python experiments/v1/run.py --work work-v1 --preflight   # every step in miniature
python experiments/v1/run.py --work work-v1               # the real run
python experiments/v1/run.py --work /tmp/v1 --smoke --allow-no-filter   # offline, CPU
```

On a Slurm cluster, from the folder holding both repositories:
`bash clinical-posttrain/scripts/slurm/setup.sh` once on a login node, then
`bash clinical-posttrain/scripts/slurm/submit.sh` (a preflight job, then the full run
if it passes). Results: `work-v1/RESULTS.md` and `work-v1/results-v1.tgz` (no weights,
machine paths removed).

## What the analysis computes

| Question | Method |
| --- | --- |
| Is a step-to-step drop real? | Paired detectable difference on the shared items (alpha 0.05, power 0.8), exact sign test on items that moved, seed spread at both steps |
| How noisy is each eval? | Interval width, seed spread, unpaired and paired detectable differences, signal to noise over the run, real changes out of all changes |
| Which evals agree? | Spearman correlation across checkpoints; pairs above 0.9 flagged as redundant |
| Has an eval saturated? | Recent scores at the ceiling, or no change beyond its detectable difference over the last third of the run |
| Smallest useful eval set | Greedy forward selection, leave-one-out R^2 against the mean of all evals |
| What caused a drop? | Item flips by category, examples trained in the window by category, rollout rewards and loss in the window |
| Contamination | 13-gram overlap of each eval item with the raw and the cleaned corpus (streams the corpus, holds only eval n-grams in memory) |

## Scope

Public data and open models only, about 1 to 3B parameters. No pretraining, no
clinical deployment claims, no credentialed datasets. Scores on question answering are
not clinical outcomes.

## Citation

If you use this software, please cite it; GitHub's "Cite this repository" button reads
[`CITATION.cff`](CITATION.cff).

## License

MIT
