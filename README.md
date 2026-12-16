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

> Status: v0.5.0. Real results from seven post-training runs (1.5B and 7B), two
> training seeds for the best recipe, and a PubMed corpus pipeline checked against
> ground truth. The full write-up is [docs/report.md](docs/report.md).

## Results

**Best recipe (v2b): Qwen2.5-1.5B-Instruct, SFT on MedQA and MedMCQA training
questions, then GRPO.** Final checkpoints (not selected ones) from two training seeds;
3 eval seeds each; change is paired against the starting model on the same items.

| Eval set | Start | Seed 0 final | Seed 1 final | Change, mean of 2 seeds (95% CI) |
| --- | --- | --- | --- | --- |
| MedMCQA dev, 936 items | 0.436 | 0.480 (+0.044) | 0.480 (+0.044) | **+0.044** [+0.025, +0.064] |
| MedQA USMLE test, 833 items, held out | 0.483 | 0.522 (+0.040) | 0.507 (+0.024) | **+0.032** [-0.002, +0.053] |
| PubMedQA, 829 items, held out | 0.665 | 0.665 (-0.001) | 0.651 (-0.015) | -0.008 [-0.017, +0.003] |

- **The in-distribution gain replicates exactly:** +0.044 on MedMCQA dev in both seeds,
  beyond the paired detectable difference (0.037).
- **Held-out MedQA improves in both seeds, by a smaller and less certain amount.** Seed 0:
  +0.040 [+0.006, +0.061], 122 items better and 78 worse (sign test p = 0.002). Seed 1:
  +0.024 [-0.011, +0.046], 114 better and 83 worse (p = 0.03). Averaged, +0.032 with an
  interval that just reaches zero: a likely but not yet established gain. Qwen2.5-7B
  scores 0.604 on the same items.
- **No transfer to PubMedQA**, a reading-comprehension task unlike the exam questions
  trained on.
- **Seed matters at this scale.** Same data and recipe, different training seed: MedQA
  ended 0.015 apart, about half the gain. One training run is not enough evidence for
  a held-out improvement of this size.

## Experiments

Same eval sets, seeds and analysis in every run; one A100 80GB (v4: two).

| Run | Recipe | MedQA change | PubMedQA change | MedMCQA dev change | Time |
| --- | --- | --- | --- | --- | --- |
| v1 | SFT on 20k MedMCQA answers (lr 1e-5), GRPO on 2k prompts (lr 1e-6) | -0.014 (detectable 0.038) | -0.012 (0.024) | +0.004 (0.035) | 67 min incl. baselines |
| v2a | GRPO only, 4k MedQA + MedMCQA prompts (lr 5e-6) | +0.002 (0.025) | -0.003 (0.012) | +0.015 (0.028) | 32 min |
| v2b, seed 0 | SFT on 13k MedQA + MedMCQA (2 epochs), then the v2a GRPO | +0.040 (0.038) | -0.001 (0.023) | +0.044 (0.038) | 61 min |
| v2b, seed 1 | same, training seed 1 | +0.024 (0.039) | -0.015 (0.023) | +0.044 (0.038) | 59 min |
| v3 | GRPO from the base model with brief reasoning before 'Answer: X' (vLLM, up to 512 tokens) | +0.020 (0.019) | +0.008 (0.008) | +0.022 (0.019) | 46 min |
| v3b | 7B-written reasoning (rejection sampled), SFT, then GRPO rewarding 25 to 250 words of reasoning, KL 0.04 | +0.012 (0.038) | +0.016 (0.030) | +0.023 (0.034) | 2 h |
| v4 | v2b recipe on Qwen2.5-7B-Instruct, LoRA rank 64, data-parallel on 2 GPUs | +0.033 (0.045) | **+0.033 (0.032)** | +0.042 (0.046) | 2.5 h |

![Final change vs start for every run, with each comparison's detectable difference](docs/figures/experiments.png)

Changes are final checkpoint minus start; in brackets, the paired detectable
difference (alpha 0.05, power 0.8). What changed from v1 to v2b: MedQA training
questions added (v1 trained on MedMCQA only), and GRPO at five times the learning rate
on twice the prompts. GRPO alone (v2a) was not enough: its best checkpoint gained
+0.034 on MedMCQA dev (step 150) but nothing on the held-out sets, and the gain faded
by the end. SFT on the exam style first, then GRPO, is what moved held-out accuracy.
v3 changes are measured under the reasoning prompt, against the starting model under
that prompt (MedQA 0.439, PubMedQA 0.680, MedMCQA dev 0.415). Its small gains are real,
but the policy learned to skip the reasoning: mean completion length fell from about 60
tokens to under 10, so it ends up answering directly, and still below the letter-prompt
scores. Rewarding only the final answer does not keep a 1.5B model reasoning; the
reasoning prompt itself scores lower than the letter prompt at this size (0.439 vs 0.483),
while 7B gains from it (0.621 vs 0.604).

v3b fixed the collapse but not the accuracy. Training the 1.5B model on 7,688
rejection-sampled 7B reasoning traces, then rewarding 25 to 250 words of reasoning with
a KL penalty, kept the reasoning (16 words before the answer at the start, 56 after
SFT, 62 at the end), but no score moved beyond noise and all stayed below the letter
prompt. At this size the reasoning survives without paying for itself.

![v3b: words of reasoning and MedQA accuracy at every checkpoint](docs/figures/v3b-reasoning.png)

v4 runs the v2b recipe on Qwen2.5-7B-Instruct (start: MedQA 0.604, PubMedQA 0.734,
MedMCQA dev 0.562) with LoRA instead of full fine-tuning, so its checkpoints fit the disk.
SFT did the work: MedQA 0.633, PubMedQA 0.762, MedMCQA dev 0.606 at the end of SFT. GRPO
then added noise rather than accuracy: scores swung by up to 0.067 between consecutive
checkpoints (PubMedQA 0.767 to 0.700 to 0.761 at steps 1063, 1113, 1163) and ended about
where SFT left them. Unlike at 1.5B, PubMedQA improved at 7B, the only change beyond its
detectable difference at the final checkpoint; the best checkpoint on dev (step 963) also
passed on MedMCQA dev (+0.051, detectable 0.043).

![v4: every 7B checkpoint on all three eval sets](docs/figures/v4-checkpoints.png)

## What the runs say about evaluating during training

1. **Pairing makes step-to-step monitoring possible.** Between consecutive checkpoints
   the paired detectable difference is 0.006 to 0.013, against 0.064 to 0.069 when
   checkpoints are treated as independent systems: 5 to 11 times smaller.
2. **A real regression, caught and traced (v1).** In the first 62 SFT steps PubMedQA fell
   0.025 (paired detectable 0.023; 122 items worse, 69 better, p = 0.0002) while loss
   fell from 1.10 to 0.36 on 1,984 MedMCQA examples. It recovered by step 186. An
   unpaired check would have missed it. Every SFT stage showed the same early dip.
3. **Gains on the training distribution can fail to transfer.** v2a's validation gain
   on MedMCQA dev never appeared on MedQA or PubMedQA, which is why checkpoints are
   picked on a validation set and reported on held-out ones.
4. **Eval agreement depends on whether training moves the model.** When it barely did
   (v1), MedQA and MedMCQA dev ranked checkpoints differently (Spearman 0.45); when it
   did (v2b), they agreed almost perfectly (0.92, redundant for this run) while
   PubMedQA followed less closely (0.74 to 0.79).
5. **Decontamination needs to ignore stock phrasing.** Removing any training question
   that shares a 13-word sequence with an eval item dropped 2,034 MedQA training
   questions; most shared only boilerplate ("which of the following is the most
   appropriate next step in management"). Ignoring sequences found in more than two eval
   items dropped 1,493, and the item-level check still found no contaminated eval item.
6. **A reward can keep a behaviour without making it useful (v3, v3b).** Accuracy alone
   missed the v3 collapse (replies fell from about 60 tokens to under 10 while scores
   rose); in v3b the reasoning was kept and accuracy did not move. Behaviour and outcome
   need their own metrics.
7. **The detectable difference grows as the model drifts.** Step to step it is about
   0.01; against the starting model after a full run it is 0.008 to 0.046. A run that
   changes the model more needs a larger effect to show anything, which is part of why
   7B gains of +0.033 to +0.042 are not all beyond noise.

**Data.** MedMCQA train: 182,822 questions; the topic filter removed 12,280,
duplicates 16,332, eval overlap 156. MedQA train: 10,178; topic filter 3,692, eval
overlap 1,493. Eval items overlapping raw training data before cleaning: MedQA test 11
of 1,273 (against MedQA train), MedMCQA dev 5 of 1,000; after cleaning, none.

**PubMed corpus.** A streaming pipeline (`clinical-posttrain pubmed-fetch` and
`corpus`) parses PubMed baseline XML and removes non-English records, retraction and
erratum notices, excluded topics, length outliers, exact duplicates, near duplicates
(MinHash LSH, estimated Jaccard 0.8 or more) and anything sharing a 13-gram with an eval
item, then writes versioned, hashed shards and a data card. On 100 baseline files spread
over all of PubMed: 2,127,464 abstracts in, 1,726,906 kept, 76 minutes on four CPU cores.
73 PubMedQA items overlapped the raw corpus and none the cleaned one. Because PubMedQA
items carry the PMID of their source abstract, the filter was checked against ground
truth: all 74 source abstracts that reached the contamination check were removed. A first
run on the first 100 files found almost no overlap only because those files hold
1970s to 1990s papers; the baseline is ordered by PMID, so a sample must be spread out.
The text itself is not redistributed.

![PubMed corpus: abstracts removed at each stage](docs/figures/corpus.png)

## How it fits together

```mermaid
flowchart TD
    subgraph data["Data (src/clinical_posttrain/data)"]
        qa["Public QA sets<br/>MedMCQA, MedQA, PubMedQA"] --> conv["Converters<br/>one common format"]
        pm["PubMed baseline XML"] --> corpus["Corpus pipeline<br/>language, notices, topics, length,<br/>exact + MinHash dedup"]
        conv --> clean["QA pipeline<br/>topic filter, dedup"]
        clean --> decon["13-gram decontamination<br/>against every eval set"]
        corpus --> decon
        decon --> man["Versioned splits and shards<br/>manifest.json, data card, hashes"]
    end
    subgraph train["Training (src/clinical_posttrain/train)"]
        man --> sft["SFT"] --> rl["GRPO or DPO<br/>rewards: correctness, format, reasoning"]
        sft -.->|data_order.jsonl| log["What each step trained on"]
        rl -.->|rollouts.jsonl| log
        sft --> ck["10+ checkpoints per stage<br/>1 or more GPUs"]
        rl --> ck
    end
    subgraph evals["Evaluation (src/clinical_posttrain/evals + clinical-eval)"]
        ck --> score["clinical-eval scores every checkpoint<br/>3 seeds, held-out sets"]
        score --> tl["Timeline, paired comparisons,<br/>detectable differences"]
        tl --> alerts["Alerts: drops beyond noise"]
        tl --> mix["Eval mix: agreement, redundancy,<br/>saturation, smallest subset"]
        alerts --> trace["Regression trace<br/>noise vs data vs step"]
        log --> trace
    end
    alerts --> rep["report.md, analysis.json,<br/>dashboard.html"]
    mix --> rep
    trace --> rep
```

| Folder | Contents |
| --- | --- |
| `src/clinical_posttrain/data` | QA converters, QA pipeline, PubMed download and parser, streaming corpus pipeline, MinHash near-dedup, contamination checks, data cards |
| `src/clinical_posttrain/train` | TRL stage runner (SFT, DPO, GRPO; multi-GPU safe), prompt formats shared with clinical-eval, rewards, GPU budget check |
| `src/clinical_posttrain/evals` | Checkpoint discovery and scoring, timelines and paired alerts, noise, eval mix, regression trace |
| `src/clinical_posttrain/report` | Analysis, Markdown report, self-refreshing HTML dashboard |
| `experiments/v1` to `v4` | One driver per experiment; each reruns end to end and skips finished steps |
| `docs/` | The write-up ([report.md](docs/report.md)) and the figures in this README |
| `configs/`, `scripts/slurm/` | Stage, data and eval configs; cluster submission scripts |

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

## Reproduce the experiments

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
python experiments/v2/run.py --work work-v2 --reuse-baselines work-v1/baselines \
  --v1-run work-v1/runs/v1                                # v2a and v2b
python experiments/v2/run.py --work work-v2 --seed 1 ...  # second training seed (v2b-s1)
python experiments/v3/run.py --work work-v3 --data-from work-v2/data   # reasoning GRPO (vLLM)
python experiments/v3b/run.py --work work-v3b --data-from work-v3/data \
  --sft-from work-v2/data/train_sft_v2.jsonl --baselines-from work-v3/baselines
python experiments/v4/run.py --work work-v4 --data-from work-v2/data --gpus 2   # 7B
clinical-posttrain pubmed-fetch --files 100 --spread --out pubmed/baseline
clinical-posttrain corpus pubmed/baseline --eval work-v2/data/evals/*.jsonl --out pubmed/corpus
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
