# How much can you trust an eval during post-training?

Motaz Alqaoud. December 2026.

## Summary

I post-trained small open models (Qwen2.5 1.5B and 7B Instruct) on public medical
exam questions and scored every training checkpoint on three held-out eval sets, with
the noise of each measurement estimated alongside the score. The goal was less to
build a better medical model than to ask a measurement question: when a number moves
during training, is it real?

Five findings:

1. **Paired comparisons are 8 to 11 times more sensitive than unpaired ones.** Scoring
   the same items at every checkpoint lets a step-to-step change of 0.006 to 0.013 be
   detected, where comparing two independent systems needs 0.064 to 0.069.
2. **One training run is not enough for a small gain.** The best recipe raised held-out
   MedQA by +0.040 with one training seed and +0.024 with another. Only the first was
   beyond the detectable difference; averaged over both, the 95% interval reaches zero.
3. **Checkpoint-level monitoring catches regressions that the end-of-run number hides.**
   A PubMedQA drop of 0.025 in the first 62 steps of one run was real (sign test
   p = 0.0002), traced to the training examples behind those steps, and recovered
   before the end of training.
4. **Some evals are redundant.** MedQA and MedMCQA dev ranked the checkpoints of the
   best run almost identically (Spearman 0.915); a smaller eval mix would have given
   the same decisions.
5. **Reward design decides what RL learns, measured or not.** With a final-answer reward,
   GRPO taught a 1.5B model to stop reasoning; accuracy rose slightly while the
   behaviour the prompt asked for disappeared. Only an eval that also measured reply
   length showed it. Rewarding the reasoning itself (v3b) kept it, but accuracy did not
   move: keeping a behaviour and making it useful are separate outcomes.

At 7B the same recipe gave larger gains (+0.03 to +0.05, mostly from SFT), but GRPO made
checkpoint scores swing by up to 0.067, and only some gains cleared a detectable
difference that itself grows as the model drifts. A 2.1M-abstract PubMed pipeline
removed every PubMedQA source abstract that reached its contamination check (74 of 74,
checked against PMIDs).

## Setup

**Models.** Qwen2.5-1.5B-Instruct for most runs; Qwen2.5-7B-Instruct for the scale run
(v4); Qwen2.5-0.5B and 7B as baselines.

**Eval sets.** MedQA USMLE test (833 of 1,273 items), PubMedQA labelled (829 of 1,000)
and 1,000 sampled MedMCQA dev items (936). A private topic exclusion list removes the
same items from every eval and training set. MedMCQA dev is the validation set used to
pick checkpoints; MedQA and PubMedQA are held out and only reported.

**Scoring.** Every checkpoint answers every item with 3 sampling seeds at temperature
0.7. A checkpoint's score is the mean over items and seeds with a 95% bootstrap
interval over items. Two checkpoints are compared on the same items: the paired
difference, its bootstrap interval, an exact sign test on the items that changed, and
the smallest difference the comparison can detect with 80% power,
(z₀.₉₇₅ + z₀.₈) · sd(d) / √n, where d is the per-item score difference.

**Training data.** MedMCQA and MedQA training questions, filtered, deduplicated and
decontaminated against every eval set with 13-gram overlap. Exam questions share stock
phrasing; ignoring n-grams found in more than two eval items kept 541 more MedQA
training questions while the item-level check still found no contaminated eval item
after cleaning (11 before).

**Training.** TRL: SFT, then GRPO with a correctness reward (and a small format
reward). Every checkpoint saved, scored and then deleted (only scores, logs and the
final model kept). Each step's training examples are recorded, so a change between
two checkpoints can be traced to the data seen in between.

## Experiments

| Run | Recipe | MedQA change | PubMedQA change | MedMCQA dev change |
| --- | --- | --- | --- | --- |
| v1 | SFT on 20k MedMCQA answers, GRPO lr 1e-6 | -0.014 (0.038) | -0.012 (0.024) | +0.004 (0.035) |
| v2a | GRPO only, lr 5e-6, 4k prompts | +0.002 | -0.003 | +0.015 |
| v2b seed 0 | SFT on 13k MedQA + MedMCQA, then v2a's GRPO | **+0.040** (0.038) | -0.001 (0.023) | **+0.044** (0.038) |
| v2b seed 1 | same, training seed 1 | +0.024 (0.039) | -0.015 (0.023) | **+0.044** (0.038) |
| v3 | GRPO with reasoning before the answer | **+0.020** (0.019) | **+0.008** (0.008) | **+0.022** (0.019) |
| v3b | 7B reasoning traces, SFT, GRPO with a reasoning reward and KL | +0.012 (0.038) | +0.016 (0.030) | +0.023 (0.034) |
| v4 | v2b recipe on 7B, LoRA, two GPUs | +0.033 (0.045) | **+0.033** (0.032) | +0.042 (0.046) |

Final checkpoint against the starting model; detectable difference in brackets; bold
when beyond it.

![Every run, final change and detectable difference](figures/experiments.png)

v3 and v3b are scored under the reasoning prompt and compared with the
starting model under that prompt.

## Findings in detail

### 1. Paired checkpoint comparisons are far more sensitive

The 95% intervals of a single checkpoint's score are about ±0.033 on MedQA. Read
naively, two checkpoints would need to differ by about 0.07 before the difference
could be trusted. Because every checkpoint answers the same items, most of that
variance (which items are hard) cancels: the detectable difference between consecutive
checkpoints was 0.006 to 0.009 in v1 and 0.008 to 0.013 in v2b. Against the starting
model, after the policy has drifted, it rises to 0.019 to 0.039. The practical rule:
report checkpoint deltas as paired comparisons on fixed items, with their own
detectable difference, not as overlapping intervals.

Seed noise (resampling at temperature 0.7) was small next to item noise: the seed
standard deviation was 0.001 to 0.011.

### 2. Training seed variance is as large as the effect

v2b raised held-out MedQA from 0.483 to 0.522 with training seed 0 (+0.040, CI
[+0.006, +0.061], 122 items better and 78 worse). The identical recipe with training
seed 1 ended at 0.507 (+0.024, CI [-0.011, +0.046]). Averaging the two runs item by
item gives +0.032, CI [-0.002, +0.053]. The in-distribution gain, by contrast, repeated
exactly (+0.044 on MedMCQA dev in both). Eval noise and training noise are different
things: the paired intervals above describe the first, and only repeated training runs
measure the second. For a gain of this size, at this scale, one run is not evidence.

### 3. A regression found, traced and explained

In v1, PubMedQA fell 0.025 between the start and step 62 of SFT (detectable 0.023;
122 items worse, 69 better; sign test p = 0.0002). The training loss fell from 1.10 to
0.36 over the 1,984 examples behind those steps, all single-letter MedMCQA answers.
The likely cause is format: PubMedQA answers are yes / no / maybe, mapped to letters,
and early SFT pushed the model towards the MedMCQA answer distribution. The drop had
recovered by step 186 and was invisible in the end-of-run comparison, which is why
every checkpoint is scored.

### 4. The eval mix: agreement, redundancy, saturation

Over v2b's checkpoints, MedQA and MedMCQA dev agreed almost perfectly (Spearman 0.915)
and would have picked the same checkpoints; PubMedQA agreed less (0.74 to 0.79) and
carried the only alerts. In v1's GRPO stage all three evals were saturated (range
0.004 to 0.006 over the last seven checkpoints), which says the stage was not
changing the model, not that the evals were broken. A one-eval subset predicts the
mix's checkpoint ranking with leave-one-out R² reported in each run's analysis.

### 5. What the reward measured and what it taught

v3 asked the 1.5B model to reason in a few sentences and end with 'Answer: X', and
rewarded the final letter (plus 0.2 for the format). Accuracy under that prompt rose
by about 0.02 on all three sets, beyond noise. But the mean reply fell from about 60
tokens to under 10: the policy learned that, at this size, reasoning lowered its
chance of being right (0.439 with reasoning against 0.483 answering directly), and
dropped it. Nothing in the accuracy metric showed this; the reply-length trace did.

v3b tested whether the collapse could be prevented. Qwen2.5-7B wrote worked answers to
the 12,993 SFT questions (two samples each); 7,688 questions kept an answer that was
right, ended in 'Answer: X' and reasoned for 25 to 250 words (mean 46). The 1.5B model
was fine-tuned on those, then trained with GRPO where the format bonus required 25 to
250 words of reasoning, with a KL penalty (0.04) to the fine-tuned model. The reasoning
survived: words before the answer went from 16 (base model) to 56 after SFT and 62 at
the end of GRPO, and the training-time reply length rose rather than fell. Accuracy did
not follow. MedQA moved 0.439 to 0.451, PubMedQA 0.680 to 0.696, MedMCQA dev 0.417 to
0.440; none beyond its detectable difference (0.030 to 0.038, larger than in v3 because
the model's answers changed more). All three stayed below the same model answering
with a single letter. Two lessons for measurement: a reward can preserve a behaviour
without making it useful, so the behaviour and the outcome need separate metrics; and
the detectable difference grows as the model drifts from its starting point, so a
run that changes the model more needs a larger effect to show anything.

![v3b reasoning and accuracy](figures/v3b-reasoning.png)

## Scale: the same recipe at 7B

v4 ran the v2b recipe (same data, prompts and schedule) on Qwen2.5-7B-Instruct,
data-parallel on two A100 GPUs, with LoRA (rank 64, all linear layers; SFT 1e-4, GRPO
5e-5) in place of full fine-tuning so that every 7B checkpoint could be kept and
scored. Training took 64 minutes and scoring 22 checkpoints two at a time 84 minutes.
The starting model's scores (0.604, 0.734, 0.562) matched the independent baseline run
exactly, a useful check that scoring is reproducible.

SFT did the work. By the end of SFT, MedQA was 0.633, PubMedQA 0.762 and MedMCQA dev
0.606. Two of those gains are larger than anything the 1.5B runs reached, and PubMedQA,
flat at 1.5B, improved at 7B. GRPO then added variance rather than accuracy: scores
swung by up to 0.067 between consecutive checkpoints (PubMedQA 0.767, 0.700, 0.761 at
steps 1063, 1113 and 1163) and the final checkpoint ended close to where SFT left it
(MedQA 0.637, PubMedQA 0.766, MedMCQA dev 0.605). Against the start, only PubMedQA
(+0.033, detectable 0.032) cleared its detectable difference at the final checkpoint;
MedQA (+0.033, 0.045) and MedMCQA dev (+0.042, 0.046) did not. The checkpoint picked on
dev (step 963) cleared it on MedMCQA dev (+0.051, 0.043) and PubMedQA (+0.038, 0.029),
not on MedQA (+0.010).

![v4 checkpoints](figures/v4-checkpoints.png)

The measurement lesson is the same as at 1.5B, sharper: the detectable difference
against the start grows with how far the model has moved (0.029 to 0.046 here), so a
7B gain of +0.04 is not automatically real, and the single-checkpoint swings in the
GRPO stage are exactly what scoring only the final model would hide. The confound to
keep in mind is LoRA: whether full fine-tuning at 7B behaves the same is open.

## The training corpus pipeline

The flagship's training sets are exam questions, but the plan includes domain text, so
the pipeline was also built for PubMed abstracts and run on 100 of the roughly 1,300
baseline files twice.

The first run took the first 100 files: 1,795,315 abstracts in, 1,258,049 kept, but
every one from the 1970s to the 1990s, because the baseline is ordered by PMID. Only 2
PubMedQA items showed overlap, which says more about the sample than about leakage.

The second run took 100 files spread evenly over the whole baseline: 2,127,464
abstracts in and 1,726,906 kept (1,709,739 train, 17,167 validation) in 76 minutes on
four CPU cores, from the 1890s to the 2020s. Removed: 117,444 not in English, 6,800
retraction, erratum or concern notices, 256,551 on excluded topics, 19,209 too short or
too long, 131 exact and 285 near duplicates (600 MinHash candidates checked), and 138
that shared a 13-gram with an eval item. Before cleaning, 73 PubMedQA items had at
least half their 13-grams in the corpus; after, none. MedQA and MedMCQA showed no
overlap with PubMed text.

PubMedQA items carry the PMID of the abstract they were written from, which gives a
ground truth for the contamination filter. 92 of those source abstracts were in the
sample. 13 left at the topic filter and 5 at the language filter; all 74 that reached
the contamination check were removed by it (recall 74 of 74). The other 64 removed
abstracts shared at least one 13-gram with an eval item without being its source.

![Corpus stages](figures/corpus.png)

One finding about the pipeline itself: PubMed's language field describes the article,
not the abstract. Five PubMedQA source abstracts, written in English for articles in
another language, were dropped as "not English", and most of the 117,444 language
removals are likely the same case. A text-based language check would keep them.

## Limitations

- Multiple-choice accuracy on exam-style questions; no free-text or clinical-workflow
  evaluation.
- Two training seeds for the best recipe; more would tighten the seed-variance estimate.
- The 7B run uses LoRA where the 1.5B runs use full fine-tuning.
- Single-letter answers are parsed from the first standalone option letter; a model
  that answers in prose can be mis-scored, which is why the reasoning runs use a
  separate 'Answer: X' parser.
- Topic exclusions make the eval sets subsets of the public ones; scores are not
  comparable to published leaderboards.

## Reproduce

Everything above is produced by `experiments/v1` to `experiments/v4` and the corpus
pipeline (`clinical-posttrain corpus`), with clinical-eval doing the scoring.
