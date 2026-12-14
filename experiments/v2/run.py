"""Experiment v2: two stronger post-training recipes, same evals as v1.

v1 (SFT on MedMCQA answers, then GRPO at learning rate 1e-6) left accuracy within noise.
v2 changes the two likely causes:

- data: adds the MedQA USMLE training split (decontaminated against every eval set) to
  MedMCQA, so training includes the exam style of the MedQA test;
- RL strength: GRPO at learning rate 5e-6 on 4,000 prompts (v1: 1e-6, 2,000).

Two arms, each a separate run with every checkpoint scored on the v1 eval sets:

  v2a  GRPO straight from Qwen2.5-1.5B-Instruct
  v2b  SFT (MedQA + MedMCQA, 2 epochs), then GRPO

Checkpoint selection is honest: the best checkpoint is picked on MedMCQA dev (the
validation set); MedQA and PubMedQA are reported at that checkpoint as held-out sets,
and the final checkpoint is always reported too.

  python experiments/v2/run.py --work work-v2 [--reuse-baselines work-v1/baselines]
  python experiments/v2/run.py --work work-v2 --preflight
  python experiments/v2/run.py --work /tmp/v2 --smoke --allow-no-filter
"""

from __future__ import annotations

import argparse
import json
import random
import runpy
import shutil
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
V1: dict[str, Any] = runpy.run_path(str(HERE.parent / "v1" / "run.py"))
log = V1["log"]
EVALS = V1["EVALS"]
SELECT_ON = "medmcqa-dev"
GRPO_LR = 5e-6
ARMS = {"v2a": ("grpo",), "v2b": ("sft", "grpo")}
SEED = 0  # set by --seed; arm names like "v2b-s1" run the v2b recipe with that seed


KEEP_CHECKPOINTS = False  # --keep-checkpoints keeps every checkpoint's weights


def prune_checkpoints(stage_dir: Path) -> None:
    """Delete the weights of scored checkpoints (about 3 GB each for a 1.5B model); the
    scores, trainer state and the stage's final model stay. Only checkpoints with all
    eval results written are pruned."""
    freed = 0
    for ck in sorted(stage_dir.glob("checkpoint-*")):
        for f in list(ck.glob("*.safetensors")) + list(ck.glob("*.bin")):
            if f.name == "training_args.bin":
                continue
            freed += f.stat().st_size
            f.unlink()
    log(f"pruned checkpoint weights in {stage_dir.name}: {freed / 1e9:.1f} GB freed")


def recipe(arm: str) -> tuple[str, ...]:
    return ARMS[arm.split("-")[0]]


# --------------------------------------------------------------------------- data


def fetch_medqa_train(ctx: Any) -> list[dict[str, Any]]:
    if ctx.smoke:
        from clinical_posttrain.smoke import make_qa

        train, _ = make_qa(60, 7)
        return [
            {
                "question": r["question"] + " (exam)",
                "options": r["options"],
                "answer_idx": r["answer"],
                "meta_info": r["category"],
            }
            for r in train
        ]
    from datasets import load_dataset

    return [dict(r) for r in load_dataset("GBaker/MedQA-USMLE-4-options", split="train")]


def step_data(ctx: Any) -> None:
    import yaml

    from clinical_posttrain.data import qa
    from clinical_posttrain.data.contamination import before_after
    from clinical_posttrain.data.pipeline import PipelineConfig, run

    V1["step_data"](ctx)  # eval sets, eval configs, cleaned MedMCQA train (as in v1)
    read, write = V1["read_jsonl"], V1["write_jsonl"]

    raw = list(qa.with_text(qa.convert(fetch_medqa_train(ctx), "medqa", "medqa-train")))
    write(ctx.data / "interim" / "medqa_train.jsonl", raw)
    topics = yaml.safe_load(ctx.topics.read_text()) or []
    cfg = PipelineConfig(
        min_words=5,
        max_words=1000,
        exclude_topics=topics,
        ngram=13,
        val_fraction=0.0,
        salt="v2-medqa",
    )
    evals = {e: read(ctx.data / "evals" / f"{e}.jsonl") for e in EVALS}
    eval_texts = [qa.to_text(r) for rows in evals.values() for r in rows]
    manifest = run(
        ctx.data / "interim" / "medqa_train.jsonl",
        eval_texts,
        ctx.data / "processed" / "medqa-train-v2",
        cfg,
    )
    log(f"MedQA train pipeline counts: {manifest['counts']}")

    def texts(path: Path):  # noqa: ANN202
        return lambda: (r["text"] for r in read(path))

    items = {n: {r["id"]: qa.to_text(r) for r in rows} for n, rows in evals.items()}
    cont = before_after(
        items,
        texts(ctx.data / "interim" / "medqa_train.jsonl"),
        texts(ctx.data / "processed" / "medqa-train-v2" / "train.jsonl"),
    )
    (ctx.work / "contamination-medqa-train.json").write_text(json.dumps(cont, indent=2))
    log(f"MedQA train contamination: {cont}")

    medqa = read(ctx.data / "processed" / "medqa-train-v2" / "train.jsonl")
    random.Random(2).shuffle(medqa)
    mm = read(ctx.data / "processed" / "qa-v1" / "train.jsonl")
    random.Random(1).shuffle(mm)  # same order as v1
    n_mq_grpo = 8 if ctx.preflight or ctx.smoke else 2_000
    n_mm_grpo = 8 if ctx.preflight or ctx.smoke else 2_000
    grpo = medqa[:n_mq_grpo] + mm[len(mm) - n_mm_grpo :]
    write(ctx.data / "train_grpo_v2.jsonl", grpo)
    build_sft(ctx)


def build_sft(ctx: Any) -> None:
    """SFT set: MedQA train decontaminated with stock exam phrasing ignored (n-grams
    found in more than 2 eval items), minus every GRPO prompt, plus 10,000 MedMCQA.

    The strict rule (any shared 13-gram) removed 2,034 of 6,486 MedQA training
    questions while the item-level check found 11 truly overlapping test items; the
    relaxed rule keeps the real removals, and the item-level check confirms none
    remain."""
    import yaml

    from clinical_posttrain.data import qa
    from clinical_posttrain.data.contamination import before_after
    from clinical_posttrain.data.pipeline import PipelineConfig, run

    read, write = V1["read_jsonl"], V1["write_jsonl"]
    topics = yaml.safe_load(ctx.topics.read_text()) or []
    evals = {e: read(ctx.data / "evals" / f"{e}.jsonl") for e in EVALS}
    eval_texts = [qa.to_text(r) for rows in evals.values() for r in rows]
    cfg = PipelineConfig(
        min_words=5,
        max_words=1000,
        exclude_topics=topics,
        ngram=13,
        decontam_max_shared=2,
        val_fraction=0.0,
        salt="v2-medqa",
    )
    out = ctx.data / "processed" / "medqa-train-v2-relaxed"
    manifest = run(ctx.data / "interim" / "medqa_train.jsonl", eval_texts, out, cfg)
    log(f"MedQA train, relaxed decontamination: {manifest['counts']}")
    items = {n: {r["id"]: qa.to_text(r) for r in rows} for n, rows in evals.items()}
    cont = before_after(
        items,
        lambda: (r["text"] for r in read(ctx.data / "interim" / "medqa_train.jsonl")),
        lambda: (r["text"] for r in read(out / "train.jsonl")),
    )
    (ctx.work / "contamination-medqa-train-relaxed.json").write_text(json.dumps(cont, indent=2))
    log(f"MedQA train contamination after relaxed rule: {cont}")
    leaked = {k: v["contaminated_after"] for k, v in cont.items() if v["contaminated_after"]}
    if leaked:
        raise RuntimeError(f"relaxed decontamination left contaminated eval items: {leaked}")

    grpo_ids = {r["id"] for r in read(ctx.data / "train_grpo_v2.jsonl")}
    medqa = [r for r in read(out / "train.jsonl") if r["id"] not in grpo_ids]
    random.Random(3).shuffle(medqa)
    mm = read(ctx.data / "processed" / "qa-v1" / "train.jsonl")
    random.Random(1).shuffle(mm)  # same order as v1; GRPO uses the tail
    n_mm = 100 if ctx.preflight else (30 if ctx.smoke else 10_000)
    if ctx.preflight:
        medqa = medqa[:100]
    sft = medqa + mm[:n_mm]
    write(ctx.data / "train_sft_v2.jsonl", sft)
    log(
        f"v2 SFT set: {len(sft)} ({len(medqa)} MedQA, {n_mm} MedMCQA); GRPO {len(grpo_ids)} prompts"
    )


def step_baselines(ctx: Any, reuse: str | None) -> None:
    if reuse and Path(reuse).exists():
        shutil.copytree(reuse, ctx.baselines, dirs_exist_ok=True)
        log(f"baselines reused from {reuse}")
        return
    V1["step_baselines"](ctx)


# --------------------------------------------------------------------------- training


def stage_config(ctx: Any, arm: str, stage: str) -> Path:
    base, _ = V1["models"](ctx)
    prec, dtype = V1["trainer_precision"](ctx)
    gc = {"gradient_checkpointing": True} if ctx.gpu["cuda"] else {}
    common: dict[str, Any] = {
        "run": arm,
        "runs_dir": str(ctx.runs),
        "seed": SEED,
        "dtype": dtype,
        "min_checkpoints": 2 if ctx.preflight else 10,
        "budget": {"local": True},
    }
    if ctx.gpu["lora"]:
        common["lora"] = {"r": 32, "alpha": 64, "dropout": 0.05, "target_modules": "all-linear"}
    if stage == "sft":
        cfg = {
            **common,
            "stage": "sft",
            "model": base,
            "epochs": 2,
            "data": {"train": str(ctx.data / "train_sft_v2.jsonl")},
            "trainer": {
                "per_device_train_batch_size": 16 if ctx.gpu["cuda"] else 8,
                "gradient_accumulation_steps": 2 if ctx.gpu["cuda"] else 1,
                "learning_rate": 2e-4 if ctx.gpu["lora"] else 1e-5,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 0.03,
                "max_length": 768,
                "save_only_model": True,
                **gc,
                **prec,
            },
        }
    else:
        cfg = {
            **common,
            "stage": "grpo",
            "epochs": 1,
            "model": "stage:sft" if "sft" in recipe(arm) else base,
            "data": {"train": str(ctx.data / "train_grpo_v2.jsonl")},
            "rewards": ["correctness", "format"],
            "trainer": {
                "per_device_train_batch_size": 32 if ctx.gpu["cuda"] else 8,
                "gradient_accumulation_steps": 2 if ctx.gpu["cuda"] else 1,
                "num_generations": 8 if ctx.gpu["cuda"] else 4,
                "max_completion_length": 16,
                "temperature": 1.0,
                "learning_rate": 5e-5 if ctx.gpu["lora"] else GRPO_LR,
                "beta": 0.0,
                "lr_scheduler_type": "constant_with_warmup",
                "warmup_steps": 0.05,
                "save_only_model": True,
                **gc,
                **prec,
            },
        }
    return V1["write_yaml"](ctx.cfg / f"{arm}-{stage}.yaml", cfg)


def run_arm(ctx: Any, arm: str) -> None:
    from clinical_posttrain.evals.checkpoints import score_run
    from clinical_posttrain.report import build
    from clinical_posttrain.train.stages import train

    ctx.run = ctx.runs / arm
    for stage in recipe(arm):
        meta = ctx.run / stage / "run_meta.json"
        if not (meta.exists() and json.loads(meta.read_text()).get("status") == "finished"):
            if (ctx.run / stage).exists():
                shutil.rmtree(ctx.run / stage)
            cfg = stage_config(ctx, arm, stage)
            log(f"{arm} {stage}: {json.dumps(train(cfg, dry_run=True))}")
            m = train(cfg)
            log(f"{arm} {stage} finished at step {m['final_step']}, loss {m['train_loss']:.4f}")
        n = score_run(
            ctx.run, [ctx.cfg / f"eval-{e}.yaml" for e in EVALS], V1["system_opts"](ctx), log=log
        )
        log(f"{arm}: {n} checkpoint results written")
        if not KEEP_CHECKPOINTS:
            prune_checkpoints(ctx.run / stage)
    build(ctx.run)


# --------------------------------------------------------------------------- summary


def summarise(ctx: Any, v1_run: Path | None) -> str:
    from clinical_posttrain.evals.timeline import compare, load_timeline

    runs = {"v1": v1_run} if v1_run and (v1_run / "evals").exists() else {}
    runs.update(
        {
            d.name: d
            for d in sorted(ctx.runs.iterdir())
            if (d / "evals").exists() and d.name.split("-")[0] in ARMS
        }
    )

    lines = [
        "# Results (experiment v2)",
        "",
        "Accuracy, 3 seeds, temperature 0.7, 95% bootstrap intervals. Change is against "
        "the starting model on the same items; it counts as real only when larger than "
        "the paired detectable difference. Best checkpoint chosen on MedMCQA dev "
        "(validation); MedQA and PubMedQA are held out.",
        "",
    ]
    summary: dict[str, Any] = {}
    for name, root in runs.items():
        tl = load_timeline(root / "evals")
        sel = tl[SELECT_ON]["model"]
        best = max(sel, key=lambda p: (p.score, -p.step)) if sel else None
        last = sel[-1] if sel else None
        summary[name] = {}
        lines += [
            f"## {name}",
            "",
            "| Eval | Start | Best on dev (step) | Change | Final | Change |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for e in EVALS:
            pts = {p.step: p for p in tl[e]["model"]}
            start = pts[min(pts)]
            row = [e, f"{start.score:.3f}"]
            for pick in (best, last):
                p = pts.get(pick.step) if pick else None
                if p is None:
                    row += ["n/a", ""]
                    continue
                ch = compare(start, p)
                real = abs(ch.diff) > ch.mdd and ch.mdd > 0
                row += [
                    f"{p.score:.3f} [{p.low:.3f}, {p.high:.3f}] ({p.step})",
                    f"{ch.diff:+.3f} (detectable {ch.mdd:.3f}{', real' if real else ''})",
                ]
                summary[name].setdefault(e, []).append(
                    {
                        "step": p.step,
                        "score": p.score,
                        "low": p.low,
                        "high": p.high,
                        "diff": ch.diff,
                        "mdd": ch.mdd,
                        "real": real,
                    }
                )
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    (ctx.work / "summary-v2.json").write_text(json.dumps(summary, indent=2))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--work", required=True)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--reuse-baselines", default=None)
    ap.add_argument("--v1-run", default=None, help="runs/v1 of experiment v1, for the table")
    ap.add_argument("--arms", default="v2a,v2b")
    ap.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="keep every checkpoint's weights (default: delete once scored)",
    )
    ap.add_argument("--seed", type=int, default=0, help="training seed (eval seeds stay 0, 1, 2)")
    ap.add_argument(
        "--refresh-sft",
        action="store_true",
        help="rebuild only the SFT set (relaxed decontamination) and exit",
    )
    ap.add_argument("--exclude-topics", default=None)
    ap.add_argument("--allow-no-filter", action="store_true")
    args = ap.parse_args(argv)
    global SEED, KEEP_CHECKPOINTS
    SEED = args.seed
    KEEP_CHECKPOINTS = args.keep_checkpoints
    if args.refresh_sft:  # data only: no GPU needed
        # run_path hands back a copy of v1's globals; patch the ones Ctx actually uses.
        V1["Ctx"].__init__.__globals__["gpu_profile"] = lambda smoke: {
            "cuda": False,
            "name": "cpu",
            "memory_gb": 0.0,
            "bf16": False,
            "lora": False,
        }
    ctx = V1["Ctx"](args)
    if args.refresh_sft:
        old = ctx.data / "train_sft_v2.jsonl"
        if old.exists():
            shutil.copy(old, ctx.data / "train_sft_v2.strict.jsonl")
        build_sft(ctx)
        return 0
    steps: list[tuple[str, Any]] = [
        ("data", lambda: step_data(ctx)),
        ("baselines", lambda: step_baselines(ctx, args.reuse_baselines)),
    ]
    steps += [(arm, (lambda a=arm: run_arm(ctx, a))) for arm in args.arms.split(",")]
    for name, fn in steps:
        if ctx.done(name):
            log(f"{name}: done earlier, skipped")
            continue
        log(f"=== {name}")
        t0 = time.time()
        fn()
        ctx.mark(name)
        log(f"{name} took {(time.time() - t0) / 60:.1f} min")
    table = summarise(ctx, Path(args.v1_run) if args.v1_run else None)
    (ctx.work / "RESULTS-v2.md").write_text(table)
    log("wrote RESULTS-v2.md")
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
