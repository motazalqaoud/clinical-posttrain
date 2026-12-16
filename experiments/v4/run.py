"""Experiment v4: the v2b recipe at 7B, trained on two GPUs.

v2b (SFT on MedQA and MedMCQA training questions, then GRPO) raised Qwen2.5-1.5B on
held-out MedQA by +0.024 to +0.040 across two training seeds. v4 asks whether the same
recipe still helps a model that starts much higher: Qwen2.5-7B-Instruct (MedQA 0.604).

Same data, prompts, eval sets, seeds and checkpoint scoring as v2b. What changes:

- model: Qwen2.5-7B-Instruct;
- parallelism: both stages run data-parallel on two GPUs (``accelerate launch``), and
  checkpoints are scored two at a time, one per GPU;
- LoRA (rank 64, all linear layers) instead of full fine-tuning, with the learning
  rates scaled for LoRA (SFT 1e-4, GRPO 5e-5). A full 7B checkpoint is about 15 GB;
  LoRA checkpoints are a few hundred MB, so every checkpoint can be kept and scored.
  This is a difference from v2b and is reported with the results.

  python experiments/v4/run.py --work work-v4 --data-from work-v2/data --gpus 2
  (add --preflight for a short check of every step)
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
V1: dict[str, Any] = runpy.run_path(str(HERE.parents[1] / "v1" / "run.py"))
log = V1["log"]
EVALS = V1["EVALS"]
SEEDS = [0, 1, 2]
MODEL = "Qwen/Qwen2.5-7B-Instruct"
RUN = "v4"
SELECT_ON = "medmcqa-dev"


def base_model(ctx: Any) -> str:
    return V1["models"](ctx)[0] if ctx.smoke else MODEL


def child(args: argparse.Namespace, *extra: str, gpu: str | None = None, launch: bool = False):
    """Run this script again for one heavy step: under ``accelerate launch`` on all GPUs
    for training, or pinned to one GPU for scoring. Returns the process (not waited)."""
    me = [str(HERE), "--work", args.work, "--gpus", str(args.gpus)]
    for flag in ("smoke", "preflight", "allow_no_filter"):
        if getattr(args, flag):
            me.append("--" + flag.replace("_", "-"))
    if args.exclude_topics:
        me += ["--exclude-topics", args.exclude_topics]
    me += list(extra)
    if launch and args.gpus > 1:
        import torch

        hw = ["--multi_gpu", "--mixed_precision", "bf16" if torch.cuda.is_available() else "no"]
        cmd = [
            sys.executable, "-m", "accelerate.commands.launch",
            "--num_processes", str(args.gpus), "--num_machines", "1",
            *hw, "--dynamo_backend", "no", *me,
        ]  # fmt: skip
    else:
        cmd = [sys.executable, *me]
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    log("child: " + " ".join(extra) + (f" (GPU {gpu})" if gpu is not None else ""))
    return subprocess.Popen(cmd, env=env)


def wait(*procs: subprocess.Popen) -> None:  # type: ignore[type-arg]
    codes = [p.wait() for p in procs]
    if any(codes):
        raise RuntimeError(f"child failed: exit codes {codes}")


# --------------------------------------------------------------------------- steps


def step_setup(ctx: Any, args: argparse.Namespace) -> None:
    src = Path(args.data_from) if args.data_from else None
    if src is None:  # smoke: build v2's data here
        V2 = runpy.run_path(str(HERE.parents[1] / "v2" / "run.py"))
        V2["step_data"](ctx)
        V2["build_sft"](ctx)
    else:
        shutil.copytree(src / "evals", ctx.data / "evals", dirs_exist_ok=True)
        for name in ("train_sft_v2.jsonl", "train_grpo_v2.jsonl"):
            shutil.copy(src / name, ctx.data / name)
    read, write = V1["read_jsonl"], V1["write_jsonl"]
    sft, grpo = read(ctx.data / "train_sft_v2.jsonl"), read(ctx.data / "train_grpo_v2.jsonl")
    if ctx.preflight:
        sft, grpo = sft[:256], grpo[:64]
    write(ctx.data / "train_sft_v4.jsonl", sft)
    write(ctx.data / "train_grpo_v4.jsonl", grpo)
    log(f"v4 data: SFT {len(sft)}, GRPO {len(grpo)} (the v2 sets)")
    for name in EVALS:
        suite: dict[str, Any] = {
            "kind": "mcqa",
            "name": name,
            "path": str(ctx.data / "evals" / f"{name}.jsonl"),
        }
        if ctx.preflight:
            suite["limit"] = 48
        V1["write_yaml"](
            ctx.cfg / f"eval-{name}.yaml",
            {
                "name": name,
                "seeds": SEEDS,
                "suite": suite,
                "exclude_topics_file": str(ctx.topics),
                "bootstrap": {"level": 0.95, "n_boot": 10_000},
            },
        )


def stage_config(ctx: Any, args: argparse.Namespace, stage: str) -> Path:
    prec, dtype = V1["trainer_precision"](ctx)
    gc = {"gradient_checkpointing": True} if ctx.gpu["cuda"] else {}
    if args.gpus > 1:
        gc["ddp_find_unused_parameters"] = False
    common: dict[str, Any] = {
        "run": RUN,
        "runs_dir": str(ctx.runs),
        "seed": 0,
        "dtype": dtype,
        "min_checkpoints": 2 if ctx.preflight else 10,
        "budget": {"local": True},
        "lora": {"r": 64, "alpha": 128, "dropout": 0.05, "target_modules": "all-linear"},
    }
    # Effective batch matches v2b: SFT 32 sequences, GRPO 64 prompts x 8 completions.
    if stage == "sft":
        cfg = {
            **common,
            "stage": "sft",
            "model": base_model(ctx),
            "epochs": 2,
            "data": {"train": str(ctx.data / "train_sft_v4.jsonl")},
            "trainer": {
                "per_device_train_batch_size": 8,
                "gradient_accumulation_steps": max(1, 32 // (8 * args.gpus)),
                "learning_rate": 1e-4,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 0.03,
                "max_length": 768,
                "save_only_model": True,
                **gc,
                **prec,
            },
        }
    else:
        per_device = 16
        cfg = {
            **common,
            "stage": "grpo",
            "epochs": 1,
            "model": "stage:sft",
            "data": {"train": str(ctx.data / "train_grpo_v4.jsonl")},
            "rewards": ["correctness", "format"],
            "trainer": {
                "per_device_train_batch_size": per_device,
                "gradient_accumulation_steps": max(1, 64 // (per_device * args.gpus)),
                "num_generations": 8,
                "max_completion_length": 16,
                "temperature": 1.0,
                "learning_rate": 5e-5,
                "beta": 0.0,
                "lr_scheduler_type": "constant_with_warmup",
                "warmup_steps": 0.05,
                "save_only_model": True,
                **gc,
                **prec,
            },
        }
    if ctx.smoke:
        cfg["trainer"].update(per_device_train_batch_size=4, gradient_accumulation_steps=1)
        if stage == "grpo":
            cfg["trainer"]["num_generations"] = 4
        cfg["lora"]["target_modules"] = "all-linear"
    return V1["write_yaml"](ctx.cfg / f"{RUN}-{stage}.yaml", cfg)


def train_stage(ctx: Any, args: argparse.Namespace, stage: str) -> None:
    from clinical_posttrain.train.stages import train

    cfg = stage_config(ctx, args, stage)
    if int(os.environ.get("RANK", "0")) == 0:
        log(f"{RUN} {stage}: {json.dumps(train(cfg, dry_run=True))}")
    m = train(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        log(f"{RUN} {stage} finished at step {m['final_step']}, loss {m['train_loss']:.4f}")


def step_train(ctx: Any, args: argparse.Namespace) -> None:
    for stage in ("sft", "grpo"):
        meta = ctx.runs / RUN / stage / "run_meta.json"
        if meta.exists() and json.loads(meta.read_text()).get("status") == "finished":
            continue
        if (ctx.runs / RUN / stage).exists():
            shutil.rmtree(ctx.runs / RUN / stage)
        wait(child(args, "--train-stage", stage, launch=True))
        if not (ctx.runs / RUN / stage / "final").exists():
            raise RuntimeError(f"{stage} left no final model")


def score_one(ctx: Any, path: str, step: int, stage: str, local: int) -> None:
    from clinical_eval.runner import run
    from clinical_eval.systems import make_system

    spec = {"kind": "hf", "name": "model", "path": path, **V1["system_opts"](ctx)}
    system = make_system(spec)
    meta = {"step": step, "stage": stage, "local_step": local, "path": path}
    for e in EVALS:
        dest = ctx.runs / RUN / "evals" / str(step) / e
        if not (dest / "results.json").exists():
            run(ctx.cfg / f"eval-{e}.yaml", dest, systems=[system], meta=meta)


def step_score(ctx: Any, args: argparse.Namespace) -> None:
    from clinical_posttrain.evals.checkpoints import discover, eval_name, result_path
    from clinical_posttrain.report import build

    run = ctx.runs / RUN
    cfgs = [ctx.cfg / f"eval-{e}.yaml" for e in EVALS]
    todo = [
        ck
        for ck in discover(run)
        if not all(result_path(run, ck.step, eval_name(c)).exists() for c in cfgs)
    ]
    log(f"checkpoints to score: {len(todo)}")
    lanes = max(1, args.gpus if ctx.gpu["cuda"] else 1)
    for i in range(0, len(todo), lanes):
        procs = [
            child(
                args,
                "--score-ckpt",
                str(ck.path),
                str(ck.step),
                ck.stage,
                str(ck.local_step),
                gpu=str(j) if ctx.gpu["cuda"] else None,
            )  # fmt: skip
            for j, ck in enumerate(todo[i : i + lanes])
        ]
        wait(*procs)
    build(run)


# --------------------------------------------------------------------------- summary


def summarise(ctx: Any) -> str:
    from clinical_posttrain.evals.timeline import compare, load_timeline

    run = ctx.runs / RUN
    tl = load_timeline(run / "evals")
    dev = tl.get(SELECT_ON, {}).get("model", [])
    best = max(dev, key=lambda p: (p.score, -p.step)) if dev else None
    stages = json.loads((run / "stages.json").read_text()) if (run / "stages.json").exists() else []
    sft_end = next((s["offset"] for s in stages if s["stage"] == "grpo"), None)
    lines = [
        "# Results (experiment v4: v2b recipe on Qwen2.5-7B-Instruct, two GPUs, LoRA)",
        "",
        "Letter prompt, 3 seeds, temperature 0.7, 95% intervals; change vs the starting "
        "model on the same items (paired).",
        "",
        "| Eval | Start | After SFT | Best on dev (step) | Change | Final (step) | Change |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    summary: dict[str, Any] = {"stages": stages}
    for e in EVALS:
        pts = {p.step: p for p in tl.get(e, {}).get("model", [])}
        if not pts:
            continue
        start, last = pts[min(pts)], pts[max(pts)]
        after_sft = pts.get(sft_end) if sft_end is not None else None
        row = [e, f"{start.score:.3f}", f"{after_sft.score:.3f}" if after_sft else "n/a"]
        for pick in (best, last):
            p = pts.get(pick.step) if pick else None
            if p is None:
                row += ["n/a", ""]
                continue
            ch = compare(start, p)
            real = abs(ch.diff) > ch.mdd > 0
            row += [
                f"{p.score:.3f} [{p.low:.3f}, {p.high:.3f}] ({p.step})",
                f"{ch.diff:+.3f} (detectable {ch.mdd:.3f}{', real' if real else ''})",
            ]
            summary.setdefault(e, []).append(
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
    lines += ["", "## Every checkpoint", "", "| Step | " + " | ".join(EVALS) + " |"]
    lines.append("| --- |" + " --- |" * len(EVALS))
    steps = sorted({p.step for e in EVALS for p in tl.get(e, {}).get("model", [])})
    for s in steps:
        cells = []
        for e in EVALS:
            p = next((q for q in tl.get(e, {}).get("model", []) if q.step == s), None)
            cells.append(f"{p.score:.3f}" if p else "")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    (ctx.work / "summary-v4.json").write_text(json.dumps(summary, indent=2))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--work", required=True)
    ap.add_argument("--data-from", default=None, help="work-v2/data")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--exclude-topics", default=None)
    ap.add_argument("--allow-no-filter", action="store_true")
    ap.add_argument("--train-stage", choices=["sft", "grpo"], help=argparse.SUPPRESS)
    ap.add_argument("--score-ckpt", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.work = str(Path(args.work).resolve())
    ctx = V1["Ctx"](args)

    if args.train_stage:
        train_stage(ctx, args, args.train_stage)
        return 0
    if args.score_ckpt:
        path, step, stage, local = args.score_ckpt
        score_one(ctx, path, int(step), stage, int(local))
        return 0

    steps = [("setup", step_setup), ("train", step_train), ("score", step_score)]
    for name, fn in steps:
        if ctx.done(name):
            log(f"{name}: done earlier, skipped")
            continue
        log(f"=== {name}")
        t0 = time.time()
        fn(ctx, args)
        ctx.mark(name)
        log(f"{name} took {(time.time() - t0) / 60:.1f} min")
    table = summarise(ctx)
    (ctx.work / "RESULTS-v4.md").write_text(table)
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
