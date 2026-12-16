"""Experiment v3b: reasoning RL that keeps the reasoning.

In v3, GRPO from Qwen2.5-1.5B-Instruct with a final-answer reward raised accuracy a
little, but the policy learned to drop its reasoning: replies shrank from about 60
tokens to under 10. At 1.5B, reasoning under this prompt scores lower than answering
straight away (MedQA 0.439 vs 0.483), so the reward pushed reasoning out.

v3b changes three things, each aimed at one cause:

1. Start from a model whose reasoning helps. Qwen2.5-7B-Instruct writes worked answers
   for the v2 SFT questions (two samples each); a sample is kept when its final letter
   is right and it reasons for 25 to 250 words (rejection sampling). The 1.5B model is
   fine-tuned on these traces first.
2. Reward reasoning, not only the format: ``reasoning_final`` gives the 0.2 format
   bonus only when 25 to 250 words of reasoning come before the answer.
3. Keep the policy near the fine-tuned model: KL penalty (beta 0.04) to that model.

Same eval sets, seeds and reasoning prompt as v3; every checkpoint scored, and the mean
reasoning length of every scored checkpoint is reported, so a collapse would show.

  python experiments/v3b/run.py --work work-v3b --data-from work-v3/data \\
      --sft-from work-v2/data/train_sft_v2.jsonl --baselines-from work-v3/baselines
  (add --preflight for a few-minute check of every step)
"""

from __future__ import annotations

import argparse
import json
import runpy
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve()
V1: dict[str, Any] = runpy.run_path(str(HERE.parents[1] / "v1" / "run.py"))
V3: dict[str, Any] = runpy.run_path(str(HERE.parents[1] / "v3" / "run.py"))
log = V1["log"]
EVALS = V1["EVALS"]
TEACHER = "Qwen/Qwen2.5-7B-Instruct"
TEACHER_SAMPLES = 2
RUN = "v3b"


def child(args: argparse.Namespace, *extra: str) -> None:
    cmd = [sys.executable, str(HERE), "--work", args.work, "--engine", args.engine]
    for flag in ("smoke", "preflight", "allow_no_filter"):
        if getattr(args, flag):
            cmd.append("--" + flag.replace("_", "-"))
    if args.exclude_topics:
        cmd += ["--exclude-topics", args.exclude_topics]
    cmd += list(extra)
    log("child: " + " ".join(extra))
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------- steps


def step_setup(ctx: Any, args: argparse.Namespace) -> None:
    V3["step_setup"](ctx, args)  # eval sets, GRPO prompts, reasoning eval configs
    src = Path(args.sft_from) if args.sft_from else ctx.data / "train_grpo_v2.jsonl"  # smoke
    rows = V1["read_jsonl"](src)
    n = 64 if ctx.preflight else (8 if ctx.smoke else len(rows))
    V1["write_jsonl"](ctx.data / "distill_pool.jsonl", rows[:n])
    log(f"distillation pool: {n} questions (the v2 SFT set, already decontaminated)")


def step_baselines(ctx: Any, args: argparse.Namespace) -> None:
    if args.baselines_from and Path(args.baselines_from).exists():
        shutil.copytree(args.baselines_from, ctx.baselines, dirs_exist_ok=True)
        log(f"baselines reused from {args.baselines_from}")
        return
    V3["step_baselines"](ctx, args)


def distill(ctx: Any, args: argparse.Namespace) -> None:
    """Teacher worked answers, rejection sampled (runs in a child process)."""
    from clinical_eval.systems import make_system

    from clinical_posttrain.train.formats import format_prompt
    from clinical_posttrain.train.rewards import (
        REASONING_WORDS,
        extract_final,
        format_final,
        reasoning_words,
    )

    rows = V1["read_jsonl"](ctx.data / "distill_pool.jsonl")
    teacher = V1["models"](ctx)[0] if ctx.smoke else TEACHER
    spec = V3["eval_system"](args, ctx, "teacher", teacher)
    system = make_system(spec)
    prompts = [format_prompt(r["question"], r["options"], "reasoning") for r in rows]
    kept: dict[str, dict[str, Any]] = {}
    stats = {"questions": len(rows), "samples": 0, "right": 0, "format": 0, "length": 0}
    lo, hi = REASONING_WORDS
    for seed in range(TEACHER_SAMPLES):
        todo = [(r, p) for r, p in zip(rows, prompts, strict=True) if r["id"] not in kept]
        if not todo:
            break
        outs = system.answer_batch([p for _, p in todo], seed=seed)
        for (r, _), text in zip(todo, outs, strict=True):
            text = text.strip()
            letters = "".join(sorted(r["options"]))
            stats["samples"] += 1
            right = extract_final(text, letters) == r["answer"]
            fmt = format_final([text], [letters])[0] > 0
            n = reasoning_words(text)
            stats["right"] += right
            stats["format"] += fmt
            stats["length"] += lo <= n <= hi
            if right and fmt and lo <= n <= hi:
                kept[r["id"]] = {**r, "reasoning": text, "teacher_seed": seed}
        log(f"teacher sample {seed}: kept {len(kept)} of {len(rows)} questions so far")
    out = list(kept.values())
    if ctx.smoke and not out:  # the tiny smoke model cannot reason; test the plumbing
        out = [
            {**r, "reasoning": f"{' '.join(['because'] * 30)}\nAnswer: {r['answer']}"} for r in rows
        ]
    V1["write_jsonl"](ctx.data / "train_sft_v3b.jsonl", out)
    words = [reasoning_words(r["reasoning"]) for r in out]
    manifest = {
        "teacher": TEACHER,
        "prompt_style": "reasoning",
        "samples_per_question": TEACHER_SAMPLES,
        "temperature": spec.get("temperature"),
        "reasoning_words": list(REASONING_WORDS),
        **stats,
        "kept": len(out),
        "kept_by_source": {
            s: sum(1 for r in out if str(r["id"]).startswith(s)) for s in ("medqa", "medmcqa")
        },
        "mean_reasoning_words": sum(words) / max(1, len(words)),
    }
    (ctx.work / "distill-manifest.json").write_text(json.dumps(manifest, indent=2))
    log(f"distillation: {json.dumps(manifest)}")


def step_distill(ctx: Any, args: argparse.Namespace) -> None:
    if not (ctx.data / "train_sft_v3b.jsonl").exists():
        child(args, "--distill")


def stage_config(ctx: Any, args: argparse.Namespace, stage: str) -> Path:
    base, _ = V1["models"](ctx)
    prec, dtype = V1["trainer_precision"](ctx)
    gc = {"gradient_checkpointing": True} if ctx.gpu["cuda"] else {}
    common: dict[str, Any] = {
        "run": RUN,
        "runs_dir": str(ctx.runs),
        "seed": 0,
        "dtype": dtype,
        "min_checkpoints": 2 if ctx.preflight else 10,
        "prompt_style": "reasoning",
        "budget": {"local": True},
    }
    if stage == "sft":
        cfg = {
            **common,
            "stage": "sft",
            "model": base,
            "epochs": 2,
            "data": {"train": str(ctx.data / "train_sft_v3b.jsonl")},
            "trainer": {
                "per_device_train_batch_size": 16 if ctx.gpu["cuda"] else 4,
                "gradient_accumulation_steps": 2 if ctx.gpu["cuda"] else 1,
                "learning_rate": 1e-5,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 0.03,
                "max_length": 1024,
                "save_only_model": True,
                **gc,
                **prec,
            },
        }
    else:
        trainer: dict[str, Any] = {
            "per_device_train_batch_size": 16 if ctx.gpu["cuda"] else 8,
            "gradient_accumulation_steps": 4 if ctx.gpu["cuda"] else 1,
            "num_generations": 8 if ctx.gpu["cuda"] else 4,
            "max_completion_length": 16 if ctx.smoke else V3["MAX_NEW"],
            "temperature": 1.0,
            "learning_rate": V3["LR"],
            "beta": 0.04,
            "lr_scheduler_type": "constant_with_warmup",
            "warmup_steps": 0.05,
            "save_only_model": True,
            **gc,
            **prec,
        }
        if args.engine == "vllm":
            trainer.update(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3)
        cfg = {
            **common,
            "stage": "grpo",
            "model": "stage:sft",
            "epochs": 1,
            "data": {"train": str(ctx.data / "train_grpo_v3.jsonl")},
            "rewards": ["correctness_final", "reasoning_final"],
            "trainer": trainer,
        }
    return V1["write_yaml"](ctx.cfg / f"{RUN}-{stage}.yaml", cfg)


def train_stage(ctx: Any, args: argparse.Namespace, stage: str) -> None:
    from clinical_posttrain.train.stages import train

    cfg = stage_config(ctx, args, stage)
    log(f"{RUN} {stage}: {json.dumps(train(cfg, dry_run=True))}")
    m = train(cfg)
    log(f"{RUN} {stage} finished at step {m['final_step']}, loss {m['train_loss']:.4f}")


def step_train(ctx: Any, args: argparse.Namespace) -> None:
    for stage in ("sft", "grpo"):
        meta = ctx.runs / RUN / stage / "run_meta.json"
        if meta.exists() and json.loads(meta.read_text()).get("status") == "finished":
            continue
        if (ctx.runs / RUN / stage).exists():
            shutil.rmtree(ctx.runs / RUN / stage)
        child(args, "--train-stage", stage)


def step_score(ctx: Any, args: argparse.Namespace) -> None:
    from clinical_posttrain.evals.checkpoints import discover, eval_name, result_path
    from clinical_posttrain.report import build

    run = ctx.runs / RUN
    cfgs = [ctx.cfg / f"eval-{e}.yaml" for e in EVALS]
    for ck in discover(run):
        if all(result_path(run, ck.step, eval_name(c)).exists() for c in cfgs):
            continue
        child(args, "--score-ckpt", str(ck.path), str(ck.step), ck.stage, str(ck.local_step))
        if ck.stage != "base" and not args.keep_checkpoints and ck.path.name != "final":
            for f in list(ck.path.glob("*.safetensors")):
                f.unlink()
    build(run)


# --------------------------------------------------------------------------- summary


def reasoning_by_step(run: Path, evalname: str = "medqa") -> dict[int, float]:
    """Mean words of reasoning before the answer, per scored checkpoint."""
    from clinical_posttrain.train.rewards import reasoning_words

    out: dict[int, float] = {}
    for f in sorted((run / "evals").glob(f"*/{evalname}/results.json")):
        rep = json.loads(f.read_text())
        items = next(iter(rep["items"].values()))
        words = [reasoning_words(str(i["output"])) for i in items]
        out[int(rep["meta"].get("step", f.parents[1].name))] = sum(words) / max(1, len(words))
    return dict(sorted(out.items()))


def summarise(ctx: Any) -> str:
    from clinical_posttrain.evals.timeline import compare, load_timeline

    run = ctx.runs / RUN
    tl = load_timeline(run / "evals")
    dev = tl.get("medmcqa-dev", {}).get("model", [])
    best = max(dev, key=lambda p: (p.score, -p.step)) if dev else None
    lines = [
        "# Results (experiment v3b: distilled reasoning, then GRPO with a reasoning reward)",
        "",
        "Reasoning prompt, up to 512 new tokens, 3 seeds, temperature 0.7, 95% intervals; "
        "change vs the starting model (Qwen2.5-1.5B-Instruct) on the same items.",
        "",
        "| Eval | Start | Best on dev (step) | Change | Final (step) | Change |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    summary: dict[str, Any] = {}
    for e in EVALS:
        pts = {p.step: p for p in tl.get(e, {}).get("model", [])}
        if not pts:
            continue
        start, last = pts[min(pts)], pts[max(pts)]
        row = [e, f"{start.score:.3f}"]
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
    words = reasoning_by_step(run)
    stages = json.loads((run / "stages.json").read_text()) if (run / "stages.json").exists() else {}
    lines += [
        "",
        "## Reasoning length and MedQA accuracy at every checkpoint",
        "",
        f"Stage offsets: {json.dumps(stages)}",
        "",
        "| Step | MedQA | Mean reasoning words |",
        "| --- | --- | --- |",
    ]
    mq = {p.step: p.score for p in tl.get("medqa", {}).get("model", [])}
    for step, w in words.items():
        lines.append(f"| {step} | {mq.get(step, float('nan')):.3f} | {w:.0f} |")
    summary["reasoning_words"] = words
    dm = ctx.work / "distill-manifest.json"
    if dm.exists():
        summary["distill"] = json.loads(dm.read_text())
        lines += ["", "## Distillation", "", "```", dm.read_text(), "```"]
    (ctx.work / "summary-v3b.json").write_text(json.dumps(summary, indent=2))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--work", required=True)
    ap.add_argument("--data-from", default=None, help="work-v3/data (eval sets, GRPO prompts)")
    ap.add_argument("--sft-from", default=None, help="questions for the teacher (v2 SFT set)")
    ap.add_argument("--baselines-from", default=None)
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--exclude-topics", default=None)
    ap.add_argument("--allow-no-filter", action="store_true")
    ap.add_argument("--distill", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--train-stage", choices=["sft", "grpo"], help=argparse.SUPPRESS)
    ap.add_argument("--score-ckpt", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.work = str(Path(args.work).resolve())
    ctx = V1["Ctx"](args)

    if args.distill:
        distill(ctx, args)
        return 0
    if args.train_stage:
        train_stage(ctx, args, args.train_stage)
        return 0
    if args.score_ckpt:
        path, step, stage, local = args.score_ckpt
        meta = {"step": int(step), "stage": stage, "local_step": int(local), "path": path}
        V3["score_model"](ctx, args, "model", path, ctx.runs / RUN / "evals", meta)
        return 0
    if not (args.sft_from or args.smoke or (ctx.data / "distill_pool.jsonl").exists()):
        ap.error("--sft-from is required for a new run")

    steps = [
        ("setup", step_setup),
        ("baselines", step_baselines),
        ("distill", step_distill),
        ("train", step_train),
        ("score", step_score),
    ]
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
    (ctx.work / "RESULTS-v3b.md").write_text(table)
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
