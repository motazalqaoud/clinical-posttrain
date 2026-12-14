"""Experiment v3: reasoning RL. The model thinks briefly, then answers 'Answer: X'.

v1 and v2 trained and scored single-letter answers. v3 lets Qwen2.5-1.5B-Instruct
reason before answering and trains that behaviour with GRPO: the reward is 1 when the
letter on the last 'Answer:' line is right (plus 0.2 for that format). Generation runs
in vLLM (colocated with training), which makes 512-token answers affordable.

Same eval sets and seeds as v1 and v2, scored with the reasoning prompt, so the
starting model is re-scored under that prompt (step 0) and the comparison is fair.
Baselines under the same prompt: Qwen2.5-1.5B and 7B Instruct.

Every heavy step runs in its own process (training; scoring each checkpoint, model by
model) so vLLM's GPU memory is released in between.

  python experiments/v3/run.py --work work-v3 --data-from work-v2/data
  python experiments/v3/run.py --work work-v3 --data-from work-v2/data --preflight
  python experiments/v3/run.py --work /tmp/v3 --smoke --allow-no-filter --engine hf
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
log = V1["log"]
EVALS = V1["EVALS"]
SEEDS = [0, 1, 2]
BASELINES = [
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 0),
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", 20),
]
MAX_NEW = 512
LR = 2e-6


# --------------------------------------------------------------------------- helpers


def eval_system(args: argparse.Namespace, ctx: Any, name: str, path: str) -> dict[str, Any]:
    if args.engine == "vllm":
        return {
            "kind": "vllm",
            "name": name,
            "path": path,
            "temperature": 0.7,
            "max_new_tokens": MAX_NEW,
            "gpu_memory_utilization": 0.85,
            "max_model_len": 4096,
        }
    spec = {
        "kind": "hf",
        "name": name,
        "path": path,
        "temperature": 0.7,
        "max_new_tokens": 8 if ctx.smoke else MAX_NEW,
        "batch_size": 16,
    }
    if not ctx.gpu["cuda"]:
        spec["device"] = "cpu"
    return spec


def child(args: argparse.Namespace, *extra: str) -> None:
    """Run this script again in a fresh process for one heavy step."""
    cmd = [sys.executable, str(HERE), "--work", args.work, "--engine", args.engine]
    if args.smoke:
        cmd.append("--smoke")
    if args.preflight:
        cmd.append("--preflight")
    if args.allow_no_filter:
        cmd.append("--allow-no-filter")
    if args.exclude_topics:
        cmd += ["--exclude-topics", args.exclude_topics]
    cmd += list(extra)
    log("child: " + " ".join(extra))
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------- steps


def step_setup(ctx: Any, args: argparse.Namespace) -> None:
    """Eval sets and GRPO prompts from v2 (same items), eval configs with the
    reasoning prompt."""
    src = Path(args.data_from) if args.data_from else None
    if src is None:  # smoke or standalone: build v2's data here
        V2 = runpy.run_path(str(HERE.parents[1] / "v2" / "run.py"))
        V2["step_data"](ctx)
    else:
        for name in ["evals", "train_grpo_v2.jsonl"]:
            s, d = src / name, ctx.data / name
            if s.is_dir():
                shutil.copytree(s, d, dirs_exist_ok=True)
            else:
                shutil.copy(s, d)
    rows = V1["read_jsonl"](ctx.data / "train_grpo_v2.jsonl")
    n = 16 if ctx.preflight else (12 if ctx.smoke else len(rows))
    V1["write_jsonl"](ctx.data / "train_grpo_v3.jsonl", rows[:n])
    log(f"v3 GRPO prompts: {n} (same set as v2)")
    for name in EVALS:
        suite: dict[str, Any] = {
            "kind": "mcqa",
            "name": name,
            "style": "reasoning",
            "path": str(ctx.data / "evals" / f"{name}.jsonl"),
        }
        if ctx.preflight:
            suite["limit"] = 24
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


def score_model(
    ctx: Any, args: argparse.Namespace, name: str, path: str, out: Path, meta: dict[str, Any]
) -> None:
    """Score one model on every eval set (runs in a child process)."""
    from clinical_eval.runner import run
    from clinical_eval.systems import make_system

    system = make_system(eval_system(args, ctx, "model" if meta else name, path))
    for e in EVALS:
        dest = out / e if not meta else out / str(meta["step"]) / e
        if (dest / "results.json").exists():
            continue
        log(f"scoring {name} on {e}")
        run(ctx.cfg / f"eval-{e}.yaml", dest, systems=[system], meta=meta or None)


def step_baselines(ctx: Any, args: argparse.Namespace) -> None:
    base, _ = V1["models"](ctx)
    models = [(n, p, m) for n, p, m in BASELINES if ctx.gpu["memory_gb"] >= m]
    if ctx.smoke:
        models = [("tiny", base, 0)]
    for name, path, _ in models:
        out = ctx.baselines / name
        if all((out / e / "results.json").exists() for e in EVALS):
            continue
        child(args, "--score", name, path, str(out))


def stage_config(ctx: Any, args: argparse.Namespace) -> Path:
    base, _ = V1["models"](ctx)
    prec, dtype = V1["trainer_precision"](ctx)
    trainer: dict[str, Any] = {
        "per_device_train_batch_size": 16 if ctx.gpu["cuda"] else 8,
        "gradient_accumulation_steps": 4 if ctx.gpu["cuda"] else 1,
        "num_generations": 8 if ctx.gpu["cuda"] else 4,
        "max_completion_length": 16 if ctx.smoke else MAX_NEW,
        "temperature": 1.0,
        "learning_rate": LR,
        "beta": 0.0,
        "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": 0.05,
        "save_only_model": True,
        **prec,
    }
    if ctx.gpu["cuda"]:
        trainer["gradient_checkpointing"] = True
    if args.engine == "vllm":
        trainer.update(use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=0.3)
    cfg = {
        "run": "v3",
        "runs_dir": str(ctx.runs),
        "stage": "grpo",
        "model": base,
        "data": {"train": str(ctx.data / "train_grpo_v3.jsonl")},
        "epochs": 1,
        "seed": 0,
        "dtype": dtype,
        "min_checkpoints": 2 if ctx.preflight else 10,
        "prompt_style": "reasoning",
        "rewards": ["correctness_final", "format_final"],
        "budget": {"local": True},
        "trainer": trainer,
    }
    return V1["write_yaml"](ctx.cfg / "v3-grpo.yaml", cfg)


def train_only(ctx: Any, args: argparse.Namespace) -> None:
    from clinical_posttrain.train.stages import train

    cfg = stage_config(ctx, args)
    log(f"v3 grpo: {json.dumps(train(cfg, dry_run=True))}")
    m = train(cfg)
    log(f"v3 grpo finished at step {m['final_step']}, loss {m['train_loss']:.4f}")


def step_train(ctx: Any, args: argparse.Namespace) -> None:
    meta = ctx.runs / "v3" / "grpo" / "run_meta.json"
    if meta.exists() and json.loads(meta.read_text()).get("status") == "finished":
        return
    if (ctx.runs / "v3" / "grpo").exists():
        shutil.rmtree(ctx.runs / "v3" / "grpo")
    child(args, "--train-only")


def step_score(ctx: Any, args: argparse.Namespace) -> None:
    from clinical_posttrain.evals.checkpoints import discover, eval_name, result_path

    run = ctx.runs / "v3"
    cfgs = [ctx.cfg / f"eval-{e}.yaml" for e in EVALS]
    for ck in discover(run):
        if all(result_path(run, ck.step, eval_name(c)).exists() for c in cfgs):
            continue
        child(args, "--score-ckpt", str(ck.path), str(ck.step), ck.stage, str(ck.local_step))
        if ck.stage != "base" and not args.keep_checkpoints:
            for f in list(ck.path.glob("*.safetensors")):
                f.unlink()
    from clinical_posttrain.report import build

    build(run)


def summarise(ctx: Any) -> str:
    from clinical_posttrain.evals.timeline import compare, load_timeline

    tl = load_timeline(ctx.runs / "v3" / "evals")
    lines = [
        "# Results (experiment v3: reasoning GRPO)",
        "",
        f"Reasoning prompt, up to {MAX_NEW} new tokens, 3 seeds, temperature 0.7, 95% "
        "intervals; change vs the starting model on the same items.",
        "",
        "| Eval | Start | Best on dev (step) | Change | Final (step) | Change |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    summary: dict[str, Any] = {}
    dev = tl.get("medmcqa-dev", {}).get("model", [])
    best = max(dev, key=lambda p: (p.score, -p.step)) if dev else None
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
    lines += [
        "",
        "## Baselines, reasoning prompt",
        "",
        "| Model | " + " | ".join(EVALS) + " |",
        "| --- |" + " --- |" * len(EVALS),
    ]
    for d in sorted(ctx.baselines.iterdir()) if ctx.baselines.exists() else []:
        cells = []
        for e in EVALS:
            f = d / e / "results.json"
            if f.exists():
                s = next(iter(json.loads(f.read_text())["systems"].values()))["score"]
                cells.append(f"{s['estimate']:.3f} [{s['low']:.3f}, {s['high']:.3f}]")
            else:
                cells.append("n/a")
        lines.append(f"| {d.name} | " + " | ".join(cells) + " |")
    (ctx.work / "summary-v3.json").write_text(json.dumps(summary, indent=2))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--work", required=True)
    ap.add_argument("--data-from", default=None, help="work-v2/data (eval sets, GRPO prompts)")
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--keep-checkpoints", action="store_true")
    ap.add_argument("--exclude-topics", default=None)
    ap.add_argument("--allow-no-filter", action="store_true")
    ap.add_argument("--train-only", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--score", nargs=3, metavar=("NAME", "PATH", "OUT"), help=argparse.SUPPRESS)
    ap.add_argument("--score-ckpt", nargs=4, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    args.work = str(Path(args.work).resolve())
    ctx = V1["Ctx"](args)

    if args.train_only:
        train_only(ctx, args)
        return 0
    if args.score:
        name, path, out = args.score
        score_model(ctx, args, name, path, Path(out), {})
        return 0
    if args.score_ckpt:
        path, step, stage, local = args.score_ckpt
        score_model(
            ctx,
            args,
            "model",
            path,
            ctx.runs / "v3" / "evals",
            {"step": int(step), "stage": stage, "local_step": int(local), "path": path},
        )
        return 0

    steps = [
        ("setup", step_setup),
        ("baselines", step_baselines),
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
    (ctx.work / "RESULTS-v3.md").write_text(table)
    print(table, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
