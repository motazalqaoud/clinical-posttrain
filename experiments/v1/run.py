"""Experiment v1: every result for clinical-eval and clinical-posttrain in one run.

Steps (each writes a marker in <work>/.done/ and is skipped on a rerun):

  data       download MedMCQA, MedQA (USMLE, 4 options) and PubMedQA (labelled); build
             the eval sets; filter, deduplicate and decontaminate the MedMCQA training
             split against all of them; contamination before/after; data card
  baselines  clinical-eval on the three eval sets: a random guesser and Qwen2.5
             0.5B, 1.5B and 7B Instruct (7B only if the GPU has room)
  sft        SFT of Qwen2.5-1.5B-Instruct on MedMCQA train (>= 10 checkpoints)
  grpo       GRPO from the SFT model with correctness and format rewards
  eval       score the starting model and every checkpoint on the three eval sets
  report     eval report, dashboard, results table
  bundle     results-v1.tgz with everything except model weights

The GPU is detected and the run adapts: bf16 where supported (else fp16 mixed
precision), LoRA when the card has under 30 GB, 7B baseline only with 20 GB or more.

  python experiments/v1/run.py --work /path/to/work               # everything
  python experiments/v1/run.py --work /path/to/work --preflight    # ~10 min check
  python experiments/v1/run.py --work /tmp/v1 --smoke              # offline, CPU
"""

from __future__ import annotations

import argparse
import io
import json
import platform
import random
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
BASELINES = [  # name, model, minimum GPU memory in GB (Apache-2.0 models only)
    ("qwen2.5-1.5b", "Qwen/Qwen2.5-1.5B-Instruct", 0),
    ("qwen2.5-0.5b", "Qwen/Qwen2.5-0.5B-Instruct", 0),
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct", 20),
]
EVALS = ("medqa", "pubmedqa", "medmcqa-dev")
SEEDS = [0, 1, 2]
STEPS = ("data", "baselines", "sft", "grpo", "eval", "report", "bundle")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- setup


class Ctx:
    def __init__(self, args: argparse.Namespace):
        self.work = Path(args.work).resolve()
        self.preflight = args.preflight
        self.smoke = args.smoke
        self.data = self.work / "data"
        self.cfg = self.work / "configs"
        self.runs = self.work / "runs"
        self.run = self.runs / "v1"
        self.baselines = self.work / "baselines"
        for d in (self.data, self.cfg, self.runs, self.baselines, self.work / ".done"):
            d.mkdir(parents=True, exist_ok=True)
        self.topics = Path(args.exclude_topics or REPO / "configs" / "exclude_topics.local.yaml")
        if not self.topics.exists():
            if not args.allow_no_filter:
                sys.exit(
                    f"topic list {self.topics} not found; pass --exclude-topics or "
                    "--allow-no-filter"
                )
            self.topics = self.cfg / "no_topics.yaml"
            self.topics.write_text("[]\n")
        self.gpu = gpu_profile(self.smoke)
        (self.work / "gpu.json").write_text(json.dumps(self.gpu, indent=2))
        log(f"GPU profile: {self.gpu}")
        self.n_sft = 200 if self.preflight else 20_000
        self.n_grpo = 16 if self.preflight else 2_000
        self.eval_limit = 40 if self.preflight else None
        self.medmcqa_dev_n = 1_000
        if self.smoke:
            self.n_sft, self.n_grpo, self.eval_limit = 40, 12, None

    def done(self, step: str) -> bool:
        return (self.work / ".done" / step).exists()

    def mark(self, step: str) -> None:
        (self.work / ".done" / step).write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def gpu_profile(smoke: bool) -> dict[str, Any]:
    import torch

    if smoke:
        return {"cuda": False, "name": "cpu", "memory_gb": 0.0, "bf16": False, "lora": False}
    if not torch.cuda.is_available():
        sys.exit("no GPU visible to PyTorch; use --smoke for a CPU run")
    props = torch.cuda.get_device_properties(0)
    mem = round(props.total_memory / 1e9, 1)
    return {
        "cuda": True,
        "name": props.name,
        "memory_gb": mem,
        "bf16": bool(torch.cuda.is_bf16_supported()),
        "lora": mem < 30,
    }


def models(ctx: Ctx) -> tuple[str, list[tuple[str, str, int]]]:
    if ctx.smoke:
        tiny = str(ctx.work / "smoke" / "tiny-model")
        return tiny, [("tiny-a", tiny, 0), ("tiny-b", tiny, 0)]
    return BASE_MODEL, [b for b in BASELINES if ctx.gpu["memory_gb"] >= b[2]]


def write_yaml(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# --------------------------------------------------------------------------- data


def fetch_raw(ctx: Ctx) -> dict[str, list[dict[str, Any]]]:
    if ctx.smoke:
        return smoke_raw(ctx)
    from datasets import load_dataset

    out = {}
    log("downloading MedMCQA, MedQA, PubMedQA")
    out["medmcqa_train"] = [
        dict(r) for r in load_dataset("openlifescienceai/medmcqa", split="train")
    ]
    out["medmcqa_dev"] = [
        dict(r) for r in load_dataset("openlifescienceai/medmcqa", split="validation")
    ]
    out["medqa_test"] = [
        dict(r) for r in load_dataset("GBaker/MedQA-USMLE-4-options", split="test")
    ]
    out["pubmedqa"] = [
        dict(r) for r in load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    ]
    return out


def smoke_raw(ctx: Ctx) -> dict[str, list[dict[str, Any]]]:
    """Synthetic rows in each public dataset's own schema, from the smoke task."""
    from clinical_posttrain.smoke import make_qa, setup

    setup(ctx.work / "smoke", n_terms=60)
    train, evals = make_qa(60, 0)
    idx = {"A": 0, "B": 1, "C": 2, "D": 3}
    mm = [
        {
            "id": r["id"],
            "question": r["question"],
            "opa": r["options"]["A"],
            "opb": r["options"]["B"],
            "opc": r["options"]["C"],
            "opd": r["options"]["D"],
            "cop": idx[r["answer"]],
            "subject_name": r["category"],
        }
        for r in train
    ]
    medqa = [
        {
            "question": r["question"],
            "options": r["options"],
            "answer_idx": r["answer"],
            "meta_info": r["category"],
        }
        for r in evals[:30]
    ]
    pub = [
        {
            "pubid": i,
            "question": r["question"],
            "context": {"contexts": ["Reference list."]},
            "final_decision": ["yes", "no", "maybe"][i % 3],
        }
        for i, r in enumerate(evals[30:])
    ]
    dev = [
        {
            "id": f"dev{i}",
            "question": r["question"],
            "opa": r["options"]["A"],
            "opb": r["options"]["B"],
            "opc": r["options"]["C"],
            "opd": r["options"]["D"],
            "cop": idx[r["answer"]],
            "subject_name": r["category"],
        }
        for i, r in enumerate(evals[:30])
    ]
    return {"medmcqa_train": mm * 3, "medmcqa_dev": dev, "medqa_test": medqa, "pubmedqa": pub}


def step_data(ctx: Ctx) -> None:
    from clinical_posttrain.data import card, qa
    from clinical_posttrain.data.contamination import before_after
    from clinical_posttrain.data.pipeline import PipelineConfig, run

    raw = fetch_raw(ctx)
    evdir = ctx.data / "evals"
    dev = list(qa.convert(raw["medmcqa_dev"], "medmcqa", "medmcqa-dev"))
    random.Random(0).shuffle(dev)
    eval_sets = {
        "medqa": list(qa.convert(raw["medqa_test"], "medqa")),
        "pubmedqa": list(qa.convert(raw["pubmedqa"], "pubmedqa")),
        "medmcqa-dev": dev[: ctx.medmcqa_dev_n],
    }
    for name, rows in eval_sets.items():
        log(
            f"eval set {name}: {write_jsonl(evdir / f'{name}.jsonl', rows)} items (before topic filter)"
        )

    train = list(qa.with_text(qa.convert(raw["medmcqa_train"], "medmcqa")))
    write_jsonl(ctx.data / "interim" / "medmcqa_train.jsonl", train)
    topics = yaml.safe_load(ctx.topics.read_text()) or []
    cfg = PipelineConfig(
        min_words=5, max_words=1000, exclude_topics=topics, ngram=13, val_fraction=0.01, salt="v1"
    )
    eval_texts = [qa.to_text(r) for rows in eval_sets.values() for r in rows]
    manifest = run(
        ctx.data / "interim" / "medmcqa_train.jsonl",
        eval_texts,
        ctx.data / "processed" / "qa-v1",
        cfg,
    )
    log(f"pipeline counts: {manifest['counts']}")

    def texts(path: Path):  # noqa: ANN202
        return lambda: (r["text"] for r in read_jsonl(path))

    items = {n: {r["id"]: qa.to_text(r) for r in rows} for n, rows in eval_sets.items()}
    cont = before_after(
        items,
        texts(ctx.data / "interim" / "medmcqa_train.jsonl"),
        texts(ctx.data / "processed" / "qa-v1" / "train.jsonl"),
    )
    ctx.run.mkdir(parents=True, exist_ok=True)
    (ctx.run / "contamination.json").write_text(json.dumps(cont, indent=2))
    log(f"contamination: {cont}")
    (ctx.data / "processed" / "qa-v1" / "README.md").write_text(
        card.render(
            manifest,
            name="clinical-qa-v1 (MedMCQA train, decontaminated)",
            licence="apache-2.0",
            sources=["MedMCQA train split (openlifescienceai/medmcqa, Apache-2.0)"],
            contamination=cont,
        )
    )

    # Disjoint, seeded training subsets for SFT and GRPO.
    clean = read_jsonl(ctx.data / "processed" / "qa-v1" / "train.jsonl")
    random.Random(1).shuffle(clean)
    write_jsonl(ctx.data / "train_sft.jsonl", clean[: ctx.n_sft])
    write_jsonl(ctx.data / "train_grpo.jsonl", clean[ctx.n_sft : ctx.n_sft + ctx.n_grpo])

    # clinical-eval configs: suite and seeds only (systems are added per use).
    for name in EVALS:
        suite: dict[str, Any] = {"kind": "mcqa", "name": name, "path": str(evdir / f"{name}.jsonl")}
        if ctx.eval_limit:
            suite["limit"] = ctx.eval_limit
        write_yaml(
            ctx.cfg / f"eval-{name}.yaml",
            {
                "name": name,
                "seeds": SEEDS,
                "suite": suite,
                "exclude_topics_file": str(ctx.topics),
                "bootstrap": {"level": 0.95, "n_boot": 10_000},
            },
        )


# --------------------------------------------------------------------------- evals


def system_opts(ctx: Ctx) -> dict[str, Any]:
    opts: dict[str, Any] = {"temperature": 0.7, "max_new_tokens": 16, "batch_size": 32}
    if ctx.gpu["cuda"]:
        opts["dtype"] = "bfloat16" if ctx.gpu["bf16"] else "float16"
    else:
        opts["device"] = "cpu"
    return opts


def step_baselines(ctx: Ctx) -> None:
    from clinical_eval.runner import run

    _, base = models(ctx)
    systems: list[dict[str, Any]] = [
        {"kind": "hf", "name": name, "path": path, **system_opts(ctx)} for name, path, _ in base
    ]
    systems.append({"kind": "echo", "name": "random-guess"})
    import torch

    for name in EVALS:
        out = ctx.baselines / name
        if (out / "results.json").exists():
            continue
        log(f"baselines on {name}: {[s['name'] for s in systems]}")
        try:
            run(ctx.cfg / f"eval-{name}.yaml", out, systems=systems)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            systems = [s for s in systems if s["name"] != "qwen2.5-7b"]
            log(f"out of GPU memory: retrying {name} without the 7B model")
            run(ctx.cfg / f"eval-{name}.yaml", out, systems=systems)


def step_eval(ctx: Ctx) -> None:
    from clinical_posttrain.evals.checkpoints import score_run

    n = score_run(ctx.run, [ctx.cfg / f"eval-{e}.yaml" for e in EVALS], system_opts(ctx), log=log)
    log(f"{n} checkpoint results written")


# --------------------------------------------------------------------------- training


def trainer_precision(ctx: Ctx) -> tuple[dict[str, Any], str]:
    if not ctx.gpu["cuda"]:
        return {"use_cpu": True}, "float32"
    if ctx.gpu["bf16"]:
        return {"bf16": True}, "bfloat16"
    return {"fp16": True}, "float32"  # fp32 weights, fp16 autocast


def stage_config(ctx: Ctx, stage: str) -> Path:
    base, _ = models(ctx)
    prec, dtype = trainer_precision(ctx)
    lora = ctx.gpu["lora"]
    common: dict[str, Any] = {
        "run": "v1",
        "runs_dir": str(ctx.runs),
        "seed": 0,
        "min_checkpoints": 10 if not ctx.preflight else 2,
        "dtype": dtype,
        "budget": {"local": True},
    }
    if lora:
        common["lora"] = {"r": 32, "alpha": 64, "dropout": 0.05, "target_modules": "all-linear"}
    gc = {"gradient_checkpointing": True} if ctx.gpu["cuda"] else {}
    if stage == "sft":
        cfg = {
            **common,
            "stage": "sft",
            "model": base,
            "epochs": 1,
            "data": {"train": str(ctx.data / "train_sft.jsonl")},
            "trainer": {
                "per_device_train_batch_size": 16 if ctx.gpu["cuda"] else 8,
                "gradient_accumulation_steps": 2 if ctx.gpu["cuda"] else 1,
                "learning_rate": 2e-4 if lora else 1e-5,
                "lr_scheduler_type": "cosine",
                "warmup_steps": 0.03,
                "max_length": 512,
                "save_only_model": True,
                **gc,
                **prec,
            },
        }
    else:
        cfg = {
            **common,
            "stage": "grpo",
            "model": "stage:sft",
            "epochs": 1,
            "data": {"train": str(ctx.data / "train_grpo.jsonl")},
            "rewards": ["correctness", "format"],
            "trainer": {
                "per_device_train_batch_size": 32 if ctx.gpu["cuda"] else 8,
                "gradient_accumulation_steps": 2 if ctx.gpu["cuda"] else 1,
                "num_generations": 8 if ctx.gpu["cuda"] else 4,
                "max_completion_length": 8,
                "temperature": 1.0,
                "learning_rate": 2e-5 if lora else 1e-6,
                "beta": 0.0,
                "save_only_model": True,
                **gc,
                **prec,
            },
        }
    return write_yaml(ctx.cfg / f"{stage}.yaml", cfg)


def step_train(ctx: Ctx, stage: str) -> None:
    from clinical_posttrain.train.stages import train

    meta_path = ctx.run / stage / "run_meta.json"
    if meta_path.exists() and json.loads(meta_path.read_text()).get("status") == "finished":
        return
    if (ctx.run / stage).exists():  # an interrupted attempt: start the stage clean
        shutil.rmtree(ctx.run / stage)
    cfg = stage_config(ctx, stage)
    log(f"training {stage}: {json.dumps(train(cfg, dry_run=True))}")
    meta = train(cfg)
    log(f"{stage} finished at step {meta['final_step']}, loss {meta['train_loss']:.4f}")


# --------------------------------------------------------------------------- report


def _cell(s: dict[str, Any]) -> str:
    sc = s["score"]
    return f"{sc['estimate']:.3f} [{sc['low']:.3f}, {sc['high']:.3f}]"


def results_table(ctx: Ctx) -> str:
    """One table per eval set: baselines and the post-trained model at the end of each
    stage, every score with its 95% interval."""
    from clinical_posttrain.evals.timeline import compare, load_timeline

    tl = load_timeline(ctx.run / "evals")
    stages = json.loads((ctx.run / "stages.json").read_text())
    lines = ["# Results (experiment v1)", ""]
    gpu = ctx.gpu
    lines += [
        f"Evals: {len(SEEDS)} seeds, temperature 0.7, 95% bootstrap intervals over items. "
        f"Hardware: 1x {gpu['name']}. Post-training: {BASE_MODEL}, SFT then GRPO on "
        "MedMCQA train (decontaminated).",
        "",
    ]
    for name in EVALS:
        res_path = ctx.baselines / name / "results.json"
        if not res_path.exists():
            continue
        res = json.loads(res_path.read_text())
        n = res["suite"]["n_items"]
        mdd = next(iter(res["systems"].values()))["mdd_vs_independent_system"]
        lines += [
            f"## {name} ({n} items; detectable difference between independent systems "
            f"about {mdd:.3f})",
            "",
            "| System | Accuracy (95% CI) | Seed sd |",
            "| --- | --- | --- |",
        ]
        for sname, s in res["systems"].items():
            lines.append(f"| {sname} | {_cell(s)} | {s['seeds']['std']:.3f} |")
        points = tl.get(name, {}).get("model", [])
        start = points[0] if points else None
        for st in stages:
            pts = [p for p in points if p.stage == st["stage"]]
            if not pts or start is None:
                continue
            end = pts[-1]
            ch = compare(start, end)
            sig = "yes" if abs(ch.diff) > ch.mdd and ch.mdd > 0 else "no"
            lines.append(
                f"| 1.5B after {st['stage'].upper()} (step {end.step}) | {end.score:.3f} "
                f"[{end.low:.3f}, {end.high:.3f}] | {end.seed_sd:.3f} |"
            )
            lines.append(
                f"| ↳ change vs start | {ch.diff:+.3f} (paired detectable {ch.mdd:.3f}; "
                f"beyond noise: {sig}) | |"
            )
        lines.append("")
    return "\n".join(lines)


def step_report(ctx: Ctx) -> None:
    from clinical_eval.report import render_markdown

    from clinical_posttrain.report import build

    build(ctx.run)
    for name in EVALS:
        p = ctx.baselines / name / "results.json"
        if p.exists():
            (ctx.baselines / name / "report.md").write_text(
                render_markdown(json.loads(p.read_text()))
            )
    (ctx.work / "RESULTS.md").write_text(results_table(ctx))
    log(f"wrote {ctx.work / 'RESULTS.md'}")


def step_bundle(ctx: Ctx) -> None:
    env = {
        "python": platform.python_version(),
        "gpu": ctx.gpu,
        "preflight": ctx.preflight,
        "packages": subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
        ).stdout.splitlines(),
    }
    (ctx.work / "environment.json").write_text(json.dumps(env, indent=2))

    def keep(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
        parts = Path(info.name).parts
        heavy = {"hf_cache", "smoke", "interim", "venv"}
        if any(p in heavy or p.startswith("checkpoint-") or p == "final" for p in parts):
            return None
        if info.name.endswith((".safetensors", ".bin", ".pt")):
            return None
        return info

    # Paths on the machine that ran this (user names, folder layout) never leave it:
    # every text file is rewritten with <work>, <repo> and ~ in their place.
    swaps = sorted(
        {str(ctx.work): "<work>", str(REPO.parent): "<repo>", str(Path.home()): "~"}.items(),
        key=lambda kv: -len(kv[0]),
    )

    def add(tar: tarfile.TarFile, path: Path, arc: str) -> None:
        if path.is_dir():
            for child in sorted(path.iterdir()):
                add(tar, child, f"{arc}/{child.name}")
            return
        info = keep(tarfile.TarInfo(arc))
        if info is None:
            return
        data = path.read_bytes()
        if path.suffix in {".json", ".jsonl", ".md", ".yaml", ".txt", ".out", ".log", ".html"}:
            text = data.decode("utf-8", errors="replace")
            for old, new in swaps:
                text = text.replace(old, new)
            data = text.encode("utf-8")
        info.size = len(data)
        info.mtime = int(path.stat().st_mtime)
        tar.addfile(info, io.BytesIO(data))

    out = ctx.work / ("results-v1-preflight.tgz" if ctx.preflight else "results-v1.tgz")
    with tarfile.open(out, "w:gz") as tar:
        for name in (
            "RESULTS.md",
            "gpu.json",
            "environment.json",
            "configs",
            "baselines",
            "runs",
            "logs",
        ):
            p = ctx.work / name
            if p.exists():
                add(tar, p, f"results-v1/{name}")
        for name in ("manifest.json", "README.md"):
            p = ctx.data / "processed" / "qa-v1" / name
            if p.exists():
                add(tar, p, f"results-v1/data/{name}")
    log(f"bundle: {out} ({out.stat().st_size / 1e6:.1f} MB)")


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--work", required=True, help="working folder (data, runs, results)")
    ap.add_argument("--preflight", action="store_true", help="tiny version of every step")
    ap.add_argument("--smoke", action="store_true", help="offline, tiny model, CPU")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--exclude-topics", default=None)
    ap.add_argument("--allow-no-filter", action="store_true")
    args = ap.parse_args(argv)
    ctx = Ctx(args)
    actions = {
        "data": lambda: step_data(ctx),
        "baselines": lambda: step_baselines(ctx),
        "sft": lambda: (step_train(ctx, "sft"), step_eval(ctx)),
        "grpo": lambda: (step_train(ctx, "grpo"), step_eval(ctx)),
        "eval": lambda: step_eval(ctx),
        "report": lambda: step_report(ctx),
        "bundle": lambda: step_bundle(ctx),
    }
    for step in args.steps.split(","):
        if ctx.done(step) and step not in ("eval", "report", "bundle"):
            log(f"{step}: done earlier, skipped")
            continue
        log(f"=== {step}")
        t0 = time.time()
        actions[step]()
        ctx.mark(step)
        log(f"{step} took {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
