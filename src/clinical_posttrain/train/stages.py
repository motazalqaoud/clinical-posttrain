"""Run one training stage (SFT, DPO or GRPO) from a YAML config with TRL.

Layout of a run::

    runs/<run>/
      stages.json                 stage order and the global step each one starts at
      <stage>/run_meta.json       config, data hashes, versions, estimate, status
      <stage>/data_order.jsonl    SFT/DPO: the exact example order training reads
      <stage>/rollouts.jsonl      GRPO: every scored completion with step and id
      <stage>/train_log.jsonl     trainer logs (loss, rewards, learning rate) by step
      <stage>/checkpoint-<step>/  saved at least ``min_checkpoints`` times
      <stage>/final/              full weights (LoRA merged), the next stage's start

SFT and DPO read a pre-shuffled order front to back (one shuffle per epoch, fixed seed),
so the examples between any two checkpoints are known exactly. GRPO keeps TRL's own
sampler (it repeats each prompt per generation); its rollout log records the ids.

Nothing runs before the budget check passes (see ``budget.py``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from pathlib import Path
from typing import Any

import yaml

from clinical_posttrain import __version__
from clinical_posttrain.data.pipeline import read_jsonl, sha256_file, write_jsonl
from clinical_posttrain.train import budget as budget_mod
from clinical_posttrain.train.formats import build, epoch_order

STAGES = ("sft", "dpo", "grpo")


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if cfg.get("stage") not in STAGES:
        raise ValueError(f"config 'stage' must be one of {STAGES}")
    for key in ("run", "model", "data"):
        if key not in cfg:
            raise ValueError(f"config needs '{key}'")
    return cfg, path.parent


def _resolve(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p).resolve()


def run_dir(cfg: dict[str, Any], base: Path) -> Path:
    return _resolve(base, cfg.get("runs_dir", "runs")) / str(cfg["run"])


def resolve_model(cfg: dict[str, Any], base: Path) -> str:
    """``model: stage:<name>`` starts from that stage's final weights in the same run."""
    model = str(cfg["model"])
    if model.startswith("stage:"):
        final = run_dir(cfg, base) / model.split(":", 1)[1] / "final"
        if not final.exists():
            raise FileNotFoundError(f"{final} not found: run that stage first")
        return str(final)
    local = _resolve(base, model)
    return str(local) if local.exists() else model  # else a Hub id


def _effective_batch(trainer: dict[str, Any]) -> int:
    import torch

    if "WORLD_SIZE" in os.environ:  # accelerate launch / torchrun: one process per GPU
        world = int(os.environ["WORLD_SIZE"])
    else:  # one process sees every GPU (the Trainer then splits each batch across them)
        world = max(1, torch.cuda.device_count()) if torch.cuda.is_available() else 1
    return (
        int(trainer.get("per_device_train_batch_size", 8))
        * int(trainer.get("gradient_accumulation_steps", 1))
        * world
    )


def plan_steps(cfg: dict[str, Any], n_examples: int, effective_batch: int) -> tuple[int, int]:
    """Total optimizer steps and the save interval giving >= ``min_checkpoints``."""
    epochs = int(cfg.get("epochs", 1))
    units = n_examples * epochs
    if cfg["stage"] == "grpo":
        units *= int(cfg.get("trainer", {}).get("num_generations", 8))
    total = max(1, math.ceil(units / effective_batch))
    save = max(1, total // int(cfg.get("min_checkpoints", 10)))
    return total, save


def _rank() -> int:
    """Process rank under ``accelerate launch`` / torchrun (0 when single-process)."""
    return int(os.environ.get("RANK", "0"))


def _is_main() -> bool:
    return _rank() == 0


def _stage_offset(root: Path, stage: str) -> int:
    path = root / "stages.json"
    stages = json.loads(path.read_text()) if path.exists() else []
    for s in stages:
        if s["stage"] == stage:
            return int(s["offset"])
    offset = 0
    if stages:
        last = stages[-1]
        meta = root / last["stage"] / "run_meta.json"
        if meta.exists():
            offset = int(last["offset"]) + int(json.loads(meta.read_text()).get("final_step", 0))
    return offset


def _register_stage(root: Path, stage: str, offset: int, init_model: str) -> None:
    path = root / "stages.json"
    stages = json.loads(path.read_text()) if path.exists() else []
    stages = [s for s in stages if s["stage"] != stage]
    stages.append({"stage": stage, "offset": offset, "init_model": init_model})
    path.write_text(json.dumps(stages, indent=2), encoding="utf-8")


def estimate_for(cfg: dict[str, Any], n_examples: int) -> budget_mod.Estimate | None:
    est = cfg.get("estimate")
    bud = cfg.get("budget", {})
    if not est:
        return None
    return budget_mod.estimate(
        cfg["stage"],
        params=float(est["params"]),
        examples=n_examples,
        tokens_per_example=float(est.get("tokens_per_example", 256)),
        epochs=float(cfg.get("epochs", 1)),
        num_generations=int(cfg.get("trainer", {}).get("num_generations", 8)),
        completion_tokens=float(cfg.get("trainer", {}).get("max_completion_length", 16)),
        peak_tflops=float(bud.get("peak_tflops", 100)),
        utilisation=float(bud.get("utilisation", 0.35)),
        price_per_gpu_hour=float(bud.get("price_per_gpu_hour", 0.0)),
    )


def check_budget(cfg: dict[str, Any], n_examples: int) -> str:
    bud = cfg.get("budget") or {}
    est = estimate_for(cfg, n_examples)
    if est is None:
        if bud.get("local"):
            return "local run, no spend (no estimate block)"
        raise budget_mod.BudgetError("a paid run needs an 'estimate' block to be costed")
    return budget_mod.check(est, bud, float(bud.get("spent_usd", 0.0)))


def _callbacks(stage_dir: Path, rollout_log: Any, meta_path: Path) -> list[Any]:
    from transformers import TrainerCallback

    class Track(TrainerCallback):  # type: ignore[misc]
        def on_step_begin(self, args, state, control, **kw):  # noqa: ANN001
            if rollout_log is not None:
                rollout_log.step = state.global_step + 1

        def on_log(self, args, state, control, logs=None, **kw):  # noqa: ANN001
            if not state.is_world_process_zero:
                return
            with (stage_dir / "train_log.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": state.global_step, **(logs or {})}) + "\n")

    return [Track()]


def _sequential(cls: type) -> type:
    from torch.utils.data import SequentialSampler

    class Sequential(cls):  # type: ignore[misc, valid-type]
        def _get_train_sampler(self, *args: Any, **kwargs: Any) -> Any:
            dataset = args[0] if args else kwargs.get("train_dataset") or self.train_dataset
            return SequentialSampler(dataset)

    Sequential.__name__ = f"Sequential{cls.__name__}"
    return Sequential


def train(config_path: str | Path, *, dry_run: bool = False) -> dict[str, Any]:
    cfg, base = load_config(config_path)
    stage = cfg["stage"]
    root = run_dir(cfg, base)
    stage_dir = root / stage

    data_path = _resolve(base, cfg["data"]["train"])
    rows = list(read_jsonl(data_path))
    if cfg["data"].get("limit"):
        rows = rows[: int(cfg["data"]["limit"])]
    if not rows:
        raise ValueError(f"no training rows in {data_path}")
    budget_line = check_budget(cfg, len(rows))  # raises before anything is written

    trainer_kw = dict(cfg.get("trainer") or {})
    effective = (
        int(trainer_kw.get("per_device_train_batch_size", 8))
        * int(trainer_kw.get("gradient_accumulation_steps", 1))
        * int(os.environ.get("WORLD_SIZE", "1"))
        if dry_run
        else _effective_batch(trainer_kw)
    )
    total_steps, save_steps = plan_steps(cfg, len(rows), effective)
    plan = {
        "stage": stage,
        "examples": len(rows),
        "effective_batch": effective,
        "total_steps": total_steps,
        "save_steps": save_steps,
        "budget": budget_line,
    }
    if dry_run:
        return plan

    # Under multi-GPU launch every rank runs this; only rank 0 writes the shared files.
    main = _is_main()
    stage_dir.mkdir(parents=True, exist_ok=True)
    init_model = resolve_model(cfg, base)
    offset = _stage_offset(root, stage)
    if main:
        _register_stage(root, stage, offset, init_model)
        for stale in ("train_log.jsonl", "rollouts.jsonl"):
            (stage_dir / stale).unlink(missing_ok=True)

    seed = int(cfg.get("seed", 0))
    records = build(
        rows,
        "sft_text" if cfg.get("format") == "text" else stage,
        str(cfg.get("prompt_style", "letter")),
    )
    if stage in ("sft", "dpo"):
        records = epoch_order(records, int(cfg.get("epochs", 1)), seed)
        if main:
            write_jsonl(
                stage_dir / "data_order.jsonl",
                (
                    {"pos": i, "id": r["id"], "category": r["category"]}
                    for i, r in enumerate(records)
                ),
            )

    meta_path = stage_dir / "run_meta.json"
    meta: dict[str, Any] = {
        "clinical_posttrain_version": __version__,
        "stage": stage,
        "run": cfg["run"],
        "init_model": init_model,
        "step_offset": offset,
        "config": cfg,
        "config_sha256": hashlib.sha256(
            json.dumps(cfg, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "data": {"path": str(data_path), "sha256": sha256_file(data_path), "rows": len(rows)},
        "examples_per_step": effective,
        "plan": plan,
        "python": platform.python_version(),
        "status": "running",
        "world_size": int(os.environ.get("WORLD_SIZE", "1")),
    }
    if main:
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    result = _run_trl(cfg, stage, stage_dir, init_model, records, trainer_kw, save_steps, seed)

    meta.update(result, status="finished")
    if main:
        meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return meta


def _run_trl(
    cfg: dict[str, Any],
    stage: str,
    stage_dir: Path,
    init_model: str,
    records: list[dict[str, Any]],
    trainer_kw: dict[str, Any],
    save_steps: int,
    seed: int,
) -> dict[str, Any]:
    import torch
    import transformers
    import trl
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(init_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = cfg.get("dtype", "auto")
    model = AutoModelForCausalLM.from_pretrained(
        init_model, dtype=dtype if dtype == "auto" else getattr(torch, dtype)
    )

    peft_config = None
    if cfg.get("lora"):
        from peft import LoraConfig

        lora = cfg["lora"]
        peft_config = LoraConfig(
            r=int(lora.get("r", 16)),
            lora_alpha=int(lora.get("alpha", 32)),
            lora_dropout=float(lora.get("dropout", 0.05)),
            target_modules=lora.get("target_modules", "all-linear"),
            task_type="CAUSAL_LM",
        )

    common: dict[str, Any] = {
        "output_dir": str(stage_dir),
        "num_train_epochs": 1 if stage in ("sft", "dpo") else int(cfg.get("epochs", 1)),
        "save_strategy": "steps",
        "save_steps": save_steps,
        "save_total_limit": None,
        "logging_steps": max(1, save_steps // 5),
        "seed": seed,
        "data_seed": seed,
        "report_to": "none",
    }
    common.update(trainer_kw)
    dataset = Dataset.from_list(records)
    rollout_log = None
    args: Any
    trainer: Any

    if stage == "sft":
        args = trl.SFTConfig(**common)
        cls = _sequential(trl.SFTTrainer)
        trainer = cls(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    elif stage == "dpo":
        args = trl.DPOConfig(**common)
        cls = _sequential(trl.DPOTrainer)
        trainer = cls(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )
    else:
        from clinical_posttrain.train.rewards import REWARDS, RolloutLog

        # One rollout file per rank: each rank scores its own share of the completions.
        name = "rollouts.jsonl" if _rank() == 0 else f"rollouts-rank{_rank()}.jsonl"
        rollout_log = RolloutLog(stage_dir / name)
        names = cfg.get("rewards", ["correctness", "format"])
        funcs: list[Any] = [rollout_log.wrap(n, REWARDS[n]) for n in names]
        args = trl.GRPOConfig(**common)
        trainer = trl.GRPOTrainer(
            model=model,
            reward_funcs=funcs,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            peft_config=peft_config,
        )

    for cb in _callbacks(stage_dir, rollout_log, stage_dir / "run_meta.json"):
        trainer.add_callback(cb)
    out = trainer.train()

    final = stage_dir / "final"
    if _is_main():
        trained = trainer.accelerator.unwrap_model(trainer.model)
        if peft_config is not None:
            trained = trained.merge_and_unload()
        trained.save_pretrained(final)
        tokenizer.save_pretrained(final)
    trainer.accelerator.wait_for_everyone()
    return {
        "final_step": int(trainer.state.global_step),
        "final_model": str(final),
        "train_loss": float(getattr(out, "training_loss", float("nan"))),
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
        },
    }
