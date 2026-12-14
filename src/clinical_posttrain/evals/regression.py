"""Trace a score drop between two checkpoints to its likely cause.

Three questions, answered from files the run already writes:

1. **Is it noise?** Paired change on the shared items with its detectable difference,
   an exact sign (McNemar-style) test on the items that moved, and the drop compared
   with the seed spread at both checkpoints.
2. **Where is it?** Which items got worse and better, and the net change by category.
3. **What was trained in between?** For SFT and DPO, the exact examples between the two
   steps (from ``data_order.jsonl``) by category; for GRPO, the rollouts and mean reward
   in that window (``rollouts.jsonl``); for every stage, the training loss and learning
   rate logged in the window (``train_log.jsonl``).

``render`` turns the trace into Markdown for the eval report.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clinical_posttrain.evals.timeline import Point, Timeline, compare


@dataclass
class Trace:
    eval_name: str
    from_step: int
    to_step: int
    score_from: float
    score_to: float
    n_items: int
    diff: float
    mdd_paired: float
    sign_test_p: float
    seed_sd: tuple[float, float]
    worse: list[str]
    better: list[str]
    by_category: dict[str, dict[str, int]]
    training: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> str:
        if -self.diff <= self.mdd_paired or self.sign_test_p >= 0.05:
            return "within eval noise"
        return "real drop (beyond the paired detectable difference, sign test p < 0.05)"


def sign_test(worse: int, better: int) -> float:
    """Two-sided exact binomial test that items moving down and up are equally likely."""
    n = worse + better
    if n == 0:
        return 1.0
    k = min(worse, better)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def _point(timeline: Timeline, eval_name: str, step: int, system: str) -> Point:
    for p in timeline[eval_name][system]:
        if p.step == step:
            return p
    raise KeyError(f"no {eval_name} result at step {step}")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def training_window(run_root: Path, from_step: int, to_step: int) -> dict[str, Any]:
    """What training did between two global steps, stage by stage."""
    stages_path = Path(run_root) / "stages.json"
    if not stages_path.exists():
        return {}
    stages = json.loads(stages_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = {}
    for s in stages:
        stage_dir = Path(run_root) / s["stage"]
        meta_path = stage_dir / "run_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        offset = int(s["offset"])
        end = offset + int(meta.get("final_step", 10**12))
        lo, hi = max(from_step, offset), min(to_step, end)
        if lo >= hi:
            continue
        local_lo, local_hi = lo - offset, hi - offset
        info: dict[str, Any] = {"global_steps": [lo, hi], "local_steps": [local_lo, local_hi]}

        per_step = int(meta.get("examples_per_step") or 0)
        order = _read_jsonl(stage_dir / "data_order.jsonl")
        if order and per_step:
            window = order[local_lo * per_step : local_hi * per_step]
            info["examples"] = len(window)
            info["examples_by_category"] = dict(Counter(r["category"] for r in window))
            info["example_ids"] = [r["id"] for r in window[:50]]

        rollouts = [
            r
            for r in _read_jsonl(stage_dir / "rollouts.jsonl")
            if local_lo < int(r["step"]) <= local_hi
        ]
        if rollouts:
            by_reward: dict[str, list[float]] = {}
            for r in rollouts:
                by_reward.setdefault(r["reward"], []).append(float(r["value"]))
            info["rollouts"] = len(rollouts)
            info["mean_reward"] = {k: round(sum(v) / len(v), 4) for k, v in by_reward.items()}
            info["prompt_ids"] = sorted({str(r["id"]) for r in rollouts})[:50]

        logs = [
            r
            for r in _read_jsonl(stage_dir / "train_log.jsonl")
            if local_lo < int(r["step"]) <= local_hi and "loss" in r
        ]
        if logs:
            info["loss"] = [round(float(r["loss"]), 4) for r in logs]
            info["learning_rate"] = [float(r.get("learning_rate", 0.0)) for r in logs]
        out[s["stage"]] = info
    return out


def trace(
    timeline: Timeline,
    eval_name: str,
    from_step: int,
    to_step: int,
    *,
    run_root: Path | None = None,
    system: str = "model",
) -> Trace:
    a, b = (
        _point(timeline, eval_name, from_step, system),
        _point(timeline, eval_name, to_step, system),
    )
    ch = compare(a, b)
    by_cat: dict[str, dict[str, int]] = {}
    cats = {**a.categories, **b.categories}
    for item in ch.worse:
        by_cat.setdefault(cats.get(item, "default"), {"worse": 0, "better": 0})["worse"] += 1
    for item in ch.better:
        by_cat.setdefault(cats.get(item, "default"), {"worse": 0, "better": 0})["better"] += 1
    return Trace(
        eval_name,
        from_step,
        to_step,
        a.score,
        b.score,
        ch.n,
        round(ch.diff, 4),
        round(ch.mdd, 4),
        round(sign_test(len(ch.worse), len(ch.better)), 4),
        (a.seed_sd, b.seed_sd),
        ch.worse,
        ch.better,
        dict(sorted(by_cat.items(), key=lambda kv: kv[1]["better"] - kv[1]["worse"])),
        training_window(run_root, from_step, to_step) if run_root else {},
    )


def render(t: Trace) -> str:
    lines = [
        f"### {t.eval_name}: step {t.from_step} to {t.to_step}",
        "",
        f"Score {t.score_from:.3f} to {t.score_to:.3f} (change {t.diff:+.3f} on {t.n_items} "
        f"shared items). Paired detectable difference {t.mdd_paired:.3f}; "
        f"{len(t.worse)} items worse, {len(t.better)} better, sign test p = {t.sign_test_p:.3f}. "
        f"Seed spread {t.seed_sd[0]:.3f} and {t.seed_sd[1]:.3f}.",
        "",
        f"**Verdict:** {t.verdict}.",
        "",
    ]
    if t.by_category:
        lines += ["| Category | Worse | Better | Net |", "| --- | --- | --- | --- |"]
        for cat, c in t.by_category.items():
            lines.append(
                f"| {cat} | {c['worse']} | {c['better']} | {c['better'] - c['worse']:+d} |"
            )
        lines.append("")
    for stage, info in t.training.items():
        lo, hi = info["local_steps"]
        lines.append(f"**Trained in between ({stage}, local steps {lo} to {hi}):**")
        if "examples_by_category" in info:
            cats = ", ".join(f"{k} {v}" for k, v in sorted(info["examples_by_category"].items()))
            lines.append(f"- {info['examples']} examples: {cats}")
        if "mean_reward" in info:
            rw = ", ".join(f"{k} {v:.3f}" for k, v in info["mean_reward"].items())
            lines.append(f"- {info['rollouts']} scored rollouts; mean reward {rw}")
        if "loss" in info:
            lines.append(f"- training loss logged: {info['loss'][0]:.4f} to {info['loss'][-1]:.4f}")
        lines.append("")
    return "\n".join(lines)
