"""Score every checkpoint of a run with clinical-eval, once or while training runs.

Each eval config is an ordinary clinical-eval config (suite, seeds, filters); its
``systems`` are replaced by the checkpoint. Results go to::

    runs/<run>/evals/<global step>/<eval name>/results.json

Global steps continue across stages (a DPO checkpoint at step 50 after a 400 step SFT
stage is global step 450), and step 0 is the model the first stage started from, so a
plot of a whole run has one x axis. A checkpoint is scored once; rerunning skips it.

Watch mode polls for new checkpoints, scores them, refreshes the dashboard, and stops
when every stage in ``stages.json`` has finished and nothing is left to score.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Checkpoint:
    step: int  # global step
    stage: str
    local_step: int
    path: Path


def _stages(run_root: Path) -> list[dict[str, Any]]:
    path = run_root / "stages.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _meta(run_root: Path, stage: str) -> dict[str, Any]:
    path = run_root / stage / "run_meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def discover(run_root: Path, *, include_base: bool = True) -> list[Checkpoint]:
    """Checkpoints that are complete on disk (``trainer_state.json`` written)."""
    run_root = Path(run_root)
    stages = _stages(run_root)
    found: dict[int, Checkpoint] = {}
    if include_base and stages:
        first = stages[0]
        found[0] = Checkpoint(0, "base", 0, Path(first["init_model"]))
    for s in stages:
        stage_dir, offset = run_root / s["stage"], int(s["offset"])
        for ck in stage_dir.glob("checkpoint-*"):
            if not (ck / "trainer_state.json").exists():
                continue  # still being written
            local = int(ck.name.rsplit("-", 1)[1])
            found[offset + local] = Checkpoint(offset + local, s["stage"], local, ck)
    return [found[k] for k in sorted(found)]


def finished(run_root: Path) -> bool:
    stages = _stages(run_root)
    return bool(stages) and all(
        _meta(run_root, s["stage"]).get("status") == "finished" for s in stages
    )


def eval_name(config_path: Path) -> str:
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    return str(cfg.get("name") or Path(config_path).stem)


def result_path(run_root: Path, step: int, name: str) -> Path:
    return Path(run_root) / "evals" / str(step) / name / "results.json"


def score_checkpoint(
    ck: Checkpoint,
    eval_config: Path,
    run_root: Path,
    system: Any,
    *,
    runner: Callable[..., dict[str, Any]] | None = None,
) -> Path:
    """Run one eval config on one checkpoint; return the results path. ``system`` is a
    clinical-eval system block (built per call) or a built system (reused)."""
    if runner is None:
        from clinical_eval.runner import run as default_runner

        runner = default_runner
    out = result_path(run_root, ck.step, eval_name(eval_config)).parent
    meta = {"step": ck.step, "stage": ck.stage, "local_step": ck.local_step, "path": str(ck.path)}
    runner(eval_config, out, systems=[system], meta=meta)
    return out / "results.json"


def system_spec(ck: Checkpoint, system: dict[str, Any] | None) -> dict[str, Any]:
    return {"kind": "hf", **(system or {}), "name": "model", "path": str(ck.path)}


def score_run(
    run_root: Path,
    eval_configs: list[Path],
    system: dict[str, Any] | None = None,
    *,
    watch: bool = False,
    interval_s: float = 30.0,
    on_new: Callable[[], None] | None = None,
    runner: Callable[..., dict[str, Any]] | None = None,
    build: Callable[[dict[str, Any]], Any] | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Score every unscored (checkpoint, eval) pair, loading each checkpoint once; in
    watch mode keep going until the run has finished. Returns results written."""
    if build is None:
        from clinical_eval.systems import make_system

        build = make_system
    written = 0
    while True:
        done_before = finished(run_root)  # read first, so a late checkpoint is not missed
        new = 0
        for ck in discover(run_root):
            todo = [
                cfg
                for cfg in eval_configs
                if not result_path(run_root, ck.step, eval_name(cfg)).exists()
            ]
            if not todo:
                continue
            loaded = build(system_spec(ck, system))
            for cfg in todo:
                log(f"scoring step {ck.step} ({ck.stage}) on {eval_name(cfg)}")
                score_checkpoint(ck, cfg, run_root, loaded, runner=runner)
                new += 1
            del loaded
        written += new
        if new and on_new:
            on_new()
        if not watch or (done_before and not new):
            return written
        time.sleep(interval_s)
