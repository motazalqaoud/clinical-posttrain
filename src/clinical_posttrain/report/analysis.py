"""Everything the report and the dashboard show, computed once from a run's files."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from clinical_posttrain.evals import mix
from clinical_posttrain.evals.noise import noise_table
from clinical_posttrain.evals.regression import trace
from clinical_posttrain.evals.timeline import Timeline, alerts, load_timeline


def _clean(x: Any) -> Any:
    """JSON-safe: NaN and infinity become None."""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    return x


def analyse(run_root: Path, system: str = "model", max_traces: int = 5) -> dict[str, Any]:
    run_root = Path(run_root)
    timeline: Timeline = load_timeline(run_root / "evals")
    stages_path = run_root / "stages.json"
    stages = json.loads(stages_path.read_text()) if stages_path.exists() else []
    steps, names, m = mix.matrix(timeline, system)
    agree = mix.agreement(names, m) if len(steps) >= 3 else {}
    subset, r2 = mix.smallest_subset(names, m) if len(steps) >= 3 and names else ([], float("nan"))
    found = alerts(timeline)
    traces = [
        trace(timeline, a.eval_name, a.from_step, a.to_step, run_root=run_root, system=a.system)
        for a in found[:max_traces]
    ]
    contamination_path = run_root / "contamination.json"
    series = {
        name: [
            {
                "step": p.step,
                "stage": p.stage,
                "score": p.score,
                "low": p.low,
                "high": p.high,
                "seed_sd": p.seed_sd,
                "n_items": len(p.items),
            }
            for p in (systems.get(system) or next(iter(systems.values())))
        ]
        for name, systems in sorted(timeline.items())
    }
    return _clean(
        {
            "run": run_root.name,
            "stages": stages,
            "series": series,
            "noise": [r.as_dict() for r in noise_table(timeline, system)],
            "mix": {
                "checkpoints": len(steps),
                "agreement": [{"a": a, "b": b, "spearman": r} for (a, b), r in agree.items()],
                "redundant": [list(p) for p in mix.redundant(agree)],
                "saturation": [s.__dict__ for s in mix.saturation(timeline, system)],
                "smallest_subset": {"evals": subset, "loo_r2": r2, "of": len(names)},
            },
            "alerts": [a.__dict__ for a in found],
            "traces": [
                {**t.__dict__, "verdict": t.verdict, "seed_sd": list(t.seed_sd)} for t in traces
            ],
            "_trace_objects": traces,
            "contamination": json.loads(contamination_path.read_text())
            if contamination_path.exists()
            else None,
        }
    )
