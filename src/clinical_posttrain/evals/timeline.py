"""Checkpoint timeline built from clinical-eval ``results.json`` files.

Layout: ``runs/<run>/evals/<step>/<eval-name>/results.json``. For each eval the
timeline holds the score, its interval and its detectable difference at every step.

``alerts`` flags a drop between consecutive checkpoints only when it is larger than
the eval's detectable difference, so ordinary eval noise does not page anyone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Point:
    step: int
    score: float
    low: float
    high: float
    mdd: float


@dataclass(frozen=True)
class Alert:
    eval_name: str
    system: str
    from_step: int
    to_step: int
    drop: float
    mdd: float

    def __str__(self) -> str:
        return (
            f"{self.eval_name}: {self.system} dropped {self.drop:.3f} from step "
            f"{self.from_step} to {self.to_step} (detectable difference {self.mdd:.3f})"
        )


Timeline = dict[str, dict[str, list[Point]]]  # eval -> system -> points by step


def load_timeline(eval_root: Path) -> Timeline:
    timeline: Timeline = {}
    for path in sorted(Path(eval_root).glob("*/*/results.json")):
        step = int(path.parent.parent.name)
        eval_name = path.parent.name
        data = json.loads(path.read_text(encoding="utf-8"))
        for system, s in data["systems"].items():
            score = s["score"]
            point = Point(
                step, score["estimate"], score["low"], score["high"], s["mdd_vs_independent_system"]
            )
            timeline.setdefault(eval_name, {}).setdefault(system, []).append(point)
    for systems in timeline.values():
        for points in systems.values():
            points.sort(key=lambda p: p.step)
    return timeline


def alerts(timeline: Timeline) -> list[Alert]:
    """Drops between consecutive checkpoints larger than the eval's detectable difference.

    Successive checkpoints answer the same items, so the paired detectable difference
    would be smaller; the unpaired one used here is the conservative choice until the
    paired comparison is wired in from clinical-eval.
    """
    found = []
    for eval_name, systems in timeline.items():
        for system, points in systems.items():
            for prev, cur in zip(points, points[1:], strict=False):
                drop = prev.score - cur.score
                if drop > max(prev.mdd, cur.mdd):
                    found.append(
                        Alert(
                            eval_name,
                            system,
                            prev.step,
                            cur.step,
                            round(drop, 4),
                            max(prev.mdd, cur.mdd),
                        )
                    )
    return found
