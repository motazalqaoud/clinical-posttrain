"""Checkpoint timeline built from clinical-eval ``results.json`` files.

Layout: ``runs/<run>/evals/<step>/<eval-name>/results.json``. For each eval the
timeline holds, at every step: the score, its interval, the seed spread, the unpaired
detectable difference and the per-item scores (averaged over seeds).

``alerts`` flags a drop between consecutive checkpoints only when it is larger than the
smallest difference the eval can detect. Consecutive checkpoints answer the same items,
so the paired detectable difference is used when per-item scores are present (it is
usually much smaller, because most items do not change); otherwise the conservative
unpaired one.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

Z_80 = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)  # alpha 0.05, power 0.8


@dataclass(frozen=True)
class Point:
    step: int
    score: float
    low: float
    high: float
    mdd: float  # unpaired, vs an independent system
    seed_sd: float = 0.0
    stage: str = ""
    items: dict[str, float] = field(default_factory=dict, compare=False, repr=False)
    categories: dict[str, str] = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class Change:
    """Paired comparison of two checkpoints on the items both answered."""

    n: int
    diff: float  # later minus earlier
    mdd: float
    paired: bool
    worse: list[str]  # items that lost score
    better: list[str]


@dataclass(frozen=True)
class Alert:
    eval_name: str
    system: str
    from_step: int
    to_step: int
    drop: float
    mdd: float
    paired: bool = False

    def __str__(self) -> str:
        kind = "paired" if self.paired else "unpaired"
        return (
            f"{self.eval_name}: {self.system} dropped {self.drop:.3f} from step "
            f"{self.from_step} to {self.to_step} ({kind} detectable difference {self.mdd:.3f})"
        )


Timeline = dict[str, dict[str, list[Point]]]  # eval -> system -> points by step


def _items(data: dict, system: str) -> tuple[dict[str, float], dict[str, str]]:
    rows = data.get("items", {}).get(system, [])
    sums: dict[str, list[float]] = {}
    cats: dict[str, str] = {}
    for r in rows:
        sums.setdefault(r["item_id"], []).append(float(r["score"]))
        cats[r["item_id"]] = r.get("category", "default")
    return {k: sum(v) / len(v) for k, v in sums.items()}, cats


def load_timeline(eval_root: Path) -> Timeline:
    timeline: Timeline = {}
    for path in sorted(Path(eval_root).glob("*/*/results.json")):
        step = int(path.parent.parent.name)
        eval_name = path.parent.name
        data = json.loads(path.read_text(encoding="utf-8"))
        stage = str(data.get("meta", {}).get("stage", ""))
        for system, s in data["systems"].items():
            score = s["score"]
            items, cats = _items(data, system)
            point = Point(
                step,
                score["estimate"],
                score["low"],
                score["high"],
                s["mdd_vs_independent_system"],
                float(s.get("seeds", {}).get("std", 0.0)),
                stage,
                items,
                cats,
            )
            timeline.setdefault(eval_name, {}).setdefault(system, []).append(point)
    for systems in timeline.values():
        for points in systems.values():
            points.sort(key=lambda p: p.step)
    return timeline


def compare(prev: Point, cur: Point) -> Change:
    common = sorted(set(prev.items) & set(cur.items))
    if not common:
        return Change(0, cur.score - prev.score, max(prev.mdd, cur.mdd), False, [], [])
    d = [cur.items[i] - prev.items[i] for i in common]
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    mdd = Z_80 * math.sqrt(var / n)
    worse = [i for i, x in zip(common, d, strict=True) if x < 0]
    better = [i for i, x in zip(common, d, strict=True) if x > 0]
    return Change(n, mean, mdd, True, worse, better)


def alerts(timeline: Timeline) -> list[Alert]:
    """Drops between consecutive checkpoints larger than the eval's detectable
    difference (paired when per-item scores are available)."""
    found = []
    for eval_name, systems in timeline.items():
        for system, points in systems.items():
            for prev, cur in zip(points, points[1:], strict=False):
                ch = compare(prev, cur)
                drop = -ch.diff
                if ch.n and drop > 0 and ch.mdd == 0:
                    # every item moved the same way: no noise at all, so any drop is real
                    found.append(
                        Alert(eval_name, system, prev.step, cur.step, round(drop, 4), 0.0, True)
                    )
                elif drop > ch.mdd:
                    found.append(
                        Alert(
                            eval_name,
                            system,
                            prev.step,
                            cur.step,
                            round(drop, 4),
                            round(ch.mdd, 4),
                            ch.paired,
                        )
                    )
    return found
