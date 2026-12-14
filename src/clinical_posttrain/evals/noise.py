"""How noisy is each eval during training?

For every eval (one system, normally the model being trained) this reports:

- ``n_items`` and the mean width of the score interval across checkpoints;
- ``seed_sd``: the mean spread across seeds at a checkpoint;
- ``mdd_unpaired``: the detectable difference against an independent system;
- ``mdd_paired``: the median paired detectable difference between consecutive
  checkpoints where any item changed (what a step-to-step change has to beat);
- ``signal``: how far the score moved over the run (max minus min);
- ``signal_to_noise``: ``signal / mdd_paired``. Below about 1, the eval cannot see
  anything that happened in this run; well above 1, it tracks training;
- ``real_changes``: how many step-to-step changes exceeded the paired detectable
  difference, out of how many.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from statistics import median

from clinical_posttrain.evals.timeline import Point, Timeline, compare


@dataclass(frozen=True)
class NoiseRow:
    eval_name: str
    system: str
    checkpoints: int
    n_items: int
    ci_width: float
    seed_sd: float
    mdd_unpaired: float
    mdd_paired: float
    signal: float
    signal_to_noise: float
    real_changes: int
    changes: int

    def as_dict(self) -> dict:
        return asdict(self)


def noise_row(eval_name: str, system: str, points: list[Point]) -> NoiseRow:
    changes = [compare(a, b) for a, b in zip(points, points[1:], strict=False)]
    # Steps where no item moved have a paired detectable difference of 0; they say
    # nothing about noise, so the median is over steps where something changed.
    paired = [c.mdd for c in changes if c.paired and c.mdd > 0]
    mdd_p = median(paired) if paired else (median(p.mdd for p in points) if points else 0.0)
    scores = [p.score for p in points]
    signal = (max(scores) - min(scores)) if scores else 0.0
    real = sum(1 for c in changes if abs(c.diff) > c.mdd and abs(c.diff) > 0)
    n_items = max((len(p.items) for p in points), default=0)
    return NoiseRow(
        eval_name,
        system,
        len(points),
        n_items,
        round(sum(p.high - p.low for p in points) / len(points), 4) if points else 0.0,
        round(sum(p.seed_sd for p in points) / len(points), 4) if points else 0.0,
        round(median(p.mdd for p in points), 4) if points else 0.0,
        round(mdd_p, 4),
        round(signal, 4),
        round(signal / mdd_p, 2) if mdd_p > 0 else float("inf") if signal > 0 else 0.0,
        real,
        len(changes),
    )


def noise_table(timeline: Timeline, system: str = "model") -> list[NoiseRow]:
    rows = []
    for eval_name, systems in sorted(timeline.items()):
        for name, points in systems.items():
            if system and name != system and len(systems) > 1:
                continue
            rows.append(noise_row(eval_name, name, points))
    return rows
