"""Eval mix: which evals agree, which say the same thing, which have stopped moving,
and the smallest set that predicts the full picture.

All of it works on the checkpoint-by-eval score matrix of one run:

- ``agreement``: Spearman rank correlation of every pair of evals across checkpoints
  (do they rank checkpoints the same way?);
- ``redundant``: pairs above a correlation threshold (one of the two adds little);
- ``saturation``: an eval is saturated when its recent scores sit near the ceiling, or
  when it stopped moving: the range over the last third of checkpoints is below its
  paired detectable difference;
- ``smallest_subset``: greedy forward selection of evals whose mean, fitted by least
  squares, predicts the mean of all evals with leave-one-out R^2 at or above a target.

With few checkpoints these are rough; the report says how many points each uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import numpy as np

from clinical_posttrain.evals.timeline import Timeline, compare


def matrix(timeline: Timeline, system: str = "model") -> tuple[list[int], list[str], np.ndarray]:
    """Steps x evals matrix over steps every eval has scored (NaN-free)."""
    series: dict[str, dict[int, float]] = {}
    for name, systems in timeline.items():
        points = systems.get(system) or next(iter(systems.values()))
        series[name] = {p.step: p.score for p in points}
    if not series:
        return [], [], np.zeros((0, 0))
    steps = sorted(set.intersection(*(set(s) for s in series.values())))
    names = sorted(series)
    m = np.array([[series[n][s] for n in names] for s in steps], dtype=float)
    return steps, names, m


def _ranks(x: np.ndarray) -> np.ndarray:
    order = x.argsort(kind="stable")
    ranks = np.empty(len(x), dtype=float)
    ranks[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):  # average ranks for ties
        idx = x == v
        ranks[idx] = ranks[idx].mean()
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = _ranks(a), _ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def agreement(names: list[str], m: np.ndarray) -> dict[tuple[str, str], float]:
    out = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            out[(names[i], names[j])] = round(spearman(m[:, i], m[:, j]), 3)
    return out


def redundant(agree: dict[tuple[str, str], float], threshold: float = 0.9) -> list[tuple[str, str]]:
    return [pair for pair, r in agree.items() if r == r and r >= threshold]


@dataclass(frozen=True)
class Saturation:
    eval_name: str
    saturated: bool
    reason: str


def saturation(
    timeline: Timeline, system: str = "model", ceiling: float = 0.95
) -> list[Saturation]:
    out = []
    for name, systems in sorted(timeline.items()):
        points = systems.get(system) or next(iter(systems.values()))
        if len(points) < 3:
            out.append(Saturation(name, False, f"only {len(points)} checkpoints"))
            continue
        tail = points[-max(3, len(points) // 3) :]
        recent = [p.score for p in tail]
        if min(recent) >= ceiling:
            out.append(Saturation(name, True, f"last scores at or above {ceiling:.2f}"))
            continue
        mdds = [compare(a, b).mdd for a, b in zip(tail, tail[1:], strict=False)]
        mdd = median(mdds) if mdds else 0.0
        spread = max(recent) - min(recent)
        if spread == 0:
            out.append(
                Saturation(name, True, f"flat: no change over the last {len(tail)} checkpoints")
            )
        elif mdd > 0 and spread < mdd:
            out.append(
                Saturation(
                    name,
                    True,
                    f"flat: range {spread:.3f} over the last {len(tail)} checkpoints, "
                    f"below the detectable difference {mdd:.3f}",
                )
            )
        else:
            out.append(Saturation(name, False, f"still moving: range {spread:.3f}"))
    return out


def _loo_r2(x: np.ndarray, y: np.ndarray) -> float:
    """Leave-one-out R^2 of y ~ a + b x."""
    n = len(y)
    if n < 3 or np.var(y) == 0:
        return float("nan")
    preds = np.empty(n)
    for i in range(n):
        keep = np.arange(n) != i
        xs, ys = x[keep], y[keep]
        if np.var(xs) == 0:
            preds[i] = ys.mean()
            continue
        b = np.cov(xs, ys, bias=True)[0, 1] / np.var(xs)
        preds[i] = ys.mean() + b * (x[i] - xs.mean())
    return float(1 - ((y - preds) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def smallest_subset(
    names: list[str], m: np.ndarray, target_r2: float = 0.95
) -> tuple[list[str], float]:
    """Fewest evals whose mean predicts the mean of all evals (leave-one-out R^2)."""
    if m.size == 0:
        return [], float("nan")
    y = m.mean(axis=1)
    chosen: list[int] = []
    best_r2 = float("-inf")
    while len(chosen) < len(names):
        scored = []
        for j in range(len(names)):
            if j in chosen:
                continue
            r2 = _loo_r2(m[:, chosen + [j]].mean(axis=1), y)
            scored.append((r2 if r2 == r2 else float("-inf"), -j))  # ties: first listed
        r2, neg_j = max(scored)
        j = -neg_j
        chosen.append(j)
        best_r2 = r2
        if r2 >= target_r2:
            break
    return [names[j] for j in chosen], round(best_r2, 3)
