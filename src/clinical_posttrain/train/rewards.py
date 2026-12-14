"""Rewards for GRPO on multiple-choice QA, and a log of every rollout.

The answer is parsed the same way clinical-eval scores it (first standalone option
letter), so the reward and the eval cannot disagree about what an answer is.

Reward functions follow the TRL signature: they get the batch's ``completions`` plus
every dataset column as keyword arguments, and return one float per completion.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any


def extract_choice(output: str, letters: str) -> str | None:
    """Same rule as clinical_eval.suites.mcqa.extract_choice."""
    allowed = "".join(sorted(letters))
    match = re.search(rf"(?<![A-Za-z])([{allowed}])(?![A-Za-z])", output.strip())
    return match.group(1) if match else None


def _text(completion: Any) -> str:
    if isinstance(completion, list):  # conversational: [{"role": ..., "content": ...}]
        return "".join(str(m.get("content", "")) for m in completion)
    return str(completion)


def correctness(
    completions: list[Any], answer: list[str], letters: list[str], **_: Any
) -> list[float]:
    """1 when the parsed letter matches the key, else 0."""
    return [
        float(extract_choice(_text(c), lt) == a)
        for c, a, lt in zip(completions, answer, letters, strict=True)
    ]


def format_ok(completions: list[Any], letters: list[str], **_: Any) -> list[float]:
    """0.2 when the reply is exactly one option letter (what the prompt asks for)."""
    out = []
    for c, lt in zip(completions, letters, strict=True):
        text = _text(c).strip().rstrip(".").strip("()")
        out.append(0.2 if len(text) == 1 and text in lt else 0.0)
    return out


REWARDS: dict[str, Callable[..., list[float]]] = {
    "correctness": correctness,
    "format": format_ok,
}


class RolloutLog:
    """Wraps reward functions so every scored completion is written to
    ``rollouts.jsonl`` with the training step, the example id and each reward.

    ``step`` is kept current by a trainer callback; the log is what a regression trace
    reads to see what the policy was doing between two checkpoints.
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.step = 0

    def wrap(self, name: str, fn: Callable[..., list[float]]) -> Callable[..., list[float]]:
        def logged(completions: list[Any], **kwargs: Any) -> list[float]:
            rewards = fn(completions, **kwargs)
            ids = kwargs.get("id") or [None] * len(rewards)
            with self.path.open("a", encoding="utf-8") as fh:
                for rid, c, r in zip(ids, completions, rewards, strict=True):
                    rec = {"step": self.step, "id": rid, "reward": name, "value": r}
                    rec["completion"] = _text(c)[:200]
                    fh.write(json.dumps(rec) + "\n")
            return rewards

        logged.__name__ = name
        return logged
