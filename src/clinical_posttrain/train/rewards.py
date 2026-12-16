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


def extract_final(output: str, letters: str) -> str | None:
    """Same rule as clinical_eval.suites.mcqa.extract_final: the letter on the last
    'Answer: X' line."""
    allowed = "".join(sorted(letters))
    found = re.findall(
        rf"answer\s*\**\s*[:：]\s*\**\s*\(?([{allowed}])\)?(?![A-Za-z])", output, re.I
    )
    return found[-1].upper() if found else None


def correctness_final(
    completions: list[Any], answer: list[str], letters: list[str], **_: Any
) -> list[float]:
    """1 when the letter on the last 'Answer: X' line matches the key, else 0."""
    return [
        float(extract_final(_text(c), lt) == a)
        for c, a, lt in zip(completions, answer, letters, strict=True)
    ]


def format_final(completions: list[Any], letters: list[str], **_: Any) -> list[float]:
    """0.2 when the reply ends with one 'Answer: X' line (reasoning, then the answer)."""
    out = []
    for c, lt in zip(completions, letters, strict=True):
        text = _text(c).strip()
        last = text.splitlines()[-1] if text else ""
        ok = (
            extract_final(last, lt) is not None
            and len(re.findall(r"answer\s*[:：]", text, re.I)) == 1
        )
        out.append(0.2 if ok else 0.0)
    return out


REASONING_WORDS = (25, 250)


def reasoning_words(text: str) -> int:
    """Words before the last 'Answer:' (the reasoning part of a reply)."""
    parts = re.split(r"answer\s*\**\s*[:：]", text, flags=re.I)
    return len(" ".join(parts[:-1]).split()) if len(parts) > 1 else 0


def reasoning_final(completions: list[Any], letters: list[str], **_: Any) -> list[float]:
    """0.2 when the reply has the 'Answer: X' format of format_final AND some reasoning
    before it (25 to 250 words). Rewarding the format alone let the policy drop the
    reasoning and answer straight away (experiment v3)."""
    lo, hi = REASONING_WORDS
    fmt = format_final(completions, letters)
    out = []
    for c, f in zip(completions, fmt, strict=True):
        n = reasoning_words(_text(c))
        out.append(0.2 if f > 0 and lo <= n <= hi else 0.0)
    return out


REWARDS: dict[str, Callable[..., list[float]]] = {
    "correctness": correctness,
    "format": format_ok,
    "correctness_final": correctness_final,
    "format_final": format_final,
    "reasoning_final": reasoning_final,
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
