"""Training records for each stage, built from rows in the common QA format.

The prompt is the same one clinical-eval uses to score multiple-choice items, so the
model is trained and evaluated on one format and a score change is not a format change.

- SFT: conversational prompt and completion (the letter, or a worked answer that
  ends in 'Answer: X' with the reasoning prompt) (``{"prompt": [user], "completion":
  [assistant]}``), so the loss covers the answer only. Corpus text, if mixed in, goes
  in as ``{"text": ...}`` in a separate file (``format: text``).
- DPO: the correct letter is chosen, one wrong letter is rejected. The wrong letter is
  picked from the row's id, so the pairs are the same on every run.
- GRPO: the prompt plus the answer key; the reward functions read the key.

Every record keeps ``id`` (and ``category``), so a checkpoint's change in score can be
traced back to the examples it was trained on.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable
from typing import Any

Row = dict[str, Any]

# Identical to clinical_eval.suites.mcqa.PROMPT (checked in the tests when installed).
PROMPT = (
    "Answer the multiple-choice question. Reply with the letter of the single best "
    "option and nothing else.\n\nQuestion: {question}\n\n{options}\n\nAnswer:"
)


# Identical to clinical_eval.suites.mcqa.REASONING_PROMPT (checked in the tests).
REASONING_PROMPT = (
    "Answer the multiple-choice question. Think it through briefly, in a few sentences, "
    "then give your final answer on its own line as 'Answer: X', where X is the letter "
    "of the single best option.\n\nQuestion: {question}\n\n{options}"
)
STYLES = {"letter": PROMPT, "reasoning": REASONING_PROMPT}


def format_prompt(question: str, options: dict[str, str], style: str = "letter") -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    return STYLES[style].format(question=question, options=opts)


def _user(row: Row, style: str = "letter") -> list[dict[str, str]]:
    return [{"role": "user", "content": format_prompt(row["question"], row["options"], style)}]


def _keep(row: Row) -> dict[str, str]:
    return {"id": str(row["id"]), "category": str(row.get("category", "default"))}


def sft_record(row: Row, style: str = "letter") -> Row:
    """Letter style: the completion is the answer letter. Reasoning style: the row's
    ``reasoning`` text (a worked answer ending in 'Answer: X'), for example a
    rejection-sampled trace from a larger model."""
    if style == "reasoning":
        if not row.get("reasoning"):
            raise ValueError(f"row {row.get('id')} has no 'reasoning' text for reasoning SFT")
        content = str(row["reasoning"])
    else:
        content = row["answer"]
    return {
        **_keep(row),
        "prompt": _user(row, style),
        "completion": [{"role": "assistant", "content": content}],
    }


def sft_text_record(row: Row) -> Row:
    """Plain text form, for mixing QA with corpus text in one language-model stage."""
    return {
        **_keep(row),
        "text": format_prompt(row["question"], row["options"]) + " " + row["answer"],
    }


def wrong_letter(row: Row, salt: str = "dpo") -> str:
    wrong = sorted(k for k in row["options"] if k != row["answer"])
    h = int(hashlib.sha256(f"{salt}:{row['id']}".encode()).hexdigest()[:8], 16)
    return wrong[h % len(wrong)]


def dpo_record(row: Row, salt: str = "dpo") -> Row:
    return {
        **_keep(row),
        "prompt": _user(row),
        "chosen": [{"role": "assistant", "content": row["answer"]}],
        "rejected": [{"role": "assistant", "content": wrong_letter(row, salt)}],
    }


def grpo_record(row: Row, style: str = "letter") -> Row:
    return {
        **_keep(row),
        "prompt": _user(row, style),
        "answer": row["answer"],
        "letters": "".join(sorted(row["options"])),
    }


BUILDERS = {"sft": sft_record, "sft_text": sft_text_record, "dpo": dpo_record, "grpo": grpo_record}


def build(rows: Iterable[Row], stage: str, style: str = "letter") -> list[Row]:
    if stage not in BUILDERS:
        raise ValueError(f"unknown stage {stage!r}; expected one of {sorted(BUILDERS)}")
    if style not in STYLES:
        raise ValueError(f"unknown prompt style {style!r}; expected one of {sorted(STYLES)}")
    if style != "letter" and stage not in ("grpo", "sft"):
        raise ValueError("the reasoning prompt style is for SFT on worked answers and GRPO")
    if stage == "grpo":
        return [grpo_record(r, style) for r in rows]
    if stage == "sft":
        return [sft_record(r, style) for r in rows]
    return [BUILDERS[stage](r) for r in rows]


def epoch_order(records: list[Row], epochs: int, seed: int) -> list[Row]:
    """Shuffle once per epoch with a fixed seed and concatenate. Training reads this
    order front to back, so the examples behind any step are known exactly."""
    order: list[Row] = []
    for epoch in range(epochs):
        batch = list(records)
        random.Random(f"{seed}:{epoch}").shuffle(batch)
        order += batch
    return order
