"""Public medical QA sets in one multiple-choice format.

The common format is the one clinical-eval scores::

    {"id": "...", "question": "...", "options": {"A": "...", ...}, "answer": "C",
     "category": "...", "source": "..."}

Converters take one raw row of a public dataset as it comes from ``datasets`` (or its
JSONL export) and return a common row, or ``None`` when the row cannot be used (no
answer key, unknown answer). Field names follow the public releases; check each
dataset's licence before using it (the January licence check), the code does not.

``to_text`` renders a row as plain text, which is what the data pipeline filters,
deduplicates and decontaminates.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Iterator
from typing import Any

Row = dict[str, Any]
LETTERS = "ABCDEFGHIJ"


def _digest(text: str) -> str:
    return hashlib.sha256(_clean(text).encode()).hexdigest()[:12]


def _clean(text: Any) -> str:
    return " ".join(str(text or "").split())


def _row(
    rid: str, question: str, options: dict[str, str], answer: str, category: str, source: str
) -> Row | None:
    question = _clean(question)
    options = {k: _clean(v) for k, v in options.items() if _clean(v)}
    if not question or answer not in options or len(options) < 2:
        return None
    return {
        "id": f"{source}:{rid}",
        "question": question,
        "options": options,
        "answer": answer,
        "category": _clean(category) or "default",
        "source": source,
    }


def from_mcqa(raw: Row, source: str = "mcqa") -> Row | None:
    """Rows already in the common format (clinical-eval JSONL)."""
    return _row(
        str(raw["id"]),
        raw["question"],
        dict(raw["options"]),
        str(raw["answer"]),
        raw.get("category", "default"),
        raw.get("source", source),
    )


def from_medmcqa(raw: Row, source: str = "medmcqa") -> Row | None:
    """MedMCQA: ``question``, ``opa``..``opd``, ``cop`` (0 to 3), ``subject_name``."""
    cop = raw.get("cop")
    if cop is None or int(cop) not in range(4):
        return None
    options = {L: raw.get(f"op{c}", "") for L, c in zip("ABCD", "abcd", strict=True)}
    return _row(
        str(raw["id"]),
        raw["question"],
        options,
        "ABCD"[int(cop)],
        raw.get("subject_name", ""),
        source,
    )


def from_medqa(raw: Row, source: str = "medqa") -> Row | None:
    """MedQA (USMLE, 4 or 5 options): ``question``, ``options`` (dict or list of
    ``{"key", "value"}``), ``answer_idx`` (a letter), ``meta_info``."""
    opts = raw["options"]
    if isinstance(opts, list):
        opts = {o["key"]: o["value"] for o in opts}
    rid = str(raw.get("id") or raw.get("_index") or _digest(raw["question"]))
    return _row(
        rid, raw["question"], dict(opts), str(raw["answer_idx"]), raw.get("meta_info", ""), source
    )


def from_pubmedqa(raw: Row, source: str = "pubmedqa") -> Row | None:
    """PubMedQA labelled set: ``pubid``, ``question``, ``context`` ({"contexts": [...]}),
    ``final_decision`` (yes, no, maybe). The context goes into the question."""
    decision = str(raw.get("final_decision", "")).lower()
    mapping = {"yes": "A", "no": "B", "maybe": "C"}
    if decision not in mapping:
        return None
    ctx = raw.get("context") or {}
    contexts = ctx.get("contexts", []) if isinstance(ctx, dict) else list(ctx)
    row = _row(
        str(raw["pubid"]),
        raw["question"],
        {"A": "yes", "B": "no", "C": "maybe"},
        mapping[decision],
        "pubmedqa",
        source,
    )
    if row and contexts:
        context = _clean(" ".join(str(c) for c in contexts))
        row["question"] = f"{context}\n\nQuestion: {row['question']}"
    return row


CONVERTERS: dict[str, Callable[..., Row | None]] = {
    "mcqa": from_mcqa,
    "medmcqa": from_medmcqa,
    "medqa": from_medqa,
    "pubmedqa": from_pubmedqa,
}


def convert(rows: Iterable[Row], kind: str, source: str | None = None) -> Iterator[Row]:
    if kind not in CONVERTERS:
        raise ValueError(f"unknown QA format {kind!r}; expected one of {sorted(CONVERTERS)}")
    fn = CONVERTERS[kind]
    for raw in rows:
        row = fn(raw, source or kind)
        if row is not None:
            yield row


def to_text(row: Row) -> str:
    """Question and options as one text, for filtering and n-gram checks."""
    opts = " ".join(f"{k}. {v}" for k, v in sorted(row["options"].items()))
    return f"{row['question']} {opts}"


def with_text(rows: Iterable[Row]) -> Iterator[Row]:
    """Add the ``text`` field the data pipeline works on."""
    for row in rows:
        yield {**row, "text": to_text(row)}
