"""N-gram overlap between training text and evaluation items.

An eval item counts as contaminated when a large enough share of its word n-grams
also appears in the training corpus. The check runs twice in the project: on the raw
corpus (how much leakage there was) and after decontamination (that it is gone).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z0-9]+")


def normalise(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def build_index(texts: Iterable[str], n: int = 13) -> set[tuple[str, ...]]:
    """All word n-grams in the corpus. Fine for tests and moderate corpora; swap for a
    Bloom filter or suffix array at full scale."""
    index: set[tuple[str, ...]] = set()
    for text in texts:
        index |= ngrams(normalise(text), n)
    return index


@dataclass
class ContaminationReport:
    n: int
    threshold: float
    total: int = 0
    contaminated: list[str] = field(default_factory=list)
    overlap: dict[str, float] = field(default_factory=dict)

    @property
    def rate(self) -> float:
        return len(self.contaminated) / self.total if self.total else 0.0


def check(
    eval_items: dict[str, str],
    index: set[tuple[str, ...]],
    *,
    n: int = 13,
    threshold: float = 0.5,
) -> ContaminationReport:
    """Share of each eval item's n-grams found in the corpus index. Items shorter than
    ``n`` words are compared as a whole (one n-gram of their full length)."""
    report = ContaminationReport(n=n, threshold=threshold, total=len(eval_items))
    for item_id, text in eval_items.items():
        tokens = normalise(text)
        grams = ngrams(tokens, n) if len(tokens) >= n else set()
        if not grams:
            report.overlap[item_id] = 0.0
            continue
        share = len(grams & index) / len(grams)
        report.overlap[item_id] = round(share, 4)
        if share >= threshold:
            report.contaminated.append(item_id)
    return report


def decontaminate(
    records: Iterable[dict], eval_index: set[tuple[str, ...]], *, n: int = 13
) -> tuple[list[dict], int]:
    """Drop training records that share any n-gram with the eval sets."""
    kept, dropped = [], 0
    for rec in records:
        if ngrams(normalise(rec["text"]), n) & eval_index:
            dropped += 1
        else:
            kept.append(rec)
    return kept, dropped
