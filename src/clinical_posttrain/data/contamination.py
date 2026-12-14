"""N-gram overlap between training text and evaluation items.

An eval item counts as contaminated when a large enough share of its word n-grams
also appears in the training corpus. The check runs twice in the project: on the raw
corpus (how much leakage there was) and after decontamination (that it is gone).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

_WORD = re.compile(r"[a-z0-9]+")


def normalise(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def build_index(texts: Iterable[str], n: int = 13, max_shared: int = 0) -> set[tuple[str, ...]]:
    """All word n-grams in the texts. Fine for eval sets and moderate corpora; swap for a
    Bloom filter or suffix array at full scale.

    ``max_shared`` > 0 leaves out n-grams found in more than that many different texts.
    Exam questions share stock phrasing ("which of the following is the most
    appropriate next step in management"); an n-gram that many eval items contain is
    boilerplate, not leakage, and would otherwise remove every training question that
    uses it."""
    if max_shared <= 0:
        index: set[tuple[str, ...]] = set()
        for text in texts:
            index |= ngrams(normalise(text), n)
        return index
    seen: dict[tuple[str, ...], int] = {}
    for text in texts:
        for g in ngrams(normalise(text), n):
            seen[g] = seen.get(g, 0) + 1
    return {g for g, c in seen.items() if c <= max_shared}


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


def check_stream(
    eval_items: dict[str, str],
    corpus_texts: Iterable[str],
    *,
    n: int = 13,
    threshold: float = 0.5,
) -> ContaminationReport:
    """Same result as ``check(eval_items, build_index(corpus_texts, n))``, but only the
    eval sets' n-grams are held in memory and the corpus is streamed once. This is the
    form that scales to a full abstract corpus."""
    item_grams = {k: ngrams(normalise(t), n) for k, t in eval_items.items()}
    wanted: set[tuple[str, ...]] = set().union(*item_grams.values()) if item_grams else set()
    hit: set[tuple[str, ...]] = set()
    for text in corpus_texts:
        tokens = normalise(text)
        for i in range(len(tokens) - n + 1):
            g = tuple(tokens[i : i + n])
            if g in wanted:
                hit.add(g)
    report = ContaminationReport(n=n, threshold=threshold, total=len(eval_items))
    for item_id, grams in item_grams.items():
        share = len(grams & hit) / len(grams) if grams else 0.0
        report.overlap[item_id] = round(share, 4)
        if grams and share >= threshold:
            report.contaminated.append(item_id)
    return report


def before_after(
    eval_sets: dict[str, dict[str, str]],
    raw_texts: Callable[[], Iterable[str]],
    clean_texts: Callable[[], Iterable[str]],
    *,
    n: int = 13,
    threshold: float = 0.5,
) -> dict[str, dict[str, float | int]]:
    """Contamination of each eval set against the raw corpus and the cleaned one.
    The text sources are callables so each corpus can be streamed twice."""
    out: dict[str, dict[str, float | int]] = {}
    for name, items in eval_sets.items():
        before = check_stream(items, raw_texts(), n=n, threshold=threshold)
        after = check_stream(items, clean_texts(), n=n, threshold=threshold)
        out[name] = {
            "items": before.total,
            "contaminated_before": len(before.contaminated),
            "rate_before": round(before.rate, 4),
            "contaminated_after": len(after.contaminated),
            "rate_after": round(after.rate, 4),
            "max_overlap_after": max(after.overlap.values(), default=0.0),
        }
    return out
