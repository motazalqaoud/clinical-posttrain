"""Data card (Hugging Face dataset README) from a pipeline manifest.

Every number in the card comes from ``manifest.json`` and, if given, the before/after
contamination report, so the card cannot drift from the data. Fields that need a human
(licence, sources, intended use) are passed in or left as clear placeholders.
"""

from __future__ import annotations

from typing import Any


def render(
    manifest: dict[str, Any],
    *,
    name: str,
    licence: str = "TODO: set after the licence check",
    sources: list[str] | None = None,
    contamination: dict[str, dict[str, Any]] | None = None,
) -> str:
    c = manifest["counts"]
    files = manifest["files"]
    cfg = manifest["config"]
    total_out = sum(f["records"] for f in files.values())
    lines = [
        "---",
        f"license: {licence}",
        "language: [en]",
        "task_categories: [question-answering]",
        "tags: [medical, clinical, post-training, decontaminated]",
        "---",
        "",
        f"# {name}",
        "",
        "Training data for clinical-posttrain, built by its reproducible pipeline: filter, "
        "deduplicate, decontaminate against every eval set, deterministic split, SHA-256 "
        "per file.",
        "",
        "## Sources",
        "",
    ]
    lines += [f"- {s}" for s in (sources or ["TODO: list each source with its licence"])]
    lines += [
        "",
        f"Source file SHA-256: `{manifest.get('source_sha256', 'n/a')}`",
        "",
        "## What the pipeline removed",
        "",
        "| Step | Records |",
        "| --- | --- |",
        f"| Input | {c['input']} |",
        f"| Too short (< {cfg['min_words']} words) | {c['too_short']} |",
        f"| Too long (> {cfg['max_words']} words) | {c['too_long']} |",
        f"| Not English | {c.get('not_english', 0)} |",
        f"| Excluded topics | {c['excluded_topic']} |",
        f"| Duplicates (after normalisation) | {c['duplicate']} |",
        f"| Overlapping an eval set ({cfg['ngram']}-gram) | {c['contaminated']} |",
        f"| **Kept** | **{total_out}** |",
        "",
        "Excluded topics: a private list of "
        f"{cfg['exclude_topics']['terms'] if isinstance(cfg['exclude_topics'], dict) else len(cfg['exclude_topics'])}"
        " terms, applied to every record (the count above).",
        "",
        "## Files",
        "",
        "| Split | Records | SHA-256 |",
        "| --- | --- | --- |",
    ]
    for split, f in files.items():
        lines.append(f"| {split} | {f['records']} | `{f['sha256']}` |")
    if contamination:
        lines += [
            "",
            "## Contamination against the eval sets",
            "",
            f"An eval item counts as contaminated when at least half of its {cfg['ngram']}-word "
            "n-grams appear in the corpus.",
            "",
            "| Eval set | Items | Before | After |",
            "| --- | --- | --- | --- |",
        ]
        for ev, r in contamination.items():
            lines.append(
                f"| {ev} | {r['items']} | {r['contaminated_before']} ({r['rate_before']:.1%}) "
                f"| {r['contaminated_after']} ({r['rate_after']:.1%}) |"
            )
    lines += [
        "",
        "## Intended use and limits",
        "",
        "Research on post-training and evaluation of small open models. Not for clinical "
        "use. Scores on question answering are not clinical outcomes.",
        "",
    ]
    return "\n".join(lines)
