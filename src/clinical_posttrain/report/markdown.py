"""The eval report: per-checkpoint scores, noise, eval mix, regressions, contamination."""

from __future__ import annotations

from typing import Any

from clinical_posttrain.evals.regression import render as render_trace


def _f(x: Any, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def render(a: dict[str, Any]) -> str:
    lines = [f"# Eval report: {a['run']}", ""]
    if a["stages"]:
        parts = [f"{s['stage']} from global step {s['offset']}" for s in a["stages"]]
        lines += ["Stages: " + "; ".join(parts) + ". Step 0 is the starting model.", ""]

    lines += ["## Scores by checkpoint", ""]
    for name, pts in a["series"].items():
        n = max((p["n_items"] for p in pts), default=0)
        lines += [
            f"### {name} ({n} items)",
            "",
            "| Step | Stage | Score (95% CI) | Seed sd |",
            "| --- | --- | --- | --- |",
        ]
        for p in pts:
            lines.append(
                f"| {p['step']} | {p['stage']} | {_f(p['score'])} [{_f(p['low'])}, "
                f"{_f(p['high'])}] | {_f(p['seed_sd'])} |"
            )
        lines.append("")

    lines += [
        "## Noise",
        "",
        "Signal to noise is how far the score moved over the run divided by the median "
        "paired detectable difference between consecutive checkpoints. Near or below 1, "
        "the eval cannot see what training did.",
        "",
        "| Eval | Items | CI width | Seed sd | Detectable diff (unpaired) | (paired, step to step) "
        "| Signal | Signal/noise | Real changes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in a["noise"]:
        lines.append(
            f"| {r['eval_name']} | {r['n_items']} | {_f(r['ci_width'])} | {_f(r['seed_sd'])} | "
            f"{_f(r['mdd_unpaired'])} | {_f(r['mdd_paired'])} | {_f(r['signal'])} | "
            f"{_f(r['signal_to_noise'], 2)} | {r['real_changes']} of {r['changes']} |"
        )

    mx = a["mix"]
    lines += [
        "",
        "## Eval mix",
        "",
        f"Computed over {mx['checkpoints']} checkpoints scored on every eval.",
        "",
    ]
    if mx["agreement"]:
        lines += ["| Eval A | Eval B | Spearman |", "| --- | --- | --- |"]
        lines += [f"| {g['a']} | {g['b']} | {_f(g['spearman'], 2)} |" for g in mx["agreement"]]
        lines.append("")
    if mx["redundant"]:
        pairs = "; ".join(f"{x} and {y}" for x, y in mx["redundant"])
        lines += [f"Redundant pairs (rank correlation at least 0.9): {pairs}.", ""]
    for s in mx["saturation"]:
        state = "saturated" if s["saturated"] else "not saturated"
        lines.append(f"- {s['eval_name']}: {state} ({s['reason']})")
    sub = mx["smallest_subset"]
    if sub["evals"]:
        lines += [
            "",
            f"Smallest subset that predicts the mean of all {sub['of']} evals: "
            f"{', '.join(sub['evals'])} (leave-one-out R^2 {_f(sub['loo_r2'])}).",
        ]

    lines += ["", "## Regressions", ""]
    if not a["alerts"]:
        lines += ["No drop between consecutive checkpoints exceeded the detectable difference.", ""]
    for al in a["alerts"]:
        kind = "paired" if al["paired"] else "unpaired"
        lines.append(
            f"- {al['eval_name']}: dropped {al['drop']:.3f} from step {al['from_step']} to "
            f"{al['to_step']} ({kind} detectable difference {al['mdd']:.3f})"
        )
    lines.append("")
    for t in a.get("_trace_objects", []):
        lines += [render_trace(t), ""]

    lines += ["## Contamination", ""]
    if a["contamination"]:
        lines += ["| Eval set | Items | Before | After |", "| --- | --- | --- | --- |"]
        for name, r in a["contamination"].items():
            lines.append(
                f"| {name} | {r['items']} | {r['contaminated_before']} ({r['rate_before']:.1%}) | "
                f"{r['contaminated_after']} ({r['rate_after']:.1%}) |"
            )
    else:
        lines.append(
            "No contamination report in this run (`clinical-posttrain contamination --before-after`)."
        )
    lines.append("")
    return "\n".join(lines)
