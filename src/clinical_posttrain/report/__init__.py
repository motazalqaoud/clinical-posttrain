"""Eval report (Markdown), analysis (JSON) and dashboard (HTML) for a run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build(run_root: Path, *, refresh_s: int | None = None, system: str = "model") -> dict[str, Any]:
    """Write ``runs/<run>/report/{report.md, analysis.json, dashboard.html}``."""
    from clinical_posttrain.report import dashboard, markdown
    from clinical_posttrain.report.analysis import analyse

    a = analyse(Path(run_root), system)
    out = Path(run_root) / "report"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(markdown.render(a), encoding="utf-8")
    (out / "dashboard.html").write_text(dashboard.render(a, refresh_s=refresh_s), encoding="utf-8")
    public = {k: v for k, v in a.items() if not k.startswith("_")}
    (out / "analysis.json").write_text(json.dumps(public, indent=2), encoding="utf-8")
    return a
