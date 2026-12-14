"""Self-contained HTML dashboard: one chart per eval (score with its 95% interval
across all checkpoints, stage boundaries, alerts), the noise table and the alert list.

No external scripts or fonts, so it opens from disk and can be published as is. In
watch mode it is rewritten after every scored checkpoint and reloads itself.
"""

from __future__ import annotations

import html
import json
from typing import Any

W, H = 560, 220
PAD = {"l": 44, "r": 16, "t": 16, "b": 30}

CSS = """
:root{--surface:#fff;--text:#191919;--muted:#666;--grid:#e6e6e6;--line:#257de0;
--band:#cce3fd;--crit:#dc3c3d;--stage:#9c9c9c}
@media (prefers-color-scheme:dark){:root{--surface:#191919;--text:#efefef;--muted:#9c9c9c;
--grid:#383838;--line:#338ced;--band:#1b64be;--crit:#eb6263;--stage:#666}}
body{margin:0;padding:24px;background:var(--surface);color:var(--text);
font:14px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 8px}
.sub{color:var(--muted);margin:0 0 16px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(560px,1fr));gap:20px}
.card h3{font-size:14px;margin:0 0 4px}.card p{margin:0 0 6px;color:var(--muted);font-size:12px}
svg text{fill:var(--muted);font-size:11px}
.gl{stroke:var(--grid);stroke-width:1}.ln{fill:none;stroke:var(--line);stroke-width:2}
.bd{fill:var(--band);opacity:.55}.pt{fill:var(--line);stroke:var(--surface);stroke-width:2}
.al{fill:var(--crit);stroke:var(--surface);stroke-width:2}.st{stroke:var(--stage);stroke-dasharray:3 3}
.hit{fill:transparent;cursor:crosshair}
#tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--text);
border:1px solid var(--grid);border-radius:6px;padding:6px 8px;font-size:12px;display:none;
box-shadow:0 2px 8px rgba(0,0,0,.15)}
table{border-collapse:collapse;font-size:13px}th,td{padding:4px 10px;text-align:right;
border-bottom:1px solid var(--grid)}th:first-child,td:first-child{text-align:left}
.crit{color:var(--crit);font-weight:600}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.hit').forEach(r=>{
 r.addEventListener('mousemove',e=>{tip.innerHTML=r.dataset.tip;tip.style.display='block';
 tip.style.left=(e.clientX+12)+'px';tip.style.top=(e.clientY+12)+'px'});
 r.addEventListener('mouseleave',()=>{tip.style.display='none'})});
"""


def _chart(
    name: str, pts: list[dict[str, Any]], stages: list[dict[str, Any]], alert_steps: set[int]
) -> str:
    if not pts:
        return ""
    steps = [p["step"] for p in pts]
    x0, x1 = min(steps), max(max(steps), min(steps) + 1)
    lo = min(p["low"] for p in pts)
    hi = max(p["high"] for p in pts)
    lo, hi = max(0.0, lo - 0.05), min(1.0, hi + 0.05)
    if hi - lo < 0.1:
        hi = min(1.0, lo + 0.1)
    iw, ih = W - PAD["l"] - PAD["r"], H - PAD["t"] - PAD["b"]

    def X(s: float) -> float:
        return PAD["l"] + (s - x0) / (x1 - x0) * iw

    def Y(v: float) -> float:
        return PAD["t"] + (1 - (v - lo) / (hi - lo)) * ih

    out = [
        f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{html.escape(name)} score by step">'
    ]
    for k in range(5):  # recessive grid with 5 ticks
        v = lo + (hi - lo) * k / 4
        out.append(
            f'<line class="gl" x1="{PAD["l"]}" x2="{W - PAD["r"]}" y1="{Y(v):.1f}" y2="{Y(v):.1f}"/>'
        )
        out.append(f'<text x="{PAD["l"] - 6}" y="{Y(v) + 4:.1f}" text-anchor="end">{v:.2f}</text>')
    for s in stages[1:]:
        x = X(int(s["offset"]))
        out.append(
            f'<line class="st" x1="{x:.1f}" x2="{x:.1f}" y1="{PAD["t"]}" y2="{H - PAD["b"]}"/>'
        )
        out.append(f'<text x="{x + 4:.1f}" y="{PAD["t"] + 10}">{html.escape(s["stage"])}</text>')
    if stages:
        out.append(
            f'<text x="{PAD["l"] + 4}" y="{PAD["t"] + 10}">{html.escape(stages[0]["stage"])}</text>'
        )
    band = [f"{X(p['step']):.1f},{Y(p['high']):.1f}" for p in pts]
    band += [f"{X(p['step']):.1f},{Y(p['low']):.1f}" for p in reversed(pts)]
    out.append(f'<polygon class="bd" points="{" ".join(band)}"/>')
    out.append(
        '<polyline class="ln" points="'
        + " ".join(f"{X(p['step']):.1f},{Y(p['score']):.1f}" for p in pts)
        + '"/>'
    )
    for p in pts:
        cls = "al" if p["step"] in alert_steps else "pt"
        r = 6 if cls == "al" else 4
        out.append(
            f'<circle class="{cls}" cx="{X(p["step"]):.1f}" cy="{Y(p["score"]):.1f}" r="{r}"/>'
        )
    out.append(f'<text x="{PAD["l"]}" y="{H - 8}">step {x0}</text>')
    out.append(f'<text x="{W - PAD["r"]}" y="{H - 8}" text-anchor="end">step {x1}</text>')
    # hover targets: one column per checkpoint, wider than the mark
    for i, p in enumerate(pts):
        left = X(pts[i - 1]["step"]) if i else PAD["l"]
        right = X(pts[i + 1]["step"]) if i + 1 < len(pts) else W - PAD["r"]
        a = (left + X(p["step"])) / 2 if i else left
        b = (right + X(p["step"])) / 2 if i + 1 < len(pts) else right
        flag = "<br><b>alert: drop beyond noise</b>" if p["step"] in alert_steps else ""
        tip = (
            f"step {p['step']} ({html.escape(p['stage'] or 'base')})<br>score {p['score']:.3f} "
            f"[{p['low']:.3f}, {p['high']:.3f}]<br>seed sd {p['seed_sd']:.3f}{flag}"
        )
        out.append(
            f'<rect class="hit" x="{a:.1f}" y="{PAD["t"]}" width="{max(1.0, b - a):.1f}" '
            f'height="{ih}" data-tip="{html.escape(tip)}"/>'
        )
    out.append("</svg>")
    return "".join(out)


def render(a: dict[str, Any], *, refresh_s: int | None = None) -> str:
    alert_steps: dict[str, set[int]] = {}
    for al in a["alerts"]:
        alert_steps.setdefault(al["eval_name"], set()).add(int(al["to_step"]))
    noise = {r["eval_name"]: r for r in a["noise"]}
    cards = []
    for name, pts in a["series"].items():
        r = noise.get(name, {})
        snr = r.get("signal_to_noise")
        sub = (
            f"{r.get('n_items', 0)} items · paired detectable difference "
            f"{(r.get('mdd_paired') or 0):.3f} · signal/noise {'n/a' if snr is None else f'{snr:.2f}'}"
        )
        cards.append(
            f'<div class="card"><h3>{html.escape(name)}</h3><p>{sub}</p>'
            f"{_chart(name, pts, a['stages'], alert_steps.get(name, set()))}</div>"
        )
    rows = "".join(
        f"<tr><td>{html.escape(r['eval_name'])}</td><td>{r['n_items']}</td>"
        f"<td>{r['ci_width']:.3f}</td><td>{r['seed_sd']:.3f}</td><td>{r['mdd_unpaired']:.3f}</td>"
        f"<td>{r['mdd_paired']:.3f}</td><td>{r['signal']:.3f}</td>"
        f"<td>{'n/a' if r['signal_to_noise'] is None else format(r['signal_to_noise'], '.2f')}</td>"
        f"<td>{r['real_changes']} of {r['changes']}</td></tr>"
        for r in a["noise"]
    )
    alerts = (
        "".join(
            f'<li><span class="crit">&#9660; {html.escape(al["eval_name"])}</span>: dropped '
            f"{al['drop']:.3f} from step {al['from_step']} to {al['to_step']} "
            f"({'paired' if al['paired'] else 'unpaired'} detectable difference {al['mdd']:.3f})</li>"
            for al in a["alerts"]
        )
        or "<li>No drop between checkpoints exceeded the detectable difference.</li>"
    )
    refresh = f'<meta http-equiv="refresh" content="{refresh_s}">' if refresh_s else ""
    data = json.dumps({k: v for k, v in a.items() if not k.startswith("_")}).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{refresh}<title>{html.escape(a["run"])}: evals during training</title><style>{CSS}</style></head>
<body><h1>{html.escape(a["run"])}: evals during training</h1>
<p class="sub">Score with its 95% interval at every checkpoint. Dashed lines mark stage changes;
red points are drops larger than the eval can detect (paired, step to step).</p>
<div class="grid">{"".join(cards)}</div>
<h2>Alerts</h2><ul>{alerts}</ul>
<h2>Noise</h2><table><thead><tr><th>Eval</th><th>Items</th><th>CI width</th><th>Seed sd</th>
<th>Detectable diff (unpaired)</th><th>(paired)</th><th>Signal</th><th>Signal/noise</th>
<th>Real changes</th></tr></thead><tbody>{rows}</tbody></table>
<div id="tip"></div><script type="application/json" id="data">{data}</script><script>{JS}</script>
</body></html>
"""
