"""Command line: data pipeline, contamination check, checkpoint alerts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from clinical_posttrain import __version__


def _eval_texts(paths: list[str]) -> list[str]:
    from clinical_posttrain.data.pipeline import read_jsonl

    texts = []
    for p in paths:
        for rec in read_jsonl(Path(p)):
            texts.append(rec.get("text") or rec.get("question", ""))
    return texts


def cmd_data(args: argparse.Namespace) -> int:
    from clinical_posttrain.data.pipeline import PipelineConfig, run

    cfg_dict = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    cfg = PipelineConfig(**(cfg_dict or {}))
    manifest = run(Path(args.source), _eval_texts(args.eval), Path(args.out), cfg)
    print(json.dumps(manifest["counts"], indent=2))
    return 0


def cmd_contamination(args: argparse.Namespace) -> int:
    from clinical_posttrain.data.contamination import build_index, check
    from clinical_posttrain.data.pipeline import read_jsonl

    index = build_index((r["text"] for r in read_jsonl(Path(args.corpus))), args.n)
    items = {}
    for p in args.eval:
        for rec in read_jsonl(Path(p)):
            items[f"{Path(p).stem}:{rec['id']}"] = rec.get("text") or rec.get("question", "")
    report = check(items, index, n=args.n, threshold=args.threshold)
    print(f"{len(report.contaminated)}/{report.total} eval items contaminated ({report.rate:.1%})")
    return 0


def cmd_alerts(args: argparse.Namespace) -> int:
    from clinical_posttrain.evals.timeline import alerts, load_timeline

    found = alerts(load_timeline(Path(args.eval_root)))
    for a in found:
        print(a)
    if not found:
        print("no drops larger than the detectable difference")
    return 1 if found and args.fail else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clinical-posttrain")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("data", help="filter, dedup, decontaminate, split and hash a corpus")
    p.add_argument("source", help="input JSONL with id and text")
    p.add_argument(
        "--eval", nargs="*", default=[], help="eval set JSONL files to decontaminate against"
    )
    p.add_argument("--config", default=None)
    p.add_argument("--out", default="data/processed")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("contamination", help="n-gram overlap of eval sets with a corpus")
    p.add_argument("corpus")
    p.add_argument("--eval", nargs="+", required=True)
    p.add_argument("--n", type=int, default=13)
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=cmd_contamination)

    p = sub.add_parser("alerts", help="score drops between checkpoints beyond eval noise")
    p.add_argument("eval_root", help="runs/<run>/evals")
    p.add_argument("--fail", action="store_true", help="exit 1 if any alert fires")
    p.set_defaults(func=cmd_alerts)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
