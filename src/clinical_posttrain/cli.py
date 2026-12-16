"""Command line for the whole loop.

Data:      fetch, qa, data, contamination, data-card, pubmed-fetch, corpus
Training:  plan, train
Evals:     eval, alerts, trace, report
Offline:   smoke-setup (tiny model and synthetic data for a CPU run)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

from clinical_posttrain import __version__

DEFAULT_TOPICS = Path("configs/exclude_topics.local.yaml")


def _eval_texts(paths: list[str]) -> list[str]:
    from clinical_posttrain.data.pipeline import read_jsonl
    from clinical_posttrain.data.qa import to_text

    texts = []
    for p in paths:
        for rec in read_jsonl(Path(p)):
            texts.append(rec.get("text") or (to_text(rec) if "options" in rec else rec["question"]))
    return texts


def _eval_items(path: str) -> dict[str, str]:
    from clinical_posttrain.data.pipeline import read_jsonl
    from clinical_posttrain.data.qa import to_text

    return {
        str(r["id"]): r.get("text") or (to_text(r) if "options" in r else r["question"])
        for r in read_jsonl(Path(path))
    }


def _topics(path: str | None) -> list[str]:
    p = Path(path) if path else DEFAULT_TOPICS
    if p.exists():
        return list(yaml.safe_load(p.read_text(encoding="utf-8")) or [])
    if path:
        raise FileNotFoundError(p)
    return []


def cmd_fetch(args: argparse.Namespace) -> int:
    from datasets import load_dataset

    from clinical_posttrain.data.pipeline import write_jsonl

    ds = load_dataset(args.dataset, args.subset, split=args.split)
    n = write_jsonl(Path(args.out), (dict(r) for r in ds))
    print(f"wrote {n} rows from {args.dataset} ({args.split}) to {args.out}")
    return 0


def cmd_qa(args: argparse.Namespace) -> int:
    from clinical_posttrain.data.pipeline import read_jsonl, write_jsonl
    from clinical_posttrain.data.qa import convert, with_text

    rows = convert(read_jsonl(Path(args.source)), args.format, args.name)
    rows = with_text(rows) if args.with_text else rows
    n = write_jsonl(Path(args.out), rows)
    print(f"wrote {n} {args.format} rows to {args.out}")
    return 0


def cmd_pubmed_fetch(args: argparse.Namespace) -> int:
    from clinical_posttrain.data.pubmed import fetch

    paths = fetch(
        Path(args.out), args.files, first=args.first, prefix=args.prefix, spread=args.spread
    )
    print(f"{len(paths)} baseline files in {args.out} (MD5 checked)")
    return 0


def cmd_corpus(args: argparse.Namespace) -> int:
    from clinical_posttrain.data import corpus, pubmed

    files = sorted(Path(args.baseline).glob("*.xml.gz"))[: args.files or None]
    if not files:
        raise SystemExit(f"no baseline files in {args.baseline}")
    topics_path = Path(args.exclude_topics) if args.exclude_topics else DEFAULT_TOPICS
    topics = yaml.safe_load(topics_path.read_text()) if topics_path.exists() else []
    if not topics and not args.allow_no_filter:
        raise SystemExit(f"no topic list at {topics_path}; pass --allow-no-filter to run without")
    cfg = corpus.CorpusConfig(exclude_topics=list(topics or []))
    if args.config:
        cfg = corpus.CorpusConfig(
            **{**(yaml.safe_load(Path(args.config).read_text()) or {}), "exclude_topics": topics}
        )
    evals = {Path(e).stem: _eval_items(e) for e in args.eval}
    inputs = [{"name": f.name, "md5": pubmed.md5_file(f)} for f in files]
    # PubMedQA items carry the PMID of the abstract they were built from.
    links = {
        "pmid-" + i.split(":", 1)[1]: name
        for name, items in evals.items()
        for i in items
        if i.startswith("pubmedqa:")
    }

    def records() -> Iterator[dict[str, Any]]:
        for f in files:
            yield from pubmed.parse(f)

    m = corpus.build(
        records(), evals, Path(args.out), cfg, inputs=inputs, links=links, progress=print
    )
    (Path(args.out) / "DATA_CARD.md").write_text(corpus.render_card(m), encoding="utf-8")
    keys = ("version", "counts", "contamination", "linked")
    print(json.dumps({k: m[k] for k in keys}, indent=2), flush=True)
    return 0


def cmd_data(args: argparse.Namespace) -> int:
    from clinical_posttrain.data.pipeline import PipelineConfig, run

    cfg_dict = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) if args.config else {}
    cfg = PipelineConfig(**(cfg_dict or {}))
    cfg.exclude_topics = list(cfg.exclude_topics) + _topics(args.exclude_topics)
    manifest = run(Path(args.source), _eval_texts(args.eval), Path(args.out), cfg)
    print(json.dumps(manifest["counts"], indent=2))
    return 0


def cmd_contamination(args: argparse.Namespace) -> int:
    from clinical_posttrain.data.contamination import before_after, check_stream
    from clinical_posttrain.data.pipeline import read_jsonl

    def texts(paths: list[str]):  # noqa: ANN202
        def gen():  # noqa: ANN202
            for p in paths:
                for r in read_jsonl(Path(p)):
                    yield r["text"]

        return gen

    eval_sets = {Path(p).stem: _eval_items(p) for p in args.eval}
    if args.after:
        report = before_after(
            eval_sets, texts([args.corpus]), texts(args.after), n=args.n, threshold=args.threshold
        )
        for name, r in report.items():
            print(
                f"{name}: {r['contaminated_before']}/{r['items']} before "
                f"({r['rate_before']:.1%}), {r['contaminated_after']}/{r['items']} after "
                f"({r['rate_after']:.1%})"
            )
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        return 0
    for name, items in eval_sets.items():
        rep = check_stream(items, texts([args.corpus])(), n=args.n, threshold=args.threshold)
        print(f"{name}: {len(rep.contaminated)}/{rep.total} items contaminated ({rep.rate:.1%})")
    return 0


def cmd_data_card(args: argparse.Namespace) -> int:
    from clinical_posttrain.data.card import render

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cont = json.loads(Path(args.contamination).read_text()) if args.contamination else None
    text = render(
        manifest,
        name=args.name,
        licence=args.licence or "TODO: set after the licence check",
        sources=args.source or None,
        contamination=cont,
    )
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    from clinical_posttrain.train.stages import train

    print(json.dumps(train(args.config, dry_run=True), indent=2))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from clinical_posttrain.train.stages import train

    meta = train(args.config)
    print(f"{meta['stage']} finished at step {meta['final_step']}: {meta['final_model']}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from clinical_posttrain.evals.checkpoints import score_run
    from clinical_posttrain.report import build

    run_root = Path(args.run)
    system = yaml.safe_load(Path(args.system).read_text()) if args.system else {}

    def refresh() -> None:
        build(run_root, refresh_s=int(args.interval) if args.watch else None)

    n = score_run(
        run_root,
        [Path(c) for c in args.evals],
        system,
        watch=args.watch,
        interval_s=args.interval,
        on_new=refresh,
    )
    build(run_root)
    print(f"{n} new results; report in {run_root / 'report'}")
    return 0


def cmd_alerts(args: argparse.Namespace) -> int:
    from clinical_posttrain.evals.timeline import alerts, load_timeline

    found = alerts(load_timeline(Path(args.eval_root)))
    for a in found:
        print(a)
    if not found:
        print("no drops larger than the detectable difference")
    return 1 if found and args.fail else 0


def cmd_trace(args: argparse.Namespace) -> int:
    from clinical_posttrain.evals.regression import render, trace
    from clinical_posttrain.evals.timeline import load_timeline

    run_root = Path(args.run)
    t = trace(
        load_timeline(run_root / "evals"),
        args.eval_name,
        args.from_step,
        args.to_step,
        run_root=run_root,
    )
    print(render(t))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from clinical_posttrain.report import build

    build(Path(args.run))
    print(f"wrote {Path(args.run) / 'report'}")
    return 0


def cmd_smoke_setup(args: argparse.Namespace) -> int:
    from clinical_posttrain.smoke import setup

    print(json.dumps(setup(Path(args.out)), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="clinical-posttrain")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download a Hugging Face dataset split to JSONL")
    p.add_argument("dataset")
    p.add_argument("--subset", default=None)
    p.add_argument("--split", default="train")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("qa", help="convert a public QA set to the common format")
    p.add_argument("source")
    p.add_argument("--format", required=True, choices=["mcqa", "medmcqa", "medqa", "pubmedqa"])
    p.add_argument("--name", default=None, help="source name used in ids")
    p.add_argument("--with-text", action="store_true", help="add 'text' for the data pipeline")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_qa)

    p = sub.add_parser("data", help="filter, dedup, decontaminate, split and hash a corpus")
    p.add_argument("source", help="input JSONL with id and text")
    p.add_argument("--eval", nargs="*", default=[], help="eval sets to decontaminate against")
    p.add_argument("--config", default=None)
    p.add_argument(
        "--exclude-topics",
        default=None,
        help=f"YAML list of excluded terms (default {DEFAULT_TOPICS} if present)",
    )
    p.add_argument("--out", default="data/processed")
    p.set_defaults(func=cmd_data)

    p = sub.add_parser("pubmed-fetch", help="download PubMed baseline XML files (MD5 checked)")
    p.add_argument("--files", type=int, required=True, help="how many baseline files")
    p.add_argument("--first", type=int, default=1)
    p.add_argument("--prefix", default=None, help="e.g. pubmed26 (default: newest)")
    p.add_argument("--spread", action="store_true", help="evenly spaced over the baseline")
    p.add_argument("--out", default="data/raw/pubmed")
    p.set_defaults(func=cmd_pubmed_fetch)

    p = sub.add_parser("corpus", help="stream PubMed abstracts through the corpus pipeline")
    p.add_argument("baseline", help="folder of baseline .xml.gz files")
    p.add_argument("--files", type=int, default=0, help="use only the first N files")
    p.add_argument("--eval", nargs="+", required=True, help="eval set JSONL files")
    p.add_argument("--config", default=None, help="YAML of CorpusConfig fields")
    p.add_argument("--exclude-topics", default=None)
    p.add_argument("--allow-no-filter", action="store_true")
    p.add_argument("--out", default="data/processed/pubmed")
    p.set_defaults(func=cmd_corpus)

    p = sub.add_parser("contamination", help="n-gram overlap of eval sets with a corpus")
    p.add_argument("corpus", help="raw corpus JSONL (with 'text')")
    p.add_argument("--eval", nargs="+", required=True)
    p.add_argument("--after", nargs="*", default=None, help="cleaned files: before/after report")
    p.add_argument("--out", default=None, help="write the before/after report as JSON")
    p.add_argument("--n", type=int, default=13)
    p.add_argument("--threshold", type=float, default=0.5)
    p.set_defaults(func=cmd_contamination)

    p = sub.add_parser("data-card", help="Hugging Face data card from a pipeline manifest")
    p.add_argument("manifest")
    p.add_argument("--name", required=True)
    p.add_argument("--licence", default=None)
    p.add_argument("--source", action="append", default=[])
    p.add_argument("--contamination", default=None, help="before/after report JSON")
    p.add_argument("--out", default="DATA_CARD.md")
    p.set_defaults(func=cmd_data_card)

    p = sub.add_parser("plan", help="steps, checkpoint cadence and cost check, no training")
    p.add_argument("config")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("train", help="run one stage (SFT, DPO or GRPO) from a config")
    p.add_argument("config")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("eval", help="score every checkpoint of a run; --watch while training")
    p.add_argument("run", help="runs/<run>")
    p.add_argument("--evals", nargs="+", required=True, help="clinical-eval configs")
    p.add_argument("--system", default=None, help="YAML with hf system options")
    p.add_argument("--watch", action="store_true")
    p.add_argument("--interval", type=float, default=60.0)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("alerts", help="score drops between checkpoints beyond eval noise")
    p.add_argument("eval_root", help="runs/<run>/evals")
    p.add_argument("--fail", action="store_true", help="exit 1 if any alert fires")
    p.set_defaults(func=cmd_alerts)

    p = sub.add_parser("trace", help="trace a drop between two checkpoints")
    p.add_argument("run")
    p.add_argument("eval_name")
    p.add_argument("from_step", type=int)
    p.add_argument("to_step", type=int)
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("report", help="eval report, analysis JSON and dashboard for a run")
    p.add_argument("run")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("smoke-setup", help="tiny offline model and synthetic data")
    p.add_argument("--out", default="smoke")
    p.set_defaults(func=cmd_smoke_setup)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
