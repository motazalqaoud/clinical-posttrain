"""Streaming pipeline for a large text corpus (PubMed abstracts).

The QA pipeline (``pipeline.py``) holds its records in memory, which is fine for tens
of thousands of questions. This one streams millions of abstracts through the same
kind of stages and holds only hashes and signatures:

1. parse     PubMed baseline XML, one record per citation with an abstract
2. filter    English, no retracted or erratum notices, length bounds, excluded topics
3. exact     duplicates after normalisation (SHA-256 of the normalised words)
4. near      near-duplicates (MinHash LSH, estimated Jaccard >= 0.8 on word 5-grams)
5. decontam  any shared 13-gram with an eval item (stock phrasing shared by many eval
             items ignored, as in the QA pipeline)
6. shard     gzipped JSONL shards, deterministic train/validation split by hashed id,
             SHA-256 per shard
7. version   manifest with every count, the config, input MD5s, eval set hashes and a
             version id derived from all of them

Contamination is measured, not only removed: for every eval set the manifest reports
how many items had at least half their 13-grams in the raw corpus (before) and in the
kept corpus (after; should be 0). PubMedQA is built from PubMed abstracts, so its
before count is the expected leak a naive corpus would carry into training.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TextIO

from clinical_posttrain import __version__
from clinical_posttrain.data.contamination import build_index, ngrams, normalise
from clinical_posttrain.data.minhash import MinHasher, NearDedup
from clinical_posttrain.data.pipeline import _topic_pattern, sha256_file, split_of

EXCLUDED_PUB_TYPES = (
    "Retracted Publication",
    "Retraction of Publication",
    "Published Erratum",
    "Expression of Concern",
)


@dataclass
class CorpusConfig:
    min_words: int = 50
    max_words: int = 1000
    languages: tuple[str, ...] = ("eng",)
    excluded_pub_types: tuple[str, ...] = EXCLUDED_PUB_TYPES
    exclude_topics: list[str] = field(default_factory=list)
    near_dup_threshold: float = 0.8
    minhash_perm: int = 128
    minhash_bands: int = 16
    ngram: int = 13
    decontam_max_shared: int = 2
    contamination_threshold: float = 0.5
    val_fraction: float = 0.01
    shard_size: int = 50_000
    salt: str = "corpus-v1"

    def public(self) -> dict[str, Any]:
        """The config as recorded in the manifest: the private topic list is replaced
        by its size and hash."""
        d = asdict(self)
        terms = d.pop("exclude_topics")
        d["exclude_topics"] = {
            "terms": len(terms),
            "sha256": hashlib.sha256("\n".join(sorted(terms)).encode()).hexdigest(),
        }
        return d


def to_text(rec: dict[str, Any]) -> str:
    title = rec.get("title", "").strip()
    return f"{title}\n\n{rec['abstract']}" if title else str(rec["abstract"])


class _Shards:
    """Writes records to ``<split>-NNNNN.jsonl.gz`` files of ``size`` records."""

    def __init__(self, out: Path, size: int):
        self.out, self.size = out, size
        self.fh: dict[str, TextIO] = {}
        self.n: Counter[str] = Counter()
        self.files: dict[str, dict[str, Any]] = {}

    def _path(self, split: str) -> Path:
        return self.out / f"{split}-{self.n[split] // self.size:05d}.jsonl.gz"

    def write(self, split: str, rec: dict[str, Any]) -> None:
        if self.n[split] % self.size == 0:
            self._close(split)
            # mtime=0 keeps the gzip bytes, and so the SHA-256, identical across runs
            raw = gzip.GzipFile(self._path(split), "wb", mtime=0)
            self.fh[split] = io.TextIOWrapper(raw, encoding="utf-8")
        self.fh[split].write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
        self.n[split] += 1

    def _close(self, split: str) -> None:
        fh = self.fh.pop(split, None)
        if fh is None:
            return
        fh.close()
        path = Path(getattr(fh.buffer, "name", ""))  # GzipFile.name is the file path
        self.files[path.name] = {"split": split, "sha256": sha256_file(path)}

    def close(self) -> dict[str, dict[str, Any]]:
        for split in list(self.fh):
            self._close(split)
        for name, info in self.files.items():
            with gzip.open(self.out / name, "rt", encoding="utf-8") as fh:
                info["records"] = sum(1 for _ in fh)
        return dict(sorted(self.files.items()))


def _eval_index(
    eval_sets: dict[str, dict[str, str]], n: int
) -> tuple[dict[str, dict[str, set[tuple[str, ...]]]], set[tuple[str, ...]]]:
    grams = {
        name: {i: ngrams(normalise(t), n) for i, t in items.items()}
        for name, items in eval_sets.items()
    }
    wanted: set[tuple[str, ...]] = set()
    for items in grams.values():
        for g in items.values():
            wanted |= g
    return grams, wanted


def _contamination(
    grams: dict[str, dict[str, set[tuple[str, ...]]]],
    hit: set[tuple[str, ...]],
    threshold: float,
) -> dict[str, dict[str, Any]]:
    out = {}
    for name, items in grams.items():
        bad = [i for i, g in items.items() if g and len(g & hit) / len(g) >= threshold]
        out[name] = {"items": len(items), "contaminated": len(bad), "ids": sorted(bad)[:50]}
    return out


def build(
    records: Iterable[dict[str, Any]],
    eval_sets: dict[str, dict[str, str]],
    out_dir: Path,
    cfg: CorpusConfig | None = None,
    *,
    inputs: list[dict[str, Any]] | None = None,
    links: dict[str, str] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run every stage over ``records`` (PubMed records from ``pubmed.parse``) and
    write shards plus ``manifest.json`` to ``out_dir``. ``eval_sets`` maps an eval set
    name to ``{item id: item text}``.

    ``links`` maps a corpus record id to the eval set built from that very document
    (PubMedQA items come from PubMed abstracts and carry their PMID). For those records
    the manifest reports where each one left the pipeline, which measures the n-gram
    check against ground truth: a linked record that is kept is a leak it missed."""
    cfg = cfg or CorpusConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    counts: Counter[str] = Counter()
    topic = _topic_pattern(cfg.exclude_topics)
    excluded_types = set(cfg.excluded_pub_types)
    seen_exact: set[bytes] = set()
    near = NearDedup(
        threshold=cfg.near_dup_threshold,
        hasher=MinHasher(num_perm=cfg.minhash_perm, bands=cfg.minhash_bands),
    )
    grams, wanted = _eval_index(eval_sets, cfg.ngram)
    # Eval n-grams that block a document: all of them, or, with decontam_max_shared,
    # those found in at most that many eval items (stock exam phrasing is not leakage).
    blocking = build_index(
        (t for items in eval_sets.values() for t in items.values()),
        cfg.ngram,
        cfg.decontam_max_shared,
    )
    hit_before: set[tuple[str, ...]] = set()
    hit_after: set[tuple[str, ...]] = set()
    shards = _Shards(out, cfg.shard_size)
    years: Counter[int] = Counter()
    dropped_ids = (out / "contaminated_ids.txt").open("w", encoding="utf-8")
    links = links or {}
    linked: dict[str, Counter[str]] = {}

    def outcome(rec: dict[str, Any], stage: str) -> None:
        name = links.get(str(rec["id"]))
        if name is not None:
            linked.setdefault(name, Counter())[stage] += 1

    for rec in records:
        counts["input"] += 1
        if progress and counts["input"] % 200_000 == 0:
            progress(f"{counts['input']:,} records, {time.time() - t0:.0f}s, {dict(counts)}")
        text = to_text(rec)
        words = normalise(text)
        langs = set(rec.get("languages") or [])
        if cfg.languages and not langs & set(cfg.languages):
            counts["not_english"] += 1
            outcome(rec, "not_english")
            continue
        if excluded_types & set(rec.get("pub_types") or []):
            counts["retracted_or_erratum"] += 1
            outcome(rec, "retracted_or_erratum")
            continue
        if len(words) < cfg.min_words:
            counts["too_short"] += 1
            outcome(rec, "too_short")
            continue
        if len(words) > cfg.max_words:
            counts["too_long"] += 1
            outcome(rec, "too_long")
            continue
        if topic and topic.search(text + " " + " ".join(rec.get("mesh") or [])):
            counts["excluded_topic"] += 1
            outcome(rec, "excluded_topic")
            continue
        key = hashlib.sha256(" ".join(words).encode()).digest()
        if key in seen_exact:
            counts["exact_duplicate"] += 1
            outcome(rec, "exact_duplicate")
            continue
        seen_exact.add(key)
        if near.seen(text):
            counts["near_duplicate"] += 1
            outcome(rec, "near_duplicate")
            continue
        doc = {tuple(words[i : i + cfg.ngram]) for i in range(len(words) - cfg.ngram + 1)}
        shared = doc & wanted
        hit_before |= shared
        if shared & blocking:
            counts["contaminated"] += 1
            outcome(rec, "contaminated")
            dropped_ids.write(str(rec["id"]) + "\n")
            continue
        hit_after |= shared
        split = split_of(str(rec["id"]), cfg.val_fraction, cfg.salt)
        shards.write(split, {"id": rec["id"], "text": text, "year": rec.get("year")})
        counts["kept"] += 1
        outcome(rec, "kept")
        if rec.get("year"):
            years[int(rec["year"]) // 10 * 10] += 1

    dropped_ids.close()
    files = shards.close()
    contamination = {
        "before": _contamination(grams, hit_before, cfg.contamination_threshold),
        "after": _contamination(grams, hit_after, cfg.contamination_threshold),
    }
    eval_hashes = {
        name: hashlib.sha256(
            "\n".join(f"{k}\t{v}" for k, v in sorted(items.items())).encode()
        ).hexdigest()
        for name, items in eval_sets.items()
    }
    identity = {
        "code": __version__,
        "config": cfg.public(),
        "inputs": inputs or [],
        "evals": eval_hashes,
    }
    manifest = {
        "version": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16],
        **identity,
        "counts": dict(counts),
        "near_dup_candidates": near.candidates,
        "decades": {str(k): v for k, v in sorted(years.items())},
        "contamination": contamination,
        "linked": {k: dict(v) for k, v in sorted(linked.items())},
        "files": files,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def read_shards(paths: Iterable[Path]) -> Iterator[dict[str, Any]]:
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def render_card(manifest: dict[str, Any], name: str = "PubMed abstracts, cleaned") -> str:
    """Data card from the manifest: every number comes from it."""
    c = manifest["counts"]
    cfg = manifest["config"]
    kept_train = sum(f["records"] for f in manifest["files"].values() if f["split"] == "train")
    kept_val = sum(f["records"] for f in manifest["files"].values() if f["split"] != "train")
    lines = [
        f"# {name}",
        "",
        f"Version `{manifest['version']}` (clinical-posttrain {manifest['code']}). Built from "
        f"{len(manifest['inputs'])} PubMed baseline files; the text is not redistributed, "
        "only this card, the manifest and the code that rebuilds it.",
        "",
        "## What each stage removed",
        "",
        "| Stage | Records |",
        "| --- | --- |",
        f"| Abstracts parsed | {c.get('input', 0):,} |",
        f"| Not in English | {c.get('not_english', 0):,} |",
        f"| Retracted, retraction, erratum or concern notices | "
        f"{c.get('retracted_or_erratum', 0):,} |",
        f"| Under {cfg['min_words']} words | {c.get('too_short', 0):,} |",
        f"| Over {cfg['max_words']} words | {c.get('too_long', 0):,} |",
        f"| Excluded topics (private list of {cfg['exclude_topics']['terms']} terms) | "
        f"{c.get('excluded_topic', 0):,} |",
        f"| Exact duplicates | {c.get('exact_duplicate', 0):,} |",
        f"| Near duplicates (MinHash, Jaccard >= {cfg['near_dup_threshold']}) | "
        f"{c.get('near_duplicate', 0):,} |",
        f"| Sharing a {cfg['ngram']}-gram with an eval item | {c.get('contaminated', 0):,} |",
        f"| **Kept** | **{c.get('kept', 0):,}** ({kept_train:,} train, {kept_val:,} validation) |",
        "",
        "## Eval contamination, before and after",
        "",
        f"An eval item counts as contaminated when at least "
        f"{cfg['contamination_threshold']:.0%} of its {cfg['ngram']}-grams appear in the corpus.",
        "",
        "| Eval set | Items | Contaminated in the raw corpus | After the pipeline |",
        "| --- | --- | --- | --- |",
    ]
    before, after = manifest["contamination"]["before"], manifest["contamination"]["after"]
    for name_ in before:
        lines.append(
            f"| {name_} | {before[name_]['items']:,} | {before[name_]['contaminated']:,} | "
            f"{after[name_]['contaminated']:,} |"
        )
    for name_, outcomes in (manifest.get("linked") or {}).items():
        found = sum(outcomes.values())
        lines += [
            "",
            f"## Ground truth: {name_} source abstracts",
            "",
            f"{found:,} of the corpus records are the very abstracts {name_} items were "
            "built from (matched by PMID). Where they left the pipeline:",
            "",
            "| Outcome | Records |",
            "| --- | --- |",
        ]
        lines += [f"| {k.replace('_', ' ')} | {v:,} |" for k, v in sorted(outcomes.items())]
        caught = outcomes.get("contaminated", 0)
        kept = outcomes.get("kept", 0)
        if caught + kept:
            lines += [
                "",
                "Of those that reached the contamination check, the 13-gram check removed "
                f"{caught:,} of {caught + kept:,} ({caught / (caught + kept):.0%}).",
            ]
    lines += [
        "",
        "## Shards",
        "",
        "| File | Split | Records | SHA-256 |",
        "| --- | --- | --- | --- |",
    ]
    for fname, f in manifest["files"].items():
        lines.append(f"| {fname} | {f['split']} | {f['records']:,} | `{f['sha256'][:16]}…` |")
    return "\n".join(lines) + "\n"
