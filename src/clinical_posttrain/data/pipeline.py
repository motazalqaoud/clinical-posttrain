"""Reproducible data pipeline over JSONL records ``{"id": ..., "text": ..., ...}``.

Stages, each counted in the manifest so the data card can report them:

1. filter: length bounds and excluded topics
2. dedup: exact duplicates after normalisation
3. decontaminate: drop records sharing an n-gram with any eval set
4. split: deterministic train/validation split by hashed id
5. version: SHA-256 of every output file, recorded in ``manifest.json``

Download and language identification are added once the source corpus is chosen
(licence check first).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from clinical_posttrain.data.contamination import build_index, decontaminate, normalise


@dataclass
class PipelineConfig:
    min_words: int = 20
    max_words: int = 2000
    exclude_topics: list[str] = field(default_factory=list)
    ngram: int = 13
    val_fraction: float = 0.02
    salt: str = "v1"


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> int:
    count = 0
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _topic_pattern(terms: list[str]) -> re.Pattern[str] | None:
    if not terms:
        return None
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + ")", re.IGNORECASE)


def filter_records(
    records: Iterable[dict[str, Any]], cfg: PipelineConfig, counts: dict[str, int]
) -> Iterator[dict[str, Any]]:
    topic = _topic_pattern(cfg.exclude_topics)
    for rec in records:
        words = len(rec["text"].split())
        if words < cfg.min_words:
            counts["too_short"] += 1
        elif words > cfg.max_words:
            counts["too_long"] += 1
        elif topic and topic.search(rec["text"]):
            counts["excluded_topic"] += 1
        else:
            yield rec


def dedup(records: Iterable[dict[str, Any]], counts: dict[str, int]) -> Iterator[dict[str, Any]]:
    seen: set[str] = set()
    for rec in records:
        key = hashlib.sha256(" ".join(normalise(rec["text"])).encode()).hexdigest()
        if key in seen:
            counts["duplicate"] += 1
            continue
        seen.add(key)
        yield rec


def split_of(record_id: str, val_fraction: float, salt: str) -> str:
    h = int(hashlib.sha256(f"{salt}:{record_id}".encode()).hexdigest()[:8], 16)
    return "validation" if h / 0xFFFFFFFF < val_fraction else "train"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(
    source: Path,
    eval_texts: Iterable[str],
    out_dir: Path,
    cfg: PipelineConfig | None = None,
) -> dict[str, Any]:
    cfg = cfg or PipelineConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {"input": 0, "too_short": 0, "too_long": 0, "excluded_topic": 0, "duplicate": 0}

    def counted(records: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        for rec in records:
            counts["input"] += 1
            yield rec

    staged = list(dedup(filter_records(counted(read_jsonl(source)), cfg, counts), counts))
    clean, counts["contaminated"] = decontaminate(
        staged, build_index(eval_texts, cfg.ngram), n=cfg.ngram
    )

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": []}
    for rec in clean:
        splits[split_of(str(rec["id"]), cfg.val_fraction, cfg.salt)].append(rec)

    files = {}
    for name, recs in splits.items():
        path = out_dir / f"{name}.jsonl"
        files[name] = {"records": write_jsonl(path, recs), "sha256": sha256_file(path)}

    manifest = {"source": str(source), "config": vars(cfg), "counts": counts, "files": files}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
