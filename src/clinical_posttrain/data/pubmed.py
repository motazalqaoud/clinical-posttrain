"""PubMed baseline: download and parse.

NLM publishes the whole PubMed database each year as about 1,300 gzipped XML files
(``pubmedYYnNNNN.xml.gz``, roughly 30,000 citations each) with an MD5 file beside each
one. ``fetch`` downloads the first N files and checks every MD5; ``parse`` streams one
file and yields one record per citation that has an abstract.

The corpus itself is not redistributed (NLM's terms allow download and use; some
abstracts remain under the publishers' copyright). Only the pipeline code, counts and
hashes are published.
"""

from __future__ import annotations

import gzip
import hashlib
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path
from typing import Any

BASELINE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"


def baseline_names(year_prefix: str, first: int, count: int) -> list[str]:
    """File names like ``pubmed26n0001.xml.gz`` for files first .. first+count-1."""
    return [f"{year_prefix}n{i:04d}.xml.gz" for i in range(first, first + count)]


def spread_names(index_html: str, prefix: str, count: int) -> list[str]:
    """``count`` file names evenly spaced over the whole baseline (oldest to newest
    PMIDs). The first files hold only the oldest citations, so a sample that is meant
    to stand for PubMed has to be spread out."""
    names = sorted(set(re.findall(rf"({prefix}n\d{{4}}\.xml\.gz)(?!\.md5)", index_html)))
    if not names:
        raise ValueError(f"no {prefix} files listed")
    if count >= len(names):
        return names
    step = len(names) / count
    return [names[int(i * step)] for i in range(count)]


def latest_prefix(index_html: str) -> str:
    """The newest ``pubmedYY`` prefix listed in the baseline directory page."""
    found = sorted(set(re.findall(r"(pubmed\d\d)n\d{4}\.xml\.gz", index_html)))
    if not found:
        raise ValueError("no baseline files listed")
    return found[-1]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(url: str, retries: int = 4) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return bytes(r.read())
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt * 5)
    raise RuntimeError("unreachable")


def fetch(
    out_dir: Path, count: int, first: int = 1, prefix: str | None = None, spread: bool = False
) -> list[Path]:
    """Download baseline files (skipping ones already present with a matching MD5):
    ``count`` files from number ``first`` on, or, with ``spread``, ``count`` files
    evenly spaced over the whole baseline."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = _get(BASELINE_URL).decode("utf-8", "replace")
    prefix = prefix or latest_prefix(index)
    names = spread_names(index, prefix, count) if spread else baseline_names(prefix, first, count)
    paths = []
    for name in names:
        dest = out_dir / name
        expected = _get(BASELINE_URL + name + ".md5").decode().split("=")[-1].strip()
        if not (dest.exists() and md5_file(dest) == expected):
            dest.write_bytes(_get(BASELINE_URL + name))
            if md5_file(dest) != expected:
                dest.unlink()
                raise ValueError(f"MD5 mismatch for {name}")
        paths.append(dest)
    return paths


def _text(el: ET.Element | None) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def parse_article(cit: ET.Element) -> dict[str, Any] | None:
    """One ``PubmedArticle`` element to a record, or None without an abstract."""
    medline = cit.find("MedlineCitation")
    if medline is None:
        return None
    art = medline.find("Article")
    if art is None:
        return None
    parts = []
    for ab in art.findall("Abstract/AbstractText"):
        label = ab.get("Label")
        body = _text(ab)
        if body:
            parts.append(f"{label}: {body}" if label else body)
    if not parts:
        return None
    year = medline.findtext("Article/Journal/JournalIssue/PubDate/Year") or ""
    if not year:
        medline_date = medline.findtext("Article/Journal/JournalIssue/PubDate/MedlineDate") or ""
        year = medline_date[:4]
    return {
        "id": "pmid-" + (medline.findtext("PMID") or "").strip(),
        "title": _text(art.find("ArticleTitle")),
        "abstract": "\n".join(parts),
        "year": int(year) if year.isdigit() else None,
        "languages": [x.text or "" for x in art.findall("Language")],
        "pub_types": [_text(x) for x in art.findall("PublicationTypeList/PublicationType")],
        "mesh": [
            _text(x.find("DescriptorName")) for x in medline.findall("MeshHeadingList/MeshHeading")
        ],
        "journal": _text(art.find("Journal/Title")),
    }


def parse(path: Path) -> Iterator[dict[str, Any]]:
    """Stream one baseline file (gzipped or plain XML), one record per abstract."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as fh:
        for _, el in ET.iterparse(fh, events=("end",)):
            if el.tag == "PubmedArticle":
                rec = parse_article(el)
                el.clear()
                if rec is not None:
                    yield rec
