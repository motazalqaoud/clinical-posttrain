import gzip
import json

import numpy as np

from clinical_posttrain.data import corpus, minhash, pubmed

ABSTRACT = (
    "Background: hypertension control in rural clinics remains poor despite inexpensive "
    "drugs and simple monitoring. Methods: we enrolled adults from twelve clinics and "
    "randomised them to nurse-led titration or usual care for twelve months. Results: "
    "systolic pressure fell further with nurse-led titration and adverse events were rare. "
    "Conclusions: nurse-led titration is a practical way to improve blood pressure control."
)


def _article(pmid, abstract, title="A trial", lang="eng", ptype="Journal Article"):
    return f"""<PubmedArticle><MedlineCitation><PMID>{pmid}</PMID><Article>
<Journal><Title>J Test</Title><JournalIssue><PubDate><Year>2015</Year></PubDate>
</JournalIssue></Journal><ArticleTitle>{title}</ArticleTitle>
<Abstract><AbstractText>{abstract}</AbstractText></Abstract><Language>{lang}</Language>
<PublicationTypeList><PublicationType>{ptype}</PublicationType></PublicationTypeList>
</Article><MeshHeadingList><MeshHeading><DescriptorName>Hypertension</DescriptorName>
</MeshHeading></MeshHeadingList></MedlineCitation></PubmedArticle>"""


def _baseline(tmp_path, articles):
    xml = "<PubmedArticleSet>" + "".join(articles) + "</PubmedArticleSet>"
    path = tmp_path / "pubmed26n0001.xml.gz"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(xml)
    return path


def test_parse_baseline(tmp_path):
    path = _baseline(tmp_path, [_article(1, ABSTRACT), _article(2, "")])
    recs = list(pubmed.parse(path))
    assert len(recs) == 1  # no abstract, no record
    r = recs[0]
    assert r["id"] == "pmid-1" and r["year"] == 2015 and r["mesh"] == ["Hypertension"]
    assert pubmed.baseline_names("pubmed26", 1, 2) == [
        "pubmed26n0001.xml.gz",
        "pubmed26n0002.xml.gz",
    ]
    assert pubmed.latest_prefix('<a href="pubmed25n0001.xml.gz"><a href="pubmed26n0001.xml.gz">')
    assert pubmed.latest_prefix('href="pubmed25n0001.xml.gz" href="pubmed26n0002.xml.gz"') == (
        "pubmed26"
    )


def test_minhash_near_duplicates():
    h = minhash.MinHasher()
    a = h.signature(ABSTRACT)
    edited = ABSTRACT.replace("twelve clinics", "12 clinics")
    other = "Imaging of the knee meniscus " * 20
    assert minhash.similarity(a, h.signature(edited)) > 0.8
    assert minhash.similarity(a, h.signature(other)) < 0.2
    nd = minhash.NearDedup()
    assert not nd.seen(ABSTRACT)
    assert nd.seen(edited)
    assert not nd.seen(other)
    assert a.dtype == np.uint32 and a.shape == (128,)


def test_corpus_build_stages_and_contamination(tmp_path):
    words = " ".join(f"w{i}" for i in range(80))
    arts = [
        _article(1, ABSTRACT),
        _article(2, ABSTRACT),  # exact duplicate
        _article(3, ABSTRACT.replace("twelve clinics", "12 clinics")),  # near duplicate
        _article(4, ABSTRACT, lang="fre", title="Un essai"),
        _article(5, ABSTRACT, ptype="Retracted Publication", title="Retracted"),
        _article(6, "Too short."),
        _article(7, words + " leaked eval passage about the knee"),  # contains eval item
        _article(8, "Tattoo removal " + words.replace("w", "g")),  # excluded topic
        _article(9, " ".join(f"z{i}" for i in range(90)), title="Unrelated"),
    ]
    path = _baseline(tmp_path, arts)
    evals = {"pubmedqa": {"e1": " ".join(f"w{i}" for i in range(20, 60)), "e2": "x y z"}}
    cfg = corpus.CorpusConfig(exclude_topics=["tattoo"], shard_size=1, val_fraction=0.0)
    m = corpus.build(pubmed.parse(path), evals, tmp_path / "out", cfg, inputs=[{"f": 1}])
    c = m["counts"]
    assert c["input"] == 9
    assert c["exact_duplicate"] == 1 and c["near_duplicate"] == 1
    assert c["not_english"] == 1 and c["retracted_or_erratum"] == 1
    assert c["too_short"] == 1 and c["excluded_topic"] == 1 and c["contaminated"] == 1
    assert c["kept"] == 2
    assert m["contamination"]["before"]["pubmedqa"]["contaminated"] == 1
    assert m["contamination"]["after"]["pubmedqa"]["contaminated"] == 0
    assert m["config"]["exclude_topics"]["terms"] == 1  # list itself not recorded
    assert "tattoo" not in json.dumps(m)
    assert len(m["files"]) == 2 and all(f["records"] == 1 for f in m["files"].values())
    again = corpus.build(pubmed.parse(path), evals, tmp_path / "out2", cfg, inputs=[{"f": 1}])
    assert again["version"] == m["version"]
    assert [f["sha256"] for f in again["files"].values()] == [
        f["sha256"] for f in m["files"].values()
    ]
    shards = sorted((tmp_path / "out").glob("train-*.jsonl.gz"))
    assert len(list(corpus.read_shards(shards))) == 2
    card = corpus.render_card(m)
    assert "| pubmedqa | 2 | 1 | 0 |" in card and "tattoo" not in card


def test_corpus_cli(tmp_path):
    from clinical_posttrain.cli import main

    base = tmp_path / "baseline"
    base.mkdir()
    _baseline(base, [_article(1, ABSTRACT), _article(2, ABSTRACT)])
    ev = tmp_path / "medqa.jsonl"
    ev.write_text(json.dumps({"id": "q1", "text": "an unrelated eval question"}) + "\n")
    out = tmp_path / "out"
    assert (
        main(
            [
                "corpus",
                str(base),
                "--eval",
                str(ev),
                "--allow-no-filter",
                "--exclude-topics",
                str(tmp_path / "none.yaml"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    m = json.loads((out / "manifest.json").read_text())
    assert m["counts"]["kept"] == 1 and m["inputs"][0]["name"] == "pubmed26n0001.xml.gz"
    assert (out / "DATA_CARD.md").exists()


def test_spread_names_and_linked_outcomes(tmp_path):
    index = "".join(
        f'<a href="pubmed26n{i:04d}.xml.gz">x</a><a href="pubmed26n{i:04d}.xml.gz.md5">'
        for i in range(1, 11)
    )
    assert pubmed.spread_names(index, "pubmed26", 3) == [
        "pubmed26n0001.xml.gz",
        "pubmed26n0004.xml.gz",
        "pubmed26n0007.xml.gz",
    ]
    assert len(pubmed.spread_names(index, "pubmed26", 50)) == 10
    words = " ".join(f"w{i}" for i in range(80))
    path = _baseline(
        tmp_path,
        [
            _article(11, words),  # the source of eval item 11: should be caught
            _article(12, " ".join(f"v{i}" for i in range(80))),  # source of item 12, reworded
            _article(13, ABSTRACT),
        ],
    )
    evals = {
        "pubmedqa": {
            "pubmedqa:11": " ".join(f"w{i}" for i in range(10, 70)),
            "pubmedqa:12": "a question about something unrelated entirely",
        }
    }
    links = {"pmid-11": "pubmedqa", "pmid-12": "pubmedqa"}
    m = corpus.build(pubmed.parse(path), evals, tmp_path / "o", corpus.CorpusConfig(), links=links)
    assert m["linked"]["pubmedqa"] == {"contaminated": 1, "kept": 1}
    card = corpus.render_card(m)
    assert "removed 1 of 2 (50%)" in card
