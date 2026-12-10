import json

from clinical_posttrain.data import contamination as cont
from clinical_posttrain.data.pipeline import PipelineConfig, run, split_of

LONG = "the quick brown fox jumps over the lazy dog near the river bank at dawn today"


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_contamination_flags_verbatim_item():
    index = cont.build_index([f"intro words {LONG} outro words"], n=8)
    report = cont.check(
        {
            "leak": LONG,
            "clean": "an entirely different question about bones and joints in the hand",
        },
        index,
        n=8,
    )
    assert report.contaminated == ["leak"]
    assert report.overlap["clean"] == 0.0
    assert report.rate == 0.5


def test_contamination_ignores_case_and_punctuation():
    index = cont.build_index([LONG.upper().replace(" ", ", ")], n=8)
    assert cont.check({"x": LONG}, index, n=8).contaminated == ["x"]


def test_decontaminate_drops_overlapping_records():
    eval_index = cont.build_index([LONG], n=8)
    kept, dropped = cont.decontaminate(
        [{"id": 1, "text": f"prefix {LONG}"}, {"id": 2, "text": "nothing shared here at all"}],
        eval_index,
        n=8,
    )
    assert dropped == 1 and [r["id"] for r in kept] == [2]


def test_split_is_deterministic():
    assert split_of("abc", 0.5, "v1") == split_of("abc", 0.5, "v1")
    splits = {split_of(str(i), 0.1, "v1") for i in range(200)}
    assert splits == {"train", "validation"}


def test_pipeline_counts_and_hashes(tmp_path):
    words = " ".join(f"w{i}" for i in range(30))
    rows = [
        {"id": "a", "text": words},
        {"id": "b", "text": words.upper()},  # duplicate after normalisation
        {"id": "c", "text": "too short"},
        {"id": "d", "text": f"liver {words}"},  # excluded topic
        {"id": "e", "text": f"{LONG} {words} extra"},  # contaminated
        {"id": "f", "text": " ".join(f"x{i}" for i in range(30))},
    ]
    src = tmp_path / "corpus.jsonl"
    _write(src, rows)
    cfg = PipelineConfig(min_words=5, exclude_topics=["liver"], ngram=8, val_fraction=0.0)
    manifest = run(src, [LONG], tmp_path / "out", cfg)
    c = manifest["counts"]
    assert c["input"] == 6
    assert (c["too_short"], c["duplicate"], c["excluded_topic"], c["contaminated"]) == (1, 1, 1, 1)
    assert manifest["files"]["train"]["records"] == 2
    again = run(src, [LONG], tmp_path / "out2", cfg)
    assert again["files"]["train"]["sha256"] == manifest["files"]["train"]["sha256"]
