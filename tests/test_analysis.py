import json

import numpy as np
import pytest

from clinical_posttrain.data import card
from clinical_posttrain.data import contamination as cont
from clinical_posttrain.evals import checkpoints, mix
from clinical_posttrain.evals.noise import noise_table
from clinical_posttrain.evals.regression import render, sign_test, trace
from clinical_posttrain.evals.timeline import alerts, compare, load_timeline
from clinical_posttrain.report import build


def write_result(root, step, name, item_scores, stage="sft", seeds=(0, 1)):
    """A clinical-eval results.json with per-item, per-seed scores."""
    d = root / "evals" / str(step) / name
    d.mkdir(parents=True)
    items = [
        {"item_id": f"i{k}", "category": "even" if k % 2 == 0 else "odd", "seed": s, "score": v}
        for k, v in enumerate(item_scores)
        for s in seeds
    ]
    mean = float(np.mean(item_scores))
    data = {
        "meta": {"step": step, "stage": stage},
        "systems": {
            "model": {
                "score": {"estimate": mean, "low": mean - 0.1, "high": mean + 0.1, "level": 0.95},
                "seeds": {"std": 0.01},
                "mdd_vs_independent_system": 0.3,
            }
        },
        "items": {"model": items},
    }
    (d / "results.json").write_text(json.dumps(data))


def make_run(tmp_path):
    run = tmp_path / "run"
    n = 40
    base = [1.0] * 20 + [0.0] * 20
    scores = {0: base, 10: base, 20: base[:-2] + [1.0, 1.0], 30: [0.0] * 10 + base[10:]}
    for step, s in scores.items():
        write_result(run, step, "big", s, stage="base" if step == 0 else "sft")
        write_result(run, step, "small", s[:10], stage="base" if step == 0 else "sft")
    sft = run / "sft"
    sft.mkdir(parents=True)
    (run / "stages.json").write_text(json.dumps([{"stage": "sft", "offset": 0, "init_model": "m"}]))
    (sft / "run_meta.json").write_text(
        json.dumps({"final_step": 30, "examples_per_step": 2, "status": "finished"})
    )
    order = [{"pos": i, "id": f"t{i}", "category": "a" if i < 40 else "b"} for i in range(60)]
    (sft / "data_order.jsonl").write_text("\n".join(json.dumps(r) for r in order))
    (sft / "train_log.jsonl").write_text(
        "\n".join(json.dumps({"step": s, "loss": 1.0 / s}) for s in range(1, 31))
    )
    assert n == len(base)
    return run


def test_paired_compare_and_alerts(tmp_path):
    run = make_run(tmp_path)
    tl = load_timeline(run / "evals")
    pts = tl["big"]["model"]
    ch = compare(pts[2], pts[3])
    assert ch.n == 40 and len(ch.worse) == 12 and not ch.better and ch.paired
    found = alerts(tl)
    assert [(a.eval_name, a.from_step, a.to_step) for a in found] == [
        ("big", 20, 30),
        ("small", 20, 30),
    ]
    assert all(a.paired for a in found)
    assert found[0].mdd < 0.3  # paired is far tighter than the unpaired 0.3


def test_noise_table(tmp_path):
    rows = {r.eval_name: r for r in noise_table(load_timeline(make_run(tmp_path) / "evals"))}
    big = rows["big"]
    assert big.n_items == 40 and big.checkpoints == 4 and big.changes == 3
    assert big.real_changes == 1 and big.signal == pytest.approx(0.3)


def test_mix_tools():
    a = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    assert mix.spearman(a, a * 2) == pytest.approx(1.0)
    assert mix.spearman(a, -a) == pytest.approx(-1.0)
    m = np.column_stack([a, a + 0.01, np.array([0.5, 0.5, 0.5, 0.5, 0.5])])
    agree = mix.agreement(["x", "y", "z"], m)
    assert mix.redundant(agree) == [("x", "y")]
    subset, r2 = mix.smallest_subset(["x", "y", "z"], m)
    assert subset == ["x"] and r2 > 0.95


def test_saturation_flags_flat_eval(tmp_path):
    run = tmp_path / "r"
    for step in range(5):
        write_result(run, step, "flat", [1.0, 0.0, 1.0, 0.0])
        write_result(run, step, "top", [1.0] * 4)
    sat = {s.eval_name: s for s in mix.saturation(load_timeline(run / "evals"))}
    assert sat["flat"].saturated and "flat" in sat["flat"].reason
    assert sat["top"].saturated and "ceiling" not in sat["top"].reason


def test_trace_finds_cause(tmp_path):
    run = make_run(tmp_path)
    t = trace(load_timeline(run / "evals"), "big", 20, 30, run_root=run)
    assert t.diff == pytest.approx(-0.3) and len(t.worse) == 12 and not t.better
    assert t.verdict.startswith("real drop")
    window = t.training["sft"]
    assert window["examples"] == 20  # 10 steps x 2 examples per step
    assert window["examples_by_category"] == {"b": 20}
    assert window["example_ids"][0] == "t40"
    text = render(t)
    assert "real drop" in text and "b 20" in text


def test_sign_test():
    assert sign_test(0, 0) == 1.0
    assert sign_test(8, 0) == pytest.approx(2 / 256)
    assert sign_test(5, 5) == 1.0


def test_check_stream_matches_index_check():
    long = "the quick brown fox jumps over the lazy dog near the river bank at dawn today"
    corpus = [f"intro {long} outro", "unrelated text " * 10]
    items = {"leak": long, "clean": "another sentence entirely with no shared words at all here"}
    a = cont.check(items, cont.build_index(corpus, 8), n=8)
    b = cont.check_stream(items, corpus, n=8)
    assert a.contaminated == b.contaminated == ["leak"] and a.overlap == b.overlap
    rep = cont.before_after({"ev": items}, lambda: corpus, lambda: corpus[1:], n=8)
    assert rep["ev"]["contaminated_before"] == 1 and rep["ev"]["contaminated_after"] == 0


def test_data_card_hides_topics():
    manifest = {
        "source_sha256": "abc",
        "config": {
            "min_words": 20,
            "max_words": 2000,
            "ngram": 13,
            "exclude_topics": {"terms": 3, "sha256": "x"},
        },
        "counts": {
            "input": 10,
            "too_short": 1,
            "too_long": 0,
            "not_english": 0,
            "excluded_topic": 2,
            "duplicate": 1,
            "contaminated": 1,
        },
        "files": {"train": {"records": 5, "sha256": "s1"}},
    }
    text = card.render(
        manifest,
        name="demo",
        contamination={
            "ev": {
                "items": 4,
                "contaminated_before": 2,
                "rate_before": 0.5,
                "contaminated_after": 0,
                "rate_after": 0.0,
            }
        },
    )
    assert "| **Kept** | **5** |" in text and "3 terms" in text and "50.0%" in text


def test_report_and_dashboard(tmp_path):
    run = make_run(tmp_path)
    (run / "contamination.json").write_text(
        json.dumps(
            {
                "ev": {
                    "items": 4,
                    "contaminated_before": 1,
                    "rate_before": 0.25,
                    "contaminated_after": 0,
                    "rate_after": 0.0,
                }
            }
        )
    )
    a = build(run)
    out = run / "report"
    md = (out / "report.md").read_text()
    assert "## Noise" in md and "real drop" in md and "25.0%" in md
    html = (out / "dashboard.html").read_text()
    assert (
        html.startswith("<!DOCTYPE html>")
        and "<svg" in html
        and "http" not in html.split("<body>")[1]
    )
    assert json.loads((out / "analysis.json").read_text())["alerts"]
    assert a["mix"]["checkpoints"] == 4


def test_discover_and_score_run(tmp_path):
    run = tmp_path / "run"
    (run / "sft" / "checkpoint-5").mkdir(parents=True)
    (run / "sft" / "checkpoint-5" / "trainer_state.json").write_text("{}")
    (run / "sft" / "checkpoint-10").mkdir()  # still being written: skipped
    (run / "dpo" / "checkpoint-2").mkdir(parents=True)
    (run / "dpo" / "checkpoint-2" / "trainer_state.json").write_text("{}")
    (run / "stages.json").write_text(
        json.dumps(
            [
                {"stage": "sft", "offset": 0, "init_model": "base"},
                {"stage": "dpo", "offset": 10, "init_model": "x"},
            ]
        )
    )
    found = checkpoints.discover(run)
    assert [(c.step, c.stage) for c in found] == [(0, "base"), (5, "sft"), (12, "dpo")]

    cfg = tmp_path / "e.yaml"
    cfg.write_text("name: ev\n")
    calls = []

    def runner(config, out, systems, meta):
        calls.append((meta["step"], systems[0]))
        out.mkdir(parents=True, exist_ok=True)
        (out / "results.json").write_text("{}")
        return {}

    built = []
    n = checkpoints.score_run(
        run,
        [cfg],
        {"temperature": 0},
        runner=runner,
        build=lambda spec: built.append(spec) or spec,
        log=lambda _: None,
    )
    assert n == 3 and [c[0] for c in calls] == [0, 5, 12]
    assert built[1] == {
        "kind": "hf",
        "temperature": 0,
        "name": "model",
        "path": str(run / "sft" / "checkpoint-5"),
    }
    assert checkpoints.score_run(run, [cfg], runner=runner, build=lambda s: s) == 0  # no rescoring


def test_build_index_skips_boilerplate():
    stock = "which of the following is the most appropriate next step in management now"
    evals = [f"case {i} {stock}" for i in range(4)] + ["a rare unique phrase " * 4]
    strict = cont.build_index(evals, n=8)
    relaxed = cont.build_index(evals, n=8, max_shared=2)
    gram = tuple(stock.split()[:8])
    assert gram in strict and gram not in relaxed
    assert tuple(("a rare unique phrase " * 2).split()) in relaxed
