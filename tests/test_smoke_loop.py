"""The whole loop on a tiny offline model: data, SFT, DPO, GRPO, checkpoint evals,
report. Needs the train and eval extras; skipped otherwise. About a minute on CPU."""

import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

NEEDS = ("torch", "transformers", "trl", "datasets", "clinical_eval")
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        any(importlib.util.find_spec(m) is None for m in NEEDS), reason="train/eval extras"
    ),
]

REPO = Path(__file__).resolve().parents[1]


def test_full_loop(tmp_path, monkeypatch):
    from clinical_posttrain.cli import main

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    shutil.copytree(REPO / "configs" / "smoke", tmp_path / "configs" / "smoke")
    monkeypatch.chdir(tmp_path)

    assert main(["smoke-setup", "--out", "smoke"]) == 0
    assert (
        main(
            [
                "qa",
                "smoke/data/qa_train.jsonl",
                "--format",
                "mcqa",
                "--with-text",
                "--out",
                "smoke/qa_text.jsonl",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "data",
                "smoke/qa_text.jsonl",
                "--eval",
                "smoke/data/eval_mcqa.jsonl",
                "--config",
                "configs/smoke/data.yaml",
                "--out",
                "smoke/processed",
            ]
        )
        == 0
    )
    Path("runs/smoke").mkdir(parents=True)
    assert (
        main(
            [
                "contamination",
                "smoke/qa_text.jsonl",
                "--eval",
                "smoke/data/eval_mcqa.jsonl",
                "--after",
                "smoke/processed/train.jsonl",
                "--out",
                "runs/smoke/contamination.json",
            ]
        )
        == 0
    )
    for stage in ("sft", "dpo", "grpo"):
        assert main(["train", f"configs/smoke/{stage}.yaml"]) == 0
    assert (
        main(
            [
                "eval",
                "runs/smoke",
                "--evals",
                "configs/smoke/eval.yaml",
                "configs/smoke/eval-half.yaml",
                "--system",
                "configs/smoke/system.yaml",
            ]
        )
        == 0
    )

    run = Path("runs/smoke")
    stages = json.loads((run / "stages.json").read_text())
    assert [s["stage"] for s in stages] == ["sft", "dpo", "grpo"]
    assert len(list((run / "sft").glob("checkpoint-*"))) >= 6
    assert (run / "sft" / "data_order.jsonl").exists()
    assert (run / "grpo" / "rollouts.jsonl").stat().st_size > 0
    steps = sorted(int(p.name) for p in (run / "evals").iterdir())
    assert steps[0] == 0 and len(steps) >= 12
    analysis = json.loads((run / "report" / "analysis.json").read_text())
    assert set(analysis["series"]) == {"smoke-mcqa", "smoke-mcqa-half"}
    assert (run / "report" / "dashboard.html").exists()
