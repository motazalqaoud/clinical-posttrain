"""Experiment v1 driver end to end in its offline mode (tiny model, synthetic rows in
each public dataset's schema). Needs the train and eval extras."""

import importlib.util
import json
import runpy
import tarfile
from pathlib import Path

import pytest

NEEDS = ("torch", "transformers", "trl", "datasets", "clinical_eval")
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        any(importlib.util.find_spec(m) is None for m in NEEDS), reason="train/eval extras"
    ),
]
RUN = Path(__file__).resolve().parents[1] / "experiments" / "v1" / "run.py"


def test_v1_smoke(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    mod = runpy.run_path(str(RUN))
    work = tmp_path / "w"
    assert mod["main"](["--work", str(work), "--smoke", "--allow-no-filter"]) == 0
    assert "## medqa" in (work / "RESULTS.md").read_text()
    stages = json.loads((work / "runs" / "v1" / "stages.json").read_text())
    assert [s["stage"] for s in stages] == ["sft", "grpo"]
    with tarfile.open(work / "results-v1.tgz") as tar:
        names = tar.getnames()
        assert "results-v1/RESULTS.md" in names
        assert not any(n.endswith(".safetensors") for n in names)
        text = b"".join(tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()).decode(
            "utf-8", "replace"
        )
    assert str(work) not in text  # machine paths removed
