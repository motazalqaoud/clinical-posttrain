import json

import pytest
import yaml

from clinical_posttrain.cli import main
from clinical_posttrain.train import budget
from clinical_posttrain.train.stages import load_config, plan_steps, train


def test_estimate_scales_and_dpo_costs_more():
    kw = dict(
        params=1e9, examples=1000, tokens_per_example=200, peak_tflops=100, price_per_gpu_hour=2.0
    )
    sft, dpo = budget.estimate("sft", **kw), budget.estimate("dpo", **kw)
    assert sft.flops == pytest.approx(6 * 1e9 * 200_000)
    assert dpo.cost_usd > 2 * sft.cost_usd
    assert budget.estimate("grpo", **kw).cost_usd > sft.cost_usd
    with pytest.raises(ValueError):
        budget.estimate("pretrain", **kw)


def test_check_needs_a_cap_unless_local():
    est = budget.Estimate("sft", 1e6, 1e15, 1.0, 3.0)
    assert "no spend" in budget.check(est, {"local": True})
    with pytest.raises(budget.BudgetError, match="cap"):
        budget.check(est, {})
    with pytest.raises(budget.BudgetError, match="price"):
        budget.check(est, {"cap_usd": 10})
    assert "of $10.00" in budget.check(est, {"cap_usd": 10, "price_per_gpu_hour": 3})
    with pytest.raises(budget.BudgetError, match="over"):
        budget.check(est, {"cap_usd": 10, "price_per_gpu_hour": 3}, spent_usd=8)


def test_plan_steps_gives_min_checkpoints():
    total, save = plan_steps({"stage": "sft", "epochs": 2, "min_checkpoints": 10}, 1000, 16)
    assert total == 125 and save == 12 and total // save >= 10
    total, _ = plan_steps({"stage": "grpo", "trainer": {"num_generations": 8}}, 100, 32)
    assert total == 25


def _cfg(tmp_path, **over):
    data = tmp_path / "train.jsonl"
    row = {"id": "1", "question": "q?", "options": {"A": "x", "B": "y"}, "answer": "A"}
    data.write_text("\n".join(json.dumps({**row, "id": str(i)}) for i in range(40)))
    cfg = {
        "run": "t",
        "stage": "sft",
        "model": "m",
        "data": {"train": "train.jsonl"},
        "trainer": {"per_device_train_batch_size": 4},
        **over,
    }
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_dry_run_plans_without_training(tmp_path):
    plan = train(_cfg(tmp_path, budget={"local": True}), dry_run=True)
    assert plan["total_steps"] == 10 and plan["save_steps"] == 1
    assert not (tmp_path / "runs").exists()


def test_paid_run_refused_without_cap(tmp_path):
    path = _cfg(tmp_path, estimate={"params": 1e9}, budget={"price_per_gpu_hour": 2})
    with pytest.raises(budget.BudgetError):
        train(path, dry_run=True)
    with pytest.raises(budget.BudgetError):
        main(["plan", str(path)])


def test_config_validation(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"stage": "pretrain"}))
    with pytest.raises(ValueError):
        load_config(path)
