"""Cost estimate for a training stage, checked against a hard cap before any run.

The estimate is deliberately simple and on the high side:

- training compute ~ 6 x parameters x tokens (forward and backward);
- DPO adds a reference model forward pass (x 4/3) and scores two answers per prompt;
- GRPO generates ``num_generations`` completions per prompt (forward only, 2 x params x
  tokens, at a lower utilisation) before each update.

GPU hours = FLOPs / (peak FLOP/s x utilisation). Cost = hours x price per GPU hour. The
cap and the price are the user's numbers in the config; nothing here guesses them. A
run on the user's own machine sets ``local: true`` and costs nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class BudgetError(RuntimeError):
    pass


@dataclass(frozen=True)
class Estimate:
    stage: str
    tokens: float
    flops: float
    gpu_hours: float
    cost_usd: float

    def __str__(self) -> str:
        return (
            f"{self.stage}: ~{self.tokens / 1e6:.1f}M tokens, {self.flops:.2e} FLOPs, "
            f"~{self.gpu_hours:.2f} GPU h, ~${self.cost_usd:.2f}"
        )


def estimate(
    stage: str,
    *,
    params: float,
    examples: int,
    tokens_per_example: float,
    epochs: float = 1.0,
    num_generations: int = 8,
    completion_tokens: float = 16,
    peak_tflops: float,
    utilisation: float = 0.35,
    price_per_gpu_hour: float = 0.0,
) -> Estimate:
    if params <= 0 or examples <= 0 or peak_tflops <= 0 or not 0 < utilisation <= 1:
        raise ValueError("need params, examples, peak_tflops > 0 and 0 < utilisation <= 1")
    seen = examples * epochs
    if stage == "sft":
        tokens = seen * tokens_per_example
        flops = 6 * params * tokens
    elif stage == "dpo":
        tokens = seen * tokens_per_example * 2  # chosen and rejected
        flops = 6 * params * tokens * 4 / 3  # plus the reference model's forward pass
    elif stage == "grpo":
        gen_tokens = seen * num_generations * (tokens_per_example + completion_tokens)
        tokens = gen_tokens
        # Generation runs at about a third of training utilisation without vLLM.
        flops = 2 * params * gen_tokens * 3 + 6 * params * gen_tokens
    else:
        raise ValueError(f"unknown stage {stage!r}")
    hours = flops / (peak_tflops * 1e12 * utilisation) / 3600
    return Estimate(stage, tokens, flops, hours, hours * price_per_gpu_hour)


def check(est: Estimate, budget: dict[str, Any], spent_usd: float = 0.0) -> str:
    """Raise unless the run fits the cap. ``budget`` is the config's ``budget`` block."""
    if budget.get("local"):
        return f"{est} (local run, no spend)"
    cap = budget.get("cap_usd")
    if cap is None:
        raise BudgetError(
            "no budget.cap_usd in the config: set a cap (or local: true for your own "
            "machine) before any paid run"
        )
    if not budget.get("price_per_gpu_hour"):
        raise BudgetError("budget.price_per_gpu_hour is needed to cost a paid run")
    if spent_usd + est.cost_usd > float(cap):
        raise BudgetError(
            f"{est} would bring spend to ${spent_usd + est.cost_usd:.2f}, over the "
            f"${float(cap):.2f} cap"
        )
    return f"{est}; spend after run ~${spent_usd + est.cost_usd:.2f} of ${float(cap):.2f}"
