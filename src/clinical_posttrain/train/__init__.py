"""Training stages (TRL): SFT, then DPO or GRPO.

Not written yet on purpose: the base model, corpus and compute cap are chosen first.
The stages will read ``configs/sft.yaml`` and ``configs/grpo.yaml`` and save a
checkpoint every ``save_steps`` so each stage has at least 10 evaluated points.
"""
