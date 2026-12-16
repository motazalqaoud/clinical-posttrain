import importlib.util

import pytest

from clinical_posttrain.data import qa
from clinical_posttrain.train import formats, rewards

ROW = {
    "id": "q1",
    "question": "Which vitamin deficiency causes scurvy?",
    "options": {"A": "Vitamin A", "B": "Vitamin B12", "C": "Vitamin C", "D": "Vitamin D"},
    "answer": "C",
    "category": "nutrition",
}


def test_medmcqa_converter():
    raw = {
        "id": "m1",
        "question": "  Drug of choice  for X? ",
        "opa": "a",
        "opb": "b",
        "opc": "c",
        "opd": "d",
        "cop": 2,
        "subject_name": "Pharmacology",
    }
    row = qa.from_medmcqa(raw)
    assert row["answer"] == "C" and row["question"] == "Drug of choice for X?"
    assert row["id"] == "medmcqa:m1" and row["category"] == "Pharmacology"
    assert qa.from_medmcqa({**raw, "cop": -1}) is None


def test_medqa_converter_list_options_and_stable_id():
    raw = {
        "question": "Q?",
        "options": [{"key": "A", "value": "x"}, {"key": "B", "value": "y"}],
        "answer_idx": "B",
        "meta_info": "step1",
    }
    a, b = qa.from_medqa(raw), qa.from_medqa(dict(raw))
    assert a["answer"] == "B" and a["options"] == {"A": "x", "B": "y"}
    assert a["id"] == b["id"]  # deterministic across runs, not Python's hash()


def test_pubmedqa_converter_keeps_context():
    raw = {
        "pubid": 7,
        "question": "Does X help?",
        "context": {"contexts": ["Background one.", "Results two."]},
        "final_decision": "no",
    }
    row = qa.from_pubmedqa(raw)
    assert row["answer"] == "B" and row["options"]["B"] == "no"
    assert row["question"].startswith("Background one. Results two.\n\nQuestion: Does X help?")
    assert qa.from_pubmedqa({**raw, "final_decision": "unsure"}) is None


def test_convert_skips_unusable_rows_and_adds_text():
    rows = list(qa.with_text(qa.convert([ROW, {**ROW, "answer": "E"}], "mcqa")))
    assert len(rows) == 1 and "Vitamin C" in rows[0]["text"]
    with pytest.raises(ValueError):
        list(qa.convert([ROW], "nope"))


def test_reasoning_sft_and_reasoning_reward():
    worked = {**ROW, "reasoning": "Scurvy comes from a lack of vitamin C.\nAnswer: C"}
    rec = formats.build([worked], "sft", "reasoning")[0]
    assert "Answer: X" in rec["prompt"][0]["content"]
    assert rec["completion"][0]["content"].endswith("Answer: C")
    with pytest.raises(ValueError):
        formats.build([worked], "dpo", "reasoning")
    long = " ".join(["word"] * 30)
    comps = [f"{long}\nAnswer: C", "Answer: C", f"{long}\nAnswer: C\nAnswer: B", long]
    assert rewards.reasoning_words(comps[0]) == 30
    assert rewards.reasoning_final(comps, letters=["ABCD"] * 4) == [0.2, 0.0, 0.0, 0.0]


@pytest.mark.skipif(importlib.util.find_spec("clinical_eval") is None, reason="clinical-eval")
def test_prompt_matches_clinical_eval():
    from clinical_eval.suites import mcqa

    assert formats.PROMPT == mcqa.PROMPT
    assert formats.format_prompt(ROW["question"], ROW["options"]) == mcqa.format_prompt(
        ROW["question"], ROW["options"]
    )
    for out in ["C", "(B)", "Answer: D.", "none", "a"]:
        assert rewards.extract_choice(out, "ABCD") == mcqa.extract_choice(out, list("ABCD"))


def test_stage_records_keep_ids():
    sft = formats.sft_record(ROW)
    assert sft["completion"][0]["content"] == "C" and sft["id"] == "q1"
    dpo = formats.dpo_record(ROW)
    assert dpo["chosen"][0]["content"] == "C"
    assert dpo["rejected"][0]["content"] in "ABD"
    assert formats.dpo_record(ROW) == dpo  # same pair every run
    grpo = formats.grpo_record(ROW)
    assert grpo["answer"] == "C" and grpo["letters"] == "ABCD"
    assert formats.sft_text_record(ROW)["text"].endswith("Answer: C")


def test_epoch_order_is_deterministic_and_complete():
    recs = [{"id": str(i)} for i in range(10)]
    a = formats.epoch_order(recs, 3, seed=1)
    assert a == formats.epoch_order(recs, 3, seed=1)
    assert len(a) == 30 and sorted(r["id"] for r in a[:10]) == sorted(r["id"] for r in recs)
    assert a[:10] != a[10:20]  # reshuffled each epoch


def test_rewards():
    comps = [[{"role": "assistant", "content": "C"}], "B", "(C).", "the answer is c"]
    ans, letters = ["C"] * 4, ["ABCD"] * 4
    assert rewards.correctness(comps, answer=ans, letters=letters) == [1.0, 0.0, 1.0, 0.0]
    assert rewards.format_ok(comps, letters=letters) == [0.2, 0.2, 0.2, 0.0]


def test_rollout_log(tmp_path):
    log = rewards.RolloutLog(tmp_path / "r.jsonl")
    log.step = 3
    fn = log.wrap("correctness", rewards.correctness)
    assert fn(["A", "B"], answer=["A", "A"], letters=["AB", "AB"], id=["x", "y"]) == [1.0, 0.0]
    lines = (tmp_path / "r.jsonl").read_text().splitlines()
    assert len(lines) == 2 and '"step": 3' in lines[0] and '"id": "x"' in lines[0]


def test_reasoning_prompt_and_rewards():
    rec = formats.grpo_record(ROW, "reasoning")
    assert "Answer: X" in rec["prompt"][0]["content"]
    with pytest.raises(ValueError):
        formats.build([ROW], "sft", "reasoning")
    comps = [
        "Scurvy is vitamin C.\nAnswer: C",
        "A seems right.\nAnswer: A",
        "C",
        "Answer: B\nAnswer: C",
    ]
    kw = {"answer": ["C"] * 4, "letters": ["ABCD"] * 4}
    assert rewards.correctness_final(comps, **kw) == [1.0, 0.0, 0.0, 1.0]
    assert rewards.format_final(comps, letters=kw["letters"]) == [0.2, 0.2, 0.0, 0.0]


@pytest.mark.skipif(importlib.util.find_spec("clinical_eval") is None, reason="clinical-eval")
def test_reasoning_prompt_and_parser_match_clinical_eval():
    from clinical_eval.suites import mcqa

    assert formats.REASONING_PROMPT == mcqa.REASONING_PROMPT
    for out in ["x\nAnswer: B", "**Answer:** (c)", "Answer: A then\nAnswer: D", "none"]:
        assert rewards.extract_final(out, "ABCD") == mcqa.extract_final(out, list("ABCD"))
