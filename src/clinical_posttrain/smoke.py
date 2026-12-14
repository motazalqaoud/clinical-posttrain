"""Offline smoke setup: a tiny random model, its tokenizer, and synthetic QA.

Lets the whole loop (data, SFT, DPO, GRPO, checkpoint evals, analysis, dashboard) run
on a laptop CPU in a few minutes with no network, in CI and before any paid run. The
numbers it produces mean nothing about medicine; they only show the machinery works.

The synthetic task: each made-up term has a fixed answer letter. Training questions
and eval questions use different wording, so the eval is not a verbatim copy.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SYLLABLES = ["ka", "lo", "mi", "ru", "te", "vo", "zi", "pa", "ne", "su", "do", "ri"]
TRAIN_TEMPLATE = "In the reference list, the term {term} is filed under which letter?"
EVAL_TEMPLATE = "Which letter does the reference list give for {term}?"

CHAT_TEMPLATE = (
    "{% for m in messages %}<|{{ m['role'] }}|> {{ m['content'] }} <|end|> {% endfor %}"
    "{% if add_generation_prompt %}<|assistant|> {% endif %}"
)


def _terms(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    terms: set[str] = set()
    while len(terms) < n:
        terms.add("".join(rng.choice(SYLLABLES) for _ in range(3)))
    return sorted(terms)


def make_qa(n_terms: int = 24, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Training rows (common QA format) and eval rows (clinical-eval MCQA format)."""
    rng = random.Random(seed)
    train, evals = [], []
    for i, term in enumerate(_terms(n_terms, seed)):
        answer = "ABCD"[rng.randrange(4)]
        options = {L: f"group {L.lower()}" for L in "ABCD"}
        category = "even" if i % 2 == 0 else "odd"
        train.append(
            {
                "id": f"smoke:{term}",
                "question": TRAIN_TEMPLATE.format(term=term),
                "options": options,
                "answer": answer,
                "category": category,
                "source": "smoke",
            }
        )
        evals.append(
            {
                "id": f"eval:{term}",
                "question": EVAL_TEMPLATE.format(term=term),
                "options": options,
                "answer": answer,
                "category": category,
            }
        )
    return train, evals


def make_model(out: Path, texts: list[str], seed: int = 0) -> Path:
    """A 2-layer Llama-style model with a word-level tokenizer built from ``texts``."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    out.mkdir(parents=True, exist_ok=True)
    specials = ["<pad>", "<unk>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>"]
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.train_from_iterator(texts, trainers.WordLevelTrainer(special_tokens=specials))
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="<|end|>",
    )
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(out)

    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=len(fast),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        pad_token_id=fast.pad_token_id,
        bos_token_id=fast.bos_token_id,
        eos_token_id=fast.eos_token_id,
        tie_word_embeddings=True,
    )
    LlamaForCausalLM(config).save_pretrained(out)
    return out


def setup(out_dir: Path, n_terms: int = 24, seed: int = 0) -> dict[str, str]:
    """Write the tiny model, QA files and configs for a full smoke run into ``out_dir``."""
    from clinical_posttrain.train.formats import format_prompt

    out_dir = Path(out_dir)
    data = out_dir / "data"
    data.mkdir(parents=True, exist_ok=True)
    train, evals = make_qa(n_terms, seed)
    for name, rows in (("qa_train.jsonl", train), ("eval_mcqa.jsonl", evals)):
        with (data / name).open("w", encoding="utf-8", newline="\n") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows)
    texts = [format_prompt(r["question"], r["options"]) for r in train + evals]
    texts += ["A B C D <|user|> <|assistant|> <|end|> user assistant"]
    model = make_model(out_dir / "tiny-model", texts, seed)
    return {
        "model": str(model),
        "train": str(data / "qa_train.jsonl"),
        "eval": str(data / "eval_mcqa.jsonl"),
    }
