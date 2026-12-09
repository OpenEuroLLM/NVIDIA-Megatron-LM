# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
"""SFTDataset packing with the OELLM ChatML format: one cu_seqlens segment per conversation.

CPU only, a small jsonl in a temp dir. Skipped without tokenizer-256k-agent (see
tests/unit_tests/tokenizers/test_sft_chatml.py) or the `datasets` package.
"""

import json
import os

import numpy as np
import pytest
import torch

pytest.importorskip("datasets")

from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.utils import Split
from megatron.training.datasets.sft_dataset import IGNORE_INDEX, SFTDataset, SFTLowLevelDataset

_CANDIDATES = [
    os.environ.get("OELLM_AGENT_TOKENIZER", ""),
    os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent"),
    "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent",
]
TOKENIZER = next(
    (p for p in _CANDIDATES if p and os.path.exists(os.path.join(p, "tokenizer.json"))), None
)

pytestmark = pytest.mark.skipif(TOKENIZER is None, reason="tokenizer-256k-agent not available")

CONV_A = [
    {"role": "user", "content": "Name a colour."},
    {"role": "assistant", "content": "Blue.", "reasoning_content": "Any colour works."},
]
CONV_B = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "2+3?"},
    {"role": "assistant", "content": "5"},
    {"role": "user", "content": "times 2?"},
    {"role": "assistant", "content": "10"},
]
CONV_C = [
    {"role": "user", "content": "Weather?", "tools": json.dumps([{"name": "w", "parameters": {}}])},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "w", "arguments": "{}"}}],
    },
    {"role": "tool", "content": "sunny"},
    {"role": "assistant", "content": "Sunny."},
]


def _norm(conv):
    """Every message with the same keys, as Arrow returns them (missing -> None)."""
    keys = ["role", "content", "reasoning_content", "tool_calls", "tools"]
    return [{k: m.get(k) for k in keys} for m in conv]


@pytest.fixture(scope="module")
def tok():
    from megatron.core.tokenizers import MegatronTokenizer

    return MegatronTokenizer.from_pretrained(
        tokenizer_path=TOKENIZER, metadata_path={"library": "sft"}, prompt_format="chatml"
    )


def _dataset(tmp_path, tok, lines, seq_length):
    path = tmp_path / "sft.jsonl"
    with open(path, "w") as fh:
        for line in lines:
            fh.write(json.dumps({"messages": line}) + "\n")
    config = GPTDatasetConfig(
        random_seed=1234,
        sequence_length=seq_length,
        blend=([str(path)], None),
        split="1,0,0",
        tokenizer=tok,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        create_attention_mask=False,
        context_parallel_size=1,
    )
    low = SFTLowLevelDataset(str(path))
    return SFTDataset(low, str(path), np.arange(len(low)), len(low), Split.train, config)


def test_pack_boundaries_per_conversation(tmp_path, tok):
    convs = [CONV_A, CONV_B, CONV_C]
    seq_length = 512
    ds = _dataset(tmp_path, tok, [[_norm(c) for c in convs]], seq_length)
    sample = ds[0]

    singles = [
        tok.tokenize_conversation(c, return_target=True, add_generation_prompt=False) for c in convs
    ]
    lengths = [len(t) for t, _ in singles]
    assert sum(lengths) < seq_length

    cu = sample["cu_seqlens"]
    n = len(convs) + 1
    # one boundary per conversation; the padding is absorbed by the last segment
    assert cu[:n].tolist() == [0, lengths[0], lengths[0] + lengths[1], seq_length]
    assert (cu[n:] == seq_length).all()
    assert int(sample["max_seqlen"]) == seq_length - lengths[0] - lengths[1]

    # tokens: the conversations back to back, each starting with <bos>, then <unk> padding
    tokens = sample["tokens"].tolist()
    expect = [t for toks, _ in singles for t in toks.tolist()]
    assert tokens[: len(expect)] == expect
    assert set(tokens[len(expect) :]) == {tok.pad}
    starts = np.cumsum([0] + lengths[:-1])
    assert all(tokens[s] == 1 for s in starts)

    # positions restart per conversation
    pos = sample["position_ids"].tolist()
    for s, length in zip(starts, lengths):
        assert pos[s : s + length] == list(range(length))

    # labels / loss mask: the shifted per-conversation targets; a conversation's last token
    # (<|im_end|>) predicts the next conversation's <bos>, which is masked
    targets = [t for _, tg in singles for t in tg.tolist()]
    labels = sample["labels"].tolist()
    mask = sample["loss_mask"].tolist()
    for i in range(len(expect) - 1):
        trained = targets[i + 1] != IGNORE_INDEX
        assert mask[i] == float(trained)
        if trained:
            assert labels[i] == targets[i + 1]
    assert not any(mask[len(expect) - 1 :])
    # the decoded loss tokens are exactly the assistant turns
    loss_ids = [labels[i] for i in range(seq_length) if mask[i]]
    text = tok.detokenize(loss_ids)
    assert text == (
        "<think>\nAny colour works.\n</think>\n\nBlue.<|im_end|>"
        "<think>\n\n</think>\n\n5<|im_end|>"
        "<think>\n\n</think>\n\n10<|im_end|>"
        "<think>\n\n</think>\n\n\n"
        '<tool_call>\n{"name": "w", "arguments": {}}\n</tool_call><|im_end|>'
        "<think>\n\n</think>\n\nSunny.<|im_end|>"
    )


def test_flat_messages_split_at_system(tmp_path, tok):
    """The upstream form (one flat list, a new conversation at every system turn) still works."""
    sys_a = [{"role": "system", "content": "A"}] + CONV_A
    flat = _norm(sys_a) + _norm(CONV_B)
    ds = _dataset(tmp_path, tok, [flat], 256)
    cu = ds[0]["cu_seqlens"]
    la = len(tok.tokenize_conversation(sys_a, return_target=False, add_generation_prompt=False))
    assert cu[:3].tolist() == [0, la, 256]


def test_truncation(tmp_path, tok):
    """A pack longer than seq_length is cut on the right; cu_seqlens ends at seq_length."""
    ds = _dataset(tmp_path, tok, [[_norm(CONV_B)] * 8], 64)
    sample = ds[0]
    assert sample["tokens"].shape == (64,)
    cu = sample["cu_seqlens"]
    assert int(cu[-1]) == 64 and (torch.diff(cu) >= 0).all()
