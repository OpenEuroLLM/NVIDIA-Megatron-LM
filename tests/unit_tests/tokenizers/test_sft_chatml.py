# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
"""OELLM ChatML SFT format (--sft-tokenizer-prompt-format chatml) on the real tokenizer-256k-agent.

CPU only. Skipped when the tokenizer is not present: $OELLM_AGENT_TOKENIZER, else the local copy
~/.cache/oellm/tokenizers/tokenizer-256k-agent, else the MareNostrum 5 path.
"""

import json
import os

import numpy as np
import pytest

from megatron.core.tokenizers.text.libraries.sft_tokenizer import IGNORE_INDEX, render_oellm_chatml

_CANDIDATES = [
    os.environ.get("OELLM_AGENT_TOKENIZER", ""),
    os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent"),
    "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent",
]
TOKENIZER = next(
    (p for p in _CANDIDATES if p and os.path.exists(os.path.join(p, "tokenizer.json"))), None
)

pytestmark = pytest.mark.skipif(TOKENIZER is None, reason="tokenizer-256k-agent not available")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather of a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
        },
    }
]


@pytest.fixture(scope="module")
def tok():
    from megatron.core.tokenizers import MegatronTokenizer

    return MegatronTokenizer.from_pretrained(
        tokenizer_path=TOKENIZER, metadata_path={"library": "sft"}, prompt_format="chatml"
    )


def _loss_spans(tok, tokens, target):
    """Decoded text of every maximal run of loss tokens."""
    keep = np.asarray(target) != IGNORE_INDEX
    spans, start = [], None
    for i, k in enumerate(list(keep) + [False]):
        if k and start is None:
            start = i
        elif not k and start is not None:
            spans.append(tok.detokenize(list(tokens[start:i])))
            start = None
    return spans


def _masked_text(tok, tokens, target):
    keep = np.asarray(target) != IGNORE_INDEX
    return tok.detokenize([t for t, k in zip(tokens, keep) if not k])


def test_single_tokens(tok):
    for piece, idx in [
        ("<tools>", 13),
        ("</tools>", 14),
        ("<tool_response>", 15),
        ("</tool_response>", 16),
        ("</think>", 17),
        ("<think>", 18),
        ("<|im_start|>", 19),
        ("<|im_end|>", 20),
        ("<tool_call>", 11),
        ("</tool_call>", 12),
    ]:
        assert tok.tokenize(piece) in ([idx], [1, idx])  # with or without the <bos> of encode()


def test_plain_no_think(tok):
    conv = [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}]
    tokens, target = tok.tokenize_conversation(
        conv, return_target=True, add_generation_prompt=False
    )
    assert tokens[0] == 1  # <bos>
    assert tok.detokenize(list(tokens)) == (
        "<bos><|im_start|>user\nWhat is 2+2?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n4<|im_end|>"
    )
    assert _loss_spans(tok, tokens, target) == ["<think>\n\n</think>\n\n4<|im_end|>"]
    assert _masked_text(tok, tokens, target) == (
        "<bos><|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
    )
    # the header tokens right before the loss are exactly "<|im_start|>assistant\n"
    first = int(np.argmax(target != IGNORE_INDEX))
    assert tok.detokenize(list(tokens[first - 3 : first])) == "<|im_start|>assistant\n"
    assert tokens[first] == 18 and tokens[-1] == 20 and target[-1] == 20


def test_think_tools_multiturn(tok):
    conv = [
        {"role": "system", "content": "You are helpful.", "tools": json.dumps(TOOLS)},
        {"role": "user", "content": "Weather in Paris?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Need the tool.",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "content": '{"temp": 21}'},
        {"role": "assistant", "content": "21 degrees.", "reasoning_content": "Report it."},
        {"role": "user", "content": "Thanks"},
        {"role": "assistant", "content": "You're welcome!"},
    ]
    tokens, target = tok.tokenize_conversation(
        conv, return_target=True, add_generation_prompt=False
    )
    tools_block = "<tools>\n" + json.dumps(TOOLS[0], ensure_ascii=False) + "\n</tools>"
    call = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
    a1 = "<think>\nNeed the tool.\n</think>\n\n\n" + call + "<|im_end|>"
    a2 = "<think>\nReport it.\n</think>\n\n21 degrees.<|im_end|>"
    a3 = "<think>\n\n</think>\n\nYou're welcome!<|im_end|>"
    assert tok.detokenize(list(tokens)) == (
        "<bos><|im_start|>system\nYou are helpful.\n\n" + tools_block + "<|im_end|>\n"
        "<|im_start|>user\nWeather in Paris?<|im_end|>\n"
        "<|im_start|>assistant\n" + a1 + "\n"
        "<|im_start|>tool\n<tool_response>\n{\"temp\": 21}\n</tool_response><|im_end|>\n"
        "<|im_start|>assistant\n" + a2 + "\n"
        "<|im_start|>user\nThanks<|im_end|>\n"
        "<|im_start|>assistant\n" + a3
    )
    assert _loss_spans(tok, tokens, target) == [a1, a2, a3]
    masked = _masked_text(tok, tokens, target)
    assert "<tool_response>" in masked and "get_weather" in masked and "Thanks" in masked
    assert "<think>" not in masked and "<|im_end|><|im_end|>" not in masked
    # the tool call tokens are trained on, as single delimiter tokens
    keep = target != IGNORE_INDEX
    assert {11, 12, 17, 18, 20} <= set(tokens[keep].tolist())
    assert 13 not in tokens[keep] and 15 not in tokens[keep] and 19 not in tokens[keep]


def test_tools_without_system_and_flat_tool_call(tok):
    conv = [
        {"role": "user", "content": "Hi", "tools": TOOLS},
        {
            "role": "assistant",
            "content": "Sure.",
            "tool_calls": [{"name": "f", "arguments": {"a": 1}}],
        },
    ]
    text, spans = render_oellm_chatml(conv)
    assert text.startswith("<|im_start|>system\n<tools>\n")
    assert text.endswith(
        'Sure.\n<tool_call>\n{"name": "f", "arguments": {"a": 1}}\n</tool_call><|im_end|>'
    )
    assert len(spans) == 1 and text[spans[0][0] :].startswith("<think>\n\n</think>\n\nSure.")


def test_inline_think_kept(tok):
    conv = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>\nhmm\n</think>\n\nanswer"},
    ]
    tokens, target = tok.tokenize_conversation(
        conv, return_target=True, add_generation_prompt=False
    )
    assert _loss_spans(tok, tokens, target) == ["<think>\nhmm\n</think>\n\nanswer<|im_end|>"]


def test_generation_prompt(tok):
    conv = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    think = tok.tokenize_conversation(conv, return_target=False, add_generation_prompt=True)
    assert tok.detokenize(list(think)).endswith("<|im_end|>\n<|im_start|>assistant\n")
    no_think = tok._tokenizer.tokenize_conversation(
        conv, return_target=False, add_generation_prompt=True, enable_thinking=False
    )
    assert tok.detokenize(list(no_think)).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    # the prompt is a prefix of the full conversation's tokens
    full = tok.tokenize_conversation(
        conv + [{"role": "assistant", "content": "A"}],
        return_target=False,
        add_generation_prompt=False,
    )
    assert list(full[: len(think)]) == list(think)
    assert list(full[: len(no_think)]) == list(no_think)


def test_empty_assistant_raises(tok):
    with pytest.raises(ValueError):
        tok.tokenize_conversation(
            [{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}],
            return_target=True,
            add_generation_prompt=False,
        )


def test_pad_inside_vocab(tok):
    assert tok.pad == 0  # <unk>; the HF <pad> (262144) is outside the 262,144-row embedding
    assert tok.eod == 2
