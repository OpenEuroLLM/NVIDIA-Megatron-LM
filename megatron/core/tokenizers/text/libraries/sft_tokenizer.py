# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.

import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import transformers

    HAVE_TRANSFORMERS = True
except ModuleNotFoundError:
    HAVE_TRANSFORMERS = False


# fmt: off
nemotron_h_aligned_custom_template = """{% for message in messages %}{% if message['role'] == 'system' %}{{ '<SPECIAL_10>System\n' + message['content'].strip() + '\n' }}{% elif message['role'] == 'user' %}{{ '<SPECIAL_11>User\n' + message['content'].strip() + '\n' + '<SPECIAL_11>Assistant\n' }}{% elif message['role'] == 'assistant' %}{{ message['content'].strip() + '\n' }}{% endif %}{% endfor %}""" # pylint: disable=line-too-long
nemotron_nano_v2_custom_template = """{% for message in messages %}{% set content = message['content'] %}{% if message['role'] == 'system' %}{{ '<SPECIAL_10>System\n' + content.replace('/think', '').replace('/no_think', '').strip() + '\n' }}{% elif message['role'] == 'user' %}{{ '<SPECIAL_11>User\n' + content.replace('/think', '').replace('/no_think', '').strip() + '\n' }}{% elif message['role'] == 'assistant' %}{{ '<SPECIAL_11>Assistant\n' + content.strip() + '\n<SPECIAL_12>\n' }}{% endif %}{% endfor %}""" # pylint: disable=line-too-long
identity_template = """{% for message in messages %}{{ message['content'] }}{% endfor %}"""
# fmt: on


IGNORE_INDEX = -100

# OELLM: ChatML exactly as the chat / agent SFT sets of the pretraining mix were rendered
# (autoexp scripts/datamix_v8/tokenize_gt.py chatml(), docs/datamix_v8/README.md), so SFT reuses
# the base model's prior. The HF chat template oellm_autoexp/hf_export/chat_template_oellm.jinja
# renders the same string (tests/unit/test_chat_template_oellm.py checks token-id equality).
#
#   <bos><|im_start|>system\n{system}\n\n<tools>\n{tool json}\n...\n</tools><|im_end|>\n
#   <|im_start|>user\n{user}<|im_end|>\n
#   <|im_start|>assistant\n<think>\n{reasoning}\n</think>\n\n{answer}
#       \n<tool_call>\n{call json}\n</tool_call><|im_end|>\n
#   <|im_start|>tool\n<tool_response>\n{result}\n</tool_response><|im_end|>
#
# Turns are joined by "\n". Every assistant turn opens with a think block; no reasoning = the
# empty "<think>\n\n</think>\n\n" (no-think convention, as Qwen3). The tool schemas go into the
# system turn (one is added when there is none), tool results are `tool` turns, both as in
# pretraining. Loss: the assistant turns' content incl. think block, tool calls and the closing
# <|im_end|>; not the "<|im_start|>assistant\n" header, not system / user / tool turns, not the
# "\n" between turns.
OELLM_CHATML_FORMATS = ("chatml", "oellm-chatml")


def _chatml_text(content) -> str:
    """Message content as a string (OpenAI content parts are concatenated)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join((p.get("text") or "") if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _chatml_json(x):
    """Parse a JSON string (tool schemas / call arguments are stored as strings in the jsonl, so
    Arrow does not merge their keys across rows); anything else is returned unchanged."""
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return x
    return x


def _chatml_assistant(msg: Dict) -> str:
    content = _chatml_text(msg.get("content"))
    reasoning = msg.get("reasoning_content") or ""
    if reasoning or not content.lstrip().startswith("<think>"):
        content = f"<think>\n{reasoning.strip()}\n</think>\n\n{content.lstrip()}"
    for tc in _chatml_json(msg.get("tool_calls")) or []:
        fn = tc.get("function") or tc
        call = {"name": fn.get("name"), "arguments": _chatml_json(fn.get("arguments"))}
        content += (
            ("\n" if content else "")
            + "<tool_call>\n"
            + json.dumps(call, ensure_ascii=False)
            + "\n</tool_call>"
        )
    return content


def render_oellm_chatml(
    conversation: List[Dict], add_generation_prompt: bool = False, enable_thinking: bool = True
) -> Tuple[str, List[Tuple[int, int]]]:
    """One conversation as ChatML text (without <bos>) and its loss spans [start, end) in chars.

    Messages: {"role", "content", optional "reasoning_content", "tool_calls" ([{"function":
    {"name", "arguments"}}], or the flat {"name", "arguments"}), "tools" (list of schemas or its
    JSON string; taken from the first message that has it)}. Content that already opens with
    <think> (and no reasoning_content) / a tool turn that already opens with <tool_response> is
    kept as it is. add_generation_prompt appends "<|im_start|>assistant\\n" (+ the empty think
    block when enable_thinking is False).
    """
    msgs = list(conversation)
    tools = None
    for m in msgs:
        if m.get("tools"):
            tools = _chatml_json(m["tools"])
            break
    if tools:
        block = (
            "<tools>\n" + "\n".join(json.dumps(t, ensure_ascii=False) for t in tools) + "\n</tools>"
        )
        if msgs and msgs[0].get("role") == "system":
            msgs[0] = dict(msgs[0], content=_chatml_text(msgs[0].get("content")) + "\n\n" + block)
        else:
            msgs = [{"role": "system", "content": block}] + msgs

    parts: List[str] = []
    spans: List[Tuple[int, int]] = []
    pos = 0

    def emit(s: str) -> None:
        nonlocal pos
        parts.append(s)
        pos += len(s)

    for i, m in enumerate(msgs):
        role = m.get("role") or "user"
        if role == "assistant":
            if not (
                _chatml_text(m.get("content")).strip()
                or (m.get("reasoning_content") or "").strip()
                or m.get("tool_calls")
            ):
                raise ValueError(f"empty assistant turn in conversation: {conversation}.")
            body = _chatml_assistant(m)
        elif role == "tool":
            body = _chatml_text(m.get("content"))
            if not body.startswith("<tool_response>"):
                body = f"<tool_response>\n{body}\n</tool_response>"
        else:
            body = _chatml_text(m.get("content"))
        if i:
            emit("\n")
        emit(f"<|im_start|>{role}\n")
        start = pos
        emit(body + "<|im_end|>")
        if role == "assistant":
            spans.append((start, pos))
    if add_generation_prompt:
        if msgs:
            emit("\n")
        emit("<|im_start|>assistant\n")
        if not enable_thinking:
            emit("<think>\n\n</think>\n\n")
    return "".join(parts), spans


@dataclass
class PromptConfig:
    """Config options for different prompt formats."""

    # How many tokens are used for the assistant prefix, e.g. "<|im_start|>assistant\n".
    # Used for masking the assistant prefix.
    assistant_prefix_len: int
    # Padding token ID.
    pad_token_id: int
    # For overriding the default chat format template.
    custom_chat_template: str
    # If the tokenizer inserts BOS token by default.
    has_bos: bool
    # If the tokenizer supports a separate role for system messages.
    has_system_role: bool
    # Wether to force a specific system message.
    force_system_message: bool = False
    system_default: dict = None


class SFTTokenizer:
    """SFT Tokenizer."""

    def __init__(self, tokenizer_path: str, prompt_format: str):
        """
        Note: Currently, only HuggingFaceTokenizer is supported as the underlying text tokenizer.

        Args:
            tokenizer_path (str): Underlying tokenizer path.
            prompt_format (str): Prompt format for the tokenizer.
        """
        if HAVE_TRANSFORMERS:
            # Currently, only HuggingFace tokenizers are supported.
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path=tokenizer_path
            )
        else:
            raise ImportError(
                "SFTTokenizer currently requires transformers library to be installed"
            )

        self._vocab_size = len(tokenizer)
        self._tokenizer = tokenizer

        if prompt_format == "nemotron-nano-v2":
            self._prompt_config = PromptConfig(
                assistant_prefix_len=3,
                pad_token_id=tokenizer.convert_tokens_to_ids("<unk>"),
                custom_chat_template=nemotron_nano_v2_custom_template,
                has_bos=False,
                has_system_role=True,
            )
        elif prompt_format == "nemotron-h-aligned":
            self._prompt_config = PromptConfig(
                assistant_prefix_len=0,
                pad_token_id=tokenizer.convert_tokens_to_ids("<SPECIAL_233>"),
                custom_chat_template=nemotron_h_aligned_custom_template,
                has_bos=False,
                has_system_role=True,
            )
        elif prompt_format == "identity":
            self._prompt_config = PromptConfig(
                assistant_prefix_len=0,
                pad_token_id=tokenizer.convert_tokens_to_ids("<unk>"),
                custom_chat_template=identity_template,
                has_bos=False,
                has_system_role=True,
            )
        elif prompt_format in OELLM_CHATML_FORMATS:
            # Rendered by render_oellm_chatml, not by a jinja template. <bos> first, as
            # --dataloader-add-bos puts it before every pretraining document. Padding is <unk>:
            # the HF <pad> (id 262144 of tokenizer-256k-agent) lies outside the 262,144-row
            # embedding, and padded labels are masked by value.
            self._prompt_config = PromptConfig(
                assistant_prefix_len=0,
                pad_token_id=tokenizer.convert_tokens_to_ids("<unk>"),
                custom_chat_template=None,
                has_bos=tokenizer.bos_token_id is not None,
                has_system_role=True,
            )
        elif prompt_format == "default":
            self._prompt_config = PromptConfig(
                assistant_prefix_len=0,
                pad_token_id=(
                    tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id
                ),
                custom_chat_template=tokenizer.chat_template,
                has_bos=tokenizer.bos_token_id is not None,
                has_system_role=True,
            )
        else:
            raise NotImplementedError("unknown SFT prompt format", prompt_format)

        self._prompt_format = prompt_format

    @staticmethod
    def _extract_token_ids(result) -> np.ndarray:
        if isinstance(result, dict) or hasattr(result, "input_ids"):
            ids = result["input_ids"]
            # Convert to 1D if it's a 2D batch [1, seq_len]
            return np.array(ids[0] if len(np.shape(ids)) > 1 else ids)

        # Handle the "Single Sequence" Encoding object (Fast Tokenizer [0] output)
        if hasattr(result, "ids"):
            return np.array(result.ids)

        if isinstance(result, list):
            return np.array(result)

        # Handles raw ndarray returned by transformers v4 apply_chat_template with
        # return_tensors="np": shape is (1, seq_len), so squeeze the batch dimension.
        arr = np.asarray(result)
        return arr[0] if arr.ndim == 2 and arr.shape[0] == 1 else arr

    def _tokenize_oellm_chatml(
        self,
        conversation: List[Dict],
        return_target: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ):
        """ChatML formats: tokenize the whole rendered string once (the template's tokenization)
        and mask by character spans. A loss span starts with the <think> that opens the assistant
        content and ends with <|im_end|>, both special tokens, so no token straddles a span
        boundary (checked: a straddling token raises)."""
        text, spans = render_oellm_chatml(
            conversation,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
        )
        enc = self._tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        prefix = [self._tokenizer.bos_token_id] if self._prompt_config.has_bos else []
        tokens = np.array(prefix + ids, dtype=np.int64)
        if not return_target:
            return tokens

        offsets = np.asarray(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
        starts, ends = offsets[:, 0], offsets[:, 1]
        keep = np.zeros(len(ids), dtype=bool)
        for a, b in spans:
            inside = (starts >= a) & (starts < b)
            straddle = ((starts < a) & (ends > a)) | (inside & (ends > b))
            if straddle.any():
                raise ValueError(
                    f"a token straddles the loss span [{a}, {b}) of conversation {conversation}"
                )
            keep |= inside
        target = tokens.copy()
        target[len(prefix) :][~keep] = IGNORE_INDEX
        target[: len(prefix)] = IGNORE_INDEX
        return tokens, target

    def tokenize_conversation(
        self,
        conversation: List[Dict],
        return_target: bool,
        add_generation_prompt: bool,
        enable_thinking: Optional[bool] = None,
    ):
        """Convert a conversation to tokens.

        Args:
            conversation (List[Dict]): Sequence of system/user/assistant messages.
                Must be in the following format:
                [
                    {"role": "system", "content": "something"},
                    {"role": "user", "content": "something1"},
                    {"role": "assistant", "content": "something2"},
                ]
            return_target (bool): Return target tokens with system and assistant masked.
            add_generation_prompt (bool): Add assistant prefix to the end.
            enable_thinking (Optional[bool]): ChatML formats only: False prefills the empty think
                block after the generation prompt (default True: the model opens <think> itself).
        """
        if self._prompt_format in OELLM_CHATML_FORMATS:
            return self._tokenize_oellm_chatml(
                conversation,
                return_target,
                add_generation_prompt,
                True if enable_thinking is None else enable_thinking,
            )

        # Skip system message if the tokenizer doesn't have a system role.
        if not self._prompt_config.has_system_role and conversation[0]["role"] == "system":
            conversation = conversation[1:]

        tokens = self._extract_token_ids(
            self._tokenizer.apply_chat_template(
                conversation,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_assistant_token_mask=False,
                return_tensors="np",
                chat_template=self._prompt_config.custom_chat_template,
            )
        )

        if not return_target:
            return tokens

        target = tokens.copy()

        # When using the default prompt format, we do not replace any tokens with IGNORE_INDEX.
        # Instead, all token losses will be used for simplicity.
        if self._prompt_format in ["default", "identity"]:
            return tokens, target

        # Mask system and user tokens in the target.
        idx = 0
        for turn_idx, turn in enumerate(conversation):

            if turn["role"].lower() == "assistant" and len(turn["content"]) == 0:
                raise ValueError(f"empty assistant turn in conversation: {conversation}.")
            if turn["role"].lower() == "assistant":
                assert conversation[turn_idx - 1]["role"].lower() in ("user", "tool")

            turn_tokens = self._extract_token_ids(
                self._tokenizer.apply_chat_template(
                    [turn], tokenize=True, chat_template=self._prompt_config.custom_chat_template
                )
            )

            # There should be only one BOS at the very beginning.
            # After the first turn, skip BOS token.
            if self._prompt_config.has_bos and turn_idx > 0:
                turn_tokens = turn_tokens[1:]
            turn_len = len(turn_tokens)

            role = turn["role"].lower()
            if role in ("system", "user", "tool"):
                target[idx : idx + turn_len] = IGNORE_INDEX
            elif role == "assistant":
                if self._prompt_config.assistant_prefix_len > 0:
                    target[idx : idx + self._prompt_config.assistant_prefix_len] = IGNORE_INDEX
            else:
                raise ValueError("Wrong role value.")

            assert np.allclose(
                tokens[idx : idx + turn_len], turn_tokens
            ), f"expected turn tokens to match tokens in conversation {conversation}"

            idx += turn_len

        assert idx == len(tokens), f"mismatch in target masking the conversation {conversation}"

        return tokens, target

    def text_to_ids(self, text: Union[str, List[Dict]]):
        """Tokenize conversation or string input."""
        if isinstance(text, list):
            # This code path is used by the inference code currently.
            return self.tokenize_conversation(
                text, return_target=False, add_generation_prompt=True
            ).tolist()

        return self._tokenizer.encode(text)

    def tokens_to_ids(self, tokens: List[str]):
        """Convert tokens to IDs."""
        return self._tokenizer.convert_tokens_to_ids(tokens)

    def ids_to_text(self, tokens: List[int]):
        """Detokenize tokens."""
        return self._tokenizer.decode(tokens)

    def ids_to_tokens(self):
        """Converts ids to tokens."""
        raise NotImplementedError("This method is not supported for SFTTokenizer.")

    def text_to_tokens(self):
        """Converts text to tokens."""
        raise NotImplementedError("This method is not supported for SFTTokenizer.")

    def tokens_to_text(self):
        """Converts tokens to text."""
        raise NotImplementedError("This method is not supported for SFTTokenizer.")

    def get_special_tokens(self):
        """Get special tokens."""
        return self._tokenizer.get_added_vocab()

    def add_special_tokens(self):
        """Add special tokens."""
        raise NotImplementedError("This method is not supported for SFTTokenizer.")

    @property
    def pad_id(self):
        """Pad token ID."""
        return self._prompt_config.pad_token_id

    @property
    def bos_id(self):
        """Beginning of sequence token ID."""
        return self._tokenizer.bos_token_id

    @property
    def eod(self):
        """End of sentence token ID."""
        return self._tokenizer.eos_token_id

    @property
    def vocab(self):
        """Vocab."""
        return NotImplementedError("not used")

    @property
    def inv_vocab(self):
        """Inverse vocab."""
        return NotImplementedError("not used")

    @property
    def vocab_size(self):
        """Vocabulary size."""
        return self._vocab_size
