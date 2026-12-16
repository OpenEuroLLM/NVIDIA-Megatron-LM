# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import Any

from pydantic import BaseModel

from ..__init__ import Request


class LLMChatMessage(BaseModel):
    role: str
    content: str


class InferenceRequest(Request):
    prompt: list[LLMChatMessage]
    tools: list[dict] | None = None
    # continue a completion cut by the collection deadline (an InferenceResponse; vllm_remote)
    resume_from: Any = None
    # a hard cap on new tokens below the trainer's budget (side generations, e.g. RLTL;DR insights)
    max_new_tokens: int | None = None
    # prefix-cache affinity (vllm_remote): requests sharing a key go to the same engine, e.g. all
    # turns of one tool episode; None = the prompt itself (a GRPO group's samples share it)
    affinity_key: str | None = None
    # never stopped by the collection deadline (a per-environment exemption for episodes that
    # cannot be resumed across collections, e.g. stateful browser / MCP sessions)
    ignore_deadline: bool = False


class InferenceResponse(BaseModel):
    """The minimum required response for an inference interface."""

    response: LLMChatMessage
    raw_text: str | None = None
    token_ids: list[int] | None = None
    prompt_length: int | None = None
    logprobs: list[float] | None = None
    finish_reason: str
    policy_epoch: list[tuple[int, int]]
    kv_cache_epoch: list[tuple[int, int]]
    num_evictions: int
    # routing replay: int32 rows (position, layer, expert_0..k-1) of the engine's recorded MoE
    # choices for token_ids (vllm_remote; None when the engine returns none)
    routed_experts: Any = None
