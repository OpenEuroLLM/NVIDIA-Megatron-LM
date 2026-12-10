# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""Rollouts from remote vLLM servers (``--rl-inference-backend vllm``).

The trainer renders each request's conversation with the chat template of
``--rl-vllm-tokenizer`` (so the token sequence the trainer later scores is exactly the one
the server saw), sends the token ids to ``/v1/completions`` of the least-loaded server and
gets back the generated token ids with their sampled-token logprobs. The weights are pushed
by ``megatron/rl/vllm/weight_sync.py`` between rollout collections; this interface only
stamps every response with the generation epoch it was produced under.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
from pydantic import PrivateAttr

from ..inference.inference_interface import (
    InferenceRequest,
    InferenceResponse,
    LLMChatMessage,
    ReturnsRaw,
    ReturnsTokens,
)
from ..server.api import InferenceServer

logger = logging.getLogger(__name__)


def _completion_body(model: str, prompt_ids: list[int], gen: Any, stop_ids: list[int]) -> dict:
    top_p = getattr(gen, "top_p", None) or 1.0  # Megatron's 0 = off; vLLM wants (0, 1]
    top_k = getattr(gen, "top_k", None)
    body = {
        "model": model,
        "prompt": prompt_ids,
        "max_tokens": int(getattr(gen, "max_tokens", None) or 1024),
        "temperature": float(gen.temperature if getattr(gen, "temperature", None) is not None else 1.0),
        "top_p": float(top_p),
        "top_k": int(top_k) if top_k not in (None, 0) else -1,
        "logprobs": 0,
        "return_token_ids": True,
        "skip_special_tokens": False,
        "stop_token_ids": stop_ids,
    }
    return body


class VLLMRemote(InferenceServer, ReturnsTokens, ReturnsRaw):
    """Remote vLLM servers as the RL inference interface."""

    endpoints: list[str]
    tokenizer_path: str
    model_name: str | None = None
    enable_thinking: bool = True
    add_bos: bool = True
    max_concurrency: int = 256
    request_timeout: float = 3600.0
    # the trainer's sequence length: a completion may run to it (Megatron-RL accepts a single-turn
    # rollout only if it ends in eod or fills exactly seq_length tokens)
    max_total_tokens: int | None = None

    _tokenizer: Any = PrivateAttr(None)
    _client: httpx.AsyncClient | None = PrivateAttr(None)
    _inflight: list[int] = PrivateAttr(default_factory=list)
    _sems: list[asyncio.Semaphore] = PrivateAttr(default_factory=list)
    _epoch: int = PrivateAttr(0)
    _stop_ids: list[int] = PrivateAttr(default_factory=list)

    @classmethod
    async def launch(cls, **kwargs) -> "VLLMRemote":
        server = cls(**kwargs)
        server._setup()
        return server

    def _setup(self) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        tok = self._tokenizer
        stop = []
        for t in ("<|im_end|>", tok.eos_token):
            if t is not None:
                i = tok.convert_tokens_to_ids(t)
                if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
                    stop.append(i)
        self._stop_ids = sorted(set(stop))
        self._inflight = [0] * len(self.endpoints)

    def _ensure_client(self) -> httpx.AsyncClient:
        # one client per event loop (the rollout loop is the asyncio loop of rank 0)
        if self._client is None:
            n = self.max_concurrency * len(self.endpoints)
            self._client = httpx.AsyncClient(
                timeout=self.request_timeout,
                limits=httpx.Limits(max_connections=n, max_keepalive_connections=n),
            )
            self._sems = [asyncio.Semaphore(self.max_concurrency) for _ in self.endpoints]
            if self.model_name is None:
                self.model_name = ""  # resolved on the first request
        return self._client

    async def _resolve_model(self) -> str:
        if self.model_name:
            return self.model_name
        r = await self._client.get(f"{self.endpoints[0]}/v1/models")
        r.raise_for_status()
        self.model_name = r.json()["data"][0]["id"]
        return self.model_name

    def render(self, request: InferenceRequest) -> list[int]:
        """The prompt token ids the trainer will score: the chat template (generation prompt)."""
        explicit = getattr(request, "prompt_token_ids", None)
        if explicit:
            return list(explicit)
        messages = [m.model_dump() for m in request.prompt]
        kwargs = {"add_generation_prompt": True, "tokenize": True,
                  "enable_thinking": self.enable_thinking}
        if request.tools:
            kwargs["tools"] = request.tools
        ids = self._tokenizer.apply_chat_template(messages, **kwargs)
        if hasattr(ids, "keys"):  # transformers >= 5 returns a BatchEncoding (a UserDict)
            ids = ids["input_ids"]
        ids = list(ids)
        bos = self._tokenizer.bos_token_id
        if self.add_bos and bos is not None and (not ids or ids[0] != bos):
            ids = [bos] + ids
        return ids

    def _pick(self) -> int:
        return min(range(len(self.endpoints)), key=lambda i: self._inflight[i])

    async def base_generate(self, request: InferenceRequest) -> InferenceResponse:
        client = self._ensure_client()
        model = await self._resolve_model()
        prompt_ids = self.render(request)
        body = _completion_body(model, prompt_ids, request.generation_args, self._stop_ids)
        if self.max_total_tokens:
            budget = self.max_total_tokens - len(prompt_ids)
            if budget < 1:
                raise ValueError(f"prompt of {len(prompt_ids)} tokens leaves no room under {self.max_total_tokens}")
            body["max_tokens"] = budget
        i = self._pick()
        self._inflight[i] += 1
        epoch = self._epoch
        try:
            async with self._sems[i]:
                r = await client.post(f"{self.endpoints[i]}/v1/completions", json=body)
                if r.status_code >= 400:
                    raise RuntimeError(f"{self.endpoints[i]}: {r.status_code} {r.text[:500]}")
                data = r.json()
        finally:
            self._inflight[i] -= 1
        choice = data["choices"][0]
        gen_ids = list(choice.get("token_ids") or [])
        lp = choice.get("logprobs") or {}
        logprobs = [float(x) if x is not None else 0.0 for x in (lp.get("token_logprobs") or [])]
        if len(logprobs) != len(gen_ids):
            raise RuntimeError(f"vLLM returned {len(logprobs)} logprobs for {len(gen_ids)} tokens")
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=False)
        # Megatron-RL ends a finished single-turn completion in the tokenizer's eod (<eos>), while the
        # chat model stops at <|im_end|>: append the eod (no inference logprob; Megatron reuses the
        # trainer's own for it), as every pretraining chat document ends "<|im_end|><eos>"
        eod = self._tokenizer.eos_token_id
        if gen_ids and eod is not None and gen_ids[-1] in self._stop_ids and gen_ids[-1] != eod:
            gen_ids = gen_ids + [eod]
        content = text
        for t in ("<|im_end|>", self._tokenizer.eos_token):
            if t and content.endswith(t):
                content = content[: -len(t)]
        return InferenceResponse(
            response=LLMChatMessage(role="assistant", content=content),
            raw_text=self._tokenizer.decode(prompt_ids + gen_ids, skip_special_tokens=False),
            token_ids=prompt_ids + gen_ids,
            prompt_length=len(prompt_ids),
            logprobs=logprobs,
            finish_reason=choice.get("finish_reason") or "stop",
            policy_epoch=[(0, epoch)],
            kv_cache_epoch=[(0, epoch)],
            num_evictions=0,
        )

    def set_generation_epoch(self, generation_epoch: int) -> None:
        self._epoch = int(generation_epoch)

    async def suspend(self) -> None:
        pass  # synchronous collection: nothing is in flight between collections

    async def resume(self) -> None:
        pass

    async def kill(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
