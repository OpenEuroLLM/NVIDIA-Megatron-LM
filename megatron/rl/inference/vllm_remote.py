# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""Rollouts from remote vLLM servers (``--rl-inference-backend vllm``).

The trainer renders each request's conversation with the chat template of
``--rl-vllm-tokenizer`` (so the token sequence the trainer later scores is exactly the one
the server saw), sends the token ids to ``/v1/completions`` of the least-loaded server and
gets back the generated token ids with their sampled-token logprobs. The weights are pushed
by ``megatron/rl/vllm/weight_sync.py`` between rollout collections; this interface only
stamps every response with the generation epoch it was produced under.

Server failures (rl_validation.md): a request that fails on transport or with a 5xx is retried
on another server (up to ``max_retries``); a server that then fails its health check leaves the
pool (``exclude_server``) until a weight push reaches it again (``set_live_servers``). When no
server is left, ``InferenceUnavailable`` is raised and the rollout becomes an ``infra_error``
(dropped from its group). In-flight weight updates (full async RL, ``pause?mode=keep``) need no
special handling here: a request frozen across a push keeps its exact per-token logprobs.
"""

from __future__ import annotations

import array
import asyncio
import hashlib
import logging
from typing import Any

import httpx
from pydantic import PrivateAttr

from ..inference.inference_interface import (
    InferenceRequest,
    InferenceUnavailable,
    InferenceResponse,
    LLMChatMessage,
    ReturnsRaw,
    ReturnsTokens,
)
from ..server.api import InferenceServer

logger = logging.getLogger(__name__)


def decode_routed_experts(b64: str | None):
    """The completion's ``routed_experts`` (vLLM ``--enable-return-routed-experts``, our fork's
    ``oellm_routing_replay``) as int32 rows (position, layer, experts...).

    Threshold mode sends those rows (2-D); the stock / full mode sends the dense
    [tokens, layers, k] array, whose rows with all-equal ids (layers without an MoE, sentinel
    rows) are not choices."""
    if not b64:
        return None
    import base64
    import io

    import numpy as np

    arr = np.load(io.BytesIO(base64.b64decode(b64)), allow_pickle=False)
    if arr.ndim == 2:
        return arr.astype(np.int32, copy=False)
    if arr.ndim != 3:
        raise ValueError(f"routed_experts of shape {arr.shape}")
    valid = (arr != arr[..., :1]).any(-1)
    pos, layer = np.nonzero(valid)
    out = np.empty((len(pos), 2 + arr.shape[-1]), dtype=np.int32)
    out[:, 0], out[:, 1], out[:, 2:] = pos, layer, arr[pos, layer]
    return out


def merge_routed_segments(segments: list):
    """Routing-replay rows of a completion generated in segments: each segment's own new
    positions (the tokens it generated) from that segment, the prompt from the first one.
    ``segments``: [rows of a resumed response (or nothing), then (start position, rows) per
    request]."""
    import numpy as np

    parts, prev_start = [], None
    items = list(segments)
    resumed = None
    if items and not isinstance(items[0], tuple):
        resumed = items.pop(0)
    # positions [start_j, start_{j+1}) come from segment j; the first request also owns the prompt
    bounds = [s for s, _ in items] + [None]
    for j, (start, rows) in enumerate(items):
        if rows is None:
            continue
        lo = 0 if (j == 0 and resumed is None) else start
        hi = bounds[j + 1]
        keep = rows[:, 0] >= lo
        if hi is not None:
            keep &= rows[:, 0] < hi
        parts.append(rows[keep])
    if resumed is not None and items:
        parts.insert(0, resumed[resumed[:, 0] < items[0][0]])
    elif resumed is not None:
        parts.insert(0, resumed)
    if not parts:
        return None
    return np.concatenate(parts).astype(np.int32, copy=False)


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
    # chat template's mode flag (anneal_hub_actions.md §2): "/think" or "/no_think" in the system turn,
    # matching enable_thinking (the anneal trains both flagged and unflagged prompts)
    mode_flag: bool = False
    add_bos: bool = True
    max_concurrency: int = 256
    request_timeout: float = 3600.0
    # the trainer's sequence length: a completion may run to it (Megatron-RL accepts a single-turn
    # rollout only if it ends in eod or fills exactly seq_length tokens)
    max_total_tokens: int | None = None
    # segmented generation (async-lite collections, rl_algorithms.md): tokens per request, 0 = one
    segment_tokens: int = 0
    # DUET-style abort of runaway completions (checked between segments): no answer marker after
    # abort_after_tokens / more than abort_trailing_tokens after the first marker; 0 = off
    abort_after_tokens: int = 0
    abort_trailing_tokens: int = 0
    abort_markers: list[str] = ["</think>", "\\boxed"]
    # prefix-cache affinity (prefix_caching.md): requests with the same key (a GRPO group's shared
    # prompt, all turns of one tool episode via request.affinity_key, the segments of one
    # completion) go to the same server and data-parallel engine (X-data-parallel-rank), so its
    # prefix cache is hit; a slot more than affinity_slack requests above the least loaded one
    # falls back to the least loaded slot
    dp_ranks: int = 1
    affinity: bool = True
    affinity_slack: int = 16
    # server failures: retries of one request on other servers; health-check timeout
    max_retries: int = 3
    health_timeout: float = 10.0
    # tests: an httpx transport (httpx.MockTransport) for every client
    transport: Any = None

    _tokenizer: Any = PrivateAttr(None)
    _client: httpx.AsyncClient | None = PrivateAttr(None)
    # one (client, semaphores) per event loop: the async producer thread and the trainer's own
    # loop (evaluation) each get theirs
    _loops: dict = PrivateAttr(default_factory=dict)
    _inflight: list[int] = PrivateAttr(default_factory=list)
    _sems: list[asyncio.Semaphore] = PrivateAttr(default_factory=list)
    _epoch: int = PrivateAttr(0)
    _stop_ids: list[int] = PrivateAttr(default_factory=list)
    _cut: bool = PrivateAttr(False)
    _slot_inflight: list[int] = PrivateAttr(default_factory=list)
    # servers out of the generation pool: dead, or not holding the current weights
    _excluded: dict = PrivateAttr(default_factory=dict)  # server index -> reason
    _infra: dict = PrivateAttr(default_factory=dict)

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
        self._slot_inflight = [0] * (len(self.endpoints) * max(1, self.dp_ranks))

    def _ensure_client(self) -> httpx.AsyncClient:
        """The httpx client (and per-server semaphores) of the running event loop."""
        key = id(asyncio.get_running_loop())
        state = self._loops.get(key)
        if state is None:
            n = self.max_concurrency * len(self.endpoints)
            client = httpx.AsyncClient(
                timeout=self.request_timeout,
                limits=httpx.Limits(max_connections=n, max_keepalive_connections=n),
                transport=self.transport,
            )
            state = (client, [asyncio.Semaphore(self.max_concurrency) for _ in self.endpoints])
            self._loops[key] = state
            if self.model_name is None:
                self.model_name = ""  # resolved on the first request
        self._client, self._sems = state
        return state[0]

    def _loop_sems(self) -> list:
        return self._loops[id(asyncio.get_running_loop())][1]

    async def _resolve_model(self) -> str:
        if self.model_name:
            return self.model_name
        client, last = self._ensure_client(), None
        for i in self.live_servers():
            try:
                r = await client.get(f"{self.endpoints[i]}/v1/models", timeout=self.health_timeout)
                r.raise_for_status()
            except httpx.HTTPError as exc:
                last = exc
                self.exclude_server(i, f"/v1/models failed: {exc!r}")
                continue
            self.model_name = r.json()["data"][0]["id"]
            return self.model_name
        raise InferenceUnavailable(f"no vLLM server answers /v1/models: {last!r}")

    def render(self, request: InferenceRequest) -> list[int]:
        """The prompt token ids the trainer will score: the chat template (generation prompt)."""
        explicit = getattr(request, "prompt_token_ids", None)
        if explicit:
            return list(explicit)
        messages = [m.model_dump() for m in request.prompt]
        kwargs = {"add_generation_prompt": True, "tokenize": True,
                  "enable_thinking": self.enable_thinking}
        if self.mode_flag:
            kwargs["mode_flag"] = True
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

    def insight_sft_sample(self, task_messages, insights: list[str]) -> tuple[list[int], list[bool]]:
        """RLTL;DR internalization sample: the task (chat template, no generation prompt), then
        one hint user message per insight; the mask marks the insight tokens (the SFT targets,
        pi(f_1 .. f_I | g)). Built from separately tokenized pieces so the spans are exact."""
        from megatron.rl.agent.reward_only_agent import HINT_HEADER

        tok = self._tokenizer
        messages = [m.model_dump() if hasattr(m, "model_dump") else dict(m) for m in task_messages]
        ids = tok.apply_chat_template(messages, add_generation_prompt=False, tokenize=True,
                                      enable_thinking=self.enable_thinking)
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        ids = list(ids)
        bos = tok.bos_token_id
        if self.add_bos and bos is not None and (not ids or ids[0] != bos):
            ids = [bos] + ids
        mask = [False] * len(ids)
        enc = lambda text: tok.encode(text, add_special_tokens=False)  # noqa: E731
        for i, insight in enumerate(insights):
            head = enc("<|im_start|>user\n" + HINT_HEADER.format(i + 1))
            body = enc(insight)
            tail = enc("<|im_end|>\n")
            ids += head + body + tail
            mask += [False] * len(head) + [True] * len(body) + [False] * len(tail)
        if tok.eos_token_id is not None:
            ids.append(tok.eos_token_id)
            mask.append(False)
        return ids, mask

    # -- the generation pool
    def live_servers(self) -> list[int]:
        return [i for i in range(len(self.endpoints)) if i not in self._excluded]

    def exclude_server(self, i: int, reason: str) -> None:
        if i not in self._excluded:
            logger.warning("vLLM server %s leaves the generation pool: %s", self.endpoints[i], reason)
            self._infra["servers_excluded"] = self._infra.get("servers_excluded", 0) + 1
        self._excluded[i] = reason

    def set_live_servers(self, live: list[int]) -> None:
        """The servers that hold the current weights (after a push); the others leave the pool."""
        live = set(int(i) for i in live)
        for i in range(len(self.endpoints)):
            if i in live:
                if self._excluded.pop(i, None) is not None:
                    logger.warning("vLLM server %s rejoins the generation pool", self.endpoints[i])
            else:
                self.exclude_server(i, "missed the weight push")

    def infra_stats(self, reset: bool = True) -> dict:
        out = dict(self._infra)
        out["servers_live"] = len(self.live_servers())
        if reset:
            self._infra = {}
        return out

    def _count(self, key: str) -> None:
        self._infra[key] = self._infra.get(key, 0) + 1

    async def _healthy(self, i: int) -> bool:
        try:
            r = await self._ensure_client().get(f"{self.endpoints[i]}/health", timeout=self.health_timeout)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def _pick(self, key: str | None = None) -> int:
        """A (server, data-parallel rank) slot: server = slot // dp_ranks, rank = slot % dp_ranks;
        only slots of servers in the pool."""
        loads = self._slot_inflight
        dp = max(1, self.dp_ranks)
        slots = [j for j in range(len(loads)) if j // dp not in self._excluded]
        if not slots:
            raise InferenceUnavailable(f"no vLLM server left in the pool ({self._excluded})")
        least = min(slots, key=lambda j: loads[j])
        if key is None or not self.affinity:
            return least
        digest = hashlib.blake2b(key.encode(), digest_size=8).digest()
        pref = int.from_bytes(digest, "little") % len(loads)
        if pref // dp in self._excluded:  # its server is gone: re-hash over the live slots
            pref = slots[int.from_bytes(digest, "little") % len(slots)]
        return pref if loads[pref] <= loads[least] + self.affinity_slack else least

    @staticmethod
    def prompt_key(prompt_ids: list[int]) -> str:
        return hashlib.blake2b(array.array("i", prompt_ids).tobytes(), digest_size=16).hexdigest()

    async def _complete(self, body: dict, key: str | None = None) -> dict:
        """POST one completion; on a transport error or a 5xx retry on another server (a server
        failing its health check then leaves the pool). 4xx = a bad request: raised as is."""
        client = self._ensure_client()
        dp = max(1, self.dp_ranks)
        last = None
        for attempt in range(self.max_retries + 1):
            slot = self._pick(key)
            i, rank = divmod(slot, dp)
            headers = {"X-data-parallel-rank": str(rank)} if dp > 1 else None
            self._inflight[i] += 1
            self._slot_inflight[slot] += 1
            try:
                async with self._loop_sems()[i]:
                    r = await client.post(f"{self.endpoints[i]}/v1/completions", json=body,
                                          headers=headers)
                if r.status_code < 400:
                    return r.json()
                if r.status_code < 500:
                    logger.error("vLLM rejected a request: %s %s", r.status_code, r.text[:500])
                    raise RuntimeError(f"{self.endpoints[i]}: {r.status_code} {r.text[:500]}")
                last = f"{self.endpoints[i]}: {r.status_code} {r.text[:200]}"
            except httpx.TransportError as exc:  # connection refused / reset, timeouts
                last = f"{self.endpoints[i]}: {type(exc).__name__}: {exc}"
            finally:
                self._inflight[i] -= 1
                self._slot_inflight[slot] -= 1
            self._count("requests_retried")
            logger.warning("vLLM request failed (attempt %d): %s", attempt + 1, last)
            if i not in self._excluded and not await self._healthy(i):
                self.exclude_server(i, f"failed health check after: {last}")
        self._count("requests_failed")
        raise InferenceUnavailable(f"vLLM request failed after {self.max_retries + 1} attempts: {last}")

    def cut_now(self) -> None:
        """Deadline (async-lite collections): in-flight completions stop at their next segment
        boundary with finish_reason "deadline" (the caller masks or resumes them)."""
        self._cut = True

    def reset_cut(self) -> None:
        self._cut = False

    def deadline_passed(self) -> bool:
        """Whether the collection deadline has been reached (multi-turn episodes stop at the next
        turn boundary instead of starting another turn)."""
        return self._cut

    def _abort_reason(self, gen_ids: list[int]) -> str | None:
        """DUET-style marker-gated abort: no answer marker after abort_after_tokens, or more than
        abort_trailing_tokens after the first marker."""
        if not (self.abort_after_tokens or self.abort_trailing_tokens) or not self.abort_markers:
            return None
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=False)
        hits = [text.find(m) for m in self.abort_markers if m in text]
        if not hits:
            if self.abort_after_tokens and len(gen_ids) >= self.abort_after_tokens:
                return "abort"
            return None
        if self.abort_trailing_tokens:
            first = min(hits)
            after = len(self._tokenizer.encode(text[first:], add_special_tokens=False))
            if after > self.abort_trailing_tokens:
                return "abort"
        return None

    async def base_generate(self, request: InferenceRequest) -> InferenceResponse:
        """One completion, generated in segments of ``segment_tokens`` (0: one request).

        Between segments the completion may stop early: marker-gated abort (``abort_*``) or the
        collection deadline (``cut_now``). ``request.resume_from`` (a previous response cut by the
        deadline) continues that completion -- prompt + partial tokens re-sent to the server,
        possibly with newer weights: ``policy_epoch`` records (generated token index, weight
        epoch) per segment, the earlier segment's logprobs stay those of the older policy."""
        self._ensure_client()
        model = await self._resolve_model()
        resume = getattr(request, "resume_from", None)
        exempt = bool(getattr(request, "ignore_deadline", False))
        if resume is not None:
            prompt_ids = list(resume.token_ids[: resume.prompt_length])
            gen_ids = list(resume.token_ids[resume.prompt_length:])
            logprobs = list(resume.logprobs or [])
            epochs = [tuple(e) for e in resume.policy_epoch]
            routed = [getattr(resume, "routed_experts", None)]
        else:
            prompt_ids = self.render(request)
            gen_ids, logprobs, epochs, routed = [], [], [], []
        key = getattr(request, "affinity_key", None) or self.prompt_key(prompt_ids)
        budget = int(getattr(request.generation_args, "max_tokens", None) or 1024)
        if self.max_total_tokens:
            budget = self.max_total_tokens - len(prompt_ids)
            if budget < 1:
                raise ValueError(f"prompt of {len(prompt_ids)} tokens leaves no room under {self.max_total_tokens}")
        if getattr(request, "max_new_tokens", None):
            budget = min(budget, int(request.max_new_tokens))
        finish = None
        while finish is None:
            left = budget - len(gen_ids)
            if left < 1:
                finish = "length"
                break
            n = min(left, self.segment_tokens) if self.segment_tokens else left
            body = _completion_body(model, prompt_ids + gen_ids, request.generation_args, self._stop_ids)
            body["max_tokens"] = n
            epoch = self._epoch
            if not epochs or epochs[-1][1] != epoch:
                epochs.append((len(gen_ids), epoch))
            data = await self._complete(body, key)
            choice = data["choices"][0]
            new_ids = list(choice.get("token_ids") or [])
            lp = choice.get("logprobs") or {}
            new_lps = [float(x) if x is not None else 0.0 for x in (lp.get("token_logprobs") or [])]
            if len(new_lps) != len(new_ids):
                raise RuntimeError(f"vLLM returned {len(new_lps)} logprobs for {len(new_ids)} tokens")
            routed.append((len(prompt_ids) + len(gen_ids),
                           decode_routed_experts(choice.get("routed_experts"))))
            gen_ids += new_ids
            logprobs += new_lps
            server_finish = choice.get("finish_reason") or "stop"
            cut = self._cut and not exempt
            if server_finish == "abort" and not cut:
                # aborted by a weight push (pause?mode=abort): continue the completion as a new
                # segment, under the new weights (its epoch is recorded at the next request)
                self._count("aborted_resumed")
                continue
            if server_finish != "length" or (new_ids and new_ids[-1] in self._stop_ids):
                finish = "stop" if server_finish == "length" else server_finish
            elif len(gen_ids) >= budget:
                finish = "length"
            elif (reason := self._abort_reason(gen_ids)) is not None:
                finish = reason
            elif cut:
                finish = "deadline"
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=False)
        # Megatron-RL ends a finished single-turn completion in the tokenizer's eod (<eos>), while the
        # chat model stops at <|im_end|>: append the eod (no inference logprob; Megatron reuses the
        # trainer's own for it), as every pretraining chat document ends "<|im_end|><eos>"
        eod = self._tokenizer.eos_token_id
        if finish == "stop" and gen_ids and eod is not None and gen_ids[-1] in self._stop_ids \
                and gen_ids[-1] != eod:
            gen_ids = gen_ids + [eod]
        content = text
        for t in ("<|im_end|>", self._tokenizer.eos_token):
            if t and content.endswith(t):
                content = content[: -len(t)]
        return InferenceResponse(
            routed_experts=merge_routed_segments(routed),
            response=LLMChatMessage(role="assistant", content=content),
            raw_text=self._tokenizer.decode(prompt_ids + gen_ids, skip_special_tokens=False),
            token_ids=prompt_ids + gen_ids,
            prompt_length=len(prompt_ids),
            logprobs=logprobs,
            finish_reason=finish,
            policy_epoch=[(int(i), int(e)) for i, e in epochs] or [(0, self._epoch)],
            kv_cache_epoch=[(int(i), int(e)) for i, e in epochs] or [(0, self._epoch)],
            num_evictions=0,
        )

    def set_generation_epoch(self, generation_epoch: int) -> None:
        self._epoch = int(generation_epoch)

    async def suspend(self) -> None:
        pass  # synchronous collection: nothing is in flight between collections

    async def resume(self) -> None:
        pass

    async def kill(self) -> None:
        key = id(asyncio.get_running_loop())
        state = self._loops.pop(key, None)
        if state is not None:
            await state[0].aclose()
        self._client = None
