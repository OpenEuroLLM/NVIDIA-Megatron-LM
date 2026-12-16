# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Adaptive grouped-rollout sampling: DAPO dynamic sampling and Never Give Up (NGU).

One collection asks an agent for ``num_groups`` groups of ``K = rollouts_per_group`` completions.
With adaptive sampling every one of those output slots is filled by a small loop:

1. draw a prompt (a prompt carried over from an earlier collection first, else a fresh one) and
   sample K completions for it (one *round*);
2. classify the round (``classify_round``):

   * ``easy``: every completion reaches ``ngu_success_threshold`` -- no gradient; the prompt is
     dropped and the slot draws another one (DAPO dynamic sampling);
   * ``accept``: the rewards differ (first round) or the round beats the best reward seen so far
     for this prompt (later rounds, open-instruct's ``never_give_up_accept_on="better"``) -- the
     slot emits one group with every kept completion of this prompt;
   * ``unsolved``: all rewards equal and below the threshold. Without NGU the prompt is dropped
     (DAPO). With NGU (Noukhovitch et al. 2026, arXiv 2609.13443) another round of K is sampled
     with probability ``ngu_p`` (geometric number of rounds, mean K / (1 - p) samples) while the
     prompt has used fewer than ``ngu_max_samples`` samples; otherwise the prompt is given up.

3. with ``ngu_rounds_per_collection = R > 0`` a prompt that is still unsolved after R rounds in
   this collection is *carried over*: its completions (with the collection they were generated
   in) and reward counts wait in ``agent._ngu_pending`` and the prompt is retried first in the
   next collection, while this slot draws a fresh prompt. This is the "async-lite" form of NGU:
   the compute that a fully asynchronous trainer would move from easy to hard prompts moves at
   collection granularity. Completions older than ``ngu_staleness`` collections are evicted from
   the trainable group; their rewards stay in the group's baseline (``ngu_baseline_sum`` /
   ``ngu_baseline_count`` on the emitted group, used by the ``ngu_anchor`` advantage).

A slot draws at most ``max_draws_per_group`` prompts. If its last draw is not accepted, the slot
emits that prompt's last round as is (``ngu_outcome="fallback"``, zero advantage under all-equal
rewards) so the collection always returns ``num_groups`` groups; with carry-over the last draw's
prompt is still carried. A slot therefore runs at most ``max_draws_per_group * R`` sequential
rounds per collection with carry-over (R = ``ngu_rounds_per_collection``), and up to
``max_draws_per_group - 1 + ngu_max_samples / K`` without it: dynamic sampling costs collection
wall time, which is why the paper pairs NGU with asynchronous RL. The give-up coin flips come from
one RNG per (seed, collection, slot), independent of completion order.

Deadline per environment (``deadline_frac`` > 0). Each agent says how its episodes meet the deadline:

* resumable (``supports_deadline_resume``, default ``supports_resume``: the single-turn default
  episode; multi-turn tool episodes of oellm_autoexp with ``deadline: resume``): a cut episode is
  carried with ``deadline_carry`` and continued next collection -- the partial turn through
  ``resume=<last response>`` (single turn) or the whole episode state through
  ``resume_episode=<cut episode>`` when the episode carries a ``resume_state``. An episode cut again
  is carried once more while it stays within the agent's ``deadline_max_staleness`` (default the
  config's), else masked;
* exempt: the agent marks its requests ``ignore_deadline``; its episodes are never cut;
* otherwise the cut episodes are masked (dropped from the group).

Cut episodes that are dropped (masked or too stale) are handed to ``agent.release_cut_episode``
(if defined) so the agent can free what it kept for the resume (sandbox workspaces).
"""

from __future__ import annotations

import asyncio
import os
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import numpy as np
from pydantic import BaseModel

EASY = "easy"
ACCEPT = "accept"
UNSOLVED = "unsolved"


class AdaptiveSamplingConfig(BaseModel):
    """Settings of the adaptive collection (see the module docstring)."""

    filter_same_reward: bool = False
    ngu_p: float = 0.0
    ngu_max_samples: int | None = None
    ngu_success_threshold: float = 1.0
    ngu_rounds_per_collection: int = 0
    ngu_staleness: int = 1
    max_draws_per_group: int = 4
    max_pending: int | None = None
    seed: int = 0
    reward_tol: float = 1e-6
    # async-lite deadline (CoPRIS-style): once this fraction of the collection's groups is done,
    # in-flight completions stop at their next segment boundary (vllm_remote segment_tokens);
    # the cut ones are masked (dropped from their group) or, with deadline_carry, continued next
    # collection (at most deadline_max_staleness collections later). 0 = no deadline.
    deadline_frac: float = 0.0
    deadline_carry: bool = False
    deadline_max_staleness: int = 1
    # RLTL;DR (arXiv 2609.37633): K sequential attempts per task; after a failed attempt the
    # policy writes a one-sentence insight from the verifier feedback; later attempts see all
    # insights while the task's running success rate is <= tldr_success_cap; one SFT sample
    # (task -> insights) per group, weighted tldr_sft_weight in the loss.
    tldr: bool = False
    tldr_success_cap: float = 0.5
    tldr_insight_tokens: int = 4096
    tldr_sft_weight: float = 0.5

    @property
    def enabled(self) -> bool:
        return self.filter_same_reward or self.ngu_p > 0 or self.deadline_frac > 0 or self.tldr

    def max_samples(self, k: int) -> int:
        return self.ngu_max_samples if self.ngu_max_samples else 8 * k


def scalar_reward(reward: Any) -> float:
    """Rollout rewards are floats; a per-turn list counts as its sum."""
    if isinstance(reward, (list, tuple)):
        return float(sum(reward))
    return float(reward)


def is_infra_error(rollout) -> bool:
    """A rollout whose reward is meaningless because the infrastructure failed (the agent sets
    ``rollout.infra_error``, e.g. a lost sandbox server): dropped, never a 0 reward."""
    return bool(getattr(rollout, "infra_error", None))


def classify_round(
    rewards: list[float], best_before: float | None, threshold: float, tol: float = 1e-6
) -> str:
    """``easy`` / ``accept`` / ``unsolved`` for one round of K rewards of a prompt."""
    r = np.asarray(rewards, dtype=np.float64)
    if best_before is None:
        if bool((r >= threshold - tol).all()):
            return EASY
        if float(r.max() - r.min()) > tol:
            return ACCEPT
        return UNSOLVED
    if float(r.max()) > best_before + tol:
        return ACCEPT
    return UNSOLVED


def ngu_continue(rng: random.Random, p: float, samples_so_far: int, k: int, cap: int) -> bool:
    """Whether NGU samples another round of k for an unsolved prompt (geometric, capped)."""
    if p <= 0 or samples_so_far + k > cap:
        return False
    return rng.random() < p


@dataclass
class PromptState:
    """One prompt's NGU chain: its sampler handle, kept completions and reward counts."""

    params: Any
    first_collection: int
    kept: list = field(default_factory=list)  # (rollout, collection it was generated in)
    evicted_sum: float = 0.0
    evicted_count: int = 0
    best: float | None = None
    samples: int = 0
    rounds: int = 0
    num_evicted: int = 0
    carried_at: int = -1
    # a round interrupted by the deadline: its finished rollouts and the cut episodes to resume
    round_done: list = field(default_factory=list)
    round_cut: list = field(default_factory=list)  # (episode, collection it was cut in)
    resumed_round: list | None = None  # the completed interrupted round, classified next
    # the sampled task (GroupRolloutParams.task): a state restored from an RL checkpoint has no
    # params; they are rebuilt from it (agent.params_for_task) when the prompt is resumed
    task: Any = None

    def evict_stale(self, collection: int, staleness: int) -> None:
        keep = []
        for rollout, born in self.kept:
            if collection - born > staleness:
                self.evicted_sum += scalar_reward(rollout.reward)
                self.evicted_count += 1
                self.num_evicted += 1
            else:
                keep.append((rollout, born))
        self.kept = keep


def new_adaptive_stats() -> dict:
    return {
        "slots": 0,
        "prompts_drawn": 0,
        "prompts_resumed": 0,
        "rounds": 0,
        "samples": 0,
        "easy": 0,
        "given_up": 0,
        "carried": 0,
        "pending_dropped": 0,
        "accepted": 0,
        "accepted_first_round": 0,
        "fallback": 0,
        "evicted": 0,
        "infra_errors": 0,
        "deadline_cut": 0,
        "deadline_resumed": 0,
        "deadline_dropped": 0,
        # groups this collection admitted to the batch (with at least one non-infra rollout):
        # the per-environment share of the batch (rl_utils.group_mix_metrics, mix guard)
        "groups_emitted": 0,
        "tldr_conditioned": 0,
        "tldr_solved": 0,
        "tldr_insights": 0,
        "tldr_insight_failures": 0,
        "tldr_sft_samples": 0,
        # rounds (counted over the prompt's whole chain) at which accepted prompts were solved
        "accept_rounds": [],
        # samples used by every finished prompt (accepted, easy, given up, fallback)
        "samples_per_prompt": [],
    }


def _emit(state: PromptState, collection: int, outcome: str, rollouts=None, **extra):
    from .api import RolloutGroup

    if rollouts is None:
        rollouts = [r for r, _ in state.kept]
        num_stale = sum(1 for _, born in state.kept if born < collection)
    else:
        num_stale = 0
    return RolloutGroup(
        rollouts=list(rollouts),
        ngu_baseline_sum=state.evicted_sum if outcome == ACCEPT else 0.0,
        ngu_baseline_count=state.evicted_count if outcome == ACCEPT else 0,
        ngu_samples=state.samples,
        ngu_rounds=state.rounds,
        ngu_num_stale=num_stale,
        ngu_num_evicted=state.num_evicted,
        ngu_collections=collection - state.first_collection + 1,
        ngu_outcome=outcome,
        **extra,
    )


def _was_cut(episode) -> bool:
    """A multi-turn episode stopped at a turn boundary sets ``deadline_cut``; a cut generation
    ends in finish_reason "deadline"."""
    if getattr(episode, "deadline_cut", False):
        return True
    responses = getattr(episode, "responses", None)
    return bool(responses) and getattr(responses[-1], "finish_reason", None) == "deadline"


def deadline_resumable(agent) -> bool:
    """Whether the agent's cut episodes can be continued in a later collection."""
    value = getattr(agent, "supports_deadline_resume", None)
    if value is None:
        value = getattr(agent, "supports_resume", False)
    return bool(value)


def deadline_staleness(agent, cfg: AdaptiveSamplingConfig) -> int:
    """Collections a cut episode may wait (per agent, e.g. long multi-turn episodes)."""
    value = getattr(agent, "deadline_max_staleness", None)
    return int(cfg.deadline_max_staleness if value is None else value)


async def release_cut_episodes(agent, episodes) -> None:
    """Free what the agent kept to resume these cut episodes (they will not be continued)."""
    release = getattr(agent, "release_cut_episode", None)
    if release is None:
        return
    for episode in episodes:
        try:
            await release(episode)
        except Exception as exc:  # noqa: BLE001 - cleanup only (the sandbox TTL removes leftovers)
            import logging

            logging.getLogger(__name__).warning("releasing a cut episode failed: %s", exc)


def _resume_kwargs(prev) -> dict:
    if getattr(prev, "resume_state", None) is not None:  # multi-turn: the whole episode state
        return {"resume_episode": prev}
    return {"resume": prev.responses[-1]}  # single turn: continue the cut completion


async def _run_round(state: PromptState, k: int, sem: asyncio.Semaphore,
                     resume: list | None = None) -> tuple[list, list]:
    """(finished rollouts, cut (episode, collection it was first cut in or None)): k fresh
    samples, or the given cut ``(episode, born)`` pairs resumed."""

    from .api import build_rollout_safely, run_episode_safely

    async def one(prev=None, born=None):
        async with sem:
            if prev is None:
                episode = await run_episode_safely(state.params)
            else:
                episode = await run_episode_safely(state.params, **_resume_kwargs(prev))
        if _was_cut(episode):
            return None, (episode, born)
        return await build_rollout_safely(state.params, episode), None

    jobs = ([one(ep, born) for ep, born in resume] if resume is not None
            else [one() for _ in range(k)])
    out = await asyncio.gather(*jobs)
    return [r for r, _ in out if r is not None], [c for _, c in out if c is not None]


async def _fill_slot(agent, request, cfg: AdaptiveSamplingConfig, collection: int, slot: int,
                     sem: asyncio.Semaphore, stats: dict):
    rng = random.Random(f"ngu:{cfg.seed}:{collection}:{slot}")
    k = request.rollouts_per_group
    cap = max(cfg.max_samples(k), k)
    ngu_p = cfg.ngu_p
    pending: deque = agent._ngu_pending
    stats["slots"] += 1
    for draw in range(cfg.max_draws_per_group):
        last_draw = draw == cfg.max_draws_per_group - 1
        if pending and pending[0].carried_at < collection:  # never resume within its collection
            state = pending.popleft()
            if state.params is None:  # restored from an RL checkpoint (megatron/rl/rl_state.py)
                state.params = agent.params_for_task(request, state.task)
            state.evict_stale(collection, cfg.ngu_staleness)
            stats["prompts_resumed"] += 1
            if state.round_cut:
                # finish the round the deadline interrupted: continue its cut completions
                limit = deadline_staleness(agent, cfg)
                fresh = [(ep, born) for ep, born in state.round_cut if collection - born <= limit]
                stale = [ep for ep, born in state.round_cut if collection - born > limit]
                stats["deadline_dropped"] += len(stale)
                stats["deadline_resumed"] += len(fresh)
                await release_cut_episodes(agent, stale)
                state.round_cut = []
                done, cut = await _run_round(state, k, sem, resume=fresh) if fresh else ([], [])
                if cut:
                    stats["deadline_cut"] += len(cut)
                    # cut again: carried once more while within the staleness limit, else masked
                    again = [(ep, born) for ep, born in cut
                             if cfg.deadline_carry and deadline_resumable(agent)
                             and collection + 1 - born <= limit]
                    await release_cut_episodes(
                        agent, [ep for ep, born in cut if collection + 1 - born > limit
                                or not (cfg.deadline_carry and deadline_resumable(agent))])
                    if again:
                        state.round_done = state.round_done + done
                        state.round_cut = again
                        state.carried_at = collection
                        pending.append(state)
                        stats["carried"] += 1
                        return _emit(state, collection, "deadline", rollouts=[])
                state.round_done, pending_round = [], state.round_done + done
                state.resumed_round = pending_round
        else:
            params = await agent.prepare_group_rollout(request)
            state = PromptState(params=params, task=getattr(params, "task", None),
                                first_collection=collection)
            stats["prompts_drawn"] += 1
        rounds_here = 0
        while True:
            resumed_round = state.resumed_round
            if resumed_round is not None:
                state.resumed_round = None
                round_rollouts, cut = resumed_round, []
            else:
                round_rollouts, cut = await _run_round(state, k, sem)
                stats["samples"] += k
            rounds_here += 1
            state.rounds += 1
            stats["rounds"] += 1
            if cut:
                stats["deadline_cut"] += len(cut)
                if cfg.deadline_carry and deadline_resumable(agent):
                    # CoPRIS-style: the round continues next collection; this slot emits nothing
                    state.round_done = list(round_rollouts)
                    state.round_cut = [(ep, collection) for ep, _ in cut]
                    state.rounds -= 1
                    state.carried_at = collection
                    pending.append(state)
                    stats["carried"] += 1
                    return _emit(state, collection, "deadline", rollouts=[])
                # otherwise the cut completions are masked: dropped from the group
                await release_cut_episodes(agent, [ep for ep, _ in cut])
                if not round_rollouts:  # past the deadline: stop drawing, emit nothing
                    return _emit(state, collection, "deadline", rollouts=[])
            valid = [r for r in round_rollouts if not is_infra_error(r)]
            stats["infra_errors"] += len(round_rollouts) - len(valid)
            if not valid:  # the whole round failed on infrastructure: no information, redraw
                if last_draw:
                    stats["fallback"] += 1
                    return _emit(state, collection, "fallback", rollouts=round_rollouts)
                break
            round_rollouts = valid
            state.samples += len(valid)
            rewards = [scalar_reward(r.reward) for r in round_rollouts]
            verdict = classify_round(rewards, state.best, cfg.ngu_success_threshold,
                                     cfg.reward_tol)
            state.best = max(rewards) if state.best is None else max(state.best, max(rewards))
            state.kept.extend((r, collection) for r in round_rollouts)
            if verdict == ACCEPT:
                stats["accepted"] += 1
                stats["accepted_first_round"] += int(state.rounds == 1)
                stats["accept_rounds"].append(state.rounds)
                stats["samples_per_prompt"].append(state.samples)
                stats["evicted"] += state.num_evicted
                return _emit(state, collection, ACCEPT)
            if verdict == UNSOLVED and ngu_continue(rng, ngu_p, state.samples, k, cap):
                limit = cfg.ngu_rounds_per_collection
                if limit and rounds_here >= limit:
                    state.carried_at = collection
                    pending.append(state)
                    stats["carried"] += 1
                    max_pending = cfg.max_pending or request.num_groups
                    while len(pending) > max_pending:
                        dropped = pending.popleft()
                        stats["pending_dropped"] += 1
                        if dropped.round_cut:
                            await release_cut_episodes(agent, [ep for ep, _ in dropped.round_cut])
                        stats["samples_per_prompt"].append(dropped.samples)
                    if last_draw:
                        # bounded collection time: the slot emits this (uninformative) round now;
                        # the prompt continues next collection (these completions stay in its
                        # chain, so a solved group later trains them once more)
                        stats["fallback"] += 1
                        return _emit(state, collection, "fallback", rollouts=round_rollouts)
                    break
                continue
            if last_draw:
                stats["fallback"] += 1
                stats["samples_per_prompt"].append(state.samples)
                return _emit(state, collection, "fallback", rollouts=round_rollouts)
            stats["easy" if verdict == EASY else "given_up"] += 1
            stats["samples_per_prompt"].append(state.samples)
            break
    raise AssertionError("unreachable: the last draw always emits")  # pragma: no cover


INSIGHT_PROMPT = """You are a verifier that is given the solution an agent proposed for the following task:

{task}

============================== AGENT SOLUTION ==============================
{attempt}
============================== END OF AGENT SOLUTION ==============================

The verifier ran and returned this output:

Attempt FAILED: {feedback}

As a verifier, you now have to produce a json with FIVE parts: 1) Summarize the agent attempt, 2) Give feedback, 3) Give the step at which it went wrong, 4) Provide the corrected step, 5) Give a one-sentence TL;DR hint.

1) Summarize the attempt: one paragraph on what the agent did and what its final answer was. Do NOT critique yet.
2) Give feedback: a paragraph on what went wrong, stopping at the FIRST thing that went wrong. Do NOT reveal any ground-truth value. Make it independent of the attempt (it will not be shown with your feedback).
3) Give the step at which it went wrong: an integer, or -1 if you cannot identify one.
4) Provide the corrected step: what the agent should have written for the wrong step, or an empty string.
5) Give a one-sentence TL;DR hint: ONE sentence, plain language, no code, a concise pointer the agent can act on. Do NOT reveal ground-truth values.

Output your answer in a JSON. Do NOT output any text except the JSON. The format should be:
{{"summary": "...", "feedback": "...", "wrong_step_id": "integer", "corrected_step": "...", "hint": "..."}}"""


def parse_insight(text: str) -> str | None:
    """The one-sentence hint of the insight JSON (after any thinking), or None."""
    import json
    import re

    text = text.rsplit("</think>", 1)[-1]
    for match in reversed(list(re.finditer(r"\{.*\}", text, flags=re.S))):
        try:
            hint = json.loads(match.group(0)).get("hint")
        except (ValueError, AttributeError):
            continue
        if isinstance(hint, str) and hint.strip():
            return " ".join(hint.split())[:500]
    m = re.search(r'"hint"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    return " ".join(m.group(1).split())[:500] if m and m.group(1).strip() else None


def _messages_text(messages) -> str:
    out = []
    for m in messages:
        role = getattr(m, "role", None) or m.get("role")
        content = getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")
        out.append(f"[{role}]\n{content}")
    return "\n\n".join(out)


async def generate_insight(iface, generation_args, task_messages, attempt_text: str,
                           feedback: str, max_tokens: int) -> str | None:
    """The policy's own TL;DR insight on a failed attempt (a separate generation)."""
    from ..inference import InferenceRequest, LLMChatMessage

    # fit the judge prompt under the server's context (2.5 chars / token, a conservative estimate)
    total = getattr(iface, "max_total_tokens", None) or 16384
    chars = int(min(20000, max(1000, 2.5 * (total - max_tokens - 700))))
    prompt = INSIGHT_PROMPT.format(task=_messages_text(task_messages)[-chars // 3:],
                                   attempt=attempt_text[-(2 * chars) // 3:],
                                   feedback=feedback or "the answer was judged incorrect.")
    req = InferenceRequest(prompt=[LLMChatMessage(role="user", content=prompt)],
                           generation_args=generation_args, max_new_tokens=max_tokens)
    from ..inference import InferenceUnavailable

    try:
        response = await iface.agenerate(req)
    except InferenceUnavailable:
        return None
    insight = parse_insight(response.response.content)
    if insight is None and os.environ.get("MEGATRON_RL_TLDR_TEST_INSIGHT"):
        # GPU smoke tests only: an untrained model writes no JSON; exercise the hint / SFT paths
        insight = f"{os.environ['MEGATRON_RL_TLDR_TEST_INSIGHT']} ({(feedback or 'failed')[:60]})"
    return insight


async def _fill_slot_tldr(agent, request, cfg: AdaptiveSamplingConfig, collection: int, slot: int,
                          sem: asyncio.Semaphore, stats: dict):
    """RLTL;DR: K sequential attempts on one task with self-generated insights; one group of the
    K attempts plus (if any insight) one SFT rollout task -> insights."""
    from .api import TokenRollout, build_rollout_safely, run_episode_safely

    k = request.rollouts_per_group
    params = await agent.prepare_group_rollout(request)
    stats["slots"] += 1
    stats["prompts_drawn"] += 1
    attempts, insights, task_messages = [], [], None
    for _ in range(k):
        rewards = [scalar_reward(r.reward) for r in attempts]
        rate = (sum(r >= cfg.ngu_success_threshold for r in rewards) / len(rewards)) if rewards else 0.0
        hints = list(insights) if insights and rate <= cfg.tldr_success_cap else []
        async with sem:
            episode = (await run_episode_safely(params, hints=hints) if hints
                       else await run_episode_safely(params))
        rollout = await build_rollout_safely(params, episode)
        rollout.tldr_num_hints = len(hints)
        stats["samples"] += 1
        stats["tldr_conditioned"] += int(bool(hints))
        if is_infra_error(rollout):
            stats["infra_errors"] += 1
            continue
        attempts.append(rollout)
        if task_messages is None and not hints:
            task_messages = list(episode.conversation[:-1])
        if scalar_reward(rollout.reward) >= cfg.ngu_success_threshold:
            stats["tldr_solved"] += 1
            continue
        info = getattr(rollout, "verifier_info", None) or {}
        feedback = info.get("feedback") or ""
        last = episode.responses[-1]
        attempt_text = getattr(last.response, "content", "") or ""
        try:
            insight = await generate_insight(request.inference_interface, request.generation_args,
                                             task_messages or episode.conversation[:-1],
                                             attempt_text, feedback, cfg.tldr_insight_tokens)
        except Exception as exc:  # noqa: BLE001 - an insight is optional
            import logging

            logging.getLogger(__name__).warning("RLTL;DR insight generation failed: %s", exc)
            insight = None
        stats["tldr_insights" if insight else "tldr_insight_failures"] += 1
        if insight:
            insights.append(insight)
    rollouts = list(attempts)
    builder = getattr(request.inference_interface, "insight_sft_sample", None)
    if insights and builder is not None and task_messages is not None and cfg.tldr_sft_weight > 0:
        ids, mask = builder(task_messages, insights)
        ref = attempts[0]
        sft = TokenRollout(trajectory=[ids], reward=0.0, generation_mask=[mask], logprobs=None,
                           env_id=ref.env_id, problem_id=ref.problem_id,
                           policy_epoch=[[(0, 0)]], kv_cache_epoch=[[(0, 0)]], num_evictions=[0])
        sft.sft_weight = cfg.tldr_sft_weight
        sft.tldr_insights = list(insights)
        sft.tldr_task = [
            {"role": getattr(m, "role", None) or m.get("role"),
             "content": getattr(m, "content", None) if not isinstance(m, dict) else m.get("content")}
            for m in task_messages
        ]
        rollouts.append(sft)
        stats["tldr_sft_samples"] += 1
    stats["accepted"] += 1
    stats["samples_per_prompt"].append(len(attempts))
    from .api import RolloutGroup

    return RolloutGroup(rollouts=rollouts, ngu_samples=len(attempts), ngu_rounds=len(attempts),
                        ngu_outcome="tldr")


async def adaptive_grouped_rollouts(agent, request) -> AsyncIterator:
    """Yield ``request.num_groups`` groups, filled by the adaptive slot loop (in slot order)."""
    cfg: AdaptiveSamplingConfig = request.adaptive
    assert cfg is not None and cfg.enabled
    assert not request.streaming, (
        "adaptive sampling (dynamic sampling / NGU) needs synchronous collections "
        "(--no-rl-partial-rollouts)")
    assert cfg.max_draws_per_group >= 1
    if getattr(agent, "_ngu_pending", None) is None:
        agent._ngu_pending = deque()
    agent._adaptive_collection = getattr(agent, "_adaptive_collection", -1) + 1
    collection = agent._adaptive_collection
    stats = new_adaptive_stats()
    agent.adaptive_stats = stats
    sem = asyncio.Semaphore(max(1, request.num_groups * request.rollouts_per_group))
    iface = request.inference_interface
    if cfg.deadline_frac > 0 and hasattr(iface, "reset_cut"):
        iface.reset_cut()
    fill = _fill_slot
    if cfg.tldr:
        if getattr(agent, "supports_resume", False):  # the default single-turn episode takes hints
            fill = _fill_slot_tldr
        else:
            import logging

            logging.getLogger(__name__).warning(
                "RLTL;DR needs the default single-turn episode; %s keeps plain sampling",
                getattr(agent, "env_id", type(agent).__name__))
    tasks = [
        asyncio.create_task(fill(agent, request, cfg, collection, slot, sem, stats))
        for slot in range(request.num_groups)
    ]
    if cfg.deadline_frac > 0 and hasattr(iface, "cut_now"):
        need = max(1, int(np.ceil(cfg.deadline_frac * len(tasks))))
        done_count = [0]

        def _on_done(_task):
            # a slot that ended on infrastructure errors only (e.g. a lost sandbox) finished fast
            # without data: it must not pull the deadline forward for the others
            try:
                group = _task.result()
                if group is not None and len(group) and all(is_infra_error(r) for r in group):
                    return
            except BaseException:  # noqa: BLE001 - cancelled / failed: counted as done
                pass
            done_count[0] += 1
            if done_count[0] == need:
                stats["deadline_at_groups"] = need
                iface.cut_now()

        for task in tasks:
            task.add_done_callback(_on_done)
    try:
        for task in tasks:
            group = await task
            if group is not None and len(group) and not all(is_infra_error(r) for r in group):
                stats["groups_emitted"] += 1
            yield group
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
