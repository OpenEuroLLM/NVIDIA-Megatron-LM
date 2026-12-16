# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""CPU tests of the RL algorithm additions: NGU / dynamic sampling (agent/adaptive_sampling.py),
advantages, length shaping and loss aggregation (advantages.py), and their wiring in rl_utils.

Async code runs through asyncio.run so no pytest asyncio plugin is needed."""

import asyncio
import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from megatron.rl.advantages import (
    LengthShapingConfig,
    anchor_positives,
    compute_advantages,
    group_advantages,
    kimi_length_rewards,
    length_target_penalty,
    loss_token_weights,
    make_loss_normalizer,
    overlong_reward,
    shape_group,
)
from megatron.rl.agent.adaptive_sampling import (
    ACCEPT,
    EASY,
    UNSOLVED,
    AdaptiveSamplingConfig,
    classify_round,
    ngu_continue,
)
from megatron.rl.agent.api import (
    GroupedRolloutGenerator,
    GroupedRolloutRequest,
    GroupRolloutParams,
    Rollout,
    RolloutGenerator,
    RolloutGroup,
    TokenRollout,
)
from megatron.rl.agent.weighted_multi_task import AgentConfig, WeightedMultiTask
from megatron.rl.inference import ReturnsRaw

K = 4


# ============================================================================ advantages
class TestAdvantages:
    def test_group_mean_matches_legacy_grpo(self):
        from megatron.rl import rl_utils

        rewards = [[0.0, 1.0, 1.0, 0.0], [0.2, 0.2, 0.9, 0.1]]
        turns = [[1, 1, 1, 1], [1, 2, 1, 1]]
        legacy = rl_utils.calculate_grpo_advantages(rewards, turns)
        new = compute_advantages(rewards, turns, mode="group_mean", std_norm=True)
        np.testing.assert_allclose(new, legacy, rtol=1e-12)

    def test_dr_grpo_no_std(self):
        adv = group_advantages([1.0, 0.0, 0.0, 0.0], std_norm=False)
        np.testing.assert_allclose(adv, [0.75, -0.25, -0.25, -0.25])

    def test_ngu_anchor_binary_formula(self):
        # 1 positive among 8 trainable completions plus 8 evicted (stale) failures in the baseline:
        # r_bar = 1/16; positive keeps 1 - r_bar; each negative -(n+/n-)(1 - r_bar)
        rewards = [1.0] + [0.0] * 7
        adv = group_advantages(rewards, mode="ngu_anchor", std_norm=False,
                               extra_sum=0.0, extra_count=8)
        r_bar = 1 / 16
        assert adv[0] == pytest.approx(1 - r_bar)
        np.testing.assert_allclose(adv[1:], -(1 / 7) * (1 - r_bar))
        assert adv.sum() == pytest.approx(0.0, abs=1e-12)

    def test_ngu_anchor_without_extras_is_centered(self):
        rewards = [1.0, 1.0, 0.0, 0.0, 0.0]
        np.testing.assert_allclose(group_advantages(rewards, mode="ngu_anchor", std_norm=False),
                                   group_advantages(rewards, std_norm=False))

    def test_ngu_anchor_partial_rewards_sum_zero(self):
        rewards = [0.0, 0.25, 0.5, 1.0, 0.0, 0.0]
        adv = group_advantages(rewards, mode="ngu_anchor", std_norm=False,
                               extra_sum=0.25, extra_count=6)
        r_bar = (sum(rewards) + 0.25) / 12
        raw = np.array(rewards) - r_bar
        pos = raw > 0
        np.testing.assert_allclose(adv[pos], raw[pos])  # positives anchored
        assert adv.sum() == pytest.approx(0.0, abs=1e-12)
        assert (adv[~pos] <= 0).all()

    def test_anchor_without_negatives_unchanged(self):
        adv = np.array([0.5, 0.5, 0.5])
        np.testing.assert_allclose(anchor_positives(adv), adv)

    def test_variable_group_sizes_turns_and_zero_mask(self):
        rewards = [[1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        turns = [[1, 2], [1, 1, 1, 1, 1, 1]]
        out = compute_advantages(rewards, turns, mode="group_mean", std_norm=False,
                                 zero_mask=[[False, True], [False] * 6])
        assert len(out) == 3 + 6
        assert out[:3] == [0.5, 0.0, 0.0]  # 2-turn rollout repeats its (zeroed) advantage
        assert out[3] == pytest.approx(5 / 6)


# ============================================================================ length shaping
class TestLengthShaping:
    @pytest.mark.parametrize("length, expected", [(50, 0.0), (80, 0.0), (90, -0.5), (100, -1.0),
                                                  (130, -1.0)])
    def test_dapo_overlong(self, length, expected):
        assert overlong_reward(length, max_len=100, buffer=20) == pytest.approx(expected)

    def test_dapo_overlong_off_and_scaled(self):
        assert overlong_reward(1000, 100, 0) == 0.0
        assert overlong_reward(95, 100, 20, penalty=0.5) == pytest.approx(-0.375)

    def test_kimi_length_reward(self):
        # lambda = 0.5 - (len - 10) / 20 -> [0.5, 0.0, -0.5]
        assert kimi_length_rewards([10, 20, 30], [True, True, True]) == [0.5, 0.0, -0.5]
        # incorrect responses get min(0, lambda)
        assert kimi_length_rewards([10, 20, 30], [False, False, False]) == [0.0, 0.0, -0.5]
        assert kimi_length_rewards([7, 7], [True, False]) == [0.0, 0.0]

    def test_length_target(self):
        assert length_target_penalty(120, 100, 0.001) == pytest.approx(-0.02)
        assert length_target_penalty(120, None, 0.001) == 0.0

    def test_shape_group_composition(self):
        cfg = LengthShapingConfig(overlong_buffer=20, length_penalty_coef=0.1, overlong_filter=True,
                                  length_target_coef=0.01, length_target=50)
        shaped = shape_group(raw_rewards=[1.0, 0.0, 1.0], lengths=[10, 90, 100],
                             truncated=[False, False, True], budgets=[100, 100, 100], cfg=cfg,
                             targets=[None, 60, None])
        assert shaped.overlong == [0.0, -0.5, -1.0]
        lam = [0.5, 0.5 - 80 / 90, -0.5]
        assert shaped.length_bonus == pytest.approx([0.1 * lam[0], 0.1 * min(0, lam[1]), 0.1 * lam[2]])
        assert shaped.target_terms == pytest.approx([-0.4, -0.3, -0.5])
        expect = [r + o + b + t for r, o, b, t in zip(shaped.raw_rewards, shaped.overlong,
                                                      shaped.length_bonus, shaped.target_terms)]
        assert shaped.rewards == pytest.approx(expect)
        assert shaped.zero_advantage == [False, False, True]

    def test_overlong_fixed_max_tokens(self):
        cfg = LengthShapingConfig(overlong_buffer=10, overlong_max_tokens=50)
        shaped = shape_group([0.0, 0.0], [45, 60], [False, False], [1000, 1000], cfg)
        assert shaped.overlong == [-0.5, -1.0]

    def test_env_override_validation(self):
        base = LengthShapingConfig()
        assert base.merged({"overlong_buffer": 64}).overlong_buffer == 64
        assert base.merged(None) is base
        with pytest.raises(ValueError, match="unknown reward_shaping"):
            base.merged({"overlong_bufer": 64})


# ============================================================================ loss aggregation
def _simulate_step(per_token_losses, masks, norm, seq_layouts, dp=1):
    """Megatron's legacy schedule over one optimizer step: each microbatch returns
    (sum(w * l) * dp * M, 1); the schedule divides by num_tokens and M, data parallel averages."""
    M = len(per_token_losses)
    total = 0.0
    for loss, mask, layout in zip(per_token_losses, masks, seq_layouts):
        starts, lengths = layout if layout else (None, None)
        w = loss_token_weights(mask, norm, starts, lengths)
        out = float((loss * w).sum()) * dp * M
        total += out / 1 / M
    return total / dp


class TestLossAggregation:
    def test_token_mean_equals_global_token_mean(self):
        # two unpacked microbatches of one sequence each: 3 and 1 loss tokens
        losses = [torch.tensor([[1.0, 2.0, 3.0, 9.0]]), torch.tensor([[5.0, 9.0, 9.0, 9.0]])]
        masks = [torch.tensor([[1.0, 1.0, 1.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]])]
        norm = make_loss_normalizer("token_mean", [3, 1], steps_per_pass=1, const_len=None)
        assert _simulate_step(losses, masks, norm, [None, None]) == pytest.approx((1 + 2 + 3 + 5) / 4)

    def test_seq_mean_token_mean_packed(self):
        # one packed bin holding two sequences (inputs 4 and 3 tokens -> 3 and 2 loss positions)
        loss = torch.tensor([[1.0, 2.0, 3.0, 9.0, 4.0, 6.0]])
        mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 1.0, 1.0]])
        norm = make_loss_normalizer("seq_mean_token_mean", [3, 2], steps_per_pass=1, const_len=None)
        got = _simulate_step([loss], [mask], norm, [([0, 4], [4, 3])])
        assert got == pytest.approx(((1 + 2 + 3) / 3 + (4 + 6) / 2) / 2)

    def test_seq_sum_const_dr_grpo(self):
        losses = [torch.tensor([[1.0, 2.0, 3.0]]), torch.tensor([[5.0, 0.0, 0.0]])]
        masks = [torch.tensor([[1.0, 1.0, 1.0]]), torch.tensor([[1.0, 0.0, 0.0]])]
        norm = make_loss_normalizer("seq_sum_const", [3, 1], steps_per_pass=1, const_len=10)
        assert _simulate_step(losses, masks, norm, [None, None]) == pytest.approx((6 + 5) / (10 * 2))

    def test_steps_per_pass_and_dp(self):
        # a collection of 8 loss tokens over 2 optimizer steps -> 4 tokens per step; dp scaling cancels
        norm = make_loss_normalizer("token_mean", [2, 2, 2, 2], steps_per_pass=2, const_len=None)
        assert norm.tokens_per_step == 4
        losses = [torch.ones(1, 2), torch.ones(1, 2)]
        masks = [torch.ones(1, 2), torch.ones(1, 2)]
        assert _simulate_step(losses, masks, norm, [None, None], dp=4) == pytest.approx(1.0)

    def test_bad_mode(self):
        with pytest.raises(ValueError):
            make_loss_normalizer("mean", [1], 1, None)


# ============================================================================ adaptive sampling
def test_classify_round():
    assert classify_round([1, 1, 1], None, 1.0) == EASY
    assert classify_round([0, 1, 1], None, 1.0) == ACCEPT
    assert classify_round([0, 0, 0], None, 1.0) == UNSOLVED
    assert classify_round([0.5, 0.5], None, 1.0) == UNSOLVED  # partial, equal: unsolved
    assert classify_round([0, 0, 1], 0.0, 1.0) == ACCEPT  # beats the chain's best
    assert classify_round([0.5, 0.0], 0.5, 1.0) == UNSOLVED  # varied but not better
    assert classify_round([1, 1], 0.0, 1.0) == ACCEPT  # later round all correct: still accepted


def test_ngu_continue_cap():
    import random

    rng = random.Random(0)
    assert not ngu_continue(rng, 0.0, 4, 4, 32)
    assert not ngu_continue(rng, 0.999999, 32, 4, 32)  # cap reached
    assert ngu_continue(random.Random(0), 0.999999, 28, 4, 32)


def easy(i):
    return 1.0


def hard(i):
    return 0.0


def mixed(i):
    return float(i % 2)


def solved_at(n):
    return lambda i: 1.0 if i == n else 0.0


class ScriptedAgent(RolloutGenerator, GroupedRolloutGenerator):
    """Prompt j follows scripts[j % len(scripts)]: reward of its i-th sample (across rounds)."""

    env_id: str = "scripted"

    def __init__(self, scripts, env_id="scripted", **kwargs):
        super().__init__(**kwargs)
        self._scripts = list(scripts)
        self._next = 0
        self.env_id = env_id

    async def get_rollout_response(self, request, inference_request):  # pragma: no cover
        raise NotImplementedError

    async def get_reward_rollouts(self, request):  # pragma: no cover
        raise NotImplementedError

    async def prepare_group_rollout(self, request):
        idx = self._next
        self._next += 1
        script = self._scripts[idx % len(self._scripts)]
        counter = itertools.count()

        async def run_episode():
            await asyncio.sleep(0)
            return next(counter)

        async def build_rollout(i):
            return Rollout(trajectory=[f"p{idx}s{i}"], reward=script(i), env_id=self.env_id,
                           problem_id=f"p{idx}", policy_epoch=[[(0, 0)]],
                           kv_cache_epoch=[[(0, 0)]], num_evictions=[0])

        return GroupRolloutParams(run_episode=run_episode, build_rollout=build_rollout)


def _request(num_groups, cfg, **kw):
    return GroupedRolloutRequest(num_groups=num_groups, rollouts_per_group=K,
                                 inference_interface=MagicMock(spec=ReturnsRaw), adaptive=cfg, **kw)


def _collect(agent, request):
    async def run():
        return [g async for g in agent.get_grouped_rollouts(request)]

    return asyncio.run(run())


def _ids(group):
    return [r.trajectory[0] for r in group.rollouts]


class TestAdaptiveSampling:
    def test_dynamic_sampling_replaces_uninformative_groups(self):
        agent = ScriptedAgent([easy, hard, mixed])
        groups = _collect(agent, _request(3, AdaptiveSamplingConfig(filter_same_reward=True,
                                                                    max_draws_per_group=8)))
        assert len(groups) == 3
        for g in groups:
            assert len(g) == K and g.ngu_outcome == "accept"
            assert np.std([r.reward for r in g.rollouts]) > 0
        st = agent.adaptive_stats
        assert st["accepted"] == 3 and st["easy"] >= 1 and st["given_up"] >= 1
        assert st["prompts_drawn"] == st["accepted"] + st["easy"] + st["given_up"]

    def test_filter_flag_alone_routes_to_dynamic_sampling(self):
        agent = ScriptedAgent([easy, mixed])
        request = GroupedRolloutRequest(num_groups=2, rollouts_per_group=K,
                                        inference_interface=MagicMock(spec=ReturnsRaw),
                                        filter_groups_with_same_reward=True)
        groups = _collect(agent, request)
        assert len(groups) == 2 and all(g.ngu_outcome == "accept" for g in groups)

    def test_ngu_resamples_hard_prompt_until_solved(self):
        agent = ScriptedAgent([solved_at(9)])  # first success in round 3 (samples 8..11)
        cfg = AdaptiveSamplingConfig(ngu_p=0.999999, ngu_max_samples=64)
        (group,) = _collect(agent, _request(1, cfg))
        assert group.ngu_outcome == "accept" and group.ngu_rounds == 3 and len(group) == 3 * K
        assert _ids(group) == [f"p0s{i}" for i in range(12)]
        assert [r.reward for r in group.rollouts].count(1.0) == 1
        assert group.ngu_baseline_count == 0 and group.ngu_num_stale == 0
        assert agent.adaptive_stats["accept_rounds"] == [3]

    def test_ngu_cap_and_give_up(self):
        agent = ScriptedAgent([hard, hard, hard, mixed])
        cfg = AdaptiveSamplingConfig(ngu_p=0.999999, ngu_max_samples=12, max_draws_per_group=4)
        (group,) = _collect(agent, _request(1, cfg))
        st = agent.adaptive_stats
        assert st["given_up"] == 3 and st["accepted"] == 1
        assert st["samples_per_prompt"] == [12, 12, 12, 4]  # capped at 12 samples per prompt
        assert _ids(group)[0] == "p3s0"

    def test_ngu_without_resampling_is_dapo(self):
        agent = ScriptedAgent([solved_at(5), mixed])
        cfg = AdaptiveSamplingConfig(filter_same_reward=True)
        (group,) = _collect(agent, _request(1, cfg))
        assert agent.adaptive_stats["given_up"] == 1 and _ids(group)[0] == "p1s0"

    def test_give_up_coin_is_seeded_and_geometric(self):
        p = 0.75

        def run(seed):
            agent = ScriptedAgent([hard])
            cfg = AdaptiveSamplingConfig(ngu_p=p, ngu_max_samples=10_000, max_draws_per_group=2,
                                         seed=seed)
            _collect(agent, _request(400, cfg))
            return agent.adaptive_stats["samples_per_prompt"]

        a, b, c = run(1), run(1), run(2)
        assert a == b and a != c
        # every prompt is hard: samples / K is geometric with mean 1 / (1 - p) = 4
        assert np.mean(a) / K == pytest.approx(1 / (1 - p), rel=0.1)

    def test_fallback_when_every_prompt_is_easy(self):
        agent = ScriptedAgent([easy])
        cfg = AdaptiveSamplingConfig(filter_same_reward=True, max_draws_per_group=3)
        (group,) = _collect(agent, _request(1, cfg))
        assert group.ngu_outcome == "fallback" and len(group) == K
        assert agent.adaptive_stats["easy"] == 2 and agent.adaptive_stats["fallback"] == 1

    def test_async_lite_carry_over_and_staleness(self):
        # prompt 0 is first solved at sample 9 (its third round); one round per collection
        agent = ScriptedAgent([solved_at(9), mixed, mixed, mixed])
        cfg = AdaptiveSamplingConfig(ngu_p=0.999999, ngu_max_samples=64,
                                     ngu_rounds_per_collection=1, ngu_staleness=1)
        c0 = _collect(agent, _request(1, cfg))
        assert agent.adaptive_stats["carried"] == 1 and len(agent._ngu_pending) == 1
        assert _ids(c0[0])[0] == "p1s0"  # the slot drew a fresh prompt meanwhile
        c1 = _collect(agent, _request(1, cfg))
        assert agent.adaptive_stats["prompts_resumed"] == 1 and agent.adaptive_stats["carried"] == 1
        assert _ids(c1[0])[0] == "p2s0"
        (g,) = _collect(agent, _request(1, cfg))
        # collection 2 resumes and solves prompt 0: its collection-0 round is older than
        # staleness 1 -> evicted (counted in the baseline), collection-1 round kept as stale
        assert g.ngu_outcome == "accept" and g.ngu_rounds == 3 and g.ngu_collections == 3
        assert _ids(g) == [f"p0s{i}" for i in range(4, 12)]
        assert g.ngu_baseline_count == K and g.ngu_baseline_sum == 0.0
        assert g.ngu_num_stale == K and g.ngu_num_evicted == K
        assert not agent._ngu_pending

    def test_carry_over_bounds_rounds_per_collection(self):
        # every prompt is hard and NGU never gives up: with one round per collection and two draws
        # a slot runs exactly two rounds, carries both prompts and emits the last round as fallback
        agent = ScriptedAgent([hard])
        cfg = AdaptiveSamplingConfig(ngu_p=0.999999, ngu_max_samples=1000,
                                     ngu_rounds_per_collection=1, max_draws_per_group=2)
        (group,) = _collect(agent, _request(1, cfg))
        st = agent.adaptive_stats
        assert st["rounds"] == 2 and st["carried"] == 2 and st["fallback"] == 1
        assert group.ngu_outcome == "fallback" and len(group) == K
        assert len(agent._ngu_pending) == 1 and st["pending_dropped"] == 1  # max_pending = 1
        (group,) = _collect(agent, _request(1, cfg))
        assert agent.adaptive_stats["prompts_resumed"] == 1 and agent.adaptive_stats["rounds"] == 2

    def test_infra_errors_are_dropped_not_zero_reward(self):
        # samples 0 and 1 of every round fail on infrastructure: they never enter the group
        agent = ScriptedAgent([mixed])
        orig = agent.prepare_group_rollout

        async def prepare(request):
            params = await orig(request)

            async def build(i):
                r = await params.build_rollout(i)
                if i % 4 < 2:
                    r.infra_error = "sandbox lost"
                return r

            return GroupRolloutParams(run_episode=params.run_episode, build_rollout=build)

        agent.prepare_group_rollout = prepare
        (g,) = _collect(agent, _request(1, AdaptiveSamplingConfig(filter_same_reward=True)))
        assert len(g) == 2 and _ids(g) == ["p0s2", "p0s3"]
        assert agent.adaptive_stats["infra_errors"] == 2 and g.ngu_samples == 2

    def test_drop_infra_error_rollouts(self):
        from megatron.rl import rl_utils

        bad = _token_rollout(0.0, 4, 4)
        bad.infra_error = "lost"
        groups = [RolloutGroup(rollouts=[_token_rollout(1.0, 4, 4), bad]), [bad]]
        out, n = rl_utils.drop_infra_error_rollouts(groups)
        assert n == 2 and len(out) == 1 and len(out[0]) == 1
        with pytest.raises(RuntimeError):
            rl_utils.drop_infra_error_rollouts([[bad]])

    def test_weighted_multi_task_forwards_adaptive(self):
        wmt = WeightedMultiTask([
            AgentConfig(agent_type=ScriptedAgent, agent_args={"scripts": [easy, mixed], "env_id": "a"},
                        weight=1.0),
            AgentConfig(agent_type=ScriptedAgent, agent_args={"scripts": [hard, mixed], "env_id": "b"},
                        weight=1.0),
        ])
        a, b = wmt.agents
        groups = _collect(wmt, _request(4, AdaptiveSamplingConfig(filter_same_reward=True)))
        assert len(groups) == 4
        assert {g.rollouts[0].env_id for g in groups} == {"a", "b"}
        assert a.adaptive_stats["easy"] >= 1 and b.adaptive_stats["given_up"] >= 1

    def test_streaming_rejected(self):
        agent = ScriptedAgent([mixed])
        with pytest.raises(AssertionError, match="synchronous"):
            _collect(agent, _request(1, AdaptiveSamplingConfig(ngu_p=0.5), streaming=True))


# ============================================================================ rl_utils wiring
class _Tok:
    eod = 2
    pad = 0
    bos = None

    def detokenize(self, ids):
        return " ".join(map(str, ids))


def _token_rollout(reward, prompt_len, gen_len, finished=True, env_id="math", seq_len=64):
    gen = [5] * (gen_len - 1) + [2 if finished else 5]
    return TokenRollout(trajectory=[[1] * prompt_len + gen], reward=reward,
                        generation_mask=[[False] * prompt_len + [True] * gen_len],
                        logprobs=[[-0.1] * gen_len], env_id=env_id,
                        policy_epoch=[[(0, 0)]], kv_cache_epoch=[[(0, 0)]], num_evictions=[0])


class TestRLUtilsWiring:
    def test_compute_group_stats_ngu_anchor_and_shaping(self):
        from megatron.rl import rl_utils

        seq_len = 64
        g1 = RolloutGroup(rollouts=[_token_rollout(1.0, 8, 10), _token_rollout(0.0, 8, 20),
                                    _token_rollout(0.0, 8, 56, finished=False)],
                          ngu_baseline_sum=0.0, ngu_baseline_count=3, ngu_outcome="accept",
                          ngu_rounds=2, ngu_samples=6)
        g2 = [_token_rollout(1.0, 8, 4, env_id="code"), _token_rollout(0.0, 8, 6, env_id="code")]
        algo = rl_utils.GroupAlgoConfig(
            advantage_mode="ngu_anchor", std_norm=False,
            shaping=LengthShapingConfig(overlong_buffer=16, overlong_filter=True),
            shaping_by_env={"code": LengthShapingConfig()},
        )
        stats = rl_utils.compute_group_stats([g1, g2], _Tok(), seq_len, algo=algo)
        assert stats.response_lens == [[10, 20, 56], [4, 6]]
        assert stats.truncated == [[False, False, True], [False, False]]
        assert stats.overlong[0] == [0.0, 0.0, -1.0]  # 56 tokens = the whole budget 64 - 8
        assert stats.overlong[1] == [0.0, 0.0]  # env override: no shaping for "code"
        shaped = [1.0, 0.0, -1.0]
        r_bar = sum(shaped) / 6
        assert stats.advantages[0] == pytest.approx(1.0 - r_bar)
        assert stats.advantages[2] == 0.0  # overlong filter
        assert stats.advantages[3:] == pytest.approx([0.5, -0.5])
        m = rl_utils.group_algo_metrics(stats)
        assert m["max_group_size"] == 3 and m["truncated_fraction"] == pytest.approx(0.2)
        assert m["ngu_mean_accept_rounds"] == 2.0

    def test_multi_turn_groups_skip_length_terms(self):
        from megatron.rl import rl_utils

        two_turn = _token_rollout(0.0, 8, 30, finished=True)
        two_turn.trajectory.append(list(two_turn.trajectory[0]))
        two_turn.generation_mask.append(list(two_turn.generation_mask[0]))
        two_turn.logprobs.append(list(two_turn.logprobs[0]))
        group = [two_turn, _token_rollout(1.0, 8, 50)]
        cfg = LengthShapingConfig(overlong_buffer=16, overlong_max_tokens=40)
        stats = rl_utils.compute_group_stats(
            [group], _Tok(), 64, algo=rl_utils.GroupAlgoConfig(shaping=cfg, std_norm=False))
        assert stats.overlong == [[0.0, 0.0]] and stats.response_lens == [[60, 50]]
        stats = rl_utils.compute_group_stats([group], _Tok(), 64, algo=rl_utils.GroupAlgoConfig(
            shaping=cfg.merged({"multi_turn": True}), std_norm=False))
        assert stats.overlong == [[-1.0, -1.0]]

    def test_env_config_reward_shaping(self, tmp_path):
        from megatron.rl import rl_utils

        env = tmp_path / "envs.yaml"
        env.write_text(
            "- agent_type: X\n  agent_args: {env_id: math}\n  weight: 1.0\n"
            "  reward_shaping: {overlong_buffer: 128, length_penalty_coef: 0.05}\n"
            "- agent_type: Y\n  agent_args: {env_id: code}\n  weight: 1.0\n")
        args = SimpleNamespace(langrl_env_config=str(env), rl_overlong_buffer=0,
                               grpo_advantage_mode="ngu_anchor", grpo_adv_std_norm=False)
        algo = rl_utils.get_group_algo_config(args)
        assert algo.advantage_mode == "ngu_anchor" and not algo.std_norm
        assert algo.shaping_for("math").overlong_buffer == 128
        assert algo.shaping_for("math").length_penalty_coef == 0.05
        assert algo.shaping_for("code").overlong_buffer == 0

    def test_adaptive_config_from_args(self):
        from megatron.rl import rl_utils

        assert rl_utils.get_adaptive_sampling_config(SimpleNamespace()) is None
        cfg = rl_utils.get_adaptive_sampling_config(SimpleNamespace(
            grpo_ngu_p=0.5, grpo_ngu_max_samples=32, grpo_ngu_staleness=2, seed=7))
        assert cfg.ngu_p == 0.5 and cfg.ngu_max_samples == 32 and cfg.ngu_staleness == 2
        assert cfg.seed == 7

    def test_rollout_agent_persists_across_collections(self, monkeypatch):
        from megatron.rl import rl_utils

        made, requests = [], []

        class Agent:
            def get_grouped_rollouts(self, request):
                requests.append(request)
                return object()

        def get_agent(_args, parallel_generation_tasks=None):
            made.append(1)
            return Agent()

        monkeypatch.setattr(rl_utils, "_ROLLOUT_GENERATOR", None)
        monkeypatch.setattr(rl_utils, "_ROLLOUT_AGENT", None)
        monkeypatch.setattr(rl_utils, "get_agent", get_agent)
        args = SimpleNamespace(
            rl_partial_rollouts=False, rl_submission_granularity="B",
            rl_consumption_granularity="B", rl_generation_lag=0, grpo_prompts_per_step=2,
            grpo_group_size=4, rl_default_temperature=1.0, inference_max_seq_length=16,
            rl_default_top_p=1.0, rl_default_top_k=0, grpo_filter_groups_with_same_reward=False,
            grpo_ngu_p=0.5)
        for _ in range(3):
            rl_utils.get_rollout_generator(args, ReturnsRaw(), 2, 4)
        assert len(made) == 1 and len(requests) == 3
        assert requests[-1].adaptive is not None and requests[-1].adaptive.ngu_p == 0.5


# ============================================================================ routing replay
class TestRoutingReplayData:
    def _vllm_hook(self):
        import importlib.util
        from pathlib import Path

        path = (Path(__file__).resolve().parents[5] / "submodules/vllm/vllm/model_executor/layers"
                / "oellm_routing_replay.py")
        if not path.exists():
            pytest.skip("vLLM submodule not checked out")
        spec = importlib.util.spec_from_file_location("oellm_routing_replay", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_vllm_margin_and_threshold_capture(self):
        mod = self._vllm_hook()
        scores = torch.tensor([[0.9, 0.8, 0.79, 0.1], [0.9, 0.5, 0.1, 0.0]])
        m = mod.selection_margin(scores, 2)
        torch.testing.assert_close(m, torch.tensor([0.01, 0.4]))
        captured = []
        moe = SimpleNamespace(_replay_margin=m)
        cap = mod._MarginCapture(captured.append, moe)
        mod.TAU = 0.05
        cap(torch.tensor([[0, 1], [0, 1]], dtype=torch.int32))
        assert captured[0].tolist() == [[0, 1], [mod.SENTINEL, mod.SENTINEL]]

    def test_sparse_rows_drop_sentinel_and_non_moe_layers(self):
        mod = self._vllm_hook()
        dense = np.zeros((3, 4, 2), dtype=np.uint8)  # layers 0, 2 are not MoE (zeros)
        dense[:, 1] = [[3, 5], [255, 255], [1, 2]]  # token 1: sentinel
        dense[:, 3] = [[7, 0], [6, 4], [255, 255]]
        rows = mod.sparse_rows(dense)
        assert rows.tolist() == [[0, 1, 3, 5], [0, 3, 7, 0], [1, 3, 6, 4], [2, 1, 1, 2]]

    def test_vllm_remote_decode(self):
        import base64
        import io

        from megatron.rl.inference.vllm_remote import decode_routed_experts

        def b64(a):
            buf = io.BytesIO()
            np.save(buf, a, allow_pickle=False)
            return base64.b64encode(buf.getvalue()).decode()

        dense = np.zeros((2, 2, 2), dtype=np.uint16)
        dense[:, 1] = [[4, 9], [65535, 65535]]
        assert decode_routed_experts(b64(dense)).tolist() == [[0, 1, 4, 9]]
        sparse = np.array([[5, 1, 2, 3]], dtype=np.int32)
        assert decode_routed_experts(b64(sparse)).tolist() == [[5, 1, 2, 3]]
        assert decode_routed_experts(None) is None

    def test_build_replay_targets_packed_positions(self):
        from megatron.rl import rl_utils

        rows_a = np.array([[0, 1, 3, 4], [2, 1, 5, 6], [1, 3, 0, 2], [9, 1, 1, 1]], np.int32)
        rows_b = np.array([[1, 1, 7, 8]], np.int32)
        t = rl_utils.build_replay_targets([(0, 4, rows_a), (4, 3, rows_b), (7, 2, None)], 10)
        assert sorted(t) == [2, 4]  # engine layers 1, 3 -> Megatron layer numbers 2, 4
        assert t[2][:, 0].tolist() == [3, -1, 5, -1, -1, 7, -1, -1, -1, -1]  # pos 9 >= len 4 dropped
        assert t[2][5].tolist() == [7, 8] and t[4][1].tolist() == [0, 2]
        assert rl_utils.build_replay_targets([(0, 4, None)], 4) is None

    def test_rollout_turn_rows(self):
        from megatron.rl import rl_utils

        r = _token_rollout(1.0, 4, 4)
        r.routed_experts = [np.array([[0, 1, 2, 3]], np.int32)]
        rows = rl_utils.replay_rows_per_turn([(r, 0), (_token_rollout(0.0, 4, 4), 0), (None, -1)])
        assert rows[0].tolist() == [[0, 1, 2, 3]] and rows[1] is None and rows[2] is None


# ============================================================================ segmented generation
class _ToyTok:
    """ids: 2 <eos>, 20 <|im_end|>, 30 </think>; any other id i decodes to ' w{i}'."""

    eos_token = "<eos>"
    eos_token_id = 2
    bos_token_id = 1
    special = {2: "<eos>", 20: "<|im_end|>", 30: "</think>"}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.special.get(i, f" w{i}") for i in ids)

    def encode(self, text, add_special_tokens=False):
        return text.replace("</think>", " x").split()


def _remote(script, **kw):
    """VLLMRemote whose server returns, per request, the next list of token ids of `script`
    (finish 'stop' if it ends in 20, else 'length')."""
    from megatron.rl.inference.vllm_remote import VLLMRemote

    r = VLLMRemote(endpoints=["http://x"], tokenizer_path="none", model_name="m", max_total_tokens=None, **kw)
    r._tokenizer = _ToyTok()
    r._stop_ids = [2, 20]
    r._inflight = [0]
    r._client = object()
    bodies = []

    async def complete(body, key=None):
        bodies.append(body)
        ids = script.pop(0)[: body["max_tokens"]]
        return {"choices": [{"token_ids": ids, "logprobs": {"token_logprobs": [-0.5] * len(ids)},
                             "finish_reason": "stop" if ids and ids[-1] == 20 else "length"}]}

    r._complete = complete
    object.__setattr__(r, "render", lambda request: [1, 5, 6])
    return r, bodies


def _req(max_tokens=12, resume=None):
    from megatron.rl.inference.inference_interface import InferenceRequest, LLMChatMessage
    from megatron.rl.__init__ import GenericGenerationArgs

    req = InferenceRequest(prompt=[LLMChatMessage(role="user", content="q")],
                           generation_args=GenericGenerationArgs(max_tokens=max_tokens),
                           resume_from=resume)
    return req


class TestSegmentedGeneration:
    def test_segments_concatenate_and_stop(self):
        r, bodies = _remote([[7, 8, 9], [10, 20]], segment_tokens=3)
        out = asyncio.run(r.base_generate(_req()))
        assert out.token_ids == [1, 5, 6, 7, 8, 9, 10, 20, 2]  # eod appended after the stop
        assert out.finish_reason == "stop" and len(out.logprobs) == 5
        assert bodies[1]["prompt"] == [1, 5, 6, 7, 8, 9] and bodies[1]["max_tokens"] == 3

    def test_marker_gated_abort(self):
        r, _ = _remote([[7, 8, 9], [10, 11, 12], [13]], segment_tokens=3, abort_after_tokens=5)
        out = asyncio.run(r.base_generate(_req()))
        assert out.finish_reason == "abort" and len(out.token_ids) == 3 + 6  # stopped after segment 2
        r, _ = _remote([[7, 30, 9], [10, 11, 12], [13, 20]], segment_tokens=3, abort_after_tokens=5)
        assert asyncio.run(r.base_generate(_req())).finish_reason == "stop"  # marker seen: no abort

    def test_deadline_cut_and_resume_records_policy_epochs(self):
        r, bodies = _remote([[7, 8], [9, 10], [11, 20]], segment_tokens=2)
        r.cut_now()
        cut = asyncio.run(r.base_generate(_req()))
        assert cut.finish_reason == "deadline" and cut.token_ids == [1, 5, 6, 7, 8]
        r.reset_cut()
        r.set_generation_epoch(3)  # new weights before the continuation
        out = asyncio.run(r.base_generate(_req(resume=cut)))
        assert out.token_ids == [1, 5, 6, 7, 8, 9, 10, 11, 20, 2] and out.finish_reason == "stop"
        assert out.policy_epoch == [(0, 0), (2, 3)] and len(out.logprobs) == 6
        assert bodies[1]["prompt"] == [1, 5, 6, 7, 8]

    def test_ignore_deadline_request_is_not_cut(self):
        r, _ = _remote([[7, 8], [9, 10], [11, 20]], segment_tokens=2)
        r.cut_now()
        assert r.deadline_passed()
        req = _req()
        req.ignore_deadline = True
        out = asyncio.run(r.base_generate(req))
        assert out.finish_reason == "stop" and out.token_ids == [1, 5, 6, 7, 8, 9, 10, 11, 20, 2]

    def test_merge_routed_segments(self):
        from megatron.rl.inference.vllm_remote import merge_routed_segments

        seg0 = np.array([[0, 1, 1, 2], [3, 1, 3, 4], [4, 1, 5, 6]], np.int32)  # prompt 0..2 + gen 3, 4
        seg1 = np.array([[3, 1, 9, 9], [5, 1, 7, 8]], np.int32)  # recomputed 3 (dropped) + new 5
        merged = merge_routed_segments([(0, seg0), (5, seg1)])
        assert merged[:, 0].tolist() == [0, 3, 4, 5] and merged[1].tolist() == [3, 1, 3, 4]
        resumed = merge_routed_segments([seg0, (5, seg1)])
        assert resumed[:, 0].tolist() == [0, 3, 4, 5]


class _DeadlineAgent(RolloutGenerator, GroupedRolloutGenerator):
    """Every sample of prompt 0 is cut by the deadline on its first attempt and finishes when resumed;
    rewards alternate 0/1 per sample; other prompts finish with mixed rewards."""

    env_id: str = "dl"
    supports_resume: bool = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self._next = 0

    async def get_rollout_response(self, request, inference_request):  # pragma: no cover
        raise NotImplementedError

    async def get_reward_rollouts(self, request):  # pragma: no cover
        raise NotImplementedError

    async def prepare_group_rollout(self, request):
        idx = self._next
        self._next += 1
        counter = itertools.count()

        async def run_episode(resume=None):
            await asyncio.sleep(0)
            i = next(counter) if resume is None else resume.i
            finish = "deadline" if (idx == 0 and resume is None) else "stop"
            return SimpleNamespace(responses=[SimpleNamespace(finish_reason=finish, i=i)])

        async def build_rollout(ep):
            i = ep.responses[-1].i
            return Rollout(trajectory=[f"p{idx}s{i}"], reward=float(i % 2), env_id="dl",
                           policy_epoch=[[(0, 0)]], kv_cache_epoch=[[(0, 0)]], num_evictions=[0])

        return GroupRolloutParams(run_episode=run_episode, build_rollout=build_rollout)


class TestDeadline:
    def test_cut_samples_carried_and_resumed(self):
        agent = _DeadlineAgent()
        cfg = AdaptiveSamplingConfig(deadline_frac=1.0, deadline_carry=True)
        (g0,) = _collect(agent, _request(1, cfg))
        assert g0.ngu_outcome == "deadline" and len(g0) == 0
        assert agent.adaptive_stats["deadline_cut"] == K and len(agent._ngu_pending) == 1
        (g1,) = _collect(agent, _request(1, cfg))
        assert agent.adaptive_stats["deadline_resumed"] == K
        assert g1.ngu_outcome == "accept" and _ids(g1) == [f"p0s{i}" for i in range(K)]

    def test_cut_samples_masked_without_carry(self):
        agent = _DeadlineAgent()
        (g,) = _collect(agent, _request(1, AdaptiveSamplingConfig(deadline_frac=1.0)))
        assert len(g) == 0 and agent.adaptive_stats["deadline_cut"] == K and not agent._ngu_pending


class _MultiTurnDeadlineAgent(RolloutGenerator, GroupedRolloutGenerator):
    """Episodes carry a ``resume_state`` (multi-turn) and are cut ``cuts`` times before they finish;
    resumes arrive as ``resume_episode``. Released episodes are recorded."""

    env_id: str = "mt"
    supports_resume: bool = False  # not the single-turn default episode ...
    supports_deadline_resume: bool = True  # ... but resumable across the deadline
    deadline_max_staleness: int | None = None

    def __init__(self, cuts=1, staleness=None, **kw):
        super().__init__(**kw)
        self._next, self.cuts, self.released = 0, cuts, []
        self.deadline_max_staleness = staleness

    async def get_rollout_response(self, request, inference_request):  # pragma: no cover
        raise NotImplementedError

    async def get_reward_rollouts(self, request):  # pragma: no cover
        raise NotImplementedError

    async def release_cut_episode(self, episode):
        self.released.append(episode.resume_state)

    async def prepare_group_rollout(self, request):
        idx = self._next
        self._next += 1
        counter = itertools.count()

        async def run_episode(resume_episode=None, resume=None):
            assert resume is None, "multi-turn episodes resume as a whole"
            await asyncio.sleep(0)
            if resume_episode is None:
                state = {"i": next(counter), "cuts": 0}
            else:
                state = dict(resume_episode.resume_state)
            if state["cuts"] < self.cuts:
                state["cuts"] += 1
                return SimpleNamespace(responses=[SimpleNamespace(finish_reason="stop")],
                                       deadline_cut=True, resume_state=state)
            return SimpleNamespace(responses=[SimpleNamespace(finish_reason="stop", i=state["i"])])

        async def build_rollout(ep):
            i = ep.responses[-1].i
            return Rollout(trajectory=[f"p{idx}s{i}"], reward=float(i % 2), env_id="mt",
                           policy_epoch=[[(0, 0)]], kv_cache_epoch=[[(0, 0)]], num_evictions=[0])

        return GroupRolloutParams(run_episode=run_episode, build_rollout=build_rollout)


class TestMultiTurnDeadline:
    CFG = AdaptiveSamplingConfig(deadline_frac=1.0, deadline_carry=True)

    def test_turn_boundary_cut_resumes_whole_episode(self):
        agent = _MultiTurnDeadlineAgent(cuts=1)
        (g0,) = _collect(agent, _request(1, self.CFG))
        assert g0.ngu_outcome == "deadline" and len(g0) == 0 and len(agent._ngu_pending) == 1
        assert agent.adaptive_stats["groups_emitted"] == 0
        (g1,) = _collect(agent, _request(1, self.CFG))
        assert agent.adaptive_stats["deadline_resumed"] == K
        assert g1.ngu_outcome == "accept" and _ids(g1) == [f"p0s{i}" for i in range(K)]
        assert agent.adaptive_stats["groups_emitted"] == 1 and not agent.released

    def test_cut_again_recarried_within_agent_staleness(self):
        agent = _MultiTurnDeadlineAgent(cuts=2, staleness=2)
        for _ in range(2):
            (g,) = _collect(agent, _request(1, self.CFG))
            assert len(g) == 0 and len(agent._ngu_pending) == 1
        (g,) = _collect(agent, _request(1, self.CFG))
        assert g.ngu_outcome == "accept" and len(g) == K and not agent.released

    def test_cut_again_beyond_staleness_masked_and_released(self):
        agent = _MultiTurnDeadlineAgent(cuts=2)  # the config's staleness 1
        _collect(agent, _request(1, self.CFG))
        (g,) = _collect(agent, _request(1, self.CFG))
        # resumed, cut again, too stale to carry: masked, the agent frees the kept state
        assert len(g) == 0 and len(agent.released) == K
        # the slot then draws a fresh prompt, which is cut and carried in turn
        assert agent.adaptive_stats["deadline_cut"] == 2 * K and len(agent._ngu_pending) == 1

    def test_masked_without_carry_released(self):
        agent = _MultiTurnDeadlineAgent(cuts=1)
        (g,) = _collect(agent, _request(1, AdaptiveSamplingConfig(deadline_frac=1.0)))
        assert len(g) == 0 and not agent._ngu_pending and len(agent.released) == K


class TestMixGuard:
    def test_target_and_shares(self):
        from megatron.rl.mix_guard import group_mix_metrics, target_mix

        wmt = SimpleNamespace(agents=[SimpleNamespace(env_id="math"), SimpleNamespace(env_id="tool"),
                                      SimpleNamespace(env_id="tool")], weights=[0.5, 0.25, 0.25])
        assert target_mix(wmt) == {"math": 0.5, "tool": 0.5}
        assert target_mix(SimpleNamespace(env_id="math")) == {"math": 1.0}
        m = group_mix_metrics({"math": {"groups_emitted": 3}, "tool": {"groups_emitted": 1}},
                              {"math": 0.5, "tool": 0.5})
        assert m["math_group_share"] == 0.75 and m["tool_group_share_target"] == 0.5

    def test_warns_only_on_deadline_skew(self, caplog):
        from megatron.rl.mix_guard import MixGuard

        target = {"math": 0.5, "tool": 0.5}
        guard = MixGuard(tol=0.10, window=2, min_groups=8)
        skew = {"math": {"groups_emitted": 8, "deadline_cut": 0}, "tool": {"groups_emitted": 0}}
        assert guard.update(skew, target)["group_mix_guard_warn"] == 0  # no deadline: no warning
        skew["tool"]["deadline_cut"] = 6
        with caplog.at_level("WARNING"):
            m = guard.update(skew, target)
        assert m["group_mix_guard_warn"] == 1 and m["group_mix_max_dev"] == 0.5
        assert "mix guard" in caplog.text and guard.warnings == 1
        fair = {"math": {"groups_emitted": 4, "deadline_cut": 2}, "tool": {"groups_emitted": 4}}
        guard.update(fair, target)
        m = guard.update(fair, target)  # the skewed collections left the window
        assert m["group_mix_guard_warn"] == 0 and m["tool_group_share_window"] == 0.5

    def test_rl_utils_metrics_include_admitted_groups(self):
        from megatron.rl.agent.adaptive_sampling import new_adaptive_stats
        from megatron.rl.rl_utils import adaptive_sampling_metrics

        st = new_adaptive_stats()
        st["groups_emitted"] = 3
        assert adaptive_sampling_metrics({"math": st})["groups_admitted"] == 3


# ============================================================================ RLTL;DR
from megatron.rl.agent.adaptive_sampling import parse_insight  # noqa: E402
from megatron.rl.advantages import positive_ratio_filter  # noqa: E402


def test_parse_insight():
    j = '{"summary": "s", "feedback": "f", "wrong_step_id": "2", "corrected_step": "", "hint": "Check the  sign."}'
    assert parse_insight("<think>{\"hint\": \"no\"}</think>\n" + j) == "Check the sign."
    assert parse_insight('blah "hint": "Use integers." trailing') == "Use integers."
    assert parse_insight("no json") is None


def test_positive_ratio_filter():
    advs = [np.array([1.0, -0.5, -0.5, -0.5]), np.array([0.0, -1.0, -1.0, 2.0])]
    out = positive_ratio_filter(advs, 0.5, seed=0)
    flat = np.concatenate(out)
    assert (flat > 0).sum() == 2 and (flat < 0).sum() == 2  # 5 negatives -> 2 kept
    assert positive_ratio_filter(advs, 0.0)[0] is advs[0]


class _HintIface(ReturnsRaw):
    """Fake interface: the insight call returns a JSON hint naming the attempt; SFT sample builder."""

    insight_calls: int = 0

    async def agenerate(self, request):
        self.insight_calls += 1
        assert request.max_new_tokens == 64 and "Attempt FAILED: wrong answer" in request.prompt[0].content
        return SimpleNamespace(response=SimpleNamespace(
            content='<think>x</think>{"hint": "insight %d"}' % self.insight_calls))

    def insight_sft_sample(self, task_messages, insights):
        ids = [1, 7, 7] + [9] * len(insights) + [2]
        return ids, [False, False, False] + [True] * len(insights) + [False]


class _TldrAgent(RolloutGenerator, GroupedRolloutGenerator):
    """Attempts fail until 2 hints are in context, then succeed."""

    env_id: str = "tldr"
    supports_resume: bool = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self.seen_hints = []

    async def get_rollout_response(self, request, inference_request):  # pragma: no cover
        raise NotImplementedError

    async def get_reward_rollouts(self, request):  # pragma: no cover
        raise NotImplementedError

    async def prepare_group_rollout(self, request):
        async def run_episode(hints=None):
            self.seen_hints.append(list(hints or []))
            ok = len(hints or []) >= 2
            return SimpleNamespace(responses=[SimpleNamespace(
                response=SimpleNamespace(content="attempt"), finish_reason="stop")],
                conversation=[SimpleNamespace(role="user", content="task"), "reply"], ok=ok)

        async def build_rollout(ep):
            r = _token_rollout(1.0 if ep.ok else 0.0, 3, 2, env_id="tldr")
            r.verifier_info = {"feedback": "wrong answer"}
            return r

        return GroupRolloutParams(run_episode=run_episode, build_rollout=build_rollout)


class TestRLTLDR:
    def test_sequential_attempts_insights_and_sft_sample(self):
        agent, iface = _TldrAgent(), _HintIface()
        request = GroupedRolloutRequest(
            num_groups=1, rollouts_per_group=K, inference_interface=iface,
            adaptive=AdaptiveSamplingConfig(tldr=True, tldr_insight_tokens=64, tldr_sft_weight=0.5))
        (g,) = asyncio.run(_drain(agent, request))
        # attempts 1, 2 fail (insights 1, 2), attempt 3 sees both and solves; success rate 1/3
        # <= 0.5 -> attempt 4 still sees them
        assert agent.seen_hints == [[], ["insight 1"], ["insight 1", "insight 2"],
                                    ["insight 1", "insight 2"]]
        attempts = [r for r in g.rollouts if not getattr(r, "sft_weight", 0)]
        sft = [r for r in g.rollouts if getattr(r, "sft_weight", 0)]
        assert [r.reward for r in attempts] == [0.0, 0.0, 1.0, 1.0] and len(sft) == 1
        assert sft[0].sft_weight == 0.5 and sum(sft[0].generation_mask[0]) == 2
        assert sft[0].tldr_insights == ["insight 1", "insight 2"]
        assert agent.adaptive_stats["tldr_insights"] == 2 and agent.adaptive_stats["tldr_conditioned"] == 3

    def test_sft_rollouts_split_and_token_weights(self):
        from megatron.rl import rl_utils

        sft = _token_rollout(0.0, 3, 2)
        sft.sft_weight = 0.5
        groups = [RolloutGroup(rollouts=[_token_rollout(1.0, 3, 2), _token_rollout(0.0, 3, 2), sft])]
        out, sfts = rl_utils.split_sft_rollouts(groups)
        assert len(out[0]) == 2 and sfts == [sft]
        rl_utils.get_rl_runtime_state().sft_weights = [0.0, 0.5]
        ctx = SimpleNamespace(packing_info=SimpleNamespace(
            seq_starts=[[0, 5]], bin_seq_indices=[[0, 1]], seq_lengths=[5, 4]))
        mask = torch.ones(1, 9)
        w = rl_utils.sft_token_weights(0, ctx, mask)
        assert w[0].tolist() == [0, 0, 0, 0, 0, 0.5, 0.5, 0.5, 0]
        rl_utils.get_rl_runtime_state().sft_weights = None


async def _drain(agent, request):
    return [g async for g in agent.get_grouped_rollouts(request)]
