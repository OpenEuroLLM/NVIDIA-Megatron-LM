# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""RL routing replay (megatron/core/transformer/moe/rl_routing_replay.py): the router uses the forced
expert ids where given (all rows or a threshold subset), its own top-k elsewhere, its own scores as weights;
flip statistics. One GPU:

    python -m torch.distributed.run --nproc-per-node 1 -m pytest -q tests/unit_tests/transformer/moe/test_rl_routing_replay.py
"""

from typing import cast

import pytest
import torch

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.transformer.moe import rl_routing_replay
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.router import Router
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.initialize import _set_random_seed
from tests.unit_tests.test_utilities import Utils

E, K = 16, 3
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


@pytest.fixture
def mp():
    Utils.initialize_model_parallel(1, 1)
    _set_random_seed(seed_=123, data_parallel_random_init=False)
    yield
    rl_routing_replay.clear()
    rl_routing_replay.pop_stats()
    Utils.destroy_model_parallel()


def _router():
    config = TransformerConfig(num_layers=2, hidden_size=32, num_attention_heads=4, num_moe_experts=E,
                               use_cpu_initialization=True, moe_router_score_function="sigmoid", moe_router_topk=K,
                               moe_aux_loss_coeff=0, bf16=True, params_dtype=torch.bfloat16, add_bias_linear=False,
                               moe_router_load_balancing_type="none", moe_router_enable_expert_bias=True)
    sub = get_submodules(get_gpt_layer_local_submodules(num_experts=E, moe_grouped_gemm=False).mlp)
    torch.manual_seed(0)
    r = cast(Router, MoELayer(config, sub).router).cuda()
    r.set_layer_number(1)
    with torch.no_grad():
        r.expert_bias.copy_(torch.linspace(-0.05, 0.05, E))
    return r


def test_forced_rows_replace_own_choice_and_keep_own_weights(mp):
    seq = 64
    x = torch.randn(seq, 1, 32, generator=torch.Generator().manual_seed(1)).cuda().bfloat16()
    r = _router()
    with torch.no_grad():
        p0, m0 = r(x)
    own = m0.float().topk(K, dim=-1).indices.sort(-1).values
    # force rows 0..9 to experts {13, 14, 15} (not what the router picks), leave the rest
    forced = torch.full((seq, K), -1, dtype=torch.long)
    forced[:10] = torch.tensor([13, 14, 15])
    rl_routing_replay.set_targets({1: forced}, tau=0.0)
    p1, m1 = r(x)
    sel = m1.float().topk(K, dim=-1).indices.sort(-1).values
    assert torch.equal(sel[:10].cpu(), torch.tensor([[13, 14, 15]] * 10))
    assert torch.equal(sel[10:], own[10:])
    assert torch.equal(p1[10:], p0[10:])
    # weights at the forced experts: the router's sigmoid scores there, renormalized (x scaling 1)
    logits = r.gating(x).view(-1, E).float()
    s = torch.sigmoid(logits[:10, 13:16])
    torch.testing.assert_close(p1[:10, 13:16].float(), (s / s.sum(-1, keepdim=True)), atol=1e-2, rtol=1e-2)
    assert p1.requires_grad  # differentiable through the router's scores
    st = rl_routing_replay.pop_stats()
    flips_expected = sum(1 for i in range(10) if own[i].tolist() != [13, 14, 15])
    assert st["routed"] == seq and st["forced"] == 10 and st["flips"] == flips_expected
    # no target for this layer number -> plain routing
    rl_routing_replay.set_targets({5: forced})
    _, m2 = r(x)
    assert torch.equal(m2, m0)


def test_full_replay_of_own_choice_changes_nothing(mp):
    seq = 32
    x = torch.randn(seq, 2, 32, generator=torch.Generator().manual_seed(2)).cuda().bfloat16()
    r = _router()
    with torch.no_grad():
        p0, m0 = r(x)
        own = m0.float().topk(K, dim=-1).indices
        rl_routing_replay.set_targets({1: own.cpu()[: seq * 2 - 3]}, tau=1.0)  # short: tail unforced
        p1, m1 = r(x)
    assert torch.equal(m0, m1)
    torch.testing.assert_close(p0, p1)
    st = rl_routing_replay.pop_stats()
    assert st["flips"] == 0 and st["forced"] == seq * 2 - 3
