# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""A non-finite global grad norm skips the optimizer step (no NaN reaches the parameters / optimizer states)."""

import math

import pytest
import torch

from megatron.core.optimizer import ChainedOptimizer
from megatron.core.optimizer.optimizer_config import OptimizerConfig
from tests.unit_tests.test_utilities import Utils

@pytest.mark.parametrize("bad_norm", [float('nan'), float('inf')])
def test_chained_optimizer_skips_update_for_nonfinite_grad_norm(bad_norm):
    """A NaN / inf global grad norm skips the step, also without a skip threshold: clipping by a NaN
    norm is a no-op (nan < 1 is False), so the NaN gradients would otherwise reach the parameters."""
    from megatron.core import parallel_state

    class MockOptimizer:
        def __init__(self, param, config):
            self.config = config
            self.param = param
            self.param_groups = [{"params": [param]}]
            self.step_called = False
            self.is_stub_optimizer = False

        def prepare_grads(self):
            return False

        def get_grad_norm(self):
            return bad_norm

        def get_parameters(self):
            return [self.param]

        def get_grad_stats_parallel_group(self):
            return parallel_state.get_model_parallel_group()

        def has_grad_norm_group(self, grad_norm_group):
            return False

        def get_grads_for_grad_norm(self, grad_norm_group=None):
            return []

        def step_with_ready_grads(self):
            self.step_called = True
            return True

    Utils.initialize_model_parallel()
    try:
        config = OptimizerConfig(clip_grad=1.0)
        param = torch.nn.Parameter(torch.ones(2, 2, device='cuda'))
        param.grad = torch.full_like(param, float('nan'))
        optimizer = MockOptimizer(param, config)
        chained_optimizer = ChainedOptimizer([optimizer])

        update_successful, grad_norm, num_zeros_in_grad = chained_optimizer.step()

        assert update_successful is False
        assert not math.isfinite(grad_norm)
        assert optimizer.step_called is False
        torch.testing.assert_close(param, torch.ones_like(param))
    finally:
        Utils.destroy_model_parallel()


def test_fp32_optimizer_skips_update_for_nan_grads():
    """A real torch optimizer behind FP32Optimizer: a NaN gradient leaves the parameter and Adam's state
    untouched."""
    from megatron.core.optimizer.optimizer import FP32Optimizer

    Utils.initialize_model_parallel()
    try:
        param = torch.nn.Parameter(torch.ones(4, device='cuda'))
        adam = torch.optim.Adam([param], lr=0.1)
        opt = FP32Optimizer(adam, OptimizerConfig(clip_grad=1.0, lr=0.1), init_state_fn=None)
        param.grad = torch.tensor([1.0, float('nan'), 1.0, 1.0], device='cuda')
        update_successful, grad_norm, _ = opt.step()
        assert update_successful is False
        assert not math.isfinite(grad_norm)
        torch.testing.assert_close(param.detach(), torch.ones(4, device='cuda'))
        assert len(adam.state) == 0
        param.grad = torch.ones(4, device='cuda')
        update_successful, grad_norm, _ = opt.step()
        assert update_successful is True
        assert torch.isfinite(param).all() and not torch.equal(param.detach(), torch.ones(4, device='cuda'))
    finally:
        Utils.destroy_model_parallel()
