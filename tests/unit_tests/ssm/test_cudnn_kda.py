# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""cuDNN's sm90 KDA kernels behind fla's chunk_kda contract (megatron/core/ssm/cudnn_kda.py) against fla's own
Triton kernels: outputs and every input gradient, with and without Complex KDA's sign gauge, varlen and equal-length
batches; and the fallback outside the cuDNN path's scope. Needs an H100 (sm90) and submodules/cudnn-frontend."""

import pytest
import torch

from megatron.core.ssm import cudnn_kda

pytestmark = pytest.mark.skipif(not cudnn_kda.is_available(), reason="needs an sm90 GPU and cudnn-frontend")


def _inputs(B, T, H, signed, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    D = cudnn_kda.HEAD_DIM
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    q, k, v = (r(B, T, H, D).to(torch.bfloat16) for _ in range(3))
    # log|alpha| in [-5, 0): the production gate's range
    gate = (-5.0 * torch.sigmoid(r(B, T, H, D))).float()
    beta = r(B, T, H).to(torch.bfloat16)
    sign = None
    if signed:
        sign = torch.where(torch.rand(B, T, H, D, device="cuda", generator=g) < 0.25, -1, 1).to(torch.int8)
    return [x.requires_grad_(x.is_floating_point()) if x is not None else None for x in (q, k, v, gate, beta)], sign


def _run(fn, xs, sign, cu_seqlens, seed=1):
    q, k, v, gate, beta = xs
    o, _ = fn(q=q, k=k, v=v, g=gate, beta=beta, sign=sign, scale=None, initial_state=None,
              output_final_state=False, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
              use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, safe_gate=False, lower_bound=-5.0,
              state_v_first=True, cu_seqlens=cu_seqlens)
    w = torch.randn(o.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed))
    grads = torch.autograd.grad((o.float() * w).sum(), xs)
    return [o.detach()] + [gr.detach() for gr in grads]


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize("varlen", [False, True])
def test_matches_fla(signed, varlen):
    from fla.ops.kda import chunk_kda as fla_chunk_kda

    cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
    if varlen:
        cu = torch.tensor([0, 300, 301, 777, 1024], dtype=torch.long, device="cuda")
        xs, sign = _inputs(1, 1024, 4, signed)
    else:
        cu = None
        xs, sign = _inputs(2, 384, 4, signed)
    ref = _run(fla_chunk_kda, xs, sign, cu)
    got = _run(cudnn_kda.chunk_kda, xs, sign, cu)
    names = ("o", "dq", "dk", "dv", "dg", "dbeta")
    errs = {n: _rel(a, b) for n, a, b in zip(names, got, ref)}
    print(f"signed={signed} varlen={varlen}: {errs}")
    for n, e in errs.items():
        assert e < 2e-2, (n, e)


def test_falls_back_outside_scope():
    from fla.ops.kda import chunk_kda as fla_chunk_kda

    cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
    xs, sign = _inputs(1, 256, 2, True)
    q, k, v, gate, beta = xs
    # a final state is outside the cuDNN path's scope: fla's kernels return it
    _, state = cudnn_kda.chunk_kda(q=q, k=k, v=v, g=gate, beta=beta, sign=sign, initial_state=None,
                                   output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
                                   use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True)
    assert state is not None
