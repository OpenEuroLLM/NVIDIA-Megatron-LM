# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""megatron/core/ssm/kda_exact_norm.py around fla's chunk_kda: the same outputs / gradients as the in-kernel l2norm
on ordinary inputs, and a finite, exact result where the in-kernel form blows up (beta = 2, no decay, a key whose bf16
rounding has |k|^2 > 1). Needs a CUDA GPU (fla's Triton kernels)."""

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def _setup(monkeypatch):
    from fla.ops.kda import chunk_kda

    from megatron.core.ssm import kda_exact_norm

    monkeypatch.setattr(kda_exact_norm, "_ORIGINAL", chunk_kda)
    return chunk_kda, kda_exact_norm.exact_norm_chunk_kda


def _call(fn, q, k, v, g, beta, sign, cu):
    o, _ = fn(q=q, k=k, v=v, g=g, beta=beta, sign=sign, scale=None, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=True,
              allow_neg_eigval=True, safe_gate=True, lower_bound=-5.0, state_v_first=True, cu_seqlens=cu)
    return o


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize("signed", [False, True])
def test_matches_in_kernel_norm(monkeypatch, signed):
    fla_chunk, exact = _setup(monkeypatch)
    gen = torch.Generator(device="cuda").manual_seed(0)
    T, H, D = 1024, 4, 128
    r = lambda *s: torch.randn(*s, device="cuda", generator=gen)  # noqa: E731
    q, k, v = (r(1, T, H, D).bfloat16().requires_grad_() for _ in range(3))
    g = (-5 * torch.sigmoid(r(1, T, H, D))).requires_grad_()
    beta = r(1, T, H).bfloat16().requires_grad_()
    sign = (torch.where(torch.rand(1, T, H, D, device="cuda", generator=gen) < 0.25, -1, 1).to(torch.int8)
            if signed else None)
    cu = torch.tensor([0, 300, T], device="cuda")
    w = r(1, T, H, D)
    xs = [q, k, v, g, beta]
    ref = _call(fla_chunk, *xs, sign, cu)
    gref = torch.autograd.grad((ref.float() * w).sum(), xs)
    out = _call(exact, *xs, sign, cu)
    gout = torch.autograd.grad((out.float() * w).sum(), xs)
    assert _rel(out, ref) < 1e-2
    for name, a, b in zip(("dq", "dk", "dv", "dg", "dbeta"), gout, gref):
        assert _rel(a, b) < 2e-2, name


def test_kernel_inputs_carry_the_norm_in_fp32(monkeypatch):
    """The kernel gets the raw bf16 key, beta / d in fp32 and sqrt(d) v, d = k^T k + eps from that same key: its erase
    term beta' k k^T has the eigenvalue exactly 1 - beta for the key it holds."""
    from megatron.core.ssm import kda_exact_norm

    seen = {}

    def spy(**kw):
        seen.update(kw)
        return kw["v"], None

    monkeypatch.setattr(kda_exact_norm, "_ORIGINAL", spy)
    gen = torch.Generator(device="cuda").manual_seed(3)
    q, k, v = (torch.randn(1, 64, 2, 128, device="cuda", generator=gen).bfloat16() for _ in range(3))
    beta = (4 * torch.randn(1, 64, 2, device="cuda", generator=gen)).bfloat16()
    g = torch.zeros(1, 64, 2, 128, device="cuda")
    kda_exact_norm.exact_norm_chunk_kda(q=q, k=k, v=v, g=g, beta=beta, use_qk_l2norm_in_kernel=True,
                                        use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True)
    assert seen["k"] is k and seen["beta"].dtype == torch.float32
    assert not (seen["use_qk_l2norm_in_kernel"] or seen["use_beta_sigmoid_in_kernel"] or seen["allow_neg_eigval"])
    d = k.float().square().sum(-1) + kda_exact_norm.EPS
    torch.testing.assert_close(seen["beta"] * d, 2 * torch.sigmoid(beta.float()), rtol=1e-6, atol=0)
    torch.testing.assert_close(seen["v"].float(), (v.float() * d.sqrt().unsqueeze(-1)).bfloat16().float())
    torch.testing.assert_close(seen["q"].float().norm(dim=-1), torch.ones(1, 64, 2, device="cuda"), atol=1e-2, rtol=0)


@pytest.mark.xfail(strict=False, reason="exactly marginal reflection chains still blow up in the chunk kernels: the "
                   "within-chunk inverse Akk is stored in bf16 (entries 1.93 for 2); fp32 Akk is the kernel fix")
def test_stays_exact_where_the_in_kernel_norm_blows_up(monkeypatch):
    """One key repeated, beta = 2, no decay: an exact reflection chain. The exact-norm form removes the |k|^2 != 1
    drift; it matches the fp64 recurrence only once the chunk kernels keep Akk in fp32."""
    fla_chunk, exact = _setup(monkeypatch)
    T, H, D = 4096, 1, 128
    gen = torch.Generator(device="cuda").manual_seed(1)
    for _ in range(100):  # a direction whose bf16 unit key overshoots |k| = 1 by at least 2e-3
        u = F.normalize(torch.randn(D, device="cuda", generator=gen), dim=0)
        if float(u.bfloat16().float().square().sum()) - 1 > 2e-3:
            break
    k = u.expand(1, T, H, D).bfloat16().contiguous()
    q = F.normalize(torch.randn(1, T, H, D, device="cuda", generator=gen), dim=-1).bfloat16()
    v = torch.randn(1, T, H, D, device="cuda", generator=gen).bfloat16()
    g = torch.zeros(1, T, H, D, device="cuda")
    beta = torch.full((1, T, H), 30.0, device="cuda").bfloat16()  # 2 sigmoid(30) = 2
    cu = torch.tensor([0, T], device="cuda")
    with torch.no_grad():
        o_ex = _call(exact, q, k, v, g, beta, None, cu).float()
    # fp64 recurrence with the exact unit key
    kk, S = F.normalize(k[0, 0, 0].double(), dim=0), torch.zeros(D, D, dtype=torch.float64, device="cuda")
    o_ref = torch.empty(T, D, dtype=torch.float64, device="cuda")
    for t in range(T):
        S = S + 2.0 * torch.outer(kk, v[0, t, 0].double() - kk @ S)
        o_ref[t] = (q[0, t, 0].double() * D ** -0.5) @ S
    assert torch.isfinite(o_ex).all()
    assert _rel(o_ex[0, :, 0], o_ref) < 2e-2
