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


def _state_call(fn, xs, sign, h0, cu, state_v_first=True):
    q, k, v, gate, beta = xs
    return fn(q=q, k=k, v=v, g=gate, beta=beta, sign=sign, scale=None, initial_state=h0, output_final_state=True,
              use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=True,
              allow_neg_eigval=True, safe_gate=False, lower_bound=-5.0, state_v_first=state_v_first, cu_seqlens=cu)


@pytest.mark.parametrize("state_v_first", [True, False])
@pytest.mark.parametrize("signed", [False, True])
def test_state_matches_fla(signed, state_v_first):
    """Initial and final state (chunked prefill): outputs, final state and every gradient incl. the initial state's."""
    from fla.ops.kda import chunk_kda as fla_chunk_kda

    cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
    cu = torch.tensor([0, 300, 777, 1024], dtype=torch.long, device="cuda")
    xs, sign = _inputs(1, 1024, 4, signed, seed=3)
    D = cudnn_kda.HEAD_DIM
    h0 = (0.1 * torch.randn(3, 4, D, D, device="cuda")).requires_grad_()
    res = {}
    for name, fn in (("fla", fla_chunk_kda), ("cudnn", cudnn_kda.chunk_kda)):
        o, ht = _state_call(fn, xs, sign, h0, cu, state_v_first)
        w = torch.randn(o.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(5))
        wh = torch.randn(ht.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(6))
        grads = torch.autograd.grad((o.float() * w).sum() + (ht * wh).sum(), xs + [h0])
        res[name] = [o.detach(), ht.detach()] + [gr.detach() for gr in grads]
    names = ("o", "final", "dq", "dk", "dv", "dg", "dbeta", "dh0")
    errs = {n: _rel(a, b) for n, a, b in zip(names, res["cudnn"], res["fla"])}
    print(f"state signed={signed} v_first={state_v_first}: {errs}")
    for n, e in errs.items():
        assert e < 2e-2, (n, e)


@pytest.mark.parametrize("T", [1, 3])
@pytest.mark.parametrize("signed", [False, True])
def test_decode_matches_fla(signed, T):
    """Decode with a cached state: fused_recurrent_kda's contract, B sequences of T tokens."""
    from fla.ops.kda import fused_recurrent_kda as fla_recurrent

    cudnn_kda._ORIGINAL_FUSED_RECURRENT_KDA = fla_recurrent
    B, H, D = 8, 4, cudnn_kda.HEAD_DIM
    xs, sign = _inputs(B, T, H, signed, seed=7)
    xs = [x.detach() for x in xs]
    h0 = 0.1 * torch.randn(B, H, D, D, device="cuda")
    with torch.no_grad():
        o_ref, ht_ref = _state_call(fla_recurrent, xs, sign, h0, None)
        o, ht = _state_call(cudnn_kda.fused_recurrent_kda, xs, sign, h0, None)
    errs = {"o": _rel(o, o_ref), "final": _rel(ht, ht_ref)}
    print(f"decode signed={signed} T={T}: {errs}")
    for n, e in errs.items():
        assert e < 2e-2, (n, e)


def _cp_worker(rank, world, lengths, port, queue):
    import os

    import torch.distributed as dist
    from fla.ops.cp import build_cp_context
    from fla.ops.kda import chunk_kda as fla_chunk_kda

    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", rank))
    cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
    T = sum(lengths)
    cu = torch.tensor([0] + list(torch.tensor(lengths).cumsum(0)), dtype=torch.long, device="cuda")
    xs, sign = _inputs(1, T, 4, True, seed=11)  # identical on every rank
    kw = dict(scale=None, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=True,
              allow_neg_eigval=True, state_v_first=True)
    q, k, v, gate, beta = xs
    w = torch.randn(1, T, 4, cudnn_kda.HEAD_DIM, device="cuda", generator=torch.Generator(device="cuda").manual_seed(13))
    # reference: the whole stream on one GPU
    o_ref, _ = cudnn_kda.chunk_kda(q=q, k=k, v=v, g=gate, beta=beta, sign=sign, cu_seqlens=cu, **kw)
    ref = [o_ref.detach()] + [x.detach() for x in torch.autograd.grad((o_ref.float() * w).sum(), xs)]
    # CP: this rank's slice
    n = T // world
    a, b = rank * n, (rank + 1) * n
    loc = [x[:, a:b].detach().clone().requires_grad_() for x in xs]
    ctx = build_cp_context(cu, group=dist.group.WORLD)
    o, _ = cudnn_kda.chunk_kda(q=loc[0], k=loc[1], v=loc[2], g=loc[3], beta=loc[4], sign=sign[:, a:b].contiguous(),
                               cp_context=ctx, **kw)
    got = [o.detach()] + [x.detach() for x in torch.autograd.grad((o.float() * w[:, a:b]).sum(), loc)]
    errs = {nm: _rel(x, r[:, a:b]) for nm, x, r in zip(("o", "dq", "dk", "dv", "dg", "dbeta"), got, ref)}
    queue.put((rank, errs))
    dist.destroy_process_group()


@pytest.mark.parametrize("world,lengths", [(2, [700, 1348]), (4, [4096]), (4, [500, 2100, 1496])])
def test_cp_matches_one_rank(world, lengths):
    """fla's context parallelism on cuDNN: every rank's slice equals the one-GPU stream (outputs, all gradients)."""
    import torch.multiprocessing as mp

    if torch.cuda.device_count() < world:
        pytest.skip(f"{world} GPUs required")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = 29700 + world + len(lengths)
    procs = [ctx.Process(target=_cp_worker, args=(r, world, lengths, port, queue)) for r in range(world)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=900) for _ in range(world))
    for p in procs:
        p.join()
    for rank, errs in sorted(results.items()):
        print(f"cp world={world} lengths={lengths} rank {rank}: {errs}")
        for n, e in errs.items():
            assert e < 2e-2, (rank, n, e)


def test_install_keeps_fla_decode():
    """install() routes chunk mode only; decode stays on fla's recurrent kernel (faster) unless decode=True."""
    import fla.layers.complex_kda_layer as layer

    chunk0, recurrent0 = layer.chunk_kda, layer.fused_recurrent_kda
    try:
        cudnn_kda.install()
        assert layer.chunk_kda is cudnn_kda.chunk_kda
        assert layer.fused_recurrent_kda is recurrent0
        assert cudnn_kda._ORIGINAL_FUSED_RECURRENT_KDA is recurrent0
        cudnn_kda.install(decode=True)
        assert layer.fused_recurrent_kda is cudnn_kda.fused_recurrent_kda
        assert cudnn_kda._ORIGINAL_FUSED_RECURRENT_KDA is recurrent0
    finally:
        layer.chunk_kda, layer.fused_recurrent_kda = chunk0, recurrent0


def test_check_finite_saves_operands(tmp_path, monkeypatch):
    """--linear-fla-kda-check-dir: a non-finite kernel output is located (first token, document) and the operands
    are saved; finite outputs save nothing."""
    monkeypatch.setattr(cudnn_kda, "_CHECK_DIR", str(tmp_path))
    monkeypatch.setattr(cudnn_kda, "_check_saves", 0)
    cu = torch.tensor([0, 5, 12], dtype=torch.int32)
    q = torch.randn(12, 2, 4)
    cudnn_kda._check_finite("bwd", {"dq": q.clone()}, {"q": q, "cu_seqlens": cu})
    assert not list(tmp_path.iterdir())
    dq = q.clone()
    dq[7, 1, 2] = float("nan")
    cudnn_kda._check_finite("bwd", {"dq": dq, "dg": None}, {"q": q, "cu_seqlens": cu})
    rec = torch.load(tmp_path / "cudnn_kda_bwd_r0_0.pt", weights_only=False)
    assert rec["first_bad"] == {"dq": (7, 1)} and rec["doc"] == (1, 5, 12)
    torch.testing.assert_close(rec["operands"]["q"], q)


@pytest.mark.parametrize("signed", [False, True])
def test_exact_key_norm_matches_fla(monkeypatch, signed):
    """--linear-fla-kda-exact-key-norm over the cuDNN path (raw key, beta / d, sqrt(d) v, kernels' l2norm / sigmoid
    off) against fla's in-kernel-norm chunk_kda: outputs and every input gradient."""
    from fla.ops.kda import chunk_kda as fla_chunk_kda

    from megatron.core.ssm import kda_exact_norm

    monkeypatch.setattr(cudnn_kda, "_ORIGINAL_CHUNK_KDA", fla_chunk_kda)
    monkeypatch.setattr(kda_exact_norm, "_ORIGINAL", cudnn_kda.chunk_kda)
    xs, sign = _inputs(1, 4096, 8, signed)
    cu = torch.tensor([0, 1000, 4096], device="cuda")
    ref = _run(fla_chunk_kda, xs, sign, cu)
    out = _run(kda_exact_norm.exact_norm_chunk_kda, xs, sign, cu)
    for name, a, b in zip(("o", "dq", "dk", "dv", "dg", "dbeta"), out, ref):
        assert _rel(a, b) < (3e-2 if name == "dg" else 1.5e-2), name



@pytest.mark.parametrize("akk_fp32", [False, True])
def test_exact_key_norm_marginal_chain(akk_fp32):
    """cuDNN with --linear-fla-kda-exact-key-norm on an exactly marginal head (one key repeated, beta = 2, no decay:
    a bounded reflection chain). With the bf16 inverse the output drifts far off (printed); with --linear-fla-kda-akk-fp32
    (Tinv / A as a bf16 head + tail in the forward and k_prep) output and gradients stay finite and bounded. Such a head
    is not computable accurately in bf16 (nothing damps rounding): over 16k tokens the error levels off at 0.3 - 1 with
    the output never above the exact one (cuDNN's 16-token chunks err on the contractive side; fla 0.1 - 0.3)."""
    import torch.nn.functional as F
    from fla.ops.kda.akk_precision import set_akk_dtype

    from megatron.core.ssm import kda_exact_norm

    kda_exact_norm._ORIGINAL = cudnn_kda.chunk_kda
    T, H, D = 4096, 1, cudnn_kda.HEAD_DIM
    gen = torch.Generator(device="cuda").manual_seed(1)
    u = F.normalize(torch.randn(D, device="cuda", generator=gen), dim=0)
    k = u.expand(1, T, H, D).bfloat16().contiguous()
    q = F.normalize(torch.randn(1, T, H, D, device="cuda", generator=gen), dim=-1).bfloat16()
    v = torch.randn(1, T, H, D, device="cuda", generator=gen).bfloat16()
    g = torch.zeros(1, T, H, D, device="cuda")
    beta = torch.full((1, T, H), 30.0, device="cuda").bfloat16()
    leaves = [x.requires_grad_() for x in (q, k, v, g, beta)]
    set_akk_dtype(torch.float32 if akk_fp32 else None)
    try:
        o, _ = kda_exact_norm.exact_norm_chunk_kda(
            q=leaves[0], k=leaves[1], v=leaves[2], g=leaves[3], beta=leaves[4], sign=None, scale=None,
            initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, safe_gate=True, lower_bound=-5.0,
            state_v_first=True, cu_seqlens=torch.tensor([0, T], device="cuda"))
        grads = torch.autograd.grad(o.float().sum(), leaves)
    finally:
        set_akk_dtype(None)
    kk, S = F.normalize(k[0, 0, 0].detach().double(), dim=0), torch.zeros(D, D, dtype=torch.float64, device="cuda")
    ref = torch.empty(T, D, dtype=torch.float64, device="cuda")
    for t in range(T):
        S = S + 2.0 * torch.outer(kk, v[0, t, 0].detach().double() - kk @ S)
        ref[t] = (q[0, t, 0].detach().double() * D ** -0.5) @ S
    o = o[0, :, 0].detach().double()
    err = float((o - ref).norm() / ref.norm())
    grads_finite = all(bool(torch.isfinite(gr).all()) for gr in grads)
    print(f"cudnn exact-norm marginal chain, akk_fp32={akk_fp32}: finite {bool(torch.isfinite(o).all())}, "
          f"grads finite {grads_finite}, rel err {err:.3g}")
    if akk_fp32:
        assert torch.isfinite(o).all() and grads_finite and err < 1.0
        assert float(o.abs().max()) < 2 * float(ref.abs().max())  # bounded: no growth past the exact output


@pytest.mark.parametrize("signed", [False, True])
def test_akk_fp32_matches_default(monkeypatch, signed):
    """The head + tail inverse changes nothing beyond rounding on ordinary inputs: cuDNN with and without
    --linear-fla-kda-akk-fp32, outputs and every input gradient."""
    from fla.ops.kda import chunk_kda as fla_chunk_kda
    from fla.ops.kda.akk_precision import set_akk_dtype

    monkeypatch.setattr(cudnn_kda, "_ORIGINAL_CHUNK_KDA", fla_chunk_kda)
    xs, sign = _inputs(1, 4096, 8, signed)
    cu = torch.tensor([0, 1000, 4096], device="cuda")
    ref = _run(cudnn_kda.chunk_kda, xs, sign, cu)
    set_akk_dtype(torch.float32)
    try:
        out = _run(cudnn_kda.chunk_kda, xs, sign, cu)
    finally:
        set_akk_dtype(None)
    for name, a, b in zip(("o", "dq", "dk", "dv", "dg", "dbeta"), out, ref):
        assert _rel(a, b) < 1e-2, name
