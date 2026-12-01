# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""cuDNN Frontend's Hopper (sm90) KDA kernels for (Complex) KDA training.

Source: NVIDIA/cudnn-frontend (submodules/cudnn-frontend), python/cudnn/linear_attention/hopper -- the sm90
companion of "cuDNN Linear Attention" (arXiv 2611.36424, whose own kernels are Blackwell-only). One fused forward
kernel and a four-kernel backward that recomputes from the forward's inputs, compiled with NVRTC and launched
through the driver API; head dim 128, packed THD operands with int32 cu_seqlens, log-space gate, fp32 g / beta.

Complex KDA (fla.layers.complex_kda_layer) runs on these kernels unchanged: its decay alpha in [-1, 1] is passed
as ``g = log|alpha|`` plus a sign, and the sign is a gauge -- the running product ``P_t = prod_{u<=t} s_u`` applied
to q and k -- so ``o = KDA(l2norm(q) * P, l2norm(k) * P, v, g, beta)``. :class:`_CudnnCKDA` does exactly what fla's
ChunkKDAFunction does around its own kernels (fused gauged l2norm, beta sigmoid, their backwards) and hands the
recurrence to cuDNN.

Only the four host modules the kernels need are loaded (``cudnn._device``, ``cudnn.frost.device``,
``cudnn.linear_attention.cake.compiler``, ``cudnn.linear_attention.hopper.cuda_{,bwd_}host``) under a stub ``cudnn``
package: the real package's ``__init__`` needs the compiled cuDNN Frontend extension, and the training image ships
an unrelated cudnn 1.28 python package that nothing in our stack imports. Cubins are cached on disk
(``CUDNN_FRONTEND_CAKE_CACHE_DIR``, default ~/.cache).

Covered: varlen / equal-length batches, initial / final state (chunked prefill), decode (fused_recurrent_kda's
contract, :func:`fused_recurrent_kda`; installed only on request: fla's recurrent kernel is faster), fla's context parallelism (FLACPContext: a sequence spanning ranks continues
from the earlier ranks' state, the parity of the sign runs on across ranks). Outside the scope -- other GPUs than sm90,
head dim != 128, non-bf16 q / k / v, GVA, in-kernel gates, CP with a state -- fla's own kernels run.
"""

import importlib
import os
import sys
import threading
import types
from pathlib import Path

import torch

HEAD_DIM = 128
_LOCK = threading.Lock()
_MODS = None
_ZEROS = {}  # device -> one zero fp32 buffer, grown to the largest request (zero initial state / final-state gradient)
_ORIGINAL_CHUNK_KDA = None


def frontend_python_dir() -> Path:
    """The cudnn-frontend python tree: $CUDNN_FRONTEND_PYTHON, else the superproject's submodule."""
    env = os.environ.get("CUDNN_FRONTEND_PYTHON")
    if env:
        return Path(env)
    # .../submodules/Megatron-LM/megatron/core/ssm/cudnn_kda.py -> .../submodules/cudnn-frontend/python
    return Path(__file__).resolve().parents[4] / "cudnn-frontend" / "python"


def _load():
    """(forward host module, backward host module), imported once under the stub ``cudnn`` package."""
    global _MODS
    with _LOCK:
        if _MODS is not None:
            return _MODS
        root = frontend_python_dir() / "cudnn"
        if not (root / "linear_attention" / "hopper" / "cuda_host.py").is_file():
            raise ImportError(f"cudnn-frontend's Hopper KDA sources not found under {root}")
        existing = sys.modules.get("cudnn")
        if existing is not None and not getattr(existing, "__oellm_stub__", False):
            raise ImportError(
                "a cudnn python package is already imported; the cuDNN KDA path loads cudnn-frontend's sources "
                "under that name"
            )

        def package(name, path):
            mod = types.ModuleType(name)
            mod.__path__ = [str(path)]
            mod.__package__ = name
            mod.__oellm_stub__ = True
            sys.modules[name] = mod
            return mod

        top = package("cudnn", root)
        # cudnn._device reads two optional hooks from the compiled extension with getattr defaults
        pybind = types.ModuleType("cudnn._pybind_module")
        sys.modules["cudnn._pybind_module"] = pybind
        top._pybind_module = pybind
        for sub in ("frost", "linear_attention", "linear_attention.cake", "linear_attention.hopper"):
            package("cudnn." + sub, root.joinpath(*sub.split(".")))
        fwd = importlib.import_module("cudnn.linear_attention.hopper.cuda_host")
        bwd = importlib.import_module("cudnn.linear_attention.hopper.cuda_bwd_host")
        _MODS = (fwd, bwd)
        return _MODS


def is_available(device=None) -> bool:
    """An sm90 device and the cudnn-frontend sources (``cuda.bindings`` importable)."""
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(device) != (9, 0):
        return False
    try:
        _load()
    except ImportError:
        return False
    return True


def _zeros(device, numel: int) -> torch.Tensor:
    """A zero fp32 buffer of at least ``numel`` elements: one per device, grown to the largest document count seen
    (one per distinct count accumulated memory with every new packing)."""
    buf = _ZEROS.get(device)
    if buf is None or buf.numel() < numel:
        buf = _ZEROS[device] = torch.zeros(numel, dtype=torch.float32, device=device)
    return buf[:numel]


def _akk_fp32() -> bool:
    """--linear-fla-kda-akk-fp32 (fla.ops.kda.akk_precision): the cuDNN kernels then keep their within-chunk inverse
    as a bf16 head + tail (forward FLAG_TINV_SPLIT, backward k_prep KDA_BWD_A_SPLIT, cudnn-frontend oellm patch)."""
    try:
        from fla.ops.kda.akk_precision import akk_fp32
    except ImportError:  # an fla without the option
        return False
    return akk_fp32()


def kda_fwd(q, k, v, g, beta, cu_seqlens, scale: float, initial_state=None):
    """(o [T, H, 128] bf16, final_state [N, H, V, K] fp32) from packed q / k / v [T, H, 128] bf16 (q / k already
    l2-normalized), g [T, H, 128] fp32 log-decay, beta [T, H] fp32 (post-sigmoid), cu_seqlens [N + 1] int32 and an
    optional initial_state [N, H, V, K] fp32. cuDNN's states are V-first ([V, K] per head: measured against fla, which
    returns [K, V] at state_v_first=False), the layout fla's Complex KDA layer uses at head dim 128."""
    fwd, _ = _load()
    T, H, D = q.shape
    N = cu_seqlens.numel() - 1
    o = torch.empty_like(v)
    final_state = torch.empty(N, H, D, D, dtype=torch.float32, device=q.device)
    init = _zeros(q.device, N * H * D * D) if initial_state is None else initial_state.float().contiguous()
    fwd.launch(
        q.device.index, torch.cuda.current_stream(q.device).cuda_stream,
        q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(), cu_seqlens.data_ptr(),
        init.data_ptr(), o.data_ptr(), final_state.data_ptr(), T, N, H, q_scale=float(scale),
        **({"flags": fwd.FLAG_TINV_SPLIT} if _akk_fp32() else {}),  # only with the patch's launcher
    )
    return o, final_state


def kda_bwd(do, q, k, v, g, beta, cu_seqlens, scale: float, initial_state=None, d_final_state=None):
    """(dq, dk, dv) bf16, (dg, dbeta) fp32 and d_initial_state [N, H, V, K] fp32 for :func:`kda_fwd`'s operands;
    recomputes from them."""
    _, bwd = _load()
    T, H, D = q.shape
    N = cu_seqlens.numel() - 1
    ws = torch.empty(bwd.workspace_bytes(T, H, N), dtype=torch.uint8, device=q.device)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dg = torch.empty(T, H, D, dtype=torch.float32, device=q.device)
    dbeta = torch.empty(T, H, dtype=torch.float32, device=q.device)
    zero = _zeros(q.device, N * H * D * D)
    init = zero if initial_state is None else initial_state.float().contiguous()
    dfinal = zero if d_final_state is None else d_final_state.float().contiguous()
    d_init = torch.empty(N, H, D, D, dtype=torch.float32, device=q.device)
    bwd.launch(
        q.device.index, torch.cuda.current_stream(q.device).cuda_stream, ws.data_ptr(),
        do.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
        cu_seqlens.data_ptr(), init.data_ptr(), dfinal.data_ptr(),
        dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), dg.data_ptr(), dbeta.data_ptr(), d_init.data_ptr(),
        T, H, N, float(scale), **({"a_split": True} if _akk_fp32() else {}),
    )
    return dq, dk, dv, dg, dbeta, d_init


# --- context parallelism ----------------------------------------------------------------------------------------
# fla's KDA CP (fla/ops/cp): a sequence that spans ranks continues from the state its earlier ranks leave. Each rank
# hands on its LAST sequence's end state from a zero start, he, and the segment's linear map on the key axis, M
# (S_end = M S_start + he); a rank's first-sequence initial state folds the earlier ranks oldest first,
# h <- M_j h + he_j. The backward mirrors it with the first sequence's local initial-state gradient dS0 and M^T:
# dh <- M_j^T dh + dS0_j, farthest first. M comes from the kernels themselves: the segment run with v = 0 from an
# identity state ends in M (stored V-first as M^T). Everything below is in the V-first layout, where those folds
# read h_T <- h_T F_j + he_T_j and dh_T <- dh_T F_j^T + dS0_T_j with F = M^T as stored.

def _segment(x, a, b):
    return x[a:b]


def _segment_map(q, k, v, g, beta, a, b, scale, with_end=True):
    """(he_T or None, F) for tokens [a, b): the zero-start end state and M^T, both [H, V, K] V-first, from one launch
    of the two segment copies (v, zero start) and (v = 0, identity start)."""
    H, D = q.shape[1], q.shape[2]
    L = b - a
    seg = lambda x: _segment(x, a, b)  # noqa: E731
    vz = torch.zeros_like(seg(v))
    if with_end:
        cat = lambda x, y: torch.cat([x, y], 0).contiguous()  # noqa: E731
        q2, k2, v2 = cat(seg(q), seg(q)), cat(seg(k), seg(k)), cat(seg(v), vz)
        g2, b2 = cat(seg(g), seg(g)), cat(seg(beta), seg(beta))
        cu2 = torch.tensor([0, L, 2 * L], dtype=torch.int32, device=q.device)
        init = torch.zeros(2, H, D, D, dtype=torch.float32, device=q.device)
        init[1] = torch.eye(D, device=q.device)
        _, fs = kda_fwd(q2, k2, v2, g2, b2, cu2, scale, init)
        return fs[0], fs[1]
    cu1 = torch.tensor([0, L], dtype=torch.int32, device=q.device)
    init = torch.eye(D, device=q.device).expand(1, H, D, D).contiguous()
    _, fs = kda_fwd(seg(q).contiguous(), seg(k).contiguous(), vz, seg(g).contiguous(), seg(beta).contiguous(), cu1,
                    scale, init)
    return None, fs[0]


def _all_gather(x, group):
    out = x.new_empty(torch.distributed.get_world_size(group), *x.shape)
    torch.distributed.all_gather_into_tensor(out, x.contiguous(), group=group)
    return out


def _cp_initial_state(q, k, v, g, beta, cu, scale, cp):
    """The initial state [N, H, V, K] of this rank's sequences under fla's CP (only the first one non-zero)."""
    H, D = q.shape[1], q.shape[2]
    N = cu.numel() - 1
    hm = torch.zeros(2, H, D, D, dtype=torch.float32, device=q.device)
    if not cp.is_last_rank:
        a, b = int(cu[-2]), int(cu[-1])
        hm[0], hm[1] = _segment_map(q, k, v, g, beta, a, b, scale)
    ag = _all_gather(hm, cp.group)
    init = torch.zeros(N, H, D, D, dtype=torch.float32, device=q.device)
    if not cp.is_first_rank:
        rank = torch.distributed.get_rank(cp.group)
        h = torch.zeros(H, D, D, dtype=torch.float32, device=q.device)
        for j in range(rank - cp.pre_num_ranks, rank):
            h = torch.bmm(h, ag[j, 1]) + ag[j, 0]
        init[0] = h
    return init


def _cp_final_grad(do, q, k, v, g, beta, cu, scale, cp):
    """The final-state gradient [N, H, V, K] of this rank's sequences from the later ranks (only the last one)."""
    H, D = q.shape[1], q.shape[2]
    N = cu.numel() - 1
    dhm = torch.zeros(2, H, D, D, dtype=torch.float32, device=q.device)
    if not cp.is_first_rank:
        a, b = int(cu[0]), int(cu[1])
        seg = lambda x: _segment(x, a, b).contiguous()  # noqa: E731
        cu1 = torch.tensor([0, b - a], dtype=torch.int32, device=q.device)
        *_, d_init = kda_bwd(seg(do), seg(q), seg(k), seg(v), seg(g), seg(beta), cu1, scale)
        dhm[0] = d_init[0]
        _, dhm[1] = _segment_map(q, k, v, g, beta, a, b, scale, with_end=False)
    ag = _all_gather(dhm, cp.group)
    dfinal = torch.zeros(N, H, D, D, dtype=torch.float32, device=q.device)
    if not cp.is_last_rank:
        rank = torch.distributed.get_rank(cp.group)
        dh = torch.zeros(H, D, D, dtype=torch.float32, device=q.device)
        for j in range(rank + cp.post_num_ranks, rank, -1):
            dh = torch.bmm(dh, ag[j, 1].transpose(-1, -2)) + ag[j, 0]
        dfinal[-1] = dh
    return dfinal


class _CudnnCKDA(torch.autograd.Function):
    """fla's ChunkKDAFunction around cuDNN's kernels: gauged l2norm of q / k, beta sigmoid, the recurrence, the
    initial / final state (fla's convention: the initial state enters as is, the final state leaves un-gauged by the
    last parity, ``gauge_state``) and fla's context parallelism."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta_raw, sign, initial_state, cu_seqlens, cu_seqlens_i32, scale, beta_scale,
                output_final_state, state_v_first, cp, qk_l2norm=True, beta_sigmoid=True):
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.gauge import gauge_last, gauge_state, kda_sign_cumprod, l2norm_gauge_pair_fwd

        p = kda_sign_cumprod(sign, cu_seqlens) if sign is not None else None
        if p is not None and cp is not None:
            from fla.ops.cp.sign import cp_sign_prefix

            p = cp_sign_prefix(p, cp)  # the parity runs on across ranks
        if not qk_l2norm:  # q / k as given (kda_exact_norm normalizes outside), the gauge only
            q_rstd = k_rstd = None
            qn, kn = (q * p.to(q.dtype), k * p.to(k.dtype)) if p is not None else (q, k)
        elif p is not None:
            qn, q_rstd, kn, k_rstd = l2norm_gauge_pair_fwd(q, k, p)
        else:
            (qn, q_rstd), (kn, k_rstd) = l2norm_fwd(q), l2norm_fwd(k)
        beta = torch.sigmoid(beta_raw.float()) * beta_scale if beta_sigmoid else beta_raw.float()
        flat = lambda x: x.reshape(-1, *x.shape[2:]).contiguous()  # noqa: E731
        qf, kf, vf, g32, bf = flat(qn), flat(kn), flat(v), flat(g.float()), flat(beta)
        to_c = (lambda s: s) if state_v_first else (lambda s: s.transpose(-1, -2))  # noqa: E731
        init_c = None
        if cp is not None:
            init_c = _cp_initial_state(qf, kf, vf, g32, bf, cu_seqlens, scale, cp)
        elif initial_state is not None:
            init_c = to_c(initial_state.float()).contiguous()
        o, final_c = kda_fwd(qf, kf, vf, g32, bf, cu_seqlens_i32, scale, init_c)
        if _CHECK_DIR:
            _check_finite("fwd", {"o": o, "final_state": final_c},
                          {"q": qf, "k": kf, "v": vf, "g": g32, "beta": bf, "cu_seqlens": cu_seqlens_i32,
                           "scale": scale, "initial_state": init_c})
        final = None
        p_last = None
        if output_final_state:
            final = to_c(final_c).contiguous()
            if p is not None:
                p_last = gauge_last(p, cu_seqlens)
                final = gauge_state(final, p_last, state_v_first)
        ctx.save_for_backward(qn, q_rstd, kn, k_rstd, v, g32, beta_raw, beta, p, p_last, init_c, cu_seqlens,
                              cu_seqlens_i32)
        ctx.scale, ctx.beta_scale, ctx.g_dtype = scale, beta_scale, g.dtype
        ctx.state_v_first, ctx.cp, ctx.has_init = state_v_first, cp, initial_state is not None
        ctx.qk_l2norm, ctx.beta_sigmoid = qk_l2norm, beta_sigmoid
        return o.view(*q.shape[:-1], v.shape[-1]), final

    @staticmethod
    def backward(ctx, do, dfinal):
        from fla.modules.l2norm import l2norm_bwd
        from fla.ops.common.gate import fused_beta_sigmoid_bwd
        from fla.ops.kda.gauge import gauge_state, l2norm_gauge_pair_bwd

        qn, q_rstd, kn, k_rstd, v, g32, beta_raw, beta, p, p_last, init_c, cu, cu32 = ctx.saved_tensors
        flat = lambda x: x.reshape(-1, *x.shape[2:]).contiguous()  # noqa: E731
        to_c = (lambda s: s) if ctx.state_v_first else (lambda s: s.transpose(-1, -2))  # noqa: E731
        qf, kf, vf, bf = flat(qn), flat(kn), flat(v), flat(beta)
        dof = flat(do.to(torch.bfloat16))
        dfinal_c = None
        if dfinal is not None:
            if p_last is not None:
                dfinal = gauge_state(dfinal, p_last, ctx.state_v_first)  # its own inverse: back into the gauged frame
            dfinal_c = to_c(dfinal.float()).contiguous()
        if ctx.cp is not None:
            dcp = _cp_final_grad(dof, qf, kf, vf, g32, bf, cu, ctx.scale, ctx.cp)
            dfinal_c = dcp if dfinal_c is None else dfinal_c + dcp
        dqn, dkn, dv, dg, dbeta, d_init_c = kda_bwd(dof, qf, kf, vf, g32, bf, cu32, ctx.scale, init_c, dfinal_c)
        if _CHECK_DIR:
            _check_finite("bwd", {"dq": dqn, "dk": dkn, "dv": dv, "dg": dg, "dbeta": dbeta},
                          {"do": dof, "q": qf, "k": kf, "v": vf, "g": g32, "beta": bf, "cu_seqlens": cu32,
                           "scale": ctx.scale, "initial_state": init_c, "d_final_state": dfinal_c})
        shape = qn.shape
        dqn, dkn, dv = dqn.view(shape), dkn.view(shape), dv.view(v.shape)
        if not ctx.qk_l2norm:
            dq, dk = (dqn * p.to(dqn.dtype), dkn * p.to(dkn.dtype)) if p is not None else (dqn, dkn)
        elif p is not None:
            dq, dk = l2norm_gauge_pair_bwd(qn, q_rstd, dqn, kn, k_rstd, dkn, p)
        else:
            dq, dk = l2norm_bwd(qn, q_rstd, dqn), l2norm_bwd(kn, k_rstd, dkn)
        if ctx.beta_sigmoid:
            dbeta_raw = fused_beta_sigmoid_bwd(beta_raw, dbeta.view(beta_raw.shape).to(beta_raw.dtype),
                                               scale=ctx.beta_scale)
        else:
            dbeta_raw = dbeta.view(beta_raw.shape).to(beta_raw.dtype)
        if _CHECK_DIR:  # after the gauge / l2norm / sigmoid backward
            _check_finite("bwd_out", {"dq": dq.reshape(-1, *dq.shape[2:]), "dk": dk.reshape(-1, *dk.shape[2:]),
                                      "dbeta_raw": dbeta_raw.reshape(-1, *dbeta_raw.shape[2:])},
                          {"cu_seqlens": cu32})
        d_init = to_c(d_init_c).contiguous() if ctx.has_init else None
        return (dq, dk, dv, dg.view(shape).to(ctx.g_dtype), dbeta_raw, None, d_init) + (None,) * 9


def supports(q, k, v, *, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
             use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False, cp_context=None, sign=None,
             allow_neg_eigval=False, **_) -> bool:
    """The cuDNN path's scope; everything else keeps fla's kernels."""
    cp = cp_context is not None and getattr(cp_context, "group", None) is not None
    return (
        q.is_cuda
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[-1] == k.shape[-1] == v.shape[-1] == HEAD_DIM
        and q.shape[2] == v.shape[2]  # no GVA
        and not use_gate_in_kernel
        and (use_beta_sigmoid_in_kernel or not allow_neg_eigval)  # fla's own rule
        and not (cp and (initial_state is not None or output_final_state))  # as fla's CP
        and (sign is None or sign.shape == q.shape)
        and is_available(q.device)
    )


def chunk_kda(q, k, v, g, beta, sign=None, scale=None, initial_state=None, output_final_state=False,
              cu_seqlens=None, allow_neg_eigval=False, state_v_first=False, cp_context=None, **kwargs):
    """fla.ops.kda.chunk_kda's contract on cuDNN's sm90 kernels where :func:`supports`, else fla's own: varlen /
    equal-length batches, initial / final state (chunked prefill), fla's context parallelism."""
    kw = dict(initial_state=initial_state, output_final_state=output_final_state, cp_context=cp_context)
    if not supports(q, k, v, sign=sign, allow_neg_eigval=allow_neg_eigval, **kw, **kwargs):
        return _ORIGINAL_CHUNK_KDA(q=q, k=k, v=v, g=g, beta=beta, sign=sign, scale=scale, cu_seqlens=cu_seqlens,
                                   allow_neg_eigval=allow_neg_eigval, state_v_first=state_v_first, **kw, **kwargs)
    cp = cp_context if cp_context is not None and getattr(cp_context, "group", None) is not None else None
    if cp is not None:
        cu_seqlens = cp.cu_seqlens  # rank-local, as fla's CP takes it
    B, T = q.shape[:2]
    if cu_seqlens is None:  # equal-length rows: B packed sequences of T tokens
        cu_seqlens = torch.arange(0, (B + 1) * T, T, dtype=torch.long, device=q.device)
        q, k, v, g, beta = (x.reshape(1, B * T, *x.shape[2:]) for x in (q, k, v, g, beta))
        if sign is not None:
            sign = sign.reshape(1, B * T, *sign.shape[2:])
    elif B != 1:
        raise ValueError(f"cu_seqlens with a batch of {B}: fla's varlen contract is a batch of 1")
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    o, final = _CudnnCKDA.apply(q, k, v, g, beta, sign, initial_state, cu_seqlens, cu_seqlens.to(torch.int32), scale,
                                2.0 if allow_neg_eigval else 1.0, output_final_state, state_v_first, cp,
                                bool(kwargs.get("use_qk_l2norm_in_kernel", False)),
                                bool(kwargs.get("use_beta_sigmoid_in_kernel", False)))
    return o.reshape(B, T, *o.shape[2:]), final


def fused_recurrent_kda(q, k, v, g, beta, sign=None, scale=None, initial_state=None, output_final_state=False,
                        cu_seqlens=None, allow_neg_eigval=False, state_v_first=False, **kwargs):
    """Decode (fla.ops.kda.fused_recurrent_kda's contract): the same cuDNN forward with the cached state, a handful of
    tokens per sequence; outside the cuDNN scope, fla's own recurrent kernel."""
    kw = dict(initial_state=initial_state, output_final_state=output_final_state)
    if not supports(q, k, v, sign=sign, **kw, **kwargs):
        return _ORIGINAL_FUSED_RECURRENT_KDA(q=q, k=k, v=v, g=g, beta=beta, sign=sign, scale=scale,
                                             cu_seqlens=cu_seqlens, allow_neg_eigval=allow_neg_eigval,
                                             state_v_first=state_v_first, **kw, **kwargs)
    kwargs.pop("safe_gate", None)
    return chunk_kda(q=q, k=k, v=v, g=g, beta=beta, sign=sign, scale=scale, cu_seqlens=cu_seqlens,
                     allow_neg_eigval=allow_neg_eigval, state_v_first=state_v_first, **kw, **kwargs)


_ORIGINAL_FUSED_RECURRENT_KDA = None


_CHECK_DIR = None
_CHECK_MAX_SAVES = 2
_check_saves = 0


def _check_finite(kind: str, outputs: dict, operands: dict) -> None:
    """With install(check_dir=...): non-finite values in ``outputs`` -> log them (first non-finite token per output)
    and, for the first _CHECK_MAX_SAVES events of this rank, save ``operands`` (the kernel's exact inputs) and the
    outputs to the check directory. One host sync per call."""
    global _check_saves
    bad = {name: t for name, t in outputs.items() if t is not None and not bool(torch.isfinite(t).all())}
    if not bad:
        return
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    first = {}
    for name, t in bad.items():
        rows = (~torch.isfinite(t)).reshape(t.shape[0], -1).any(-1)
        idx = torch.nonzero(rows).flatten()
        first[name] = (int(idx[0]), int(rows.sum()))
    cu = operands.get("cu_seqlens")
    doc = None
    if cu is not None:
        t0 = min(v[0] for v in first.values())
        bounds = cu.tolist()
        doc = next((i, bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i] <= t0 < bounds[i + 1])
    path = None
    if _check_saves < _CHECK_MAX_SAVES:
        os.makedirs(_CHECK_DIR, exist_ok=True)
        path = os.path.join(_CHECK_DIR, f"cudnn_kda_{kind}_r{rank}_{_check_saves}.pt")
        torch.save({"kind": kind, "rank": rank, "first_bad": first, "doc": doc,
                    "operands": {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in operands.items()},
                    "outputs": {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in outputs.items()}},
                   path)
        _check_saves += 1
    print(f"[rank{rank}] cudnn_kda {kind}: non-finite {first} (first token, tokens); document (index, start, end) "
          f"{doc}; saved {path}", flush=True)


def install(decode: bool = False, check_dir=None) -> None:
    """Route fla's Complex KDA layer's chunk mode through :func:`chunk_kda` (process-wide, idempotent); decode through
    :func:`fused_recurrent_kda` only with ``decode``: on H100 fla's recurrent kernel is 2x faster per decode step at
    batch 1-16 (176 vs 351 us, 16 heads) and on par at 256. ``check_dir``: see :func:`_check_finite`."""
    global _ORIGINAL_CHUNK_KDA, _ORIGINAL_FUSED_RECURRENT_KDA, _CHECK_DIR
    import fla.layers.complex_kda_layer as layer

    if check_dir:
        _CHECK_DIR = check_dir

    if layer.chunk_kda is not chunk_kda:
        _ORIGINAL_CHUNK_KDA = layer.chunk_kda
        layer.chunk_kda = chunk_kda
    if _ORIGINAL_FUSED_RECURRENT_KDA is None and layer.fused_recurrent_kda is not fused_recurrent_kda:
        _ORIGINAL_FUSED_RECURRENT_KDA = layer.fused_recurrent_kda
    if decode and layer.fused_recurrent_kda is not fused_recurrent_kda:
        _ORIGINAL_FUSED_RECURRENT_KDA = layer.fused_recurrent_kda
        layer.fused_recurrent_kda = fused_recurrent_kda
