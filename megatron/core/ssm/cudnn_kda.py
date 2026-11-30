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

Scope (anything else falls back to fla's chunk_kda, see :func:`chunk_kda`): an sm90 device, bf16 q / k / v of head
dim 128, no initial / final state (training), fla's in-kernel l2norm and beta sigmoid, no context parallelism.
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


def kda_fwd(q, k, v, g, beta, cu_seqlens, scale: float) -> torch.Tensor:
    """o [T, H, 128] bf16 from packed q / k / v [T, H, 128] bf16 (q / k already l2-normalized), g [T, H, 128]
    fp32 log-decay, beta [T, H] fp32 (post-sigmoid), cu_seqlens [N + 1] int32."""
    fwd, _ = _load()
    T, H, D = q.shape
    N = cu_seqlens.numel() - 1
    o = torch.empty_like(v)
    final_state = torch.empty(N, H, D, D, dtype=torch.float32, device=q.device)  # written, unused
    init = _zeros(q.device, N * H * D * D)
    fwd.launch(
        q.device.index, torch.cuda.current_stream(q.device).cuda_stream,
        q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(), cu_seqlens.data_ptr(),
        init.data_ptr(), o.data_ptr(), final_state.data_ptr(), T, N, H, q_scale=float(scale),
    )
    return o


def kda_bwd(do, q, k, v, g, beta, cu_seqlens, scale: float):
    """(dq, dk, dv) bf16 and (dg, dbeta) fp32 for :func:`kda_fwd`'s operands; recomputes from them."""
    _, bwd = _load()
    T, H, D = q.shape
    N = cu_seqlens.numel() - 1
    ws = torch.empty(bwd.workspace_bytes(T, H, N), dtype=torch.uint8, device=q.device)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dg = torch.empty(T, H, D, dtype=torch.float32, device=q.device)
    dbeta = torch.empty(T, H, dtype=torch.float32, device=q.device)
    zero = _zeros(q.device, N * H * D * D)  # zero initial state, zero final-state gradient
    d_init = torch.empty(N, H, D, D, dtype=torch.float32, device=q.device)  # written, unused
    bwd.launch(
        q.device.index, torch.cuda.current_stream(q.device).cuda_stream, ws.data_ptr(),
        do.data_ptr(), q.data_ptr(), k.data_ptr(), v.data_ptr(), g.data_ptr(), beta.data_ptr(),
        cu_seqlens.data_ptr(), zero.data_ptr(), zero.data_ptr(),
        dq.data_ptr(), dk.data_ptr(), dv.data_ptr(), dg.data_ptr(), dbeta.data_ptr(), d_init.data_ptr(),
        T, H, N, float(scale),
    )
    return dq, dk, dv, dg, dbeta


class _CudnnCKDA(torch.autograd.Function):
    """fla's ChunkKDAFunction around cuDNN's kernels: gauged l2norm of q / k, beta sigmoid, the recurrence."""

    @staticmethod
    def forward(ctx, q, k, v, g, beta_raw, sign, cu_seqlens, cu_seqlens_i32, scale, beta_scale):
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.gauge import kda_sign_cumprod, l2norm_gauge_pair_fwd

        p = kda_sign_cumprod(sign, cu_seqlens) if sign is not None else None
        if p is not None:
            qn, q_rstd, kn, k_rstd = l2norm_gauge_pair_fwd(q, k, p)
        else:
            (qn, q_rstd), (kn, k_rstd) = l2norm_fwd(q), l2norm_fwd(k)
        beta = torch.sigmoid(beta_raw.float()) * beta_scale
        shape = q.shape  # [1, T, H, D]
        flat = lambda x: x.reshape(-1, *x.shape[2:]).contiguous()  # noqa: E731
        g32 = flat(g.float())
        o = kda_fwd(flat(qn), flat(kn), flat(v), g32, flat(beta), cu_seqlens_i32, scale)
        ctx.save_for_backward(qn, q_rstd, kn, k_rstd, v, g32, beta_raw, beta, p, cu_seqlens_i32)
        ctx.scale, ctx.beta_scale, ctx.g_dtype = scale, beta_scale, g.dtype
        return o.view(*shape[:-1], v.shape[-1])

    @staticmethod
    def backward(ctx, do):
        from fla.modules.l2norm import l2norm_bwd
        from fla.ops.common.gate import fused_beta_sigmoid_bwd
        from fla.ops.kda.gauge import l2norm_gauge_pair_bwd

        qn, q_rstd, kn, k_rstd, v, g32, beta_raw, beta, p, cu32 = ctx.saved_tensors
        flat = lambda x: x.reshape(-1, *x.shape[2:]).contiguous()  # noqa: E731
        dqn, dkn, dv, dg, dbeta = kda_bwd(
            flat(do.to(torch.bfloat16)), flat(qn), flat(kn), flat(v), g32, flat(beta), cu32, ctx.scale
        )
        shape = qn.shape
        dqn, dkn, dv = dqn.view(shape), dkn.view(shape), dv.view(v.shape)
        if p is not None:
            dq, dk = l2norm_gauge_pair_bwd(qn, q_rstd, dqn, kn, k_rstd, dkn, p)
        else:
            dq, dk = l2norm_bwd(qn, q_rstd, dqn), l2norm_bwd(kn, k_rstd, dkn)
        dbeta_raw = fused_beta_sigmoid_bwd(beta_raw, dbeta.view(beta_raw.shape).to(beta_raw.dtype), scale=ctx.beta_scale)
        return dq, dk, dv, dg.view(shape).to(ctx.g_dtype), dbeta_raw, None, None, None, None, None


def supports(q, k, v, *, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
             use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False, cp_context=None, sign=None, **_) -> bool:
    """The cuDNN path's scope; everything else keeps fla's kernels."""
    return (
        q.is_cuda
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.shape[-1] == k.shape[-1] == v.shape[-1] == HEAD_DIM
        and q.shape[2] == v.shape[2]  # no GVA
        and initial_state is None
        and not output_final_state
        and use_qk_l2norm_in_kernel
        and not use_gate_in_kernel
        and use_beta_sigmoid_in_kernel
        and cp_context is None
        and (sign is None or sign.shape == q.shape)
        and is_available(q.device)
    )


def chunk_kda(q, k, v, g, beta, sign=None, scale=None, cu_seqlens=None, allow_neg_eigval=False, **kwargs):
    """fla.ops.kda.chunk_kda's contract on cuDNN's sm90 kernels where :func:`supports`, else fla's own."""
    if not supports(q, k, v, sign=sign, **kwargs):
        return _ORIGINAL_CHUNK_KDA(q=q, k=k, v=v, g=g, beta=beta, sign=sign, scale=scale, cu_seqlens=cu_seqlens,
                                   allow_neg_eigval=allow_neg_eigval, **kwargs)
    B, T = q.shape[:2]
    if cu_seqlens is None:  # equal-length rows: B packed sequences of T tokens
        cu_seqlens = torch.arange(0, (B + 1) * T, T, dtype=torch.long, device=q.device)
        q, k, v, g, beta = (x.reshape(1, B * T, *x.shape[2:]) for x in (q, k, v, g, beta))
        if sign is not None:
            sign = sign.reshape(1, B * T, *sign.shape[2:])
    elif B != 1:
        raise ValueError(f"cu_seqlens with a batch of {B}: fla's varlen contract is a batch of 1")
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    o = _CudnnCKDA.apply(q, k, v, g, beta, sign, cu_seqlens, cu_seqlens.to(torch.int32), scale,
                         2.0 if allow_neg_eigval else 1.0)
    return o.reshape(B, T, *o.shape[2:]), None


def install() -> None:
    """Route fla's Complex KDA layer through :func:`chunk_kda` (process-wide, idempotent)."""
    global _ORIGINAL_CHUNK_KDA
    import fla.layers.complex_kda_layer as layer

    if layer.chunk_kda is chunk_kda:
        return
    _ORIGINAL_CHUNK_KDA = layer.chunk_kda
    layer.chunk_kda = chunk_kda
