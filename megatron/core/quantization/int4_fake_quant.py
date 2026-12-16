"""Weight fake quantization in the llama.cpp block formats and plain INT4, for quantization-aware
training (QAT) of the weights users run at Q4 (llama.cpp Q4_K_M GGUFs).

Formats (blocks run along the last dimension, the GEMM's K, as llama.cpp stores rows):

- ``q4_k``: llama.cpp Q4_K, ``quantize_row_q4_K_ref`` (no importance matrix): super-blocks of 256 = 8
  sub-blocks of 32, each with its own scale and min found by ``make_qkx2_quants`` (weighted least squares
  over 21 candidate grids), scales / mins quantized to 6 bits against the super-block's fp16 ``d`` /
  ``dmin``: ``y = d * sc * q - dmin * m``, q in [0, 15]. 4.5 bits per weight.
- ``q6_k``: llama.cpp Q6_K (``make_qx_quants`` over 16-element sub-blocks, int8 scales, fp16 ``d``).
- ``q4_0`` / ``q5_0`` / ``q8_0``: the 32-element llama.cpp formats (fp16 scale from the signed absmax).
- ``sym<g>``: symmetric INT4 RTN, one fp32 scale ``amax / 7`` per ``g`` elements, levels [-7, 7]
  (the format of megatron_fsdp/int4_param_gather.py and the W4A16 int4 kernels, g = 128).
- ``asym<g>``: asymmetric INT4 RTN, per ``g`` elements fp32 ``scale = (max - min) / 15`` and ``min``.
- ``nvfp4``: NVFP4 as served by the oellm vLLM fork (``vllm/model_executor/layers/quantization/utils/oellm_fp4.py``,
  bit-identical, see ``fp4_rows``): E2M1 values, one E4M3 scale per 16 elements, one per-matrix global scale
  that is a **power of two** (``2^ceil(log2(amax / (6 * 448)))``), so every dequantized weight
  ``e2m1 * e4m3 * global`` is exactly representable in bf16 and any kernel (Triton / Marlin W4A16, Blackwell
  native NVFP4) uses the same weights. 4.5 bits per weight. The global scale is per matrix: the last two
  dimensions of ``w`` (one expert's ``[2I, h]`` / ``[h, I]``).
- ``mxfp4``: OCP MXFP4: E2M1 values, one E8M0 scale ``2^(floor(log2(amax)) - 2)`` per 32 elements (values above
  6x the scale saturate). ``mxfp4u``: the same storage with the scale rounded up (``2^ceil(log2(amax / 6))``,
  no saturation). 4.25 bits per weight.
- ``nvfp4m`` / ``mxfp4m``: the same storage, block scales chosen by a least-squares search over a few
  candidates around the amax scale (``fp4_rows``); the quantizer is free, the format (and kernel) is the same.

``fake_quant(w, fmt)`` returns the dequantized weights in ``w``'s dtype (the torch references,
which track the C code operation by operation; they differ from ggml only where C's sequential fp32 sums
and contractions round differently, ~1e-5 of the elements). ``fake_quant_(w, fmt)`` writes them in place
(Triton for ``q4_k`` on CUDA).

QAT (``--qat-format``): Megatron-FSDP applies the fake quantization to the target weights right after
every parameter all-gather (megatron_fsdp/param_and_grad_buffer.py), in place in the gathered bucket and on
the all-gather stream, so forward and backward GEMMs see the quantized weights, the gradient lands on the
fp32 main weights unchanged (straight-through estimator), and the main weights / optimizer (MuOwn, Adam),
checkpoints and HF exports stay normal high-precision weights. Buckets that are not sharded (a DP-shard
group of one) are quantized in place once per optimizer step, after the main -> model weight copy.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

QK_K = 256
GROUP_MAX_EPS = 1e-15

# --------------------------------------------------------------------------- torch references


def _rint(x: torch.Tensor) -> torch.Tensor:
    """ggml nearest_int: round half to even (the 1.5 * 2^23 trick), as torch.round."""
    return torch.round(x)


def _fp16(x: torch.Tensor) -> torch.Tensor:
    """GGML_FP32_TO_FP16 then back (round to nearest even; overflow -> inf as the C conversion)."""
    return x.to(torch.float16).to(torch.float32)


def _first_signed_absmax(xb: torch.Tensor) -> torch.Tensor:
    """The value with the largest |x| per row of ``xb`` (the first one on ties, as the C loops)."""
    idx = xb.abs().argmax(dim=-1, keepdim=True)
    return xb.gather(-1, idx)


def _make_qkx2(x: torch.Tensor, w: torch.Tensor, nmax: int, rmin: float, rdelta: float, nstep: int):
    """make_qkx2_quants over the rows of ``x`` [..., n] with weights ``w``: (scale, the_min = -min)."""
    f32 = torch.float32
    mn = x.amin(dim=-1).clamp(max=0.0)
    mx = x.amax(dim=-1)
    sum_w = w.sum(-1)
    sum_x = (w * x).sum(-1)
    deg = mx == mn
    rng = torch.where(deg, torch.ones_like(mx), mx - mn)
    iscale = nmax / rng
    scale = 1.0 / iscale
    xm = x - mn[..., None]
    lv = _rint(iscale[..., None] * xm).clamp_(0, nmax)
    best_err = (w * (scale[..., None] * lv + mn[..., None] - x) ** 2).sum(-1)
    best_scale, best_min = scale, mn
    for i in range(nstep + 1):
        # as the C loop: the grid of every candidate starts at the current best min (updated in place)
        num = torch.tensor(rmin, dtype=f32) + torch.tensor(rdelta, dtype=f32) * i + nmax
        isc = num.to(x.device) / torch.where(deg, torch.ones_like(mx), mx - best_min)
        lv = _rint(isc[..., None] * (x - best_min[..., None])).clamp_(0, nmax)
        wl = w * lv
        sum_l = wl.sum(-1)
        sum_l2 = (wl * lv).sum(-1)
        sum_xl = (wl * x).sum(-1)
        den = sum_w * sum_l2 - sum_l * sum_l
        this_scale = (sum_w * sum_xl - sum_x * sum_l) / den
        this_min = (sum_l2 * sum_x - sum_l * sum_xl) / den
        pos = this_min > 0
        this_min = torch.where(pos, torch.zeros_like(this_min), this_min)
        this_scale = torch.where(pos, sum_xl / sum_l2, this_scale)
        cur = (w * (this_scale[..., None] * lv + this_min[..., None] - x) ** 2).sum(-1)
        upd = (den > 0) & (cur < best_err)
        best_err = torch.where(upd, cur, best_err)
        best_scale = torch.where(upd, this_scale, best_scale)
        best_min = torch.where(upd, this_min, best_min)
    zero = torch.zeros_like(best_scale)
    return torch.where(deg, zero, best_scale), torch.where(deg, -mn, -best_min)


def _q4_k_rows(x: torch.Tensor) -> torch.Tensor:
    """Q4_K round trip of fp32 ``x`` [n, 256 k] (quantize_row_q4_K_ref + dequantize_row_q4_K)."""
    xb = x.reshape(-1, QK_K // 32, 32)
    av = torch.sqrt((xb * xb).sum(-1, keepdim=True) / 32)
    w = av + xb.abs()
    scales, mins = _make_qkx2(xb, w, 15, -1.0, 0.1, 20)  # [nsb, 8]
    max_scale = scales.amax(-1, keepdim=True).clamp(min=0.0)
    max_min = mins.amax(-1, keepdim=True).clamp(min=0.0)
    inv_scale = torch.where(max_scale > 0, 63.0 / max_scale, torch.zeros_like(max_scale))
    inv_min = torch.where(max_min > 0, 63.0 / max_min, torch.zeros_like(max_min))
    ls = _rint(inv_scale * scales).clamp(max=63.0)
    lm = _rint(inv_min * mins).clamp(max=63.0)
    d = _fp16(max_scale / 63.0)
    dmin = _fp16(max_min / 63.0)
    d1 = (d * ls)[..., None]
    m1 = (dmin * lm)[..., None]
    nz = d1 != 0
    q = _rint((xb + m1) / torch.where(nz, d1, torch.ones_like(d1))).clamp_(0, 15)
    y = torch.where(nz, d1 * q - m1, -m1.expand_as(xb))
    return y.reshape(x.shape)


def _make_qx(x: torch.Tensor, nmax: int):
    """make_qx_quants(n, nmax, x, L, rmse_type=1, NULL) over the rows of ``x``: the scale."""
    mx = _first_signed_absmax(x).squeeze(-1)
    small = mx.abs() < GROUP_MAX_EPS
    safe = torch.where(small, torch.ones_like(mx), mx)
    w = x * x

    def stats(iscale):
        lv = _rint(iscale[..., None] * x).clamp_(-nmax, nmax - 1)
        wl = w * lv
        return (wl * x).sum(-1), (wl * lv).sum(-1)

    sumlx, suml2 = stats(-nmax / safe)
    scale = torch.where(suml2 != 0, sumlx / suml2, torch.zeros_like(sumlx))
    best = scale * sumlx
    for i in range(-9, 10):
        if i == 0:
            continue
        num = torch.tensor(nmax, dtype=torch.float32) + torch.tensor(0.1, dtype=torch.float32) * i
        sumlx, suml2 = stats(-num.to(x.device) / safe)
        upd = (suml2 > 0) & (sumlx * sumlx > best * suml2)
        new_scale = sumlx / torch.where(suml2 > 0, suml2, torch.ones_like(suml2))
        scale = torch.where(upd, new_scale, scale)
        best = torch.where(upd, new_scale * sumlx, best)
    return torch.where(small, torch.zeros_like(scale), scale)


def _q6_k_rows(x: torch.Tensor) -> torch.Tensor:
    """Q6_K round trip of fp32 ``x`` [n, 256 k] (quantize_row_q6_K_ref + dequantize_row_q6_K)."""
    xb = x.reshape(-1, QK_K // 16, 16)
    scales = _make_qx(xb, 32)  # [nsb, 16]
    max_scale = _first_signed_absmax(scales)  # [nsb, 1]
    zero_blk = max_scale.abs() < GROUP_MAX_EPS
    iscale = -128.0 / torch.where(zero_blk, torch.ones_like(max_scale), max_scale)
    d = _fp16(1.0 / iscale)
    sc = _rint(iscale * scales).clamp(max=127.0)
    d1 = (d * sc)[..., None]
    nz = d1 != 0
    q = _rint(xb / torch.where(nz, d1, torch.ones_like(d1))).clamp_(-32, 31)
    y = torch.where(nz, d1 * q, torch.zeros_like(xb))
    y = torch.where(zero_blk[..., None], torch.zeros_like(y), y)
    return y.reshape(x.shape)


def _q_n_0_rows(x: torch.Tensor, half: int) -> torch.Tensor:
    """Q4_0 (half = 8) / Q5_0 (half = 16) round trip over 32-element blocks."""
    xb = x.reshape(-1, 32)
    mx = _first_signed_absmax(xb)
    d = mx / -half
    idd = torch.where(d != 0, 1.0 / torch.where(d != 0, d, torch.ones_like(d)), torch.zeros_like(d))
    q = torch.floor(xb * idd + (half + 0.5)).clamp_(max=2 * half - 1)  # (int8)(x + 8.5f): x + 8.5 > 0
    return ((q - half) * _fp16(d)).reshape(x.shape)


def _q8_0_rows(x: torch.Tensor) -> torch.Tensor:
    xb = x.reshape(-1, 32)
    amax = xb.abs().amax(-1, keepdim=True)
    d = amax / 127.0
    idd = torch.where(d != 0, 1.0 / torch.where(d != 0, d, torch.ones_like(d)), torch.zeros_like(d))
    v = xb * idd
    q = torch.sign(v) * torch.floor(v.abs() + 0.5)  # roundf: half away from zero
    return (q * _fp16(d)).reshape(x.shape)


def _sym_rows(x: torch.Tensor, g: int) -> torch.Tensor:
    xb = x.reshape(-1, g)
    amax = xb.abs().amax(-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 7.0, torch.ones_like(amax))
    return (_rint(xb / scale).clamp_(-7, 7) * scale).reshape(x.shape)


def _asym_rows(x: torch.Tensor, g: int) -> torch.Tensor:
    xb = x.reshape(-1, g)
    mn, mx = xb.amin(-1, keepdim=True), xb.amax(-1, keepdim=True)
    scale = torch.where(mx > mn, (mx - mn) / 15.0, torch.ones_like(mx))
    return (_rint((xb - mn) / scale).clamp_(0, 15) * scale + mn).reshape(x.shape)


# --------------------------------------------------------------------------- FP4 (NVFP4 / MXFP4)
# The serving quantizer of the vLLM fork (oellm_fp4.py) runs exactly these operations; the unit test
# tests/unit/quant/test_fp4_quant.py checks the two bit for bit.

FP4_FORMATS = ("nvfp4", "nvfp4m", "mxfp4", "mxfp4u", "mxfp4m")
E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_E4M3_MAX = 448.0


def _e2m1_code(a: torch.Tensor) -> torch.Tensor:
    """|value| / scale (fp32, >= 0) -> the E2M1 magnitude code 0..7 (round to nearest, ties to even, saturating
    at 6)."""
    c = (a > 0.25).to(torch.uint8)
    c += a >= 0.75
    c += a > 1.25
    c += a >= 1.75
    c += a > 2.5
    c += a >= 3.5
    c += a > 5.0
    return c


def _pow2(k: torch.Tensor) -> torch.Tensor:
    """2^k (fp32, exact: built from the exponent bits) for integer k, clamped to [-126, 127]."""
    return ((k.to(torch.int32).clamp(-126, 127) + 127) << 23).view(torch.float32)


def _ceil_log2(x: torch.Tensor) -> torch.Tensor:
    """ceil(log2(x)) for x > 0 (exact, via frexp)."""
    m, e = torch.frexp(x)
    return torch.where(m == 0.5, e - 1, e)


def nvfp4_global_scale(w: torch.Tensor) -> torch.Tensor:
    """The per-matrix NVFP4 global scale of ``w`` [..., R, K] (fp32, shape ``w.shape[:-2]``): the power of two
    ``2^ceil(log2(amax / (6 * 448)))``, 1 for an all-zero matrix."""
    amax = w.detach().abs().amax(dim=(-2, -1)).float()
    r = amax / (6.0 * NVFP4_E4M3_MAX)
    return torch.where(amax > 0, _pow2(_ceil_log2(torch.where(amax > 0, r, torch.ones_like(r)))),
                       torch.ones_like(r))


NVFP4_SEARCH = tuple(range(-6, 3))  # nvfp4m: E4M3 scale codes tried around the amax one
MXFP4_SEARCH = (-1, 0, 1)  # mxfp4m: exponents tried around the OCP one


def _sse_seq(d: torch.Tensor) -> torch.Tensor:
    """Sum of squares over the last dimension in a fixed sequential order (elementwise ops only: the same bits
    on every device and torch version, so an MSE search picks the same candidate in Megatron and vLLM)."""
    e = d[..., 0] * d[..., 0]
    for i in range(1, d.shape[-1]):
        e = e + d[..., i] * d[..., i]
    return e


def _fp4_codes(xb: torch.Tensor, scale: torch.Tensor):
    """(magnitude codes [.., bs], dequantized fp32 [.., bs]) of blocks ``xb`` at block scales ``scale``."""
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    code = _e2m1_code(xb.abs() / safe[..., None])
    code = torch.where((scale > 0)[..., None], code, torch.zeros_like(code))
    lut = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=xb.device)
    y = lut[code.long()] * scale[..., None]
    return code, torch.where(xb < 0, -y, y)


def fp4_rows(x: torch.Tensor, fmt: str, g: Optional[torch.Tensor] = None):
    """FP4 quantization of rows ``x`` [R, K] (fp32; K a multiple of the block): returns (codes uint8 [R, K]
    = sign << 3 | magnitude code, block scales uint8 [R, K / block] (E4M3 bits for nvfp4*, E8M0 for mxfp4*),
    the fp32 dequantization scale per block [R, K / block]). ``g`` [R] or scalar: the nvfp4 global scale of
    each row's matrix. ``nvfp4`` / ``mxfp4`` / ``mxfp4u`` set the block scale from the block's amax;
    ``nvfp4m`` / ``mxfp4m`` take the candidate (``NVFP4_SEARCH`` / ``MXFP4_SEARCH`` around it) with the least
    squared error (first one on ties)."""
    nv = fmt in ("nvfp4", "nvfp4m")
    if not nv and fmt not in ("mxfp4", "mxfp4u", "mxfp4m"):
        raise ValueError(f"not an FP4 format: {fmt!r}")
    bs = 16 if nv else 32
    xb = x.reshape(x.shape[0], -1, bs)
    amax = xb.abs().amax(-1)
    if nv:
        g = torch.as_tensor(g, dtype=torch.float32, device=x.device).reshape(-1, 1) if g is not None else \
            torch.ones(1, 1, device=x.device)
        s0 = (amax / 6.0 / g).clamp_(max=NVFP4_E4M3_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
        steps = NVFP4_SEARCH if fmt == "nvfp4m" else (0,)
        cands = [(s0.to(torch.int16) + d).clamp_(0, 126).to(torch.uint8) for d in steps]
        to_scale = lambda sb: sb.view(torch.float8_e4m3fn).float() * g  # noqa: E731
    else:
        nz = amax > 0
        safe = torch.where(nz, amax, torch.ones_like(amax))
        if fmt == "mxfp4u":  # rounded up: amax / scale <= 6, nothing saturates
            k = _ceil_log2(safe / 6.0)
        else:  # OCP: floor(log2(amax)) - emax(E2M1) = frexp exponent - 3
            k = torch.frexp(safe)[1] - 3
        k = torch.where(nz, k, torch.zeros_like(k))
        steps = MXFP4_SEARCH if fmt == "mxfp4m" else (0,)
        cands = [((k + d).clamp(-126, 127) + 127).to(torch.uint8) for d in steps]
        to_scale = lambda sb: _pow2(sb.to(torch.int32) - 127)  # noqa: E731
    best = None
    for sb in cands:
        scale = to_scale(sb)
        code, y = _fp4_codes(xb, scale)
        if len(cands) == 1:
            best = (sb, scale, code)
            break
        err = _sse_seq(y - xb)
        if best is None:
            best = (sb, scale, code, err)
            continue
        m = err < best[3]
        best = (torch.where(m, sb, best[0]), torch.where(m, scale, best[1]),
                torch.where(m[..., None], code, best[2]), torch.where(m, err, best[3]))
    sbits, scale, code = best[:3]
    code = code | ((xb < 0).to(torch.uint8) << 3)
    return code.reshape(x.shape), sbits, scale


def fp4_dequant_rows(code: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """codes [R, K] (uint8 sign << 3 | magnitude) x fp32 block scales [R, K / block] -> fp32 [R, K]."""
    lut = torch.tensor(E2M1_VALUES + tuple(-v for v in E2M1_VALUES), dtype=torch.float32, device=code.device)
    v = lut[code.long()]
    bs = code.shape[-1] // scale.shape[-1]
    return (v.view(code.shape[0], -1, bs) * scale[..., None]).view(code.shape)


def _fp4_fake_quant(w: torch.Tensor, fmt: str, chunk_rows: int) -> torch.Tensor:
    k = w.shape[-1]
    rows_per = w.shape[-2] if w.dim() >= 2 else 1
    flat = w.reshape(-1, k)
    g_rows = None
    if fmt in ("nvfp4", "nvfp4m"):
        g = nvfp4_global_scale(w.reshape(-1, rows_per, k)).reshape(-1)
        g_rows = g.repeat_interleave(rows_per)
    out = torch.empty_like(flat)
    for s in range(0, flat.shape[0], chunk_rows):
        code, _, scale = fp4_rows(flat[s : s + chunk_rows].float(), fmt,
                                  None if g_rows is None else g_rows[s : s + chunk_rows])
        out[s : s + chunk_rows] = fp4_dequant_rows(code, scale).to(w.dtype)
    return out.view(w.shape)


def block_size(fmt: str) -> int:
    """The number of contiguous elements along K one block of ``fmt`` covers."""
    if fmt in ("nvfp4", "nvfp4m"):
        return 16
    if fmt in ("mxfp4", "mxfp4u", "mxfp4m"):
        return 32
    if fmt in ("q4_k", "q6_k"):
        return QK_K
    if fmt in ("q4_0", "q5_0", "q8_0"):
        return 32
    m = re.fullmatch(r"(sym|asym)(\d+)", fmt)
    if m:
        return int(m.group(2))
    raise ValueError(f"unknown fake-quant format {fmt!r}")


def bits_per_weight(fmt: str) -> float:
    """Storage bits per weight (incl. scales) of ``fmt``."""
    fixed = {"q4_k": 4.5, "q6_k": 6.5625, "q4_0": 4.5, "q5_0": 5.5, "q8_0": 8.5, "nvfp4": 4.5, "nvfp4m": 4.5,
             "mxfp4": 4.25, "mxfp4u": 4.25, "mxfp4m": 4.25}
    if fmt in fixed:
        return fixed[fmt]
    kind, g = re.fullmatch(r"(sym|asym)(\d+)", fmt).groups()
    return 4 + (32 if kind == "sym" else 64) / int(g)


def fake_quant(w: torch.Tensor, fmt: str, chunk_rows: int = 1 << 14) -> torch.Tensor:
    """``w`` [..., K] after a round trip through ``fmt`` (blocks along K), in ``w``'s dtype; the torch
    reference (fp32 math, processed in chunks of rows to bound the temporaries)."""
    if fmt in (None, "", "none", "bf16"):
        return w
    k = w.shape[-1]
    bs = block_size(fmt)
    if k % bs:
        raise ValueError(f"{fmt}: the last dimension {k} is not a multiple of {bs}")
    if fmt in FP4_FORMATS:
        return _fp4_fake_quant(w, fmt, chunk_rows)
    m = re.fullmatch(r"(sym|asym)(\d+)", fmt)
    fn = {
        "q4_k": _q4_k_rows,
        "q6_k": _q6_k_rows,
        "q4_0": lambda x: _q_n_0_rows(x, 8),
        "q5_0": lambda x: _q_n_0_rows(x, 16),
        "q8_0": _q8_0_rows,
    }.get(fmt)
    if fn is None:
        g = int(m.group(2))
        fn = (lambda x: _sym_rows(x, g)) if m.group(1) == "sym" else (lambda x: _asym_rows(x, g))
    flat = w.reshape(-1, k)
    out = torch.empty_like(flat)
    for s in range(0, flat.shape[0], chunk_rows):
        out[s : s + chunk_rows] = fn(flat[s : s + chunk_rows].float()).to(w.dtype)
    return out.view(w.shape)


# --------------------------------------------------------------------------- Triton Q4_K

if HAVE_TRITON:
    try:  # Triton >= 3.0
        from triton.language.extra.cuda.libdevice import rint as _tl_rint
    except ImportError:  # pragma: no cover
        try:
            from triton.language.extra.libdevice import rint as _tl_rint
        except ImportError:
            _tl_rint = tl.math.rint

    @triton.jit
    def _q4_k_kernel(x_ptr, off_ptr, num_ptr, n_sb, SB: tl.constexpr):
        """In-place Q4_K round trip of ``n_sb`` super-blocks at element offsets ``off_ptr[i]`` of
        ``x_ptr`` (bf16 / fp32); ``num_ptr`` the 21 fp32 grid numerators ``-1 + 0.1 i + 15``."""
        R: tl.constexpr = SB * 8
        pid = tl.program_id(0)
        rows = tl.arange(0, R)
        cols = tl.arange(0, 32)
        sb = pid * SB + rows // 8
        rmask = sb < n_sb
        base = tl.load(off_ptr + sb, mask=rmask, other=0)
        ptrs = x_ptr + base[:, None] + (rows % 8)[:, None] * 32 + cols[None, :]
        mask = rmask[:, None]
        x = tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
        av = tl.sqrt(tl.sum(x * x, axis=1) / 32.0)
        w = av[:, None] + tl.abs(x)
        mn = tl.minimum(tl.min(x, axis=1), 0.0)
        mx = tl.max(x, axis=1)
        sum_w = tl.sum(w, axis=1)
        sum_x = tl.sum(w * x, axis=1)
        deg = mx == mn
        rng = tl.where(deg, 1.0, mx - mn)
        xm = x - mn[:, None]
        iscale = 15.0 / rng
        scale = 1.0 / iscale
        lv = tl.minimum(tl.maximum(_tl_rint(iscale[:, None] * xm), 0.0), 15.0)
        diff = scale[:, None] * lv + mn[:, None] - x
        best_err = tl.sum(w * diff * diff, axis=1)
        best_scale = scale
        best_min = mn
        for i in range(21):  # a real loop: unrolled, 21 iterations of [R, 32] temporaries spill
            num = tl.load(num_ptr + i)
            isc = num / tl.where(deg, 1.0, mx - best_min)  # the C loop's grid moves with the best min
            lv = tl.minimum(tl.maximum(_tl_rint(isc[:, None] * (x - best_min[:, None])), 0.0), 15.0)
            wl = w * lv
            sum_l = tl.sum(wl, axis=1)
            sum_l2 = tl.sum(wl * lv, axis=1)
            sum_xl = tl.sum(wl * x, axis=1)
            den = sum_w * sum_l2 - sum_l * sum_l
            den_s = tl.where(den != 0, den, 1.0)
            this_scale = (sum_w * sum_xl - sum_x * sum_l) / den_s
            this_min = (sum_l2 * sum_x - sum_l * sum_xl) / den_s
            pos = this_min > 0
            this_min = tl.where(pos, 0.0, this_min)
            this_scale = tl.where(pos, sum_xl / tl.where(sum_l2 != 0, sum_l2, 1.0), this_scale)
            diff = this_scale[:, None] * lv + this_min[:, None] - x
            cur = tl.sum(w * diff * diff, axis=1)
            upd = (den > 0) & (cur < best_err)
            best_err = tl.where(upd, cur, best_err)
            best_scale = tl.where(upd, this_scale, best_scale)
            best_min = tl.where(upd, this_min, best_min)
        sc = tl.where(deg, 0.0, best_scale)
        mi = tl.where(deg, -mn, -best_min)
        max_scale = tl.maximum(tl.max(tl.reshape(sc, (SB, 8)), axis=1), 0.0)
        max_min = tl.maximum(tl.max(tl.reshape(mi, (SB, 8)), axis=1), 0.0)
        max_scale = tl.reshape(tl.broadcast_to(max_scale[:, None], (SB, 8)), (R,))
        max_min = tl.reshape(tl.broadcast_to(max_min[:, None], (SB, 8)), (R,))
        inv_scale = tl.where(max_scale > 0, 63.0 / tl.where(max_scale > 0, max_scale, 1.0), 0.0)
        inv_min = tl.where(max_min > 0, 63.0 / tl.where(max_min > 0, max_min, 1.0), 0.0)
        ls = tl.minimum(_tl_rint(inv_scale * sc), 63.0)
        lm = tl.minimum(_tl_rint(inv_min * mi), 63.0)
        d = (max_scale / 63.0).to(tl.float16).to(tl.float32)
        dmin = (max_min / 63.0).to(tl.float16).to(tl.float32)
        d1 = d * ls
        m1 = dmin * lm
        nz = d1 != 0
        q = tl.minimum(tl.maximum(_tl_rint((x + m1[:, None]) / tl.where(nz, d1, 1.0)[:, None]), 0.0), 15.0)
        y = tl.where(nz[:, None], d1[:, None] * q - m1[:, None], -m1[:, None] + 0.0 * x)
        tl.store(ptrs, y.to(x_ptr.dtype.element_ty), mask=mask)


_NUMS: Dict[torch.device, torch.Tensor] = {}


def _q4_k_nums(device) -> torch.Tensor:
    if device not in _NUMS:
        f = torch.float32
        _NUMS[device] = torch.stack(
            [torch.tensor(-1.0, dtype=f) + torch.tensor(0.1, dtype=f) * i + 15 for i in range(21)]
        ).to(device)
    return _NUMS[device]


# One thread per 32-element sub-block, the C code of ggml-quants.c almost verbatim (sequential fp32 sums, no
# FMA contraction: -fmad=false), so it matches llama.cpp built without contraction bit for bit; the 8 threads
# of a super-block exchange their scale / min by warp shuffles. ~10x the Triton kernel's speed: the Triton
# version spends its time in cross-lane reductions (5 per candidate grid).
_CUDA_SRC = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

template <typename T> __device__ inline float ld(const T* p);
template <> __device__ inline float ld<float>(const float* p) { return *p; }
template <> __device__ inline float ld<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }
template <typename T> __device__ inline void st(T* p, float v);
template <> __device__ inline void st<float>(float* p, float v) { *p = v; }
template <> __device__ inline void st<__nv_bfloat16>(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }

__device__ inline int nearest_int(float v) { return __float2int_rn(v); }

template <typename T>
__global__ void q4k_kernel(T* buf, const int64_t* offs, int64_t n_sb) {
    const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t sb = g >> 3;
    const int j = (int)(g & 7);
    const bool valid = sb < n_sb;
    float x[32], w[32];
    T* p = valid ? buf + offs[sb] + j * 32 : buf;
    float sum_x2 = 0.f;
    for (int l = 0; l < 32; ++l) { x[l] = valid ? ld<T>(p + l) : 0.f; sum_x2 += x[l] * x[l]; }
    const float av_x = sqrtf(sum_x2 / 32);
    for (int l = 0; l < 32; ++l) w[l] = av_x + fabsf(x[l]);
    // make_qkx2_quants(32, 15, x, w, L, &min, Laux, -1.f, 0.1f, 20, false)
    float mn = x[0], mx = x[0], sum_w = w[0], sum_x = sum_w * x[0];
    for (int i = 1; i < 32; ++i) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        sum_w += w[i];
        sum_x += w[i] * x[i];
    }
    if (mn > 0) mn = 0;
    float scale, the_min;
    if (mx == mn) {
        scale = 0.f; the_min = -mn;
    } else {
        float iscale = 15 / (mx - mn);
        scale = 1 / iscale;
        float best_error = 0;
        for (int i = 0; i < 32; ++i) {
            int l = nearest_int(iscale * (x[i] - mn));
            l = max(0, min(15, l));
            float diff = scale * l + mn - x[i];
            best_error += w[i] * (diff * diff);
        }
        for (int is = 0; is <= 20; ++is) {
            iscale = (-1.f + 0.1f * is + 15) / (mx - mn);
            float sum_l = 0, sum_l2 = 0, sum_xl = 0;
            float la[32];  // Laux
            for (int i = 0; i < 32; ++i) {
                int l = nearest_int(iscale * (x[i] - mn));
                l = max(0, min(15, l));
                la[i] = (float)l;
                sum_l += w[i] * l;
                sum_l2 += w[i] * l * l;
                sum_xl += w[i] * l * x[i];
            }
            float D = sum_w * sum_l2 - sum_l * sum_l;
            if (D > 0) {
                float this_scale = (sum_w * sum_xl - sum_x * sum_l) / D;
                float this_min = (sum_l2 * sum_x - sum_l * sum_xl) / D;
                if (this_min > 0) { this_min = 0; this_scale = sum_xl / sum_l2; }
                float cur_error = 0;
                for (int i = 0; i < 32; ++i) {
                    float diff = this_scale * la[i] + this_min - x[i];
                    cur_error += w[i] * (diff * diff);
                }
                if (cur_error < best_error) { best_error = cur_error; scale = this_scale; mn = this_min; }
            }
        }
        the_min = -mn;
    }
    // super-block: max scale / min over the 8 sub-blocks (lanes 8k..8k+7 of the warp)
    float max_scale = fmaxf(scale, 0.f), max_min = fmaxf(the_min, 0.f);
    for (int o = 1; o < 8; o <<= 1) {
        max_scale = fmaxf(max_scale, __shfl_xor_sync(0xffffffff, max_scale, o, 8));
        max_min = fmaxf(max_min, __shfl_xor_sync(0xffffffff, max_min, o, 8));
    }
    if (!valid) return;
    const float inv_scale = max_scale > 0 ? 63.f / max_scale : 0.f;
    const float inv_min = max_min > 0 ? 63.f / max_min : 0.f;
    const int ls = min(63, nearest_int(inv_scale * scale) & 255);
    const int lm = min(63, nearest_int(inv_min * the_min) & 255);
    const float d = __half2float(__float2half_rn(max_scale / 63.f));
    const float dmin = __half2float(__float2half_rn(max_min / 63.f));
    const float d1 = d * ls, m1 = dmin * lm;
    for (int ii = 0; ii < 32; ++ii) {
        float y;
        if (d1 != 0.f) {
            int l = nearest_int((x[ii] + m1) / d1);
            l = max(0, min(15, l));
            y = d1 * l - m1;
        } else {
            y = -m1;
        }
        st<T>(p + ii, y);
    }
}

void q4k_inplace(torch::Tensor buf, torch::Tensor offs) {
    const int64_t n = offs.numel();
    if (n == 0) return;
    const int threads = 256;
    const int64_t blocks = (n * 8 + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (buf.scalar_type() == torch::kBFloat16) {
        q4k_kernel<__nv_bfloat16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(buf.data_ptr()), offs.data_ptr<int64_t>(), n);
    } else {
        TORCH_CHECK(buf.scalar_type() == torch::kFloat32, "q4k_inplace: bf16 or fp32");
        q4k_kernel<float><<<blocks, threads, 0, stream>>>(buf.data_ptr<float>(), offs.data_ptr<int64_t>(), n);
    }
}
"""
_CUDA_EXT = []


def _cuda_q4k():
    """The CUDA Q4_K kernel (compiled once per machine via torch.utils.cpp_extension; None if unavailable
    or OELLM_Q4K_IMPL=triton)."""
    import os

    if os.environ.get("OELLM_Q4K_IMPL", "cuda") != "cuda":
        return None
    if not _CUDA_EXT:
        try:
            from torch.utils.cpp_extension import load_inline

            mod = load_inline(
                name="oellm_q4k_v2",
                cpp_sources="void q4k_inplace(torch::Tensor buf, torch::Tensor offs);",
                cuda_sources="#include <ATen/cuda/CUDAContext.h>\n" + _CUDA_SRC,
                functions=["q4k_inplace"],
                extra_cuda_cflags=["-O3", "-fmad=false"],
                verbose=False,
            )
            _CUDA_EXT.append(mod)
        except Exception as exc:  # no nvcc / compiler: the Triton kernel
            import warnings

            warnings.warn(f"int4_fake_quant: CUDA Q4_K kernel unavailable ({exc}); using Triton")
            _CUDA_EXT.append(None)
    return _CUDA_EXT[0]


def q4_k_inplace_offsets(buf: torch.Tensor, sb_offsets: torch.Tensor, sb_per_program: int = 1,
                         num_warps: int = 4) -> None:
    """Q4_K round trip, in place, of the 256-element super-blocks of the flat CUDA tensor ``buf`` that
    start at the element offsets ``sb_offsets`` (int64, on ``buf``'s device): one launch for any set of
    weights, e.g. all target parameters of an FSDP bucket (the CUDA kernel, else Triton)."""
    n = sb_offsets.numel()
    if n == 0:
        return
    assert buf.is_cuda and buf.dtype in (torch.bfloat16, torch.float32), buf.dtype
    ext = _cuda_q4k() if buf.dtype in (torch.bfloat16, torch.float32) else None
    if ext is not None:
        ext.q4k_inplace(buf, sb_offsets.contiguous())
        return
    assert HAVE_TRITON
    grid = (triton.cdiv(n, sb_per_program),)
    _q4_k_kernel[grid](buf, sb_offsets, _q4_k_nums(buf.device), n, SB=sb_per_program, num_warps=num_warps)


def super_block_offsets(start: int, numel: int, device) -> torch.Tensor:
    """Element offsets of the super-blocks of a weight occupying ``[start, start + numel)``."""
    return torch.arange(start, start + numel, QK_K, dtype=torch.int64, device=device)


def fake_quant_(w: torch.Tensor, fmt: str) -> torch.Tensor:
    """In-place ``fake_quant`` (Triton Q4_K for a contiguous CUDA tensor, else the torch reference)."""
    if fmt in (None, "", "none", "bf16"):
        return w
    if fmt == "q4_k" and HAVE_TRITON and w.is_cuda and w.is_contiguous():
        if w.shape[-1] % QK_K:
            raise ValueError(f"q4_k: the last dimension {w.shape[-1]} is not a multiple of {QK_K}")
        flat = w.view(-1)
        q4_k_inplace_offsets(flat, super_block_offsets(0, flat.numel(), w.device))
        return w
    if fmt in FP4_FORMATS and HAVE_TRITON and w.is_cuda and w.is_contiguous() and \
            os.environ.get("QAT_FP4_TORCH") != "1":
        return fp4_fake_quant_triton_(w, fmt)
    w.copy_(fake_quant(w, fmt))
    return w


# --------------------------------------------------------------------------- Triton FP4 (QAT speed)

if HAVE_TRITON:

    @triton.jit
    def _e4m3_code(v):
        """RNE E4M3 code of fp32 v in [0, 448] (int32), from the fp32 bits (any architecture)."""
        bits = v.to(tl.int32, bitcast=True)
        sub = v < 0.015625  # 2^-6: subnormal E4M3, code = rne(v * 2^9)
        sub_code = _tl_rint(v * 512.0).to(tl.int32)
        r = (bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20  # mantissa rounded to 3 bits (carry into the exponent)
        return tl.where(sub, sub_code, r - ((127 - 7) << 3))

    @triton.jit
    def _e4m3_value(code):
        """E4M3 code (int32 0..126) -> fp32, exactly (fp16 bits << 7, times 2^8)."""
        return (code << 7).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 256.0

    @triton.jit
    def _e2m1_mag(a):
        c = (a > 0.25).to(tl.int32)
        c += (a >= 0.75).to(tl.int32)
        c += (a > 1.25).to(tl.int32)
        c += (a >= 1.75).to(tl.int32)
        c += (a > 2.5).to(tl.int32)
        c += (a >= 3.5).to(tl.int32)
        c += (a > 5.0).to(tl.int32)
        # code -> value exactly: fp16 bits code << 9, times 2^14
        return (c << 9).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32) * 16384.0

    @triton.jit
    def _fp4_fq_kernel(x_ptr, g_ptr, n_blocks, blocks_per_mat, BS: tl.constexpr, NV: tl.constexpr,
                       MODE: tl.constexpr, LO: tl.constexpr, HI: tl.constexpr, BLK: tl.constexpr):
        """In-place FP4 round trip of ``n_blocks`` contiguous blocks of BS elements (fp4_rows, bit-exact).
        NV: nvfp4 (E4M3 scale x the matrix's power-of-two global g_ptr[block // blocks_per_mat]); else MXFP4
        (MODE 0 OCP floor, 1 rounded up). Candidates LO..HI around the amax scale, least sequential SSE."""
        pid = tl.program_id(0)
        b = pid * BLK + tl.arange(0, BLK)
        bm = b < n_blocks
        base = b.to(tl.int64) * BS
        amax = tl.zeros((BLK,), dtype=tl.float32)
        for j in tl.static_range(BS):
            xj = tl.load(x_ptr + base + j, mask=bm, other=0.0).to(tl.float32)
            amax = tl.maximum(amax, tl.abs(xj))
        if NV:
            g = tl.load(g_ptr + b // blocks_per_mat, mask=bm, other=1.0)
            v = tl.minimum(tl.math.div_rn(tl.math.div_rn(amax, 6.0), g), 448.0)
            c0 = _e4m3_code(v)
        else:
            nz = amax > 0
            safe = tl.where(nz, amax, 1.0)
            if MODE == 1:
                r = tl.math.div_rn(safe, 6.0)
                rb = r.to(tl.int32, bitcast=True)
                k = ((rb >> 23) & 0xFF) - 127 + ((rb & 0x7FFFFF) != 0).to(tl.int32)
            else:
                k = ((safe.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 129
            c0 = tl.where(nz, k, 0)
        best_err = tl.zeros((BLK,), dtype=tl.float32)
        best_s = tl.zeros((BLK,), dtype=tl.float32)
        for d in tl.static_range(LO, HI + 1):
            if NV:
                s = _e4m3_value(tl.minimum(tl.maximum(c0 + d, 0), 126)) * g
            else:
                kk = tl.minimum(tl.maximum(c0 + d, -126), 127)
                s = ((kk + 127) << 23).to(tl.float32, bitcast=True)
            safe_s = tl.where(s > 0, s, 1.0)
            err = tl.zeros((BLK,), dtype=tl.float32)
            for j in tl.static_range(BS):
                xj = tl.load(x_ptr + base + j, mask=bm, other=0.0).to(tl.float32)
                y = tl.where(s > 0, _e2m1_mag(tl.math.div_rn(tl.abs(xj), safe_s)), 0.0) * s
                dj = tl.where(xj < 0, -y, y) - xj
                if j == 0:
                    err = dj * dj
                else:
                    err = err + dj * dj
            if d == LO:
                best_err = err
                best_s = s
            else:
                m = err < best_err
                best_err = tl.where(m, err, best_err)
                best_s = tl.where(m, s, best_s)
        safe_s = tl.where(best_s > 0, best_s, 1.0)
        for j in tl.static_range(BS):
            ptr = x_ptr + base + j
            xj = tl.load(ptr, mask=bm, other=0.0).to(tl.float32)
            y = tl.where(best_s > 0, _e2m1_mag(tl.math.div_rn(tl.abs(xj), safe_s)), 0.0) * best_s
            tl.store(ptr, tl.where(xj < 0, -y, y).to(x_ptr.dtype.element_ty), mask=bm)


def fp4_fake_quant_triton_(w: torch.Tensor, fmt: str, blk: int = 128) -> torch.Tensor:
    """In-place FP4 fake quantization of a contiguous CUDA tensor [..., R, K] (bit-exact with fake_quant)."""
    assert HAVE_TRITON and w.is_cuda and w.is_contiguous() and fmt in FP4_FORMATS
    k = w.shape[-1]
    bs = block_size(fmt)
    if k % bs:
        raise ValueError(f"{fmt}: the last dimension {k} is not a multiple of {bs}")
    rows = w.shape[-2] if w.dim() >= 2 else 1
    nv = fmt.startswith("nvfp4")
    g = nvfp4_global_scale(w.reshape(-1, rows, k)).reshape(-1).contiguous() if nv else \
        torch.ones(1, device=w.device)
    n_blocks = w.numel() // bs
    lo, hi = {"nvfp4m": (NVFP4_SEARCH[0], NVFP4_SEARCH[-1]),
              "mxfp4m": (MXFP4_SEARCH[0], MXFP4_SEARCH[-1])}.get(fmt, (0, 0))
    _fp4_fq_kernel[(triton.cdiv(n_blocks, blk),)](
        w, g, n_blocks, rows * k // bs, BS=bs, NV=nv, MODE=1 if fmt == "mxfp4u" else 0, LO=lo, HI=hi, BLK=blk,
        enable_fp_fusion=False)  # mul + add rounded separately, as torch does
    return w


# --------------------------------------------------------------------------- llama.cpp Q4_K_M recipe


def llama_use_more_bits(i_layer: int, n_layers: int) -> bool:
    """llama-quant.cpp use_more_bits: the layers whose ffn_down (attn_v) Q4_K_M stores as Q6_K."""
    return i_layer < n_layers // 8 or i_layer >= 7 * n_layers // 8 or (i_layer - n_layers // 8) % 3 == 2


def llama_q4_k_m_type(kind: str, i_layer: int, n_ffn_down: int) -> str:
    """The llama.cpp Q4_K_M type of a MoE model's (n_expert > 1) weight: ``kind`` in {up, gate, down}
    (routed or shared expert; ``i_layer`` the block index, ``n_ffn_down`` the number of ffn_down tensors
    in the GGUF, e.g. 2 per MoE layer with a shared expert)."""
    if kind == "down" and llama_use_more_bits(i_layer, n_ffn_down):
        return "q6_k"
    return "q4_k"


# --------------------------------------------------------------------------- QAT state

# parameter-name patterns of the QAT targets (Megatron hybrid / GPT names)
TARGET_PATTERNS = {
    "experts": r"\.mlp\.experts\.linear_fc(?P<fc>[12])\.weight\d*$",
    "shared_experts": r"\.mlp\.shared_experts\.linear_fc(?P<fc>[12])\.weight$",
    "attention": r"\.self_attention\.(linear_qkv|linear_proj|linear_q\w*|linear_kv\w*|linear_gate)\.weight$",
    "dense_mlp": r"\.mlp\.linear_fc(?P<fc>[12])\.weight$",
}


@dataclass
class QATState:
    """Process-wide QAT settings (configured once from the arguments; the FSDP gather reads them)."""

    fmt: str = "none"  # q4_k_m | q4_k | sym128 | asym32 | q4_0 | ...
    targets: List[str] = field(default_factory=lambda: ["experts"])
    start_iter: int = 0
    q6k_tensors: str = "skip"  # q4_k_m: the tensors llama.cpp stores as Q6_K: skip | q6_k | q4_k
    n_ffn_down: int = 0
    iteration: int = 0
    _formats: Dict[str, Optional[str]] = field(default_factory=dict)

    @property
    def enabled(self) -> bool:
        return self.fmt not in ("none", "", None)

    def active(self, lookahead: int = 0) -> bool:
        """Whether the forward of iteration ``iteration + lookahead`` runs quantized."""
        return self.enabled and self.iteration + lookahead >= self.start_iter

    def format_of(self, name: str) -> Optional[str]:
        """The fake-quant format of parameter ``name`` (None: not a target)."""
        if name in self._formats:
            return self._formats[name]
        fmt = None
        if self.enabled:
            for tgt in self.targets:
                m = re.search(TARGET_PATTERNS[tgt], name)
                if not m:
                    continue
                fmt = self.fmt
                if self.fmt == "q4_k_m":
                    fc = m.groupdict().get("fc")
                    layer = re.search(r"layers\.(\d+)\.", name)
                    kind = "down" if fc == "2" else "up"
                    fmt = "q4_k"
                    if layer is not None and llama_q4_k_m_type(kind, int(layer.group(1)), self.n_ffn_down) == "q6_k":
                        fmt = {"skip": None, "q6_k": "q6_k", "q4_k": "q4_k"}[self.q6k_tensors]
                break
        self._formats[name] = fmt
        return fmt


STATE = QATState()


def count_ffn_down(hybrid_layer_pattern: Optional[str], num_layers: int, num_moe_experts, shared: bool) -> int:
    """The number of ffn_down tensors in the model's GGUF (llama.cpp's n_ffn_down)."""
    if hybrid_layer_pattern:
        from collections import Counter

        c = Counter(hybrid_layer_pattern.replace("|", ""))
        return c.get("E", 0) * (2 if shared else 1) + c.get("-", 0)
    return num_layers * (2 if (num_moe_experts and shared) else 1)


def configure(args) -> QATState:
    """Set STATE from the Megatron arguments (``--qat-*``)."""
    STATE.fmt = getattr(args, "qat_format", "none") or "none"
    STATE.targets = list(getattr(args, "qat_targets", None) or ["experts"])
    STATE.start_iter = int(getattr(args, "qat_start_iter", 0) or 0)
    STATE.q6k_tensors = getattr(args, "qat_q6k_tensors", "skip") or "skip"
    STATE.n_ffn_down = count_ffn_down(
        getattr(args, "hybrid_layer_pattern", None),
        args.num_layers,
        getattr(args, "num_experts", None),
        bool(getattr(args, "moe_shared_expert_intermediate_size", None)),
    )
    STATE._formats.clear()
    for t in STATE.targets:
        if t not in TARGET_PATTERNS:
            raise ValueError(f"--qat-targets: unknown target {t!r} (one of {sorted(TARGET_PATTERNS)})")
    if STATE.enabled and STATE.fmt != "q4_k_m":
        block_size(STATE.fmt)
    return STATE


def set_iteration(iteration: int) -> None:
    """Called by the training loop before each step (the start-iteration gate). Megatron-FSDP advances it
    by one when it installs the stepped weights (its gathers from then on are the next step's)."""
    STATE.iteration = int(iteration)


def apply_to_params(named: List[tuple], lookahead: int = 0) -> int:
    """Fake-quantize, in place, the target tensors of ``named`` [(name, tensor)] when QAT is active;
    returns the number of tensors changed."""
    if not STATE.active(lookahead):
        return 0
    n = 0
    for name, t in named:
        fmt = STATE.format_of(name)
        if fmt is not None and t.numel():
            fake_quant_(t, fmt)
            n += 1
    return n


def max_q4_k_error_bound(x: torch.Tensor) -> float:
    """A loose bound for tests: |Q4_K(x) - x| <= the sub-block range / 15 * 2 (grid step plus the
    6-bit scale / min quantization)."""
    xb = x.float().reshape(-1, 32)
    return float(((xb.amax(-1) - xb.amin(-1).clamp(max=0)) / 15.0 * 2).max())


__all__ = [
    "QK_K",
    "HAVE_TRITON",
    "FP4_FORMATS",
    "fp4_rows",
    "fp4_dequant_rows",
    "nvfp4_global_scale",
    "fp4_fake_quant_triton_",
    "fake_quant",
    "fake_quant_",
    "block_size",
    "bits_per_weight",
    "q4_k_inplace_offsets",
    "super_block_offsets",
    "llama_use_more_bits",
    "llama_q4_k_m_type",
    "TARGET_PATTERNS",
    "QATState",
    "STATE",
    "configure",
    "set_iteration",
    "apply_to_params",
    "count_ffn_down",
]

