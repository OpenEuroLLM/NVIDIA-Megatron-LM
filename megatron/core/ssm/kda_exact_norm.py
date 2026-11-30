# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""Complex KDA with the key normalization folded into fp32 scalars (--linear-fla-kda-exact-key-norm).

The chunk kernels (fla's and cuDNN's) l2-normalize the key in fp32 and store it in bf16, so the unit key they compute
with has |k|^2 = 1 + delta, delta ~ 1e-3 (up to 6e-3 measured). With beta -> 2 (allow_neg_eigval) the erase term
I - beta k k^T then has the eigenvalue 1 - beta (1 + delta) ~ -(1 + 2 delta): a head that keeps beta at 2 and does not
decay grows its state by ~0.25 % per token until the output reaches 1e34 or inf (v4b CKDA layer 46, 2026-11-30).

Here the kernels get the raw bf16 key k, beta' = beta / d and v' = sqrt(d) v with d = k^T k + eps in fp32 from that
same stored key:  S += beta' k (v' - k^T S)^T = (beta / sqrt(d)) k v^T - (beta / d) k k^T S,  i.e. the exact
unit-key delta rule, now with an erase eigenvalue of exactly 1 - beta for the key the kernel holds. q is normalized as
before (it only reads the state). The state is the same as before in exact arithmetic (final states and decode stay
compatible); the kernels' own l2norm and beta sigmoid are switched off, the sign gauge stays inside them. Gradients
flow through d and the scalings by autograd.
"""

import torch

EPS = 1e-6  # fla's l2norm eps: k / sqrt(k^T k + eps)
_ORIGINAL = None


@torch.compile(dynamic=False)
def _prepare(q, k, v, beta, beta_scale: float):
    """(q / |q|, sqrt(d) v, beta_scale sigmoid(beta) / d) with d = k^T k + eps in fp32 from the bf16 key the kernel
    stores (the sign gauge leaves d unchanged); one fused pass forward and backward (torch.compile)."""
    qf = q.float()
    qn = (qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + EPS)).to(q.dtype)
    d = k.float().square().sum(-1) + EPS
    v_d = (v.float() * d.sqrt().unsqueeze(-1)).to(v.dtype)
    beta_d = torch.sigmoid(beta.float()) * beta_scale / d
    return qn, v_d, beta_d


def exact_norm_chunk_kda(q, k, v, g, beta, use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                         use_gate_in_kernel=False, allow_neg_eigval=False, **kwargs):
    """fla.ops.kda.chunk_kda's contract; the l2norm / sigmoid-in-kernel calls of Complex KDA take the exact-norm
    form, anything else passes through unchanged."""
    if not (use_qk_l2norm_in_kernel and use_beta_sigmoid_in_kernel) or use_gate_in_kernel:
        return _ORIGINAL(q=q, k=k, v=v, g=g, beta=beta, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                         use_beta_sigmoid_in_kernel=use_beta_sigmoid_in_kernel, use_gate_in_kernel=use_gate_in_kernel,
                         allow_neg_eigval=allow_neg_eigval, **kwargs)
    qn, v_d, beta_d = _prepare(q, k, v, beta, 2.0 if allow_neg_eigval else 1.0)
    return _ORIGINAL(q=qn, k=k, v=v_d, g=g, beta=beta_d, use_qk_l2norm_in_kernel=False,
                     use_beta_sigmoid_in_kernel=False, use_gate_in_kernel=False, allow_neg_eigval=False, **kwargs)


def install() -> None:
    """Wrap the chunk_kda that fla's Complex KDA layer calls (after a backend install, before kda_check; idempotent).
    Decode (fused_recurrent_kda) keeps its path: it normalizes the key in fp32 registers (|k|^2 = 1 to ~1e-7)."""
    global _ORIGINAL
    import fla.layers.complex_kda_layer as layer

    if layer.chunk_kda is not exact_norm_chunk_kda:
        _ORIGINAL = layer.chunk_kda
        layer.chunk_kda = exact_norm_chunk_kda
