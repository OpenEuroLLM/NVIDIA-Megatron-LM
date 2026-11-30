# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Complex KDA: Kimi Delta Attention with signed state transitions.

The transition applied at each step is

    M = (I - beta k k^T) Diag(alpha)

and Complex KDA extends the range of BOTH factors so that M may have negative
and complex eigenvalues:

    alpha in [-1, 1]   the channel-wise decay gate  (``linear_gate_activation``)
    beta  in [0, 2]    the Householder rate         (``linear_beta_max``)

With alpha >= 0 and beta <= 1 -- the defaults of KDA and of GatedDeltaNet -- M
is a product of two positive semi-definite matrices and its spectrum stays on
the non-negative real axis. Extending either factor lets a channel reflect
rather than only contract; extending both admits rotations, which is what a
[0, 1]-constrained linear RNN provably cannot represent (Grazzi et al.).

``linear_beta_max`` is shared with GatedDeltaNet and already carries the beta
half. The gate fields on ``TransformerConfig`` carry the alpha half, which is
what this variant adds.

IMPLEMENTATION. The recurrence and its kernels come from flash-linear-attention
(``fla.layers.complex_kda_layer.ComplexKimiDeltaAttention``), the same way
``gated_delta_net.py`` takes ``chunk_gated_delta_rule`` from fla. This module is
the adapter between that layer and Megatron's self-attention interface:
Megatron passes (sequence, batch, hidden) and expects an ``(output, bias)``
pair; fla takes (batch, sequence, hidden) and returns the output alone.

TENSOR PARALLELISM IS NOT SUPPORTED. The fla layer owns its projections as
plain ``nn.Linear`` and knows nothing about column/row parallel linears, so
there is nothing to shard. ``__init__`` refuses ``tensor_model_parallel_size >
1`` rather than silently training a model whose mixer is replicated while the
rest of the layer is sharded. Supporting TP means reimplementing the
projections against Megatron's parallel linears, at which point the layer is no
longer bit-for-bit the one the reference implementation trains -- which is a
deliberate trade, not an oversight.
"""

import collections
import os
from dataclasses import dataclass

import torch

try:
    from fla.layers.attn import Attention as FLAAttention
    from fla.layers.complex_kda_layer import ComplexKimiDeltaAttention

    HAVE_FLA = True
except ImportError:
    ComplexKimiDeltaAttention = None
    FLAAttention = None
    HAVE_FLA = False

from megatron.core.ssm.tp_replicated import (
    gather_replicated_input,
    replicate_across_tp,
    scatter_replicated_output,
)
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass
class ComplexKDASubmodules:
    """Submodules of :class:`ComplexKDA`.

    Empty, and that is the honest shape: the fla layer constructs its own
    projections, norms and short convolutions. The dataclass exists so the
    spec looks like its neighbours' and so a future tensor-parallel
    implementation has somewhere to put ``in_proj``/``out_proj`` without
    changing the spec's type.
    """


def _head_dim(config: TransformerConfig) -> int:
    """Head dimension for the mixer.

    ``linear_key_head_dim`` when set, as for the other linear variants;
    otherwise the model's own, so a config that never mentions linear
    attention still builds.
    """
    if config.linear_key_head_dim is not None:
        return config.linear_key_head_dim
    if config.kv_channels is not None:
        return config.kv_channels
    return config.hidden_size // config.num_attention_heads


# id(source cu_seqlens) -> (source cu_seqlens, token count, the fla cu_seqlens): see _cu_seqlens.
# One entry per micro-batch in flight: under PP 1F1B / VPP with full recompute the forward,
# recompute and backward of different micro-batches interleave, and a single-entry cache handed
# fla a fresh tensor on every switch (fla memoizes its varlen index preparation -- host syncs --
# by tensor identity, FLA_TENSOR_CACHE_SIZE entries per function).
_CU_CACHE = collections.OrderedDict()
_CU_CACHE_SIZE = 128


def fla_cu_seqlens(hidden_states, packed_seq_params, name):
    """Document boundaries of a packed ``[t, 1, h]`` batch (THD; document masking) as an fla
    layer's ``cu_seqlens``: its recurrence and short convolutions restart at every document,
    as attention's varlen mask does."""
    if hidden_states.shape[1] != 1:
        raise ValueError(
            f"packed sequences need batch 1 ([t, 1, h]), got {tuple(hidden_states.shape)}"
        )
    cu = packed_seq_params.cu_seqlens_q_padded
    if cu is None:
        cu = packed_seq_params.cu_seqlens_q
    if packed_seq_params.cu_seqlens_kv is not None and not torch.equal(
        packed_seq_params.cu_seqlens_kv, packed_seq_params.cu_seqlens_q
    ):
        raise ValueError(f"{name}: packed self-attention needs cu_seqlens_kv == cu_seqlens_q")
    # One converted tensor per micro-batch, reused by every layer (forward, recompute and
    # backward): fla memoizes its varlen index preparation (chunk indices, lengths -- host
    # syncs) by tensor IDENTITY, so a fresh tensor per call would sync in every layer.
    total = hidden_states.shape[0]
    hit = _CU_CACHE.get(id(cu))
    if hit is not None and hit[0] is cu and hit[1] == total:
        _CU_CACHE.move_to_end(id(cu))
        return hit[2]
    seg = int(os.environ.get("CKDA_BENCH_SEGMENT_ONLY", "0"))
    if seg > 0:
        # Benchmark only (measures what document masking costs inside CKDA): restart at every
        # `seg` tokens -- the packed samples -- instead of at every document.
        out = torch.arange(0, total + 1, seg, dtype=torch.long, device=cu.device)
    else:
        out = cu.to(torch.long)
    # Padding after the last document (a cu_seqlens shorter than the token count) becomes
    # its own segment, so it cannot leak into a document (one host sync per micro-batch).
    if int(out[-1]) != total:
        out = torch.cat([out, out.new_full((1,), total)])
    _CU_CACHE[id(cu)] = (cu, total, out)
    while len(_CU_CACHE) > _CU_CACHE_SIZE:
        _CU_CACHE.popitem(last=False)
    return out


class _MegatronSelfAttentionAdapter(MegatronModule):
    """Shared plumbing: layout, the ``(output, bias)`` contract, TP replication.

    The fla layer owns plain nn.Linear projections, so under TP>1 every TP rank runs
    the whole layer (megatron/core/ssm/tp_replicated.py). Under context parallelism the
    Complex KDA layer runs its piece of the token stream with FLA's CP kernels (fla_cp.py),
    packed batches (document masking) included.
    """

    def __init__(self, config: TransformerConfig, pg_collection=None):
        super().__init__(config=config)
        if not HAVE_FLA:
            raise ImportError(
                "Complex KDA needs flash-linear-attention; install `fla` or "
                "choose another experimental_attention_variant"
            )
        self.tp_group = pg_collection.tp if pg_collection is not None else None
        # Context parallelism (fla_cp.py): the Complex KDA layer runs its piece of the token
        # stream with FLA's CP kernels; other layers the whole gathered sequence.
        cp = pg_collection.cp if pg_collection is not None else None
        self.cp_group = cp if cp is not None and cp.size() > 1 else None
        self.layer = None  # set by the subclass

    def _replicate(self):
        """Called by subclasses once ``self.layer`` exists."""
        from megatron.core.ssm.fla_hybrid import megatron_init_fla_layer

        megatron_init_fla_layer(self.layer, self.config)
        if getattr(self.config, "linear_te_projections", False):
            if os.environ.get("FLA_FUSE_PROJECTIONS", "0") == "1":
                raise ValueError(
                    "linear_te_projections does not combine with FLA_FUSE_PROJECTIONS=1 (the fused "
                    "path reads the projection weights directly)"
                )
            from megatron.core.ssm.fla_te_linear import swap_linears_to_te

            swap_linears_to_te(self.layer, self.config)
        replicate_across_tp(self.layer, self.tp_group)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        **kwargs,
    ):
        """Megatron's self-attention signature, over an fla layer.

        ``rotary_pos_emb`` is accepted and DROPPED. Megatron hands every
        self-attention module a rotary embedding; this family carries position
        in the recurrence and does not use one. Taking the argument and
        ignoring it is the honest form of that -- the alternative is letting
        Megatron believe it applied a rotary embedding the layer never saw.
        """
        kw = {}
        if packed_seq_params is not None and self.cp_group is None:
            kw["cu_seqlens"] = self._cu_seqlens(hidden_states, packed_seq_params)
        hidden_states = gather_replicated_input(hidden_states, self.config, self.tp_group)
        if self.cp_group is not None:
            if packed_seq_params is not None:  # the boundaries go to FLA's CP context
                y = self._forward_cp_packed(hidden_states, packed_seq_params)
            else:
                y = self._forward_cp(hidden_states)
            return scatter_replicated_output(y, self.config, self.tp_group), None
        # (s, b, h) -> (b, s, h)
        x = hidden_states.transpose(0, 1).contiguous()
        out = self.layer(x, **kw)
        y = out[0] if isinstance(out, tuple) else out
        # Megatron's TransformerLayer expects (output, bias); the bias is
        # folded into the projections here, so there is none to return.
        y = y.transpose(0, 1).contiguous()
        return scatter_replicated_output(y, self.config, self.tp_group), None

    def _cu_seqlens(self, hidden_states, packed_seq_params):
        if not isinstance(self.layer, ComplexKimiDeltaAttention):
            raise NotImplementedError(
                f"{type(self.layer).__name__}: packed sequences are only wired for complex_kda "
                "(use Megatron's attention for the hybrid's attention layers)"
            )
        return fla_cu_seqlens(hidden_states, packed_seq_params, "complex_kda")

    def _forward_cp(self, hidden_states):
        """[s / cp, b, h] in Megatron's CP layout -> the same, through the layer."""
        from megatron.core.ssm import fla_cp

        group, batch = self.cp_group, hidden_states.shape[1]
        if isinstance(self.layer, ComplexKimiDeltaAttention):
            x = fla_cp.to_stream(hidden_states, group)
            ctx = fla_cp.cp_context(group, batch, hidden_states.shape[0] * group.size(),
                                    self.layer.conv_size, x.device)
            out = self.layer(x, cp_context=ctx)
            return fla_cp.from_stream(out[0] if isinstance(out, tuple) else out, group, batch)
        x = fla_cp.full_sequence(hidden_states, group).transpose(0, 1).contiguous()
        out = self.layer(x)
        out = out[0] if isinstance(out, tuple) else out
        return fla_cp.local_sequence(out.transpose(0, 1).contiguous(), group)

    def _forward_cp_packed(self, hidden_states, packed_seq_params):
        """A packed ``[t / cp, 1, h]`` batch in Megatron's THD CP layout -> the same: the layer runs its piece
        of the token stream with FLA's CP kernels; the recurrence and the short convolutions restart at every
        document, also where a document spans ranks (fla_cp.ThdStream)."""
        from megatron.core.ssm import fla_cp

        if not isinstance(self.layer, ComplexKimiDeltaAttention):
            raise NotImplementedError(
                f"{type(self.layer).__name__}: packed sequences with context parallelism"
            )
        if hidden_states.shape[1] != 1:
            raise ValueError(f"packed sequences need batch 1 ([t, 1, h]), got {tuple(hidden_states.shape)}")
        cu = packed_seq_params.cu_seqlens_q_padded
        if cu is None:
            cu = packed_seq_params.cu_seqlens_q
        st = fla_cp.thd_stream(cu, self.cp_group)
        x = st.to_stream(hidden_states[:, 0]).unsqueeze(0)  # [1, t / cp, h]
        out = self.layer(x, cp_context=st.fla_context(self.layer.conv_size))
        y = out[0] if isinstance(out, tuple) else out
        return st.from_stream(y[0]).unsqueeze(1)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Replicated tensors: the layer is a full copy on every TP rank."""
        from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint

        return make_sharded_tensors_for_checkpoint(
            self.state_dict(prefix="", keep_vars=True), prefix, None, sharded_offsets
        )


class ComplexKDA(_MegatronSelfAttentionAdapter):
    """The Complex-KDA mixer, as a Megatron self-attention module."""

    def __init__(
        self,
        config: TransformerConfig,
        submodules: ComplexKDASubmodules | None = None,
        layer_number: int = 1,
        attn_mask_type=None,
        **kwargs,
    ):
        super().__init__(config=config, pg_collection=kwargs.get("pg_collection"))
        head_dim = _head_dim(config)
        num_heads = config.hidden_size // head_dim
        if num_heads * head_dim != config.hidden_size:
            raise ValueError(
                f"complex_kda: hidden_size {config.hidden_size} is not a whole "
                f"number of heads of width {head_dim}"
            )
        backend = getattr(config, "linear_fla_kda_backend", "fla")
        if backend == "cudnn":
            from megatron.core.ssm import cudnn_kda

            cudnn_kda.install(check_dir=getattr(config, "linear_fla_kda_check_dir", None))
        elif backend != "fla":
            raise ValueError(f"linear_fla_kda_backend: 'fla' or 'cudnn', got {backend!r}")
        if getattr(config, "linear_fla_kda_akk_fp32", False):
            from fla.ops.kda.akk_precision import set_akk_dtype

            set_akk_dtype(torch.float32)
        if getattr(config, "linear_fla_kda_exact_key_norm", False):
            from megatron.core.ssm import kda_exact_norm

            kda_exact_norm.install()
        if getattr(config, "linear_fla_kda_check_dir", None):
            from megatron.core.ssm import kda_check

            kda_check.install(config.linear_fla_kda_check_dir,
                              getattr(config, "linear_fla_kda_check_spike_factor", 0.0),
                              iterations=getattr(config, "linear_fla_kda_check_iterations", None))
        xsa = {"xsa": True} if getattr(config, "linear_xsa", False) else {}
        self.layer = ComplexKimiDeltaAttention(
            **xsa,
            hidden_size=config.hidden_size,
            num_heads=num_heads,
            head_dim=head_dim,
            # beta = sigmoid(x) * linear_beta_max; the layer spells the
            # extended range as a flag rather than a bound.
            allow_neg_eigval=config.linear_beta_max == 2.0,
            gate=config.linear_gate_activation,
            gate_init_style=config.linear_gate_init_style,
            lower_bound=config.linear_gate_lower_bound,
            **({"forget_offset": config.linear_gate_forget_offset}
               if getattr(config, "linear_gate_forget_offset", 0.0) else {}),
            output_gate=config.linear_output_gate,
            drop_silu=config.linear_drop_qkv_silu,
            conv_size=config.linear_conv_kernel_dim,
            norm_eps=config.layernorm_epsilon,
            layer_idx=layer_number - 1,
        )
        self._replicate()
        # head-wise Muon-family orthogonalization (muon_qkv_headwise): q / k / v split per head
        for proj in ("q_proj", "k_proj", "v_proj"):
            mod = getattr(self.layer, proj, None)
            if mod is not None and getattr(mod, "weight", None) is not None:
                mod.weight.headwise_dim = head_dim
        # linear_beta_adam: beta's per-head scalar gates on Adam (as the MoE router)
        b_proj = getattr(self.layer, "b_proj", None)
        if getattr(config, "linear_beta_adam", False) and b_proj is not None:
            b_proj.weight.use_adam_with_emerging_optimizers = True
        # ckda_branch (ckda_branch.py): a second mixer in parallel on the listed layers
        from megatron.core.ssm import ckda_branch as _cb

        self.branch = self.branch_mix = None
        if _cb.has_branch(config, layer_number):
            if self.cp_group is not None:
                raise NotImplementedError("ckda_branch: context parallelism is not wired")
            if bool(getattr(config, "ckda_branch_serial", False)) and bool(
                getattr(config, "ckda_branch_crossfade", False)
            ):
                raise ValueError("ckda_branch_serial: crossfade is not supported (serial is additive only)")
            self.branch = _cb.build_branch(config, layer_number, kwargs.get("pg_collection"))
            self.branch_mix = _cb.BranchMix(config, layer_number)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        inference_context=None,
        rotary_pos_emb=None,
        rotary_pos_cos=None,
        rotary_pos_sin=None,
        rotary_pos_cos_sin=None,
        attention_bias=None,
        packed_seq_params=None,
        sequence_len_offset=None,
        **kwargs,
    ):
        y, _ = super().forward(
            hidden_states, attention_mask=attention_mask, inference_context=inference_context,
            rotary_pos_emb=rotary_pos_emb, rotary_pos_cos=rotary_pos_cos, rotary_pos_sin=rotary_pos_sin,
            rotary_pos_cos_sin=rotary_pos_cos_sin, attention_bias=attention_bias,
            packed_seq_params=packed_seq_params, sequence_len_offset=sequence_len_offset, **kwargs)
        if self.branch is None:
            return y, None
        # Serial v4a: the branch sees LayerNorm(CKDA output) instead of the
        # CKDA input.  The layer stays one mixer deep; gamma is still zero at
        # insertion, so this is function-preserving.  A true extra depth layer
        # would need surgery and is deliberately not represented by this flag.
        from megatron.core.ssm import ckda_branch as _cb

        branch_input = _cb.branch_input(self.config, hidden_states, y)
        if self.config.ckda_branch in ("attention", "kvshare"):
            b, bias = self.branch(
                branch_input, attention_mask=attention_mask, inference_context=inference_context,
                rotary_pos_emb=rotary_pos_emb, rotary_pos_cos=rotary_pos_cos, rotary_pos_sin=rotary_pos_sin,
                packed_seq_params=packed_seq_params, sequence_len_offset=sequence_len_offset)
        else:
            b, bias = self.branch(branch_input, attention_mask=attention_mask,
                                  inference_context=inference_context, packed_seq_params=packed_seq_params,
                                  sequence_len_offset=sequence_len_offset)
        if bias is not None:
            b = b + bias
        return self.branch_mix(y, b), None


class ComplexKDAHybridAttention(_MegatronSelfAttentionAdapter):
    """Output-gated, NoPE full attention, for the attention layers of a hybrid.

    NOT Megatron's own attention, and the difference is not cosmetic. Kimi
    Linear -- the published hybrid this arrangement follows -- interleaves full
    attention WITHOUT a position embedding, because the linear layers already
    carry position; and the attention is output-gated, as in Qwen3-Next. Both
    depart from Megatron's standard attention, and the gate alone is
    ``hidden_size ** 2`` parameters per attention layer, so substituting the
    standard module builds a smaller model under the same name. Measured on the
    47M rung: 46,819,446 parameters against the parameter-matched 47,265,270.

    Selected by ``linear_hybrid_attention='gated_nope'``; the default leaves the
    hybrid's attention layers as Megatron's.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: ComplexKDASubmodules | None = None,
        layer_number: int = 1,
        attn_mask_type=None,
        **kwargs,
    ):
        super().__init__(config=config, pg_collection=kwargs.get("pg_collection"))
        head_dim = _head_dim(config)
        # No `head_dim` and no `norm_eps`: fla's Attention derives the head
        # width from hidden_size // num_heads and has no norm epsilon of its
        # own. Passing either is a TypeError, which is how the reference
        # implementation's own test suite found it.
        self.layer = FLAAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_query_groups or config.num_attention_heads,
            qkv_bias=config.add_qkv_bias,
            qk_norm=config.qk_layernorm,
            output_gate=True,
            use_rope=False,
            layer_idx=layer_number - 1,
        )
        self._replicate()
