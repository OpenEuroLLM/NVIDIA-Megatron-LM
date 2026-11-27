# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Engram: conditional memory via hashed n-gram lookup (HybridModel symbol `N`).

Cheng et al., "Conditional Memory via Scalable Lookup: A New Axis of Sparsity for
Large Language Models" (arXiv:2601.07372). Per token t an Engram layer

1. maps the token ids to canonical ids (optional ``engram_token_map``: NFKC +
   lowercasing collapses surface variants),
2. hashes every suffix n-gram ``(x'_{t-n+1}, ..., x'_t)``, n in ``engram_ngram_orders``,
   with ``engram_num_heads`` multiplicative-XOR hash heads into tables of prime size,
3. concatenates the rows into ``e_t`` and fuses it into the residual stream:

    k = W_K e,  v = W_V e,  alpha = sigmoid(RMSNorm(h) . RMSNorm(k) / sqrt(d))
    v~ = alpha * v,  Y = SiLU(causal_conv(v~)) + v~,  h <- h + Y

   with a depthwise causal conv (kernel ``engram_conv_kernel_size``, dilation = the
   largest n-gram order) initialised to zero.

The lookup addresses depend on the token ids alone, so the tables can live off the
GPU at inference. Here they are trained on the GPU: under tensor parallelism the
rows of the (concatenated) table are sharded like a vocab-parallel embedding (masked
local lookup, then all-reduce); the small projections, norms and conv are replicated
across TP ranks (tp_replicated.py) and the layer runs on the whole sequence, so it
also works with sequence parallelism. Under context parallelism Engram gathers the
whole sequence (see ``cp_group``); a packed batch under CP is split instead: each rank computes
its contiguous piece of the token stream from a short halo (``_forward_cp_packed``). Packed
batches (document masking: THD, ``[t, 1, h]``) restart the n-grams and the causal conv at
every document: a token's history never reaches into the previous document, exactly as
at the sequence start.

The table parameters carry ``is_engram_table`` so the optimizer can give them their
own learning-rate multiplier and no weight decay (``engram_lr_mult``).
"""

import math
from typing import Optional

import numpy as np
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.ssm.tp_replicated import (
    gather_replicated_input,
    replicate_across_tp,
    scatter_replicated_output,
)
from megatron.core.tensor_parallel import get_cuda_rng_tracker
from megatron.core.tensor_parallel.mappings import reduce_from_tensor_model_parallel_region
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.utils import (
    ensure_metadata_has_dp_cp_group,
    make_sharded_tensors_for_checkpoint,
)

# Rows of the concatenated table are padded to a multiple of this, independent of the
# TP size, so a checkpoint's global table shape does not change with the parallelism.
_ROW_ALIGN = 4096
# Fixed seed of the hash multipliers: part of the model definition, not of training.
_HASH_SEED = 0x5EED_E46A
# Fixed seeds of the sign hash (engram_sign_hash): its multipliers and its +-1 table.
_SIGN_HASH_SEED = 0x516E_0BAD
_SIGN_TABLE_SEED = 0x516E_7AB1
# Offset of the auxiliary lookups' hash / sign-hash seeds (engram_aux_ngram_orders).
_AUX_SEED_OFFSET = 0xA0C5
# A token-id offset so that the "before the sequence start" filler (0) is distinct.
_PAD_ID = 0



def engram_output_scale(config, layer_number: Optional[int] = None) -> float:
    """The factor on the Engram layers' output (recall surgery, docs/recall_surgery_ambitious.md): 1 before
    ``engram_output_scale_start``, then linear to ``engram_output_scale`` over ``engram_output_scale_ramp``
    steps (0: at once). The iteration is the training loop's or, when later, the loaded checkpoint's
    (ckda_branch.current_iteration), so an eval-only run of a checkpoint sees that checkpoint's scale.
    ``engram_output_scale_layers`` (0-based decoder indices) restricts it to those layers: the Engram layer
    ``layer_number`` (1-based, as the hybrid stack numbers its layers) outside the list keeps 1."""
    target = float(getattr(config, "engram_output_scale", 1.0))
    if target == 1.0:
        return 1.0
    layers = getattr(config, "engram_output_scale_layers", None)
    if layers is not None:
        if layer_number is None:
            raise ValueError("engram_output_scale_layers needs the Engram layer's layer_number")
        if (int(layer_number) - 1) not in {int(i) for i in layers}:
            return 1.0
    from megatron.core.ssm.ckda_branch import current_iteration

    it = current_iteration()
    start = int(getattr(config, "engram_output_scale_start", 0))
    ramp = int(getattr(config, "engram_output_scale_ramp", 0))
    if it is None:  # no training loop (tests, inference): the target
        return target
    t = it - start
    if t <= 0:
        return 1.0
    if ramp <= 0 or t >= ramp:
        return target
    return 1.0 + (target - 1.0) * t / ramp

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def engram_aux_num_heads(config: TransformerConfig) -> int:
    return getattr(config, "engram_aux_num_heads", 0) or config.engram_num_heads


def engram_aux_orders(config: TransformerConfig) -> list[int]:
    return list(getattr(config, "engram_aux_ngram_orders", None) or [])


def engram_table_sizes(config: TransformerConfig) -> list[int]:
    """Distinct primes, one per lookup in lookup order: >= engram_table_size for every (order,
    head) of the main lookups, then >= engram_aux_table_size for the auxiliary ones (distinct
    from the main primes). The main sizes do not depend on the auxiliary lookups."""
    sizes, candidate = [], config.engram_table_size
    for _ in range(len(config.engram_ngram_orders) * config.engram_num_heads):
        while not _is_prime(candidate):
            candidate += 1
        sizes.append(candidate)
        candidate += 1
    aux = len(engram_aux_orders(config)) * engram_aux_num_heads(config)
    candidate = getattr(config, "engram_aux_table_size", 0) or config.engram_table_size
    used = set(sizes)
    for _ in range(aux):
        while not _is_prime(candidate) or candidate in used:
            candidate += 1
        sizes.append(candidate)
        used.add(candidate)
        candidate += 1
    return sizes


def engram_hash_multipliers(
    config: TransformerConfig,
    layer_number: Optional[int] = None,
    seed: int = _HASH_SEED,
    aux: bool = False,
) -> torch.Tensor:
    """[orders * heads, max_order] odd int64 multipliers (< 2**31), deterministic; per
    layer under ``engram_hash_per_layer``. ``seed``: the row hash's, or the sign hash's.
    ``aux``: the auxiliary lookups' (engram_aux_ngram_orders), from their own seed."""
    if config.engram_hash_per_layer:
        seed += 10007 * int(layer_number or 0)
    if aux:
        seed += _AUX_SEED_OFFSET
        orders, heads = engram_aux_orders(config), engram_aux_num_heads(config)
    else:
        orders, heads = config.engram_ngram_orders, config.engram_num_heads
    rng = np.random.default_rng(seed)
    mult = rng.integers(1 << 20, 1 << 31, size=(len(orders) * heads, max(orders)))
    return torch.from_numpy(mult | 1).to(torch.int64)


def engram_hash_layer_number(
    config: TransformerConfig, layer_number: Optional[int]
) -> Optional[int]:
    """The layer number the n-gram hash seeds use.

    ``V`` layers (``kv_share_layers``) are insertions: they add depth without renumbering
    the layers after them. An Engram layer behind inserted V layers keeps the hash
    multipliers of its pre-insertion position, so the stitched model stays
    function-preserving (docs/recall_surgery_ambitious.md §22: the second Engram layer
    moves from layer_number 50 to 53, and its seeds must stay those of 50).
    """
    if layer_number is None:
        return None
    index = int(layer_number) - 1
    inserted = {int(i) for i in (getattr(config, "kv_share_layers", None) or [])}
    return index - sum(1 for i in inserted if i < index) + 1


def engram_sign_table(config: TransformerConfig) -> torch.Tensor:
    """The fixed +-1 table of ``engram_sign_hash``: [engram_sign_table_size, embed_dim]."""
    rng = np.random.default_rng(_SIGN_TABLE_SEED)
    bits = rng.integers(0, 2, size=(config.engram_sign_table_size, config.engram_embed_dim))
    return torch.from_numpy(2.0 * bits - 1.0).to(torch.float32)


def document_positions(cu_seqlens: torch.Tensor, total: int) -> torch.Tensor:
    """Position of every token of a packed sequence within its document: ``[total]``.

    ``cu_seqlens`` are the document boundaries (``[docs + 1]``, starting at 0); tokens past
    the last boundary (padding) continue the last document. On the device, no host sync.
    """
    cu = cu_seqlens.to(torch.int64)
    idx = torch.arange(total, device=cu.device)
    doc = torch.searchsorted(cu[1:], idx, right=True).clamp_(max=cu.numel() - 2)
    return idx - cu[doc]


def engram_hash(
    token_ids: torch.Tensor,
    orders: list[int],
    num_heads: int,
    multipliers: torch.Tensor,
    sizes: list[int],
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Row index per (order, head) of every suffix n-gram: [b, s] -> [b, s, orders*heads].

    ``h = XOR_i (x_{t-i} + 1) * a_i`` over the last n tokens, then ``h mod M``. Positions
    before the sequence start -- or, with ``positions`` (``[b, s]``, the position within the
    document, see :func:`document_positions`), before the document start -- contribute the
    filler 0. Products stay below 2**52, so the int64 arithmetic never overflows.
    """
    b, s = token_ids.shape
    shifted = token_ids.to(torch.int64) + 1
    # history[i] = x_{t-i} + 1, zero before the start
    history = [shifted] + [
        F.pad(shifted, (i, 0), value=_PAD_ID)[:, :s] for i in range(1, max(orders))
    ]
    if positions is not None:
        history = [hist.masked_fill(positions < i, _PAD_ID) for i, hist in enumerate(history)]
    out = []
    lookup = 0
    for n in orders:
        for _ in range(num_heads):
            h = torch.zeros_like(shifted)
            for i in range(n):
                h = h ^ (history[i] * multipliers[lookup, i])
            out.append(torch.remainder(h, sizes[lookup]))
            lookup += 1
    return torch.stack(out, dim=-1)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(x.dtype)


class _GateTerms(nn.Module):
    """The optional scalars of the Engram gates, one per gate: ``query_mix`` (lambda of
    ``engram_branch_query="learned"``, from 0), ``scale`` (``engram_gate_scale``, from 1) and
    ``logit_scale`` (``engram_gate_logit_scale``, from 1, applied before the signed square root)."""

    def __init__(self, n_gates: int, query_mix: bool, scale: bool, logit_scale: bool, device):
        super().__init__()
        self.query_mix = nn.Parameter(torch.zeros(n_gates, device=device)) if query_mix else None
        self.scale = nn.Parameter(torch.ones(n_gates, device=device)) if scale else None
        self.logit_scale = nn.Parameter(torch.ones(n_gates, device=device)) if logit_scale else None


class EngramLayer(MegatronModule):
    """One Engram memory layer: ``h + Engram(h, token_ids)``.

    The stack hands it the token ids through ``set_input_ids`` before each forward
    (HybridStack does this for every `N` position).
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules=None,
        layer_number: Optional[int] = None,
        pg_collection: Optional[ProcessGroupCollection] = None,
        **kwargs,
    ):
        super().__init__(config)
        assert pg_collection is not None, "pg_collection must be provided for EngramLayer"
        # Context parallelism: the n-gram hash and the causal conv need the history across
        # the (load-balanced) CP chunks, so Engram runs on the gathered sequence and keeps
        # this rank's chunks (fla_cp.py; its compute is not split over CP).
        self.cp_group = pg_collection.cp if pg_collection.cp.size() > 1 else None
        self.config = config
        self.layer_number = layer_number
        # The hash seeds, pinned across layer insertions (engram_hash_layer_number). The
        # output scale and the metrics keep the layer's own stack position.
        hash_layer_number = engram_hash_layer_number(config, layer_number)
        self.tp_group = pg_collection.tp
        tp_size, tp_rank = self.tp_group.size(), self.tp_group.rank()

        self.orders = list(config.engram_ngram_orders)
        self.num_heads = config.engram_num_heads
        self.aux_orders = engram_aux_orders(config)
        self.aux_heads = engram_aux_num_heads(config) if self.aux_orders else 0
        self.n_main = len(self.orders) * self.num_heads
        self.embed_dim = config.engram_embed_dim
        self.sizes = engram_table_sizes(config)  # main lookups, then the auxiliary ones
        offsets = np.cumsum([0] + self.sizes[:-1])
        self.register_buffer(
            "row_offsets", torch.tensor(offsets, dtype=torch.int64), persistent=False
        )
        self.register_buffer(
            "hash_mult", engram_hash_multipliers(config, hash_layer_number), persistent=False
        )
        if config.engram_sign_hash:
            self.register_buffer(
                "sign_mult",
                engram_hash_multipliers(config, hash_layer_number, seed=_SIGN_HASH_SEED),
                persistent=False,
            )
            self.register_buffer("sign_table", engram_sign_table(config), persistent=False)
        token_map = None
        if config.engram_token_map is not None:
            token_map = torch.from_numpy(np.load(config.engram_token_map).astype(np.int64))
        self.register_buffer("token_map", token_map, persistent=False)
        if self.aux_orders:
            self.register_buffer(
                "aux_hash_mult", engram_hash_multipliers(config, hash_layer_number, aux=True),
                persistent=False,
            )
            if config.engram_sign_hash:
                self.register_buffer(
                    "aux_sign_mult",
                    engram_hash_multipliers(config, hash_layer_number, seed=_SIGN_HASH_SEED, aux=True),
                    persistent=False,
                )
            aux_map = None
            if getattr(config, "engram_aux_token_map", None) is not None:
                aux_map = torch.from_numpy(np.load(config.engram_aux_token_map).astype(np.int64))
            self.register_buffer("aux_token_map", aux_map, persistent=False)

        rows = sum(self.sizes)
        device = torch.cuda.current_device()
        self.sharded = config.engram_table_parallel == "dp"
        if self.sharded:
            # Rows sharded over every rank of the stage, looked up with all-to-all and
            # updated from sparse row gradients (engram_sharded.py).
            if not config.engram_table_fp32:
                raise ValueError("engram_table_parallel='dp' keeps the tables in fp32")
            group = getattr(pg_collection, "tp_dp_cp", None)
            if group is None:  # migration fallback: collections built before tp_dp_cp
                from megatron.core import parallel_state

                group = parallel_state.get_tensor_and_data_parallel_group(
                    with_context_parallel=True
                )
            self.shard_group = group
            self.shard_size, self.shard_rank = group.size(), group.rank()
            self.total_rows = rows  # exact: the global shape never depends on the layout
            from megatron.core.ssm.engram_sharded import balanced_row_range

            self.row_start, row_end = balanced_row_range(rows, self.shard_rank, self.shard_size)
            self.rows_per_rank = row_end - self.row_start
            # Not a DDP parameter: its gradient arrives sparse, on its owner only.
            self.table = nn.Parameter(
                torch.empty(self.rows_per_rank, self.embed_dim, device=device), requires_grad=False
            )
            # A plain attribute, not a buffer: Float16Module's cast must not touch it.
            if os.environ.get("ENGRAM_SPARSE_GRAD", "0") == "1":
                # only the touched rows' gradients (4 B per table parameter less)
                from megatron.core.ssm.engram_sharded import SparseRowGrad

                self.table_grad = SparseRowGrad(self.rows_per_rank, self.embed_dim, device)
            else:
                self.table_grad = torch.zeros_like(self.table, dtype=torch.float32)
            self.table.engram_sharded_table = True
            self.table.engram_grad = self.table_grad
            # the row layout, for the fsdp_dtensor checkpoint of a table hidden from Megatron-FSDP
            self.table._engram_rows = (self.total_rows, self.shard_group)
        else:
            # Concatenated table, rows sharded across TP like a vocab-parallel embedding.
            self.total_rows = int(math.ceil(rows / _ROW_ALIGN) * _ROW_ALIGN)
            assert self.total_rows % tp_size == 0, (self.total_rows, tp_size)
            self.rows_per_rank = self.total_rows // tp_size
            self.row_start = tp_rank * self.rows_per_rank
            table_dtype = torch.float32 if config.engram_table_fp32 else config.params_dtype
            self.table = nn.Parameter(
                torch.empty(self.rows_per_rank, self.embed_dim, device=device, dtype=table_dtype)
            )
            setattr(self.table, "tensor_model_parallel", True)
            setattr(self.table, "partition_dim", 0)
            setattr(self.table, "partition_stride", 1)
        setattr(self.table, "is_engram_table", True)

        mem_dim = self.embed_dim * len(self.sizes)
        h = config.hidden_size
        self.key_proj = nn.Linear(mem_dim, h, bias=False, device=device, dtype=config.params_dtype)
        self.value_proj = nn.Linear(
            mem_dim, h, bias=False, device=device, dtype=config.params_dtype
        )
        self.hidden_norm = _RMSNorm(h, float(getattr(config, "engram_gate_query_eps", config.layernorm_epsilon))).to(device)
        self.key_norm = _RMSNorm(h, config.layernorm_epsilon).to(device)
        # engram_branch_gates: the key projections and norms of mHC streams 1 .. n - 1 (stream 0 has
        # the ones above, so a checkpoint without per-stream gates loads after copying them in).
        self.branch_gates = bool(getattr(config, "engram_branch_gates", False))
        self.n_gates = config.mhc_expansion_rate if self.branch_gates else 1
        self.branch_query = getattr(config, "engram_branch_query", "read")
        if self.branch_query not in ("read", "stream", "learned"):
            raise ValueError(f"engram_branch_query: read, stream or learned, got {self.branch_query!r}")
        extra = range(self.n_gates - 1)
        self.key_proj_extra = nn.ModuleList(
            nn.Linear(mem_dim, h, bias=False, device=device, dtype=config.params_dtype)
            for _ in extra
        )
        self.hidden_norm_extra = nn.ModuleList(
            _RMSNorm(h, config.layernorm_epsilon).to(device) for _ in extra
        )
        self.key_norm_extra = nn.ModuleList(
            _RMSNorm(h, config.layernorm_epsilon).to(device) for _ in extra
        )
        self.gate_terms = _GateTerms(
            self.n_gates,
            query_mix=self.branch_gates and self.branch_query == "learned",
            scale=bool(getattr(config, "engram_gate_scale", False)),
            logit_scale=bool(getattr(config, "engram_gate_logit_scale", False)),
            device=device,
        )
        self.conv_norm = (
            _RMSNorm(h, config.layernorm_epsilon).to(device) if config.engram_conv_prenorm else None
        )
        self.kernel_size = config.engram_conv_kernel_size
        self.dilation = max(self.orders)
        self.conv1d = nn.Conv1d(
            h,
            h,
            kernel_size=self.kernel_size,
            groups=h,
            bias=False,
            dilation=self.dilation,
            device=device,
            dtype=config.params_dtype,
        )
        self.reset_parameters()
        # Everything but the table is one full copy per TP rank.
        for module in (
            self.key_proj,
            self.value_proj,
            self.hidden_norm,
            self.key_norm,
            self.key_proj_extra,
            self.hidden_norm_extra,
            self.key_norm_extra,
            self.gate_terms,
            self.conv1d,
            *([self.conv_norm] if self.conv_norm is not None else []),
        ):
            replicate_across_tp(module, self.tp_group)
        self._input_ids = None
        self._step_lookup = None  # see prefetch_step_lookup
        self._step_groups = None  # ENGRAM_STEP_GROUP: see stash_step_groups
        # mHC / Block AttnRes / nGPT replace `h + Engram(h)` (residual_scheme_adapter.py).
        from megatron.core.transformer.residual_scheme_adapter import (
            ResidualSchemeAdapter,
            residual_scheme_active,
        )

        self.residual_scheme = (
            ResidualSchemeAdapter(config, layer_number) if residual_scheme_active(config) else None
        )
        self._depth_state = None
        # Under Linear Depth Memory (no streams: an mHC checkpoint converted by mhc_to_ldm.py) every stream's gate
        # query is the layer input and the layer writes the mean of its n gated outputs -- the averaged gates; with
        # all n gates alike that is the single-gate layer.
        self._branch_mean = self.branch_gates and bool(getattr(config, "depth_memory", False))
        if self.branch_gates and not self._branch_mean:
            from megatron.core.transformer.mhc import MHCMixer

            mixer = getattr(self.residual_scheme, "mhc_mixer", None)
            if not isinstance(mixer, MHCMixer) or config.mhc_lerp:
                raise ValueError("engram_branch_gates needs dense mHC without mhc_lerp, or depth_memory")
            if self.cp_group is not None:
                raise NotImplementedError("engram_branch_gates with context parallelism")

    def _apply(self, fn, recurse=True):
        """Keep an fp32 table (``engram_table_fp32``) through the model's bf16/fp16 cast.

        Float16Module converts the whole model with ``module.bfloat16()``; a dtype
        conversion is detected by probing ``fn`` and then applied to everything but
        the table, which only follows device moves.
        """
        if not self.config.engram_table_fp32 or "table" not in self._parameters:
            return super()._apply(fn, recurse)
        probe = fn(torch.zeros(1, dtype=torch.float32, device=self.table.device))
        if probe.dtype == torch.float32:
            return super()._apply(fn, recurse)
        table = self._parameters.pop("table")
        try:
            super()._apply(fn, recurse)
        finally:
            if table.device != probe.device:
                table.data = table.data.to(probe.device)
            self._parameters["table"] = table
        return self

    def reset_parameters(self):
        if not self.config.perform_initialization:
            return
        if self.sharded:
            # Every shard draws its own rows (the model-parallel RNG is shared across DP).
            gen = torch.Generator(device=self.table.device)
            gen.manual_seed(1_000_003 * int(self.layer_number or 0) + 7919 * self.shard_rank + 17)
            with torch.no_grad():
                self.table.normal_(mean=0.0, std=self.config.init_method_std, generator=gen)
        else:
            with get_cuda_rng_tracker().fork():  # different rows on every TP rank
                nn.init.normal_(self.table, mean=0.0, std=self.config.init_method_std)
        self.config.init_method(self.key_proj.weight)
        for proj in self.key_proj_extra:
            self.config.init_method(proj.weight)
        self.config.output_layer_init_method(self.value_proj.weight)
        nn.init.zeros_(self.conv1d.weight)  # starts as Y = v~

    def _lookup_rows(self, ids, positions=None, sign: bool = False):
        """[b, s] token ids -> [b, s, L] rows of every lookup, WITHOUT the row offsets: the main
        lookups (engram_token_map ids, their multipliers and sizes), then the auxiliary ones
        (engram_aux_token_map ids, their own multipliers and sizes). ``sign``: the sign hash's
        rows into the fixed sign table instead."""
        mapped = ids if self.token_map is None else self.token_map[ids]
        if sign:
            mult, sizes = self.sign_mult, [self.config.engram_sign_table_size] * self.n_main
        else:
            mult, sizes = self.hash_mult, self.sizes[: self.n_main]
        rows = engram_hash(mapped, self.orders, self.num_heads, mult, sizes, positions=positions)
        if not self.aux_orders:
            return rows
        aux_ids = ids if self.aux_token_map is None else self.aux_token_map[ids]
        n_aux = len(self.aux_orders) * self.aux_heads
        if sign:
            mult, sizes = self.aux_sign_mult, [self.config.engram_sign_table_size] * n_aux
        else:
            mult, sizes = self.aux_hash_mult, self.sizes[self.n_main :]
        aux = engram_hash(aux_ids, self.aux_orders, self.aux_heads, mult, sizes, positions=positions)
        return torch.cat([rows, aux], dim=-1)

    def step_lookup_supported(self) -> bool:
        """The step-level lookup (engram_sharded.py): sharded tables, TP 1, no CP."""
        return self.sharded and self.tp_group.size() == 1 and self.cp_group is None

    def _hashed_rows(self, ids, cu):
        ids = ids.reshape(1, -1)
        positions = document_positions(cu.to(ids.device).reshape(-1), ids.shape[1]).unsqueeze(0)
        rows = self._lookup_rows(ids, positions)
        return (rows + self.row_offsets).reshape(-1), (ids.data_ptr(), ids.numel())

    def stash_step_groups(self, tokens_list, cu_seqlens_list, group_size: int) -> None:
        """ENGRAM_STEP_GROUP=G: the step lookup in groups of G micro-batches (the whole-step
        lookup holds every row + fp32 gradient of the step: ~6 GiB at 32 x 32k tokens). A group's
        rows are exchanged at the first forward that needs them; its row gradients go to their
        owners after the last of its micro-batches' backwards. The DP ranks of a stage run the
        same schedule, so the exchanges match."""
        groups = []
        for start in range(0, len(tokens_list), group_size):
            groups.append(
                {
                    "batches": list(
                        zip(
                            tokens_list[start : start + group_size],
                            cu_seqlens_list[start : start + group_size],
                        )
                    ),
                    "lookup": None,
                    "remaining": None,
                }
            )
        key_to_group = {}
        for g in groups:
            for ids, _ in g["batches"]:
                key_to_group[(ids.reshape(1, -1).data_ptr(), ids.numel())] = g
        self._step_groups = key_to_group
        if os.environ.get("ENGRAM_ASYNC_GROUPS", "0") == "1":
            # every group's rows now, all exchange plans in one host sync, group 0 in flight
            from megatron.core.ssm.engram_sharded import plan_group_exchanges

            for g in groups:
                self._group_rows(g)
            plans = plan_group_exchanges(self, [g["uniq"] for g in groups])
            for i, (g, plan) in enumerate(zip(groups, plans)):
                g["plan"], g["next"] = plan, groups[i + 1] if i + 1 < len(groups) else None
            self._start_group_exchange(groups[0])
        from megatron.core.ssm.engram_sharded import PENDING_STEP_LOOKUPS

        PENDING_STEP_LOOKUPS.append(self)

    def _group_rows(self, group):
        """A group's sorted unique rows and each micro-batch's inverse index."""
        rows_all, keys, sizes = [], [], []
        for ids, cu in group["batches"]:
            rows, key = self._hashed_rows(ids, cu)
            rows_all.append(rows)
            sizes.append(rows.numel())
            keys.append(key)
        uniq, inverse = torch.unique(torch.cat(rows_all), return_inverse=True)
        group["uniq"], group["inverse"] = uniq, dict(zip(keys, inverse.split(sizes)))

    def _start_group_exchange(self, group):
        from megatron.core.ssm.engram_sharded import GroupExchange

        if group is not None and group.get("exchange") is None and group["batches"]:
            group["exchange"] = GroupExchange(
                self, group["uniq"], group["plan"], self.config.params_dtype
            )

    def _group_lookup(self, group):
        """Exchange a stashed group's rows (once)."""
        from megatron.core.ssm.engram_sharded import exchange_rows

        if "plan" in group:  # ENGRAM_ASYNC_GROUPS: in flight since the previous group
            self._start_group_exchange(group)
            exchange = group["exchange"]
            values = exchange.wait()
            group["lookup"] = {
                "values": values,
                "grad": torch.zeros(values.shape[0], self.embed_dim, dtype=torch.float32,
                                    device=values.device),
                "exchange": exchange,
                "inverse": group.pop("inverse"),
            }
            group["remaining"] = len(group["batches"])
            self._start_group_exchange(group["next"])  # one group ahead
            return
        rows_all, keys, sizes = [], [], []
        for ids, cu in group["batches"]:
            rows, key = self._hashed_rows(ids, cu)
            rows_all.append(rows)
            sizes.append(rows.numel())
            keys.append(key)
        uniq, inverse = torch.unique(torch.cat(rows_all), return_inverse=True)
        values, state = exchange_rows(self, uniq, self.config.params_dtype)
        grad = torch.zeros(uniq.numel(), self.embed_dim, dtype=torch.float32, device=values.device)
        group["lookup"] = {
            "values": values,
            "grad": grad,
            "state": state,
            "inverse": dict(zip(keys, inverse.split(sizes))),
        }
        group["remaining"] = len(group["batches"])

    def _group_backward_done(self, group):
        group["remaining"] -= 1
        if group["remaining"] == 0:
            self._flush_group(group)

    def _flush_group(self, group):
        from megatron.core.ssm.engram_sharded import exchange_grads

        lookup, group["lookup"] = group["lookup"], None
        if lookup is not None and "exchange" in lookup:
            lookup["exchange"].flush_grads(lookup["grad"], self.config.params_dtype)
            group["exchange"] = None
        elif lookup is not None:
            exchange_grads(self, lookup["state"], lookup["grad"], self.config.params_dtype)
        group["batches"] = []  # done: nothing of it is looked up again this step

    def prefetch_step_lookup(self, tokens_list, cu_seqlens_list) -> None:
        """Fetch every row this step's micro-batches look up (packed ``[1, T]`` token tensors and
        their cu_seqlens), deduplicated, in one exchange; each micro-batch's forward then gathers
        locally (keyed by its token tensor) and the row gradients go to their owners at
        flush_step_lookup (EngramTableOptimizer.prepare_grads)."""
        from megatron.core.ssm.engram_sharded import PENDING_STEP_LOOKUPS, exchange_rows

        rows_all, keys, sizes = [], [], []
        for ids, cu in zip(tokens_list, cu_seqlens_list):
            ids = ids.reshape(1, -1)
            positions = document_positions(cu.to(ids.device).reshape(-1), ids.shape[1]).unsqueeze(0)
            rows = (self._lookup_rows(ids, positions) + self.row_offsets).reshape(-1)
            rows_all.append(rows)
            sizes.append(rows.numel())
            keys.append((ids.data_ptr(), ids.numel()))
        uniq, inverse = torch.unique(torch.cat(rows_all), return_inverse=True)
        values, state = exchange_rows(self, uniq, self.config.params_dtype)
        grad = torch.zeros(uniq.numel(), self.embed_dim, dtype=torch.float32, device=values.device)
        self._step_lookup = {
            "values": values,
            "grad": grad,
            "state": state,
            "inverse": dict(zip(keys, inverse.split(sizes))),
        }
        PENDING_STEP_LOOKUPS.append(self)

    def flush_step_lookup(self) -> None:
        """The step's row gradients -> their owners' table_grad (one exchange)."""
        from megatron.core.ssm.engram_sharded import exchange_grads

        step, self._step_lookup = self._step_lookup, None
        if step is not None:
            exchange_grads(self, step["state"], step["grad"], self.config.params_dtype)
        groups, self._step_groups = self._step_groups, None
        if groups:  # a group whose backwards did not all run (none expected): flush it now
            for group in {id(g): g for g in groups.values()}.values():
                if group["lookup"] is not None:
                    self._flush_group(group)
                elif group.get("exchange") is not None:  # issued, never looked up
                    group["exchange"].wait()
                    group["exchange"] = None

    def set_input_ids(self, input_ids: Optional[torch.Tensor]) -> None:
        """Token ids [b, s] of the current micro-batch (set by HybridStack)."""
        self._input_ids = input_ids

    def _memory(
        self, input_ids: torch.Tensor, positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """e_t for every position: [b, s] -> [s, b, lookups * embed_dim], full on every rank.
        ``positions`` ([b, s], within the document) restart the n-grams at documents."""
        groups = self._step_groups
        if groups is not None:
            group = groups.get((input_ids.data_ptr(), input_ids.numel()))
            if group is not None and group["batches"]:
                if group["lookup"] is None:
                    self._group_lookup(group)
                from megatron.core.ssm.engram_sharded import StepRowGather

                lookup = group["lookup"]
                grad_on = torch.is_grad_enabled()
                anchor = torch.zeros((), device=input_ids.device, requires_grad=grad_on)
                emb = StepRowGather.apply(
                    anchor,
                    lookup["values"],
                    lookup["grad"],
                    lookup["inverse"][(input_ids.data_ptr(), input_ids.numel())],
                    (lambda g=group: self._group_backward_done(g)) if grad_on else None,
                )
                b, s = input_ids.shape
                return emb.reshape(b, s, -1).transpose(0, 1)
        step = self._step_lookup
        if step is not None:
            inverse = step["inverse"].get((input_ids.data_ptr(), input_ids.numel()))
            if inverse is not None:
                from megatron.core.ssm.engram_sharded import StepRowGather

                anchor = torch.zeros(
                    (), device=input_ids.device, requires_grad=torch.is_grad_enabled()
                )
                emb = StepRowGather.apply(anchor, step["values"], step["grad"], inverse)
                b, s = input_ids.shape
                return emb.reshape(b, s, -1).transpose(0, 1)
        rows = self._lookup_rows(input_ids, positions) + self.row_offsets  # [b, s, L] global rows
        if self.sharded:
            return self._sharded_memory(rows)
        local = rows - self.row_start
        outside = (local < 0) | (local >= self.rows_per_rank)
        emb = F.embedding(local.masked_fill(outside, 0), self.table)
        emb = emb.masked_fill(outside.unsqueeze(-1), 0.0)
        if self.tp_group.size() > 1:
            emb = reduce_from_tensor_model_parallel_region(emb, group=self.tp_group)
        b, s = input_ids.shape
        return emb.reshape(b, s, -1).transpose(0, 1)

    def _signs(
        self, input_ids: torch.Tensor, positions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``engram_sign_hash``: the +-1 pattern of every (n-gram, lookup), [s, b, L * dim],
        from an independent hash of the same (canonical) n-grams into the fixed sign table.
        Applied to e_t in every lookup path (direct, step, grouped); constant, so autograd
        carries the sign into the row gradients."""
        rows = self._lookup_rows(input_ids, positions, sign=True)  # [b, s, L]
        signs = F.embedding(rows, self.sign_table)  # [b, s, L, dim]
        b, s = input_ids.shape
        return signs.reshape(b, s, -1).transpose(0, 1)

    def _sharded_memory(self, rows: torch.Tensor) -> torch.Tensor:
        """``engram_table_parallel="dp"``: [b, s, L] rows -> [s, b, L * embed_dim].

        TP ranks hold the same tokens, so each looks up only its slice of the sequence
        and the slices are gathered; the replicated Engram compute makes the gradient of
        the gathered rows identical across TP, so the gather's backward just keeps the
        local slice and every row gradient reaches its owner once.
        """
        from megatron.core.ssm.engram_sharded import sharded_lookup
        from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

        b, s, lookups = rows.shape
        tp = self.tp_group.size()
        if s % tp:
            raise ValueError(f"engram_table_parallel='dp' needs seq ({s}) divisible by TP ({tp})")
        lo = self.tp_group.rank() * (s // tp)
        local = rows[:, lo : lo + s // tp].reshape(-1)
        emb = sharded_lookup(self, local, self.config.params_dtype)
        emb = emb.reshape(b, s // tp, lookups * self.embed_dim).transpose(0, 1).contiguous()
        if tp > 1:
            emb = gather_from_sequence_parallel_region(
                emb, tensor_parallel_output_grad=False, group=self.tp_group
            )
        return emb

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        inference_context=None,
        packed_seq_params=None,
        **kwargs,
    ) -> torch.Tensor:
        if inference_context is not None:
            raise NotImplementedError("Engram does not support Megatron inference.")
        if self._input_ids is None:
            raise RuntimeError(
                "EngramLayer needs the token ids; HybridStack passes them on the pipeline "
                "stages that hold `N` layers."
            )
        ctx = None
        if self.residual_scheme is not None:
            hidden_states, ctx = self.residual_scheme.read(hidden_states, self._depth_state)
        h = gather_replicated_input(hidden_states, self.config, self.tp_group)  # [s, b, h]
        if self._branch_mean:  # depth memory: the input stands in for every stream (query_mix stays in the graph)
            h = self._branch_queries(h, h.unsqueeze(-2).expand(*h.shape[:-1], self.n_gates, h.shape[-1]))
        elif self.branch_gates:  # one query per mHC stream: [s, b, n, h]
            h = self._branch_queries(h, gather_replicated_input(ctx[0], self.config, self.tp_group))
        input_ids = self._input_ids
        if self.cp_group is not None and packed_seq_params is not None:
            y = self._forward_cp_packed(h, input_ids, packed_seq_params)
        elif self.cp_group is not None:
            from megatron.core.ssm import fla_cp

            h = fla_cp.full_sequence(h, self.cp_group)
            input_ids = fla_cp.full_sequence(
                input_ids.transpose(0, 1), self.cp_group, differentiable=False
            ).transpose(0, 1)
            y = fla_cp.local_sequence(self._engram(h, input_ids, None), self.cp_group)
        else:
            positions = None
            if packed_seq_params is not None:
                positions = self._document_positions(packed_seq_params)
            y = self._engram(h, input_ids, positions)
        y = scatter_replicated_output(y, self.config, self.tp_group)
        scale = engram_output_scale(self.config, self.layer_number)
        if scale != 1.0:
            y = y * scale
        if self._branch_mean:
            y = y.mean(dim=-2)
        elif self.branch_gates:
            return self.residual_scheme.write_streams(y, ctx)
        if self.residual_scheme is not None:
            return self.residual_scheme.write(y, ctx, self._depth_state, self.layer_number)
        return hidden_states + y

    def _branch_queries(self, read: torch.Tensor, streams: torch.Tensor) -> torch.Tensor:
        """The gate queries of the ``n`` mHC streams (``engram_branch_query``), ``[s, b, n, h]``, from the mHC
        read ``[s, b, h]`` and the streams ``[s, b, n, h]``."""
        read = read.unsqueeze(-2)
        if self.branch_query == "read":
            return read.expand(-1, -1, self.n_gates, -1)
        streams = streams.to(read.dtype)
        if self.branch_query == "stream":
            return streams
        lam = self.gate_terms.query_mix.to(read.dtype).view(-1, 1)
        return read + lam * (streams - read)

    def _branch_gate_logits(self, q: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        """``<RMSNorm_m(q_m), RMSNorm_m(k_m)>`` of every stream m, [s, b, n, 1], for the queries ``q``
        [s, b, n, h] and the memory ``e``, as ``q_m . (w_q w_k)_m . k_m / (rms(q_m) rms(k_m))``: no fp32
        copies of the n normalized queries and keys (64k tokens x 4 streams x 2048 are 2 GiB each)."""
        weight = torch.cat([self.key_proj.weight] + [p.weight for p in self.key_proj_extra])
        k = F.linear(e, weight).unflatten(-1, (self.n_gates, -1))  # [s, b, n, h]
        w = torch.stack(
            [
                hn.weight.float() * kn.weight.float()
                for hn, kn in zip(
                    [self.hidden_norm, *self.hidden_norm_extra], [self.key_norm, *self.key_norm_extra]
                )
            ]
        )  # [n, h]
        dot = ((q * w.to(q.dtype)) * k).sum(-1, keepdim=True, dtype=torch.float32)
        dim = q.shape[-1]
        eps_q, eps_k = self.hidden_norm.eps, self.key_norm.eps

        def inv_rms(x, eps):
            ms = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32).square() / dim
            return torch.rsqrt(ms + eps)

        return dot * inv_rms(q, eps_q) * inv_rms(k, eps_k)

    def _norm_gated(self, v: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """``conv_norm(alpha_m * v)`` for ``v`` [s, b, 1, h] and the gates ``alpha`` [s, b, n, 1], from one
        normalization of ``v``: ``RMSNorm(a v) = w v a / sqrt(a^2 ms(v) + eps)``."""
        ms = v.float().pow(2).mean(-1, keepdim=True)
        a = alpha.float()
        beta = a * torch.rsqrt(a.square() * ms + self.conv_norm.eps)
        return (v * self.conv_norm.weight.to(v.dtype)) * beta.to(v.dtype)

    def _engram(self, h: torch.Tensor, input_ids: torch.Tensor, positions) -> torch.Tensor:
        """The layer's output ``Y`` for hidden states ``h`` [s, b, h] and token ids [b, s]; ``positions`` [s]
        (batch 1): every token's position within its document (packed batches), else None. With
        ``engram_branch_gates`` ``h`` holds one gate query per mHC stream, [s, b, n, h], and ``Y`` one
        output per stream, [s, b, n, h]."""
        e = self._memory(
            input_ids, None if positions is None else positions.unsqueeze(0)
        ).to(h.dtype)
        if self.config.engram_sign_hash:
            e = e * self._signs(
                input_ids, None if positions is None else positions.unsqueeze(0)
            ).to(e.dtype)
        if self.branch_gates:
            gate = self._branch_gate_logits(h, e)
        else:
            k = self.key_proj(e)
            gate = (self.hidden_norm(h).float() * self.key_norm(k).float()).sum(-1, keepdim=True)
        v = self.value_proj(e)
        gate = gate / math.sqrt(h.shape[-1])
        if self.gate_terms.logit_scale is not None:
            gate = gate * self.gate_terms.logit_scale.to(gate.dtype).view(-1, 1)
        if self.config.engram_gate_signed_sqrt:
            gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        if self.gate_terms.scale is not None:
            gate = gate * self.gate_terms.scale.float().view(-1, 1)
        alpha = torch.sigmoid(gate).to(h.dtype)
        from megatron.core.transformer import arch_metrics

        if arch_metrics.active():
            n = arch_metrics.num_layers_of(self.config)
            arch_metrics.record_mean("engram/query_rms", self.layer_number, n, h.float().pow(2).mean(-1).sqrt())
            arch_metrics.record_mean("engram/gate", self.layer_number, n, alpha)
            arch_metrics.record_mean("engram/gate_closed", self.layer_number, n, alpha < 0.05)
            arch_metrics.record_mean("engram/gate_open", self.layer_number, n, alpha > 0.95)
            if self.branch_gates:
                for m in range(self.n_gates):
                    arch_metrics.record_mean(f"engram/gate_s{m}", self.layer_number, n, alpha[..., m, :])
                arch_metrics.record_mean(
                    "engram/gate_stream_spread", self.layer_number, n, alpha.float().std(dim=-2)
                )
        if self.branch_gates:
            v = v.unsqueeze(-2)  # [s, b, 1, h], gated per stream
            conv_in = alpha * v if self.conv_norm is None else self._norm_gated(v, alpha)
            v = alpha * v
            conv_in = conv_in.flatten(1, 2)  # the streams as batch entries of the conv
        else:
            v = alpha * v
            conv_in = v if self.conv_norm is None else self.conv_norm(v)
        if positions is None:
            pad = (self.kernel_size - 1) * self.dilation
            conv = self.conv1d(F.pad(conv_in.permute(1, 2, 0), (pad, 0))).permute(2, 0, 1)
        else:
            conv = self._document_conv(conv_in, positions)
        if self.branch_gates:
            conv = conv.unflatten(1, (-1, self.n_gates))
        return F.silu(conv) + v

    def _forward_cp_packed(self, h, input_ids, packed_seq_params) -> torch.Tensor:
        """A packed batch under context parallelism (THD layout, ``h`` [t / cp, 1, h], ids [1, t / cp]): this
        rank computes the Engram of ITS contiguous piece of the token stream (lookups and compute split over
        the CP ranks), from a halo of the tokens before it -- the n-gram history of the conv's reach plus the
        conv's reach, ``(kernel - 1) * dilation + max order - 1`` tokens -- with every token's position within
        its document (global boundaries), so the result equals the single-rank one."""
        from megatron.core.ssm import fla_cp

        if input_ids.shape[0] != 1 or h.shape[1] != 1:
            raise ValueError(f"Engram: packed sequences need batch 1, got ids {tuple(input_ids.shape)}")
        cu = packed_seq_params.cu_seqlens_q_padded
        if cu is None:
            cu = packed_seq_params.cu_seqlens_q
        st = fla_cp.thd_stream(cu, self.cp_group)
        halo = (self.kernel_size - 1) * self.dilation + max(self.orders + self.aux_orders) - 1
        lo = max(0, st.rank * st.n - halo)
        hi = (st.rank + 1) * st.n
        h_seg = st.full(h[:, 0])[lo:hi].unsqueeze(1)  # [seg, 1, h]
        ids_seg = st.full(input_ids[0], differentiable=False)[lo:hi].unsqueeze(0)  # [1, seg]
        pos_seg = document_positions(cu, st.total)[lo:hi]
        y = self._engram(h_seg, ids_seg, pos_seg)[st.rank * st.n - lo:]  # this rank's piece [n, 1, h]
        return st.from_stream(y[:, 0]).unsqueeze(1)

    def _document_positions(self, packed_seq_params) -> torch.Tensor:
        """Position within its document of every token of a packed ``[1, t]`` batch."""
        if self.cp_group is not None:
            raise NotImplementedError("Engram: packed sequences with context parallelism")
        input_ids = self._input_ids
        if input_ids.shape[0] != 1:
            raise ValueError(
                f"Engram: packed sequences need batch 1 ([1, t] ids), got {tuple(input_ids.shape)}"
            )
        cu = packed_seq_params.cu_seqlens_q_padded
        if cu is None:
            cu = packed_seq_params.cu_seqlens_q
        return document_positions(cu, input_ids.shape[1])

    def _document_conv(self, v: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """The depthwise causal conv of ``forward`` ([s, b, h], b = 1), tap by tap, without
        the taps that reach before the token's document start."""
        weight = self.conv1d.weight[:, 0, :]  # [h, kernel]
        out = None
        for k in range(self.kernel_size):
            lag = (self.kernel_size - 1 - k) * self.dilation
            if lag == 0:
                tap = v
            else:
                tap = F.pad(v, (0, 0, 0, 0, lag, 0))[: v.shape[0]]
                tap = tap.masked_fill((positions < lag).view(-1, 1, 1), 0.0)
            term = tap * weight[:, k]
            out = term if out is None else out + term
        return out

    def _table_hidden(self) -> bool:
        """The dp-sharded table, unregistered from Megatron-FSDP (hide_sharded_tables)."""
        return getattr(self, "sharded", False) and "table" not in self._parameters and (
            getattr(self, "table", None) is not None
        )

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self._table_hidden():  # fsdp_dtensor: the table as a row-sharded DTensor
            from megatron.core.ssm.engram_sharded import row_sharded_dtensor

            destination[prefix + "table"] = row_sharded_dtensor(
                self.table.data, self.total_rows, self.shard_group
            )

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys,
                              unexpected_keys, error_msgs):
        key = prefix + "table"
        if self._table_hidden() and key in state_dict:
            value = state_dict.pop(key)
            local = value.to_local() if hasattr(value, "to_local") else value
            if local.data_ptr() != self.table.data_ptr():  # DCP loads in place otherwise
                self.table.data.copy_(local)
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys,
                                      unexpected_keys, error_msgs)

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """The table is sharded on rows (over TP, or every rank of the stage under
        engram_table_parallel="dp"); everything else is replicated."""
        metadata = ensure_metadata_has_dp_cp_group(metadata)
        state = self.state_dict(prefix="", keep_vars=True)
        if not self.sharded:
            return make_sharded_tensors_for_checkpoint(
                state,
                prefix,
                {"table": 0},
                sharded_offsets,
                tp_group=self.tp_group,
                dp_cp_group=metadata["dp_cp_group"],
            )
        from megatron.core.dist_checkpointing.mapping import ShardedTensor

        table = state.pop("table")
        out = make_sharded_tensors_for_checkpoint(
            state,
            prefix,
            {},
            sharded_offsets,
            tp_group=self.tp_group,
            dp_cp_group=metadata["dp_cp_group"],
        )
        # Disjoint row ranges with an exact global shape: one writer per row, any layout.
        prepend = len(sharded_offsets)
        global_shape = [1] * prepend + [self.total_rows, self.embed_dim]
        global_offset = [0] * prepend + [self.row_start, 0]
        for axis, rank_offset, fragments in sharded_offsets:
            global_shape[axis], global_offset[axis] = fragments, rank_offset
        key = f"{prefix}table"
        out[key] = ShardedTensor(
            key=key,
            data=table,
            dtype=table.dtype,
            local_shape=tuple(table.shape),
            global_shape=tuple(global_shape),
            global_offset=tuple(global_offset),
            axis_fragmentations=None,
            replica_id=(0, 0, 0),
            prepend_axis_num=prepend,
        )
        return out


def prefetch_engram_step_lookups(model_chunks, packed_doc_attention) -> None:
    """ENGRAM_STEP_LOOKUP=1 (training, document masking): one row exchange per step and Engram
    layer, from the micro-batches packed_doc_attention prefetched for every model chunk."""
    chunks = model_chunks if isinstance(model_chunks, (list, tuple)) else [model_chunks]
    for vp_stage, chunk in enumerate(chunks):
        layers = [
            m for m in chunk.modules() if isinstance(m, EngramLayer) and m.step_lookup_supported()
        ]
        if not layers:
            continue
        key = packed_doc_attention._key(vp_stage if len(chunks) > 1 else None)
        batches = packed_doc_attention._BATCH_STASH.get(key)
        metadata = packed_doc_attention._METADATA_STASH.get(key)
        if not batches or batches[0] is None or not metadata:
            continue
        tokens = [b["tokens"] for b in batches]
        cus = [m.cu_seqlens for m in metadata]
        group_size = int(os.environ.get("ENGRAM_STEP_GROUP", "0"))
        for layer in layers:
            if 0 < group_size < len(tokens):
                layer.stash_step_groups(tokens, cus, group_size)
            else:
                layer.prefetch_step_lookup(tokens, cus)
