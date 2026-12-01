# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

import logging
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Literal, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from megatron.core.enums import Fp4Recipe, Fp8Recipe
from megatron.core.inference.moe import InferenceGroupedGemmBackend
from megatron.core.quantization.quant_config import RecipeConfig
from megatron.core.transformer.cuda_graph_config import (
    ALLOWED_INFERENCE_SCOPES,
    get_deprecated_cuda_graph_modules_migration,
    normalize_cuda_graph_modules,
    normalize_inference_cuda_graph_scope,
    validate_deprecated_cuda_graph_modules_migration_inputs,
)
from megatron.core.transformer.enums import (
    AttnBackend,
    CudaGraphModule,
    CudaGraphScope,
    InferenceCudaGraphScope,
)
from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

from .._rank_utils import log_single_rank
from ..fusions.fused_bias_geglu import quick_gelu
from ..model_parallel_config import ModelParallelConfig
from ..utils import (
    _validate_dsa_kernel_backend_dependencies,
    get_te_version,
    init_method_normal,
    is_te_min_version,
    is_torch_min_version,
    mup_scaled_init_method_normal,
    scaled_init_method_normal,
)

logger = logging.getLogger(__name__)

try:
    from packaging.version import Version as PkgVersion

    HAVE_PACKAGING = True
except ImportError:
    HAVE_PACKAGING = False


@dataclass
class TransformerConfig(ModelParallelConfig):
    """Configuration object for megatron-core transformers.

    The initialization function has an argument for each parameter,
    including those in ModelParallelConfig.
    """

    ####################
    # model architecture
    ####################

    num_layers: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Number of transformer layers in a transformer block."""

    mtp_num_layers: Optional[int] = None
    """Number of Multi-Token Prediction (MTP) Layers.
    MTP extends the prediction scope to multiple future tokens at each position.
    This MTP implementation sequentially predict additional tokens
    by using D sequential modules to predict D additional tokens.
    """

    mtp_loss_scaling_factor: Optional[float] = 0.1
    """Weighting factor of Multi-Token Prediction (MTP) loss.
    We compute the average of the MTP losses across all depths, 
    and multiply it the scaling factor to obtain the overall MTP loss, 
    which serves as an additional training objective.
    """

    mtp_use_repeated_layer: bool = False
    """Use a single MTP layer repeatedly instead of multiple separate layers."""

    mtp_parallel: bool = False
    """Parallel latent MTP (needs mtp_latent): ONE MTP layer on the decoder's hidden state predicts all
    mtp_num_layers offsets at once -- output k = final_norm(t + P_k t) with a zero-initialised h x h P_k per
    offset, through the shared head -- instead of mtp_num_layers sequential depths. The hybrid pattern still lists
    mtp_num_layers depths (the depth count); only the first is built."""

    mtp_detach_heads: bool = False
    """If True, detach MTP head inputs from the main model graph.
    This prevents MTP loss gradients from flowing back to the main model,
    only training the MTP heads themselves."""

    mtp_latent: bool = False
    """MTP in latent space: depth k's input is the normalised hidden state of depth k - 1 (no embedding of
    the next token concatenated, no eh_proj) -- the drafts need no token in between."""

    mtp_loss_stride: int = 1
    """MTP losses on every k-th position only (with liger_fused_linear_cross_entropy: the vocabulary head
    runs on those positions only), normalised like the full loss -- the knob for the MTP head cost."""

    mtp_hybrid_override_pattern: Optional[str] = None
    """DEPRECATED: Use unified hybrid_layer_pattern instead.
    Legacy argument for loading old checkpoints.
    Force a specific hybrid layer pattern for MTP layers.
    """

    num_layers_in_first_pipeline_stage: Optional[int] = None
    """Number of transformer layers on first pipeline stage.
    None implies equal layer division across PP ranks."""

    num_layers_in_last_pipeline_stage: Optional[int] = None
    """Number of transformer layers on last pipeline stage.
    None implies equal layer division across PP ranks."""

    pipeline_model_parallel_layout: Optional[Union[str, list, PipelineParallelLayerLayout]] = None
    """Custom definition of the pipeline parallel partitioning.
    Support type:
    - str: e.g., 'Et*3|(tt|)*29,m|L'. Stages are split by '|', replicated stages or layers
    can be described with multiplication. Commas can be used cosmetically.
    - list: e.g., [['embedding', 'decoder'], ['decoder', 'decoder', 'decoder', 'loss']].
    - PipelineParallelLayerLayout: a PipelineParallelLayerLayout object.
    If given either a string or a list, it will be transferred into a PipelineParallelLayerLayout
    in post init. Let i = a * pp_size + b, then layout[i] gives a list of the layers 
    in the a-th vpp stage and the b-th pp stage, i.e., vpp(0)pp(0), vpp(0)pp(1), ..., 
    vpp(i)pp(j), vpp(i)pp(j+1), ..., vpp(-1)pp(-2), vpp(-1)pp(-1).
    In the inner lists of layers, 'embedding' or 'E' denotes the embedding layer, 'loss' or 'L'
    denotes the loss function, and 'decoder' or 't' denotes the transformer decoder layer.
    Examples:
        [['embedding', 'decoder'], ['decoder', 'decoder', 'decoder', 'loss']]:
        pp = 2, vpp = None
        pp rank 0 holds: embedding, decoder
        pp rank 1 holds: decoder*3, loss
        'E|(tt|)*2,(t|)*4,mL':
        pp = 2, vpp = 4
        vpp rank 0 pp rank 0 holds: embedding
        vpp rank 0 pp rank 1~2 holds: decoder*2
        vpp rank 0 pp rank 3 holds: decoder
        vpp rank 1 pp rank 0~2 holds: decoder
        vpp rank 1 pp rank 3 holds: mtp, loss"""

    account_for_embedding_in_pipeline_split: bool = False
    """If set, the embedding layer will be treated as a standard transformer
    layer in the context of partition and placement for pipeline parallelism."""

    account_for_loss_in_pipeline_split: bool = False
    """If set, the loss layer will be treated as a standard transformer
    layer in the context of partition and placement for pipeline parallelism."""

    hidden_size: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Transformer hidden size."""

    num_attention_heads: int = field(default=0, metadata={"argparse_meta": {"default": None}})
    """Number of transformer attention heads."""

    attention_backend: AttnBackend = AttnBackend.auto
    """Attention backend to run. By default we let transformer engine
    decide the best backend to run (except in the case of local).
    If attention backend is local we use the local pytorch implementation in mcore.
    Users can specify exact backend by changing this config. """

    flash_attention_version: Optional[Literal[2, 3, 4]] = None
    """Pin the FlashAttention generation (2, 3, or 4) used by both the training
    (TransformerEngine) and inference (mcore dynamic-batching) attention paths. When
    None, each path selects a version automatically based on what is installed. Pinning
    is required for batch-invariant mode: the training-side logprob recompute and the
    inference engine must run the same kernel, since different FlashAttention
    generations use different tile sizes and softmax accumulation orders and therefore
    differ bitwise. On the training side this is enforced via TransformerEngine's
    NVTE_FLASH_ATTN_V2/V3/V4 selection environment variables."""

    softmax_scale: Optional[float] = None
    """Softmax scale for attention scaling."""

    softmax_type: Literal['vanilla', 'off-by-one', 'learnable'] = 'vanilla'
    """Applies modified softmax from https://www.evanmiller.org/attention-is-off-by-one.html. 
       Supports both TE FusedAttention and local unfused attention. Supports both a fixed offset and 
       and learnable offset."""

    num_query_groups: Optional[int] = field(
        default=None, metadata={"argparse_meta": {"default": 1}}
    )
    """Number of query groups for group query attention. If None, normal attention is used."""

    ffn_hidden_size: Optional[int] = None
    """Transformer Feed-Forward Network hidden size. This is set to 4*hidden_size
    if not provided."""

    kv_channels: Optional[int] = None
    """Projection weights dimension in multi-head attention. This is set to hidden_size //
    num_attention_heads if not provided."""

    hidden_dropout: float = 0.1
    """Dropout probability for transformer hidden state."""

    attention_dropout: float = 0.1
    """Post attention dropout probability."""

    fp32_residual_connection: bool = False
    """If true, move residual connections to fp32."""

    # @jcasper should we keep this option?
    apply_residual_connection_post_layernorm: bool = False
    """If True, uses the original BERT residule connection ordering."""

    layernorm_epsilon: float = field(
        default=1e-5, metadata={"argparse_meta": {"arg_names": ["--norm-epsilon"]}}
    )
    """Epsilon value for any LayerNorm/RMSNorm operations."""

    layernorm_zero_centered_gamma: bool = field(
        default=False, metadata={"argparse_meta": {"arg_names": ["--apply-layernorm-1p"]}}
    )
    """If set to True, the LayerNorm is adjusted to center the gamma values around 0. This improves
    numerical stability."""

    add_bias_linear: bool = field(
        default=True, metadata={"argparse_meta": {"arg_names": ["--disable-bias-linear"]}}
    )
    """Include/exclude a bias term in all linear layers (QKV projections, after core attention,
    and two in MLP layer)."""

    add_qkv_bias: bool = False
    """Add a bias term only for QKV projections."""

    gated_linear_unit: bool = False
    """Use a gated linear unit for the first linear layer in the MLP."""

    activation_func: Callable[[torch.Tensor], torch.Tensor] = F.gelu
    """Activation function to use for the non-linearity in the MLP."""

    activation_func_fp8_input_store: bool = False
    """Store the input of MLP activation function in FP8 for backprop to save memory.
    The stored input is casted back to the original precision before backprop compuatation."""

    glu_linear_offset: float = 0.0
    """Offset term in the GLU activation function: activation_func(x[0]) * (x[1] + offset). Only 
    used when gated_linear_unit is True"""

    activation_func_clamp_value: Optional[float] = None
    """Clamp the output of the linear_fc1 in the activation function: quick_gelu (GeGLU) and SwiGLU
    (gpt-oss / DeepSeek-V4.1: the gate half capped at the value, the linear half to +-value; the
    gradient is zero where a clamp is active). SwiGLU: the unfused path and the fused
    bias_swiglu / weighted_swiglu kernels; the Triton SwiGLU falls back to the fused kernel, TE's
    fused ScaledSwiGLU op raises."""

    moe_log_seq_aux_loss: bool = False
    """Record the sequence-level load-balancing loss (seq_load_balancing_loss, the
    seq_aux_loss of DeepSeek-V3 at coefficient 1) as a metric without adding it to the
    objective -- for runs balancing with the batch-level aux_loss / the expert bias."""

    moe_expert_post_act_norm: bool = False
    """Routed experts: normalize the activation (SwiGLU output) per token over the hidden units
    before the router weight and fc2, a = p * h / rms(h), without a scale vector (anGPT's
    post_act_norm; fc2's rows carry the magnitude). Bounds an expert's output by its fc2 row
    norms whatever its input or alignment does. TEGroupedMLP (fused SwiGLU kernel, or unfused),
    MoonEP, SequentialMLP; not with the TE op fuser or TE activation modules; expert TP 1."""

    mlp_post_act_norm: bool = False
    """The same post-activation norm in the dense MLPs and the shared experts (TP 1)."""

    post_act_norm_floor: float = 0.0
    """Both post-activation norms: 0 normalizes every token, h / rms(h); > 0 is the bounded norm
    h / max(rms(h), floor) (anGPT's "bound"): activations below the floor pass through (scaled
    by 1 / floor), only larger ones are held at rms floor -- a cap on runaway activations that
    leaves normal operation unchanged."""

    post_act_norm_smooth: bool = False
    """The smooth bounded post-activation norm h / sqrt(1 + mean(h^2) / floor^2): the identity
    for small activations and rms floor for large ones, without the kink of the max (needs
    post_act_norm_floor > 0)."""

    num_moe_experts: Optional[int] = None
    """Number of experts to use for MoE layer. When set, it replaces MLP with MoE layer. Set to None
    for no MoE."""

    rotary_interleaved: bool = False
    """True is rotate pairs of even and odd dimensions (RoFormer style), False is rotate pairs of
    first half and second half (LLaMa style). Default to False."""

    window_size: Optional[Tuple[int, int]] = None
    """If not None, then will use sliding window attention. The size of the window is specified by
    the numbers inside the tuple; -1 is special value meaning "infinite window size"."""

    window_attn_skip_freq: Optional[Union[int, List[int]]] = None
    """Frequency of full attention layers among sliding window attention layers. Accepts either:
    - An integer N: Represents a (N-1):1 ratio, one full attention layer after (N-1) SWA layers.
    - A list that defines a custom pattern, e.g.: [1,1,1,1,0,0,0,0], where 1 represents SWA. """

    normalization: Literal['LayerNorm', 'RMSNorm'] = "LayerNorm"
    """Which norm to use for normalization layers, valid options are `LayerNorm` and `RMSNorm`."""

    qk_layernorm: bool = False
    """Whether to apply `normalization` type of normalization to the query and key embeddings."""

    qk_l2_norm: bool = False
    """Whether to apply llama 4-style qk L2 norm."""

    qk_clip: bool = False
    """Whether to clip the query and key weights. Needed for Muon MLA Model training."""

    qk_clip_alpha: float = 0.5
    """The balancing alpha for qk-clip. Q = Q * (eta ** alpha)"""

    qk_clip_threshold: float = 100
    """The balancing threshold for qk-clip. eta = min(threshold / max_attention_logits, 1.0)"""

    log_max_attention_logit: bool = False
    """Whether to log the max attention logit across whole model. Decoupled from qk_clip,
    defualts to False. Setting qk_clip will automatically log the max logit"""

    attention_output_gate: bool = False
    """Whether to apply output gate to the attention layers."""

    test_mode: bool = False
    """Whether to run real-time tests."""

    calculate_per_token_loss: bool = False
    """Whether cross entropy loss is calculated over the actual number of non-padded tokens in the
    global batch, versus the default behavior of assuming all tokens are non-padded."""

    multi_latent_attention: bool = False
    """Whether to use multi-latent attention."""

    no_rope_freq: Optional[Union[int, List[int]]] = None
    """Controls which layers perform Rotary Position Embedding (RoPE). Accepts either:
    An integer N: Creates a pattern where RoPE is skipped every N-1 layers. For example,
    no_rope=4 means RoPE is applied for 3 layers, then skipped for 1 layer, repeating this pattern.
    A list of integers: Defines a custom pattern where 1 means skip RoPE and 0 means apply RoPE.
    For example, [0,1,1,0] means: apply RoPE, skip RoPE, skip RoPE, apply RoPE."""

    ####################
    # attention variant
    ####################
    experimental_attention_variant: Optional[
        Literal[
            'gated_delta_net', 'mlstm', 'mamba', 'dsa', 'kda', 'signed_kda', 'panini', 'complex_kda',
            'triadic', 'power', 'kronlstm',
        ]
    ] = None
    """Type of attention variant to use. Currently support gated_delta_net, mlstm,
    dsa, the FLA hybrids (kda, signed_kda, panini) and complex_kda."""

    experimental_attention_variant_loss_scale_func: Optional[Callable[[torch.Tensor], None]] = None
    """Optional hook for experimental attention variants to receive the main loss scale."""

    ####################
    # DSA
    ####################
    dsa_indexer_n_heads: Optional[int] = None
    """Number of DSA indexer heads."""

    dsa_indexer_head_dim: Optional[int] = None
    """Dimension per DSA indexer head."""

    dsa_indexer_topk: Optional[int] = None
    """Number of top-k tokens to select in DSA indexer."""

    dsa_indexer_topk_freq: int = 1
    """Frequency of DSA indexer top-k computation across layers.
    A value greater than 1 enables cross-layer top-k sharing."""

    dsa_indexer_skip_topk_offset: int = 0
    """Layer offset for DSA cross-layer top-k sharing."""

    dsa_indexer_loss_coeff: Optional[float] = None
    """Coefficient for the DSA indexer KL divergence loss. Set to 0 to disable indexer loss."""

    dsa_indexer_use_sparse_loss: bool = False
    """Whether to use sparse DSA indexer loss. If True, the indexer loss will be computed using the
    top-k indices."""

    dsa_kernel_backend: Literal["none", "tilelang", "cudnn"] = "none"
    """Optional fused DSA kernel backend.
    ``none`` disables fused DSA kernels. Explicit ``tilelang`` or ``cudnn`` enables only that
    backend. Unsupported DSA layouts continue to use the PyTorch fallback."""

    dsa_indexer_rope_interleaved: bool = False
    """Whether DSA indexer RoPE should use MLA-style interleaving."""

    dsa_indexer_rotate_activation: bool = True
    """Whether DSA indexer should apply Hadamard rotate_activation to q/k before scoring."""

    dsa_indexer_scoring_relu: bool = True
    """Whether DSA indexer should apply ReLU to q@k^T scores before weighting."""

    dsa_indexer_k_norm_epsilon: Optional[float] = None
    """Optional epsilon override for the DSA indexer key LayerNorm."""

    dsa_indexer_k_norm_fp32: bool = False
    """Whether DSA indexer key LayerNorm should run on fp32 inputs."""

    ####################
    # linear attention
    ####################
    linear_attention_freq: Optional[Union[int, List[int]]] = None
    """Frequency between LA (linear attention) layers 
    and SDPA (scaled dot-product attention) layers.
    Accepts either:
    - An integer N: Represents a (N-1):N ratio, meaning (N-1) LA layers for every 1 SDPA layer
    - A list that defines a custom pattern, e.g.: [1,1,1,0,1,1,1,0,1,1,1,0]"""

    linear_conv_kernel_dim: Optional[int] = 4
    """Conv kernel dimension for the gated delta net."""

    short_conv_kernel_size: int = 3
    """Kernel width of the gated short convolution, the `C` layers of a hybrid model
    (LFM2's `conv_L_cache`)."""

    short_conv_bias: bool = False
    """Whether the gated short convolution's depthwise conv has a bias (LFM2's
    `conv_bias`). Its projections follow `add_bias_linear`."""

    engram_ngram_orders: List[int] = field(default_factory=lambda: [2, 3])
    """N-gram orders an Engram (`N`) layer hashes, e.g. 2 3 for bigrams and trigrams."""

    engram_num_heads: int = 4
    """Hash heads per n-gram order; each head has its own table."""

    engram_table_size: int = 262144
    """Rows per Engram hash table (rounded up to distinct primes, one per head)."""

    engram_embed_dim: int = 64
    """Width of one Engram table row; the memory vector concatenates
    len(engram_ngram_orders) * engram_num_heads rows."""

    engram_conv_kernel_size: int = 4
    """Kernel of Engram's depthwise causal conv (dilation = the largest n-gram order)."""

    engram_gate_signed_sqrt: bool = False
    """Engram gate as in DeepSeek's reference code (engram_demo_v1.py): the scaled
    key-query dot product goes through a signed square root, sign(x) sqrt(|x|), before the
    sigmoid, which keeps the gate out of saturation. False: sigmoid of the dot product."""

    engram_conv_prenorm: bool = False
    """RMS-normalize the gated value before Engram's causal conv (the reference code's
    ShortConv): Y = SiLU(conv(RMSNorm(v~))) + v~."""

    engram_sign_hash: bool = False
    """A random +-1 pattern per (n-gram, lookup) multiplies each retrieved row, from a second,
    independent hash into a fixed sign table (the count-sketch trick of modded-nanogpt PR 360):
    n-grams that share a table row usually carry different patterns, so their contributions
    to the row (and its gradient) cancel in expectation and each reads its own value back."""

    engram_sign_table_size: int = 8192
    """Rows of the fixed +-1 sign table of ``engram_sign_hash`` (each ``engram_embed_dim``
    wide; not trained, not checkpointed: a function of a fixed seed)."""

    attention_logit_scale: float = 1.0
    """Factor on the softmax scale of the softmax-attention layers (``softmax_scale`` becomes
    ``attention_logit_scale / sqrt(kv_channels)``, or the factor times an explicit / MuP ``softmax_scale``):
    a sharper (> 1) or flatter (< 1) attention distribution. Recall surgery: the ambitious v4 NoPE
    attention at x1.25 (inference) reads spans better (CoQA F1 +3.1). 1 = unchanged."""

    engram_output_scale: float = 1.0
    """Factor on every Engram layer's output (recall surgery: damping the hashed n-gram path, which drives
    a closer-mention bias). 1 = unchanged; reached linearly over ``engram_output_scale_ramp`` steps from
    ``engram_output_scale_start`` (megatron/core/ssm/engram.py engram_output_scale)."""

    engram_output_scale_start: int = 0
    """Iteration where the ramp of ``engram_output_scale`` starts (the factor is 1 before it)."""

    engram_output_scale_ramp: int = 0
    """Steps of the linear ramp from 1 to ``engram_output_scale`` (0: at once)."""

    engram_output_scale_layers: Optional[list[int]] = None
    """The Engram layers ``engram_output_scale`` applies to, as 0-based indices in the decoder's layer list
    (``hybrid_layer_pattern`` positions, as the checkpoint keys ``decoder.layers.<i>`` and
    ``ckda_branch_layers``; the ambitious v4 Engram layers are 2 and 49). None = every Engram layer; the
    others keep factor 1 (recall surgery: the deep Engram off, the early one -- which carries the
    multilingual reading -- unchanged)."""

    engram_branch_gates: bool = False
    """Per-stream Engram gates under mHC (the Engram paper's multi-branch integration): every residual
    stream m gets its own gate alpha_m from its own key projection, key norm and hidden norm, and takes
    its own output Y_m = SiLU(conv(alpha_m v)) + alpha_m v (one shared table, value projection and conv),
    instead of one gate on the mHC read whose output all streams take. Stream 0 keeps ``key_proj`` /
    ``key_norm`` / ``hidden_norm``; the others are ``key_proj_extra`` / ``key_norm_extra`` /
    ``hidden_norm_extra``. Copies of stream 0's (scripts/korbi/production/add_engram_branch_gates.py) and
    ``engram_branch_query="read"`` continue a checkpoint without them exactly. Dense mHC only."""

    engram_branch_query: str = "read"
    """The query of stream m's gate with ``engram_branch_gates``: "read" (the mHC read, the one query
    without per-stream gates), "stream" (stream m itself, as in the paper), or "learned"
    (read + lambda_m * (stream_m - read), lambda_m learnable from 0)."""

    engram_gate_scale: bool = False
    """A learnable factor per gate (per stream with ``engram_branch_gates``) on the gate's logit, from 1:
    lets the gate become selective. 1 = the gate as it is."""

    engram_gate_logit_scale: bool = False
    """A learnable scalar per gate (per stream with ``engram_branch_gates``) on the gate's logit,
    applied BEFORE the signed square root, from 1: the fix for a collapsed query. With
    ``engram_gate_query_eps`` the query norm is scale-invariant, so this scalar sets the logit size
    instead of the hidden magnitude. Initialise it at the checkpoint's mean query RMS
    (scripts/korbi/production/add_engram_branch_gates.py --logit-scale) to stay function-preserving."""

    engram_gate_query_eps: float = 1e-5
    """The eps of the Engram gate's query RMSNorm. ``layernorm_epsilon`` (1e-5) floors a collapsed
    query (mean h^2 << eps) and crushes the logit; a scale-invariant query uses ~1e-12 (with
    ``engram_gate_logit_scale``). The key side keeps ``layernorm_epsilon``."""

    engram_hash_per_layer: bool = False
    """Hash multipliers of their own for every Engram layer (the reference code seeds them
    per layer), so two Engram layers do not share their n-gram collisions. False: one set
    of multipliers for all Engram layers."""

    exclusive_self_attention: bool = False
    """Exclusive self attention (Zhai 2026, arXiv:2603.09078): orthogonalize every
    attention output head against the token's own value vector (fused Triton kernel,
    together with the output gate when attention_output_gate is set)."""

    canon_layers: str = ""
    """Canon layers (Allen-Zhu, Physics of LMs 4.1): any of "ABCD" -- A the token-mixer
    input, B the attention q/k/v, C the MLP input, D the MLP fc1 output (fused with
    SwiGLU). Short causal depthwise convolutions with a residual, zero-initialized; see
    megatron/core/transformer/canon.py."""

    canon_kernel_size: int = 4
    """Kernel width of the Canon convolutions."""

    pkm_heads: int = 4
    """Memory heads of a product-key memory (`P`) layer; their reads are summed."""

    pkm_num_keys: int = 512
    """Sub-keys per half; the memory has pkm_num_keys**2 value rows."""

    pkm_key_dim: int = 256
    """Query / product-key width (split into two halves of pkm_key_dim // 2)."""

    pkm_topk: int = 32
    """Candidates kept per half and rows read per head."""

    pkm_value_dim: Optional[int] = None
    """Width of a value row; None = hidden_size."""

    pkm_gated: bool = True
    """Memory+ (Berges et al. 2024): gate the read with SiLU(W_g h) before the output
    projection."""

    pkm_table_parallel: str = "tp"
    """Values table distribution, as engram_table_parallel: "tp" (rows over TP, DDP
    gradient) or "dp" (rows over the whole stage, sparse updates)."""

    engram_table_parallel: str = "tp"
    """How Engram tables are distributed. "tp": rows sharded over tensor parallelism,
    replicated over data parallelism (DDP reduces their dense gradient). "dp": rows
    sharded over every rank of the pipeline stage (tensor x data x context parallel),
    looked up with all-to-all and updated by EngramTableOptimizer from sparse row
    gradients -- no table-sized gradient traffic; requires engram_table_fp32."""

    engram_table_fp32: bool = True
    """Keep the Engram tables as fp32 parameters under bf16/fp16 training. Their rows
    receive small, sparse gradients; an fp32 table accumulates them in fp32 and is
    its own optimizer master copy, so it costs about what a bf16 table plus its fp32
    master and bf16 gradient do. The lookups are cast to the compute dtype."""

    engram_token_map: Optional[str] = None
    """Path to a .npy int array mapping token id -> canonical id (Engram's tokenizer
    compression, e.g. NFKC + lowercasing). None hashes the raw token ids."""

    engram_aux_ngram_orders: List[int] = field(default_factory=list)
    """A second set of Engram lookups (empty = off) over ids mapped by ``engram_aux_token_map``
    (e.g. a finer compression that keeps accents: NFKC + lowercasing only), with its own hash
    multipliers, sign hash and table rows appended after the main ones; its rows join the memory
    vector after the main ones. The main lookups (sizes, hashes, row offsets, conv dilation) do
    not change, so a checkpoint without it widens function-preservingly (zero key / value
    projection columns for the new rows: scripts/korbi/production/widen_engram_aux.py)."""

    engram_aux_num_heads: int = 0
    """Hash heads per order of the auxiliary lookups (0 = engram_num_heads)."""

    engram_aux_table_size: int = 0
    """Rows per auxiliary table (0 = engram_table_size; distinct primes, after the main ones)."""

    engram_aux_token_map: Optional[str] = None
    """Token map of the auxiliary lookups (.npy, as engram_token_map); None = raw token ids."""

    linear_key_head_dim: Optional[int] = 128
    """Query and key head dimension for the gated delta net."""

    linear_value_head_dim: Optional[int] = 128
    """Value and gate head dimension for the gated delta net."""

    linear_num_key_heads: Optional[int] = 16
    """Number of query and key heads for the gated delta net."""

    linear_num_value_heads: Optional[int] = 32
    """Number of value and gate heads for the gated delta net."""

    linear_beta_max: float = 1.0

    ####################
    # FLA hybrid variants (signed_kda / panini). These wrap complete
    # flash-linear-attention layers, which own their projections, so they need
    # their own knobs rather than reusing the GDN linear_* ones (beyond
    # linear_key_head_dim / linear_num_key_heads / linear_conv_kernel_dim).
    # Defaults follow flash-linear-attention/lm/configs/signed-kda.json, the
    # settings used for the published LM experiments.
    ####################
    linear_fla_expand_v: float = 1.0
    """Value-dim expansion for the FLA hybrid layers (expand_v)."""

    linear_xsa: bool = False
    """Exclusive self attention for the linear mixers: project each head's recurrence output
    off the token's own value before the output norm (fused_xsa.py) -- the self-copy a
    token's own delta-rule write returns, about beta (q . k) v. Native GDN, mLSTM and the
    triadic mixer apply it here; the FLA layers (kda, signed_kda, complex_kda) need the
    ComplexKDA fork's xsa option."""

    linear_kronlstm_target_gate: bool = True
    """KronLSTM (variant "kronlstm", fla.layers.kronlstm via megatron/core/ssm/fla_hybrid.py):
    learn the write (target) gate c; the forget gate is linear_fla_gate ("softplus" is KronLSTM's
    own, the signed gates give f in [-1, 1] through the sign gauge), beta in [0, 2] is
    linear_fla_allow_neg_eigval."""

    linear_kronlstm_decouple_erase: bool = True
    """KronLSTM: beta gates the erase only and the target gate alone the write (the paper's
    default); needs linear_kronlstm_target_gate."""

    linear_kronlstm_normalize_v: bool = True
    """KronLSTM: L2-normalise v per head (the paper's default)."""

    linear_kronlstm_neg_eigval_init_bias: bool = False
    """KronLSTM with linear_fla_allow_neg_eigval (s = 2): bias the erase gate at init (-ln 3) so
    s * beta starts at mean 0.5, mostly in [0, 1] -- as with s = 1 -- while the full [0, 2] stays
    reachable."""

    linear_kronlstm_output_gate: str = "linear"
    """KronLSTM's output gate: "linear" (the paper's dense hidden x value_dim projection) or
    "lowrank" (complex_kda's hidden -> head_dim -> value_dim, its parameter count)."""

    linear_kronlstm_forget_angle: bool = False
    """KronLSTM polar forget gate f = m cos(theta): magnitude m the softplus gate (linear_fla_gate
    softplus), angle theta = pi sigmoid(.) per key dimension, starting near 0 (f in [-m, m])."""

    linear_kronlstm_forget_angle_init: str = "narrow"
    """KronLSTM polar forget gate's initial angle: "narrow" (theta 0.157 on every channel: the softplus
    gate's start) or "broad" (the angle bias drawn per channel over [logit 0.05, logit 0.95]: cos(theta)
    in (-0.988, 0.988), both signs and a spread of magnitudes from step 0)."""

    linear_kronlstm_erase_angle: bool = False
    """KronLSTM polar erase gate: kept eigenvalue 1 - beta = r cos(phi) per head (beta in [0, 2],
    the write kept in [0, 1]), starting at the s = 1 beta."""

    linear_kronlstm_signed_write: bool = False
    """KronLSTM write gate c = 2 sigmoid(.) - 1 in [-1, 1] (mean 0.5 at init)."""

    attention_length_scaling: str = "none"
    """Length-dependent attention temperature: query i scaled by f(n_i), n_i its keys (position in
    its document + 1). "logn": max(1, log n / log base), parameter-free (evaluation beyond the
    training length); "ssmax": s_h log n with a learnt s per head (Scalable-Softmax, init
    1 / log base). Self-attention layers only (in the hybrid: the `*` layers). Positions follow
    context parallelism's sharding and continue from the KV cache at inference (static, flash
    decode and dynamic batching); not yet for inference under context parallelism."""

    attention_length_scaling_base: int = 8192
    """The length where the scaling is 1 (the training sequence length)."""

    moe_router_stay_bonus: float = 0.0
    """Routing locality for expert offloading: a token's expert SELECTION gets this bonus on the experts the previous
    token selects without it (its plain top-k: parallel in training, the same rule at inference); the gate weights
    stay the router's. Logit units with quantile balancing, score units on the plain top-k path (expert bias). Useful
    around the score gaps: a huge bonus only copies the predecessor's plain selection. The first token of a micro-batch
    row gets none; document and CP-chunk boundaries inside a row are not reset."""

    moe_router_log_stay_rate: bool = False
    """Log moe/stay_rate: the share of a token's selected experts the previous token selected too (per MoE layer,
    averaged) -- the expert reuse an offload cache sees."""

    moe_global_aux_counts_from_forward: bool = False
    """Under activation recompute, the global aux loss's token counts come from the checkpointed layer's first
    (no-grad) forward: it launches their all-reduce over the TP x DP x CP group asynchronously, and the recompute
    reuses the result instead of a blocking collective. The aux loss runs only with grad enabled, i.e. in the
    recompute, where each MoE layer's count all-reduce stalled every rank until the slowest arrived (48 global
    syncs per backward at v4b). Same routing, same counts; layers outside a checkpoint keep the synchronous path."""

    page_sparse_selector: Optional[str] = None
    """Page-sparse attention for the self-attention layers (experimental_attention_variant/page_sparse.py):
    every query attends to the sink pages, a local window and ``page_sparse_topk`` earlier pages chosen by
    this selector -- dense, window, page_mean, quest, oracle, token_topk, compress_mean (CSA2-like), indexer
    (a learned PageIndexer) -- ONE selection per token for all heads. None: the configured core attention."""

    page_sparse_page: int = 64
    """Page size (tokens) of page_sparse_selector."""

    page_sparse_topk: int = 32
    """Selected pages per query (token_topk: page_sparse_topk * page tokens; compress_mean: that many tokens'
    worth of compressed entries)."""

    page_sparse_window: int = 512
    """Local window (tokens, a multiple of the page) before the query's own page."""

    page_sparse_sink_pages: int = 1
    """Always-attended pages at the sequence (document) start."""

    page_sparse_compress: int = 4
    """compress_mean: tokens per mean-pooled entry."""

    page_sparse_indexer_heads: int = 4
    """indexer: index-query heads."""

    page_sparse_indexer_dim: int = 64
    """indexer: index key / query dim (the GPU index per page at inference)."""

    page_sparse_indexer_loss_coeff: float = 0.0
    """indexer: weight of the KL to the dense attention's page mass (0: trained only through the LM loss,
    which does not reach the selection)."""

    page_sparse_dense_forward: bool = False
    """indexer warm-up: the LM keeps dense attention while the indexer learns the dense page mass."""

    page_sparse_backend: str = "flex"
    """page selectors' kernel: "flex" (FlexAttention, fused Triton forward / backward, a block mask of each
    query block's page union), "gathered" (the exact torch reference) or "token" (per-token selection,
    select_block 1: every query token its own pages, NSA's selection kernel over the packed documents --
    token_sparse.py; page_mean / page_maxpool / quest, CP 1) or "rowmask" (the packed flex path's selection with a
    Triton kernel taking one bit word per (64-query tile, page): per-token choices inside block candidates at near
    block-wise cost -- rowmask_attention.py; page 64, flex_q_block 64; pure per-token selection -- select_block 1, no
    block candidates, per_group -- runs head-packed tiles of 8 queries x the group's heads, whose page union is that
    of 8 queries, with the selection built chunk-wise); token_topk / compress_mean are always gathered."""

    page_sparse_flex_q_block: int = 64
    """flex: queries per block-mask row (smaller: tighter page unions, more blocks)."""

    page_sparse_select_block: int = 1
    """Selection granularity: 1 = per query; B = one selection per block of B queries (the block's first query
    selects, the rest reuse it; V4.1's Reuse). Flex then attends just the budget per block (page_sparse_flex_q_block
    = B or a divisor)."""

    page_sparse_select_score: str = "first"
    """Block selection score: first (the block's first query) or prev_max (max over it and the previous block's
    queries; causal)."""

    page_sparse_per_group: bool = False
    """One page selection per KV group (from that group's query heads and keys) instead of one for all heads."""

    page_sparse_share_source: int = 0
    """Share one selection across the attention layers: the layer with this layer number selects, the others reuse
    it (0: every layer selects; page selectors; no pipeline parallelism)."""

    page_sparse_packed_flex: bool = True
    """Page selectors under flex: one FlexAttention call for every document of a packed batch (spans laid out on
    page boundaries) instead of one call per document. H100, 49 documents in 64k, fwd + bwd: 10 x 128 heads
    page_mean 164 -> 108 ms, window 133 -> 78 ms; 16 x 256 page_mean 293 -> 264 ms, window 258 -> 218 ms."""

    page_sparse_hier_group: int = 0
    """Hierarchical (coarse-to-fine) page selection: pages per group, scored first (0: flat)."""

    page_sparse_hier_topk: int = 8
    """Hierarchical selection: groups kept per query (pages are chosen only within them)."""

    page_sparse_nsa_block: int = 32
    """nsa: compression block (tokens); page_sparse_page is the selection block."""

    page_sparse_nsa_stride: int = 16
    """nsa: compression stride."""

    page_sparse_nsa_select_window: int = 64
    """nsa: local tokens (whole pages) of the selection branch; page_sparse_window is the window branch."""

    page_sparse_csa2_topk_entries: int = 512
    """csa2: selected compressed entries (page_sparse_compress tokens each); page_sparse_window = the raw SWA."""

    page_sparse_lsa_pool: int = 4
    """lsa: tokens per pooled key."""

    page_sparse_lsa_block: int = 512
    """lsa: pooled keys per cluster block."""

    page_sparse_lsa_buckets: int = 32
    """lsa: buckets per cluster block (page_sparse_topk buckets are selected)."""

    page_sparse_lsa_latent: bool = False
    """lsa: D-LSA -- cluster and score in a learned latent space (per-KV-group key / query maps, identity at init),
    trained by KL to the dense attention mass per bucket (page_sparse_indexer_loss_coeff; with
    page_sparse_dense_forward as its warm-up)."""

    page_sparse_lsa_visibility: str = "window"
    """lsa: which buckets a query may select. "window": buckets whose whole cluster block ends before the query's
    window (up to page_sparse_lsa_pool x page_sparse_lsa_block tokens before the window are unreachable);
    "block": the reference's rule -- buckets of cluster blocks closed before the query's own block, their
    members inside the raw window skipped (audit 2026-11-18). Use a cluster span equal to the window."""

    page_sparse_lsa_kl_every: int = 1
    """lsa (D-LSA): distill on every max(page_sparse_select_block, this)-th query only (the anchor grid). The KL target
    is the dense attention mass, so a per-token KL under per-token selection costs dense attention again; 64 gives
    every selection granularity the distillation signal of select_block 64."""

    page_sparse_csa2_entry_bias: float = 0.0
    """csa2: added to every compressed entry's logit. An entry's logit is the mean of its m tokens' logits, so the
    softmax under-weights compressed context; log(page_sparse_compress) restores the m tokens' share for
    redundant ones (audit 2026-11-18)."""

    page_sparse_csa2_entry_rms: bool = False
    """csa2: rescale each compressed entry key to its members' mean RMS (averaging roughly halves it)."""

    page_sparse_selector_adam: bool = False
    """The sparse-attention selector's own parameters (NSA compressors / gates, CSA2 compression weights and
    indexer, D-LSA maps, the page indexer) on Adam instead of the matrix optimizer (Muon / MuOwn): orthogonalised
    updates move zero-initialised matrices to a fixed norm after one step whatever the gradient (audit
    2026-11-18: NSA's gate rows)."""

    page_sparse_block_candidates: int = 0
    """Per-token selection (page_sparse_select_block 1) inside block candidates: each block of
    page_sparse_flex_q_block queries keeps the pages most often in its queries' own top-k (this many), every query
    picks its top-k among them -- the flex kernel's page union per block stays bounded (~ block-wise cost) while the
    choices are per token. 0: plain per-token selection (unbounded union)."""

    page_sparse_dense_layers: Optional[list[int]] = None
    """0-based decoder layer indices (like ``kv_share_layers``) whose self-attention stays dense (the configured core
    attention) under ``page_sparse_selector``; e.g. the first attention layer of an attention-first hybrid."""

    linear_kronlstm_forget_offset: float = 0.0
    """KronLSTM: a fixed extra decay per step on every forget channel (log|f| - offset); 0.012 is
    the polar forget gate's init cap without its angle."""

    linear_kronlstm_unit_write: bool = False
    """KronLSTM with linear_fla_allow_neg_eigval (s = 2): keep the write c in [0, 1] by construction.
    The op's s scales the write cap as well as the erase, so without this the write is s * c in
    [0, 2]; with it only the erase is extended (s * beta in [0, 2])."""

    linear_power_deg: int = 2
    """Power retention (variant "power", megatron/core/ssm/power_retention.py): the even degree
    of the (q . k)^deg similarity; the state per head is binom(d+deg-1, deg) x (d+1). The
    public Triton kernels (the baseline) implement deg = 2."""

    linear_power_chunk_size: int = 256
    """Power retention: the chunk size of the chunked algorithm (256: 15% faster than 128 on
    H100 at head dim 64, the speed suite's chunk sweep)."""

    linear_power_switch_over_seq_len: int = 8192
    """Power retention: sequences up to this length run the quadratic (attention) form, longer
    ones the chunked recurrence. At 4096 tokens the attention form is 1.7x (head dim 64) to
    7x (128) faster than the best chunk size on H100 (bench_power.py); 0: always chunked."""

    linear_power_attention_impl: str = "triton"
    """Power retention's quadratic form: "triton" (megatron/core/fusions/fused_power_attention.py:
    a flash-style kernel without softmax rescaling, deg 2; on H100 1.1-1.3x faster than
    retention's kernel at head dim 64-256, bench_power.py), "retention" (the package's Triton
    kernel) or "flex" (FlexAttention with the deg-th power and the gate as a score_mod)."""

    linear_power_rope: bool = False
    """Power retention: rotary embeddings on q / k (the reference model's choice); off = NoPE."""

    linear_triadic_e: int = 2
    """Triadic linear attention (variant "triadic", megatron/core/ssm/triadic.py): E, the
    number of state slices per head (the second key's width); 1 is the base mixer."""

    linear_triadic_base: str = "kda"
    """The delta rule the triadic state extends: "gdn" (a decay per slice), "kda" (plus KDA's
    per-channel decay) or "ckda" (the signed channel gate of linear_fla_gate, beta up to 2)."""

    linear_triadic_kernel: str = "auto"
    """Triadic backend: "kda" (FLA's chunk_kda on the expanded keys; every base, E*D <= 256),
    "cute" (cute-triadic-gdn's CuTe kernels: base gdn, head dim 128, sm90+) or "auto" (cute
    when it applies and is installed, else kda)."""

    linear_fla_gate: str = "signed_sigmoid2"
    """Decay-gate parameterisation. "softplus"/"sigmoid" give alpha in (0,1];
    "signed_sigmoid2"/"signed_tanh" give alpha in [-1,1]. The signed forms plus
    allow_neg_eigval are what admit a negative spectrum."""

    linear_fla_output_gate: str = "linear"
    """Output gate: "linear" (Kimi K3) or "lowrank" (Kimi Linear)."""

    linear_fla_lower_bound: float = -5.0
    """Floor of the log decay gate; also its eps floor. Must be in [-5, 0)."""

    linear_fla_allow_neg_eigval: bool = True
    """beta in (0, 2) rather than (0, 1), i.e. allow Householder reflections."""

    linear_fla_drop_silu: bool = True
    """signed_kda only: replace the q/k/v SiLU (after the short convs) with the
    identity. True is what every signed_kda run so far used -- it was the legacy
    layer's default and was never passed -- while the released
    ComplexKimiDeltaAttention defaults to False, so it is passed explicitly."""

    linear_fla_v_gate: str = "signed_sigmoid2"
    """panini only: the value-index gate. "none" reduces panini to signed KDA."""

    linear_fla_lower_bound_v: float = -2.0
    """panini only: floor of log|c| for the value gate. Sets the gauge dynamic
    range; deliberately tighter than the key gate's -5.

    Only affects THROUGHPUT when linear_fla_v_gate_in_kernel is False, where it
    sets value_segment_length() and hence the number of kernel launches. On the
    in-kernel path it is a pure modelling knob."""

    linear_fla_gate_init_style: str = "spread"
    """FLA signed layers only: how the decay gate's dt_bias is initialised.

    "shipped": every channel starts at alpha = +(1 - dt), i.e. exactly the
    unsigned KDA baseline, and training must discover negative channels itself.
    "spread" (this field's default, and the legacy layer's): the same magnitudes
    with the sign flipped on a random half of the channels, plus f_proj's last
    layer scaled by 0.1, so frac(alpha < 0) ~ 0.5 at init.

    Parameter shapes are IDENTICAL either way -- this only changes initial
    values -- so a "shipped" arm needs no re-matching of ffn.

    This is a confound for the signed-vs-unsigned comparison: kda7 has no such
    mechanism (all channels positive), so skda7/pda7 on "spread" differ from it
    in BOTH parameterisation and initialisation. FLA's own docstring flags this,
    and notes its init targets exp(-dt) to match the unsigned gates bit for bit.
    The released ComplexKimiDeltaAttention defaults to "shipped"; the legacy
    layer defaulted to "spread". It is always passed explicitly, so the default
    here is what decides, and it stays "spread" to keep earlier runs as they
    were."""

    linear_fla_gate_neg_frac: Optional[float] = None
    """FLA signed layers: fraction of decay-gate channels initialised NEGATIVE.

    FLA offers only two bundled presets -- "shipped" = (neg_frac 0.0, fproj
    scale 1.0) and "spread" = (neg_frac 0.5, fproj scale 0.1) -- which confound
    sign diversity with the input-dependence of the gate. Setting this (and/or
    linear_fla_gate_fproj_scale) builds the layer with the "shipped" init and
    then re-signs dt_bias here, so the two are independent.

    Sign and magnitude share one pre-activation u: |alpha| = eps + (1-eps)
    |tanh(u/2)| and s = sign(u), so |alpha| -> eps at the crossing. A channel
    born at the wrong sign can only cross by walking through near-total state
    erasure, which is why the negative fraction is a real prior and not a free
    initialisation choice."""

    linear_fla_gate_fproj_scale: Optional[float] = None
    """FLA signed layers: multiplier on f_proj's last layer at init.

    FLA's "spread" hardcodes 0.1 so the assigned sign is not swamped by the
    input-dependent term -- but that also damps how much the gate responds to
    the input at all, which is the thing a per-key-dim gate is for. Set
    explicitly to separate the two effects."""

    linear_fla_v_gate_init_style: Optional[str] = None
    """panini only: the same for the VALUE gate. None follows
    linear_fla_gate_init_style, which is FLA's own behaviour."""

    linear_fla_megatron_init: bool = False
    """Re-initialize the projections of the self-contained FLA layers (kda, signed_kda,
    panini, complex_kda and its gated NoPE attention) the Megatron way: every
    ``nn.Linear`` weight with ``init_method``, the output projection ``o_proj`` with
    ``output_layer_init_method``. FLA's own layers keep PyTorch's default init, whose
    output projection is ~7x larger than Megatron's scaled init, so at the start of
    training these mixers write much more into the residual stream than the other
    mixers do. Gate parameters (A_log, dt_bias) and biases keep FLA's init. Off by
    default so earlier runs stay reproducible."""

    linear_fla_kda_backend: str = "fla"
    """complex_kda only: the kernels of the KDA recurrence. "fla" (default): fla's Triton chunk kernels.
    "cudnn": cuDNN Frontend's Hopper (sm90) fused KDA forward / backward (submodules/cudnn-frontend,
    megatron/core/ssm/cudnn_kda.py) with Complex KDA's sign as a q / k gauge; calls outside its scope (other GPUs,
    head dim != 128, initial / final state, context parallelism) keep fla's kernels."""

    linear_fla_kda_exact_key_norm: bool = False
    """complex_kda: fold the key normalization into fp32 scalars (megatron/core/ssm/kda_exact_norm.py): the chunk
    kernels get the raw bf16 key, beta / d and sqrt(d) v with d = k^T k in fp32, so the erase term's eigenvalue is
    exactly 1 - beta for the key they hold. The kernels' fp32-normalized, bf16-stored unit keys have |k|^2 = 1 + ~1e-3:
    with beta at 2 and no decay a head's state then grows ~0.25 % per token (1e34 / inf outputs, v4b layer 46). Same
    function and states in exact arithmetic; either backend."""

    linear_fla_kda_akk_fp32: bool = False
    """complex_kda, fla backend: store the chunk kernels' within-chunk inverse Akk in fp32 (fla.ops.kda.akk_precision;
    products with Akk split into two bf16 dots). With the bf16 Akk an exactly marginal head (beta = 2, unit key, no
    decay) explodes although its recurrence is bounded; fp32 Akk keeps it finite (+~12 % CKDA kernel time). The cuDNN
    backend does the same with its own inverse (forward Tinv and backward k_prep A as a bf16 head + tail)."""

    linear_fla_kda_check_dir: Optional[str] = None
    """linear_fla_kda_backend "cudnn" only, a debugging aid: check every cuDNN KDA forward / backward output for
    non-finite values (one host sync per call) and, on the first ones of a rank, save the kernel's exact operands
    to this directory (cudnn_kda_<fwd|bwd>_r<rank>_<n>.pt) for an offline replay against fla's kernels.
    Either backend: megatron/core/ssm/kda_check.py captures the Complex KDA calls whose output or gradients are
    non-finite or spike (linear_fla_kda_check_spike_factor) at the chunk_kda boundary."""

    linear_fla_kda_check_spike_factor: float = 0.0
    """With linear_fla_kda_check_dir: a Complex KDA call also triggers a capture when the absolute maximum of its
    output or of a gradient exceeds this factor times the largest one of the process's first 400 calls (0: only
    non-finite values trigger)."""

    linear_fla_kda_check_iterations: Optional[List[int]] = None
    """With linear_fla_kda_check_dir: save captures only in these iterations (the step numbers the training log
    prints); triggers in other iterations are only logged. None: every iteration (at most 2 saves per rank)."""

    linear_fla_torch_compile: bool = False
    """Wrap the FLA layer's forward in torch.compile to fuse the gate/projection
    epilogues that sit around the Triton kernel.

    CUDA graphs (cuda_graph_impl) already remove launch overhead but do not fuse,
    so every elementwise gate op still round-trips HBM. Measured per-layer
    fwd+bwd at B16/T4096/hidden512 on GH200, eager -> compiled: panini
    24.24 -> 15.53 ms (1.56x), signed_kda 11.07 -> 8.90 (1.24x), but plain kda
    6.92 -> 7.99 (0.87x -- SLOWER). Enable it per variant, not globally: layers
    with little torch-side glue only pay the overhead.

    Requires excluding running_sign from dynamo; see
    _exclude_running_sign_from_dynamo in megatron/core/ssm/fla_hybrid.py."""

    linear_fla_v_gate_in_kernel: bool = True
    """panini only: apply the value gauge INSIDE the kernel instead of looping
    over segments in Python.

    Off (the FLA default), the layer re-bases the value gauge per segment around
    chunk_kda, costing T/value_segment_length(lower_bound_v) launches per layer
    per forward -- 64 launches at the default lower_bound_v=-2.0 with T=4096,
    each on only 64 tokens. Measured at the matched-down 0.1B geometry that is
    1179 ms/iter (67.3 TFLOP/s) versus 332 for plain kda. On the in-kernel path
    the same re-basing rides in BC=16 tiles inside launches that already happen,
    so lower_bound_v no longer trades against speed.

    Defaults to True here, unlike FLA, whose False keeps the reference gauge as
    the shipped path."""

    """Upper bound of the delta-rule step size beta for the gated delta net.

    beta is produced as ``linear_beta_max * sigmoid(x)``, so this sets the range
    to ``[0, linear_beta_max)``. The delta rule applies the state transition
    ``(I - beta k k^T)``, whose eigenvalues therefore lie in
    ``(1 - linear_beta_max, 1]``:

    - ``1.0`` (default) -> eigenvalues in ``(0, 1]``, the standard DeltaNet /
      GatedDeltaNet formulation.
    - ``2.0`` -> eigenvalues in ``(-1, 1]``. Allowing negative eigenvalues lets
      the recurrence represent reflections rather than only contractions, which
      is what enables state tracking (e.g. parity / group word problems) that
      is provably out of reach for [0, 1]-constrained linear RNNs.
      See Grazzi et al., "Unlocking State-Tracking in Linear RNNs Through
      Negative Eigenvalues".

    Values other than 1.0 and 2.0 are permitted but untested."""

    linear_beta_activation: str = "sigmoid"
    """Shape of the delta-rule step size beta for the gated delta net.

    beta is ``linear_beta_max * g(x)`` where ``g`` maps to ``(0, 1)``:

    - ``"sigmoid"`` (default): ``g(x) = sigmoid(x)``. Steepest at x=0
      (slope 1/4), so the eigenvalue moves fastest through the middle of its
      range and no particular value is favoured.
    - ``"double_sigmoid"``: ``g(x) = (sigmoid(4(x-1)) + sigmoid(4(x+1))) / 2``.
      Two offset sigmoids sum to a curve with the same ``(0, 1)`` range but a
      flat plateau at ``g(0) = 0.5`` (slope ~0.071, ~3.5x flatter than sigmoid).
      Paired with ``linear_beta_max=2.0`` this is exactly
      ``sigmoid(4(x-1)) + sigmoid(4(x+1))``: beta plateaus at 1.0, i.e. the
      transition eigenvalue ``1 - beta`` plateaus at 0 — the pure delta-rule
      "erase" point. The flat region makes that the stable default the model
      sits at unless the pre-activation is pushed away from 0, while still
      reaching contraction (beta<1) and reflection (beta>1) at the tails."""

    ####################
    # Complex KDA
    ####################
    # Complex KDA is Kimi Delta Attention with the ranges of BOTH recurrence
    # parameters extended so the transition can be signed. The Householder rate
    # beta is the shared `linear_beta_max` above -- 2.0 is the extended range --
    # and the fields here are the decay gate, which is what Complex KDA adds
    # over KDA and what no other variant in this file has.
    #
    # Every default below is the underlying layer's own, so declaring the
    # variant and nothing else builds the shipped configuration.
    linear_gate_activation: Literal[
        'softplus', 'sigmoid', 'signed_sigmoid2', 'signed_tanh'
    ] = 'signed_sigmoid2'
    """Parameterisation of the channel-wise decay gate alpha, for complex_kda.

    The transition is ``(I - beta k k^T) Diag(alpha)``. This selects how alpha
    is produced from its pre-activation, and therefore its range:

    - ``"softplus"``: ``alpha = exp(-softplus(x))`` in ``(0, 1]``. KDA's own
      parameterisation; the transition cannot change sign.
    - ``"sigmoid"``: ``alpha = sigmoid(x)`` in ``(0, 1)``. Bounded, unsigned.
    - ``"signed_sigmoid2"`` (default): ``alpha = 2 sigmoid(x) - 1`` in
      ``(-1, 1)``. Signed, so a channel can reflect rather than only decay.
    - ``"signed_tanh"``: ``alpha = tanh(x)`` in ``(-1, 1)``. Signed, steeper
      through zero.

    Only the signed forms permit the rotations and reflections the extended
    range exists for. Paired with ``linear_beta_max=2.0`` both eigenvalue
    factors are signed, which is the full Complex-KDA setting."""

    linear_gate_init_style: Literal['shipped', 'spread'] = 'shipped'
    """Initialisation of the decay gate, for complex_kda. Signed gates only.

    ``"shipped"`` starts every channel at the same point; ``"spread"``
    initialises two populations. Ignored by unsigned gates."""

    linear_gate_lower_bound: float = -5.0
    """Lower bound on the decay gate's pre-activation, for complex_kda.

    Clamps how fast a channel may forget within one step."""

    linear_gate_forget_offset: float = 0.0
    """complex_kda: a fixed extra decay per step on every channel (log|alpha| - offset, clamped at
    linear_gate_lower_bound): shorter memory horizons."""

    linear_output_gate: Literal['lowrank', 'linear'] = 'lowrank'
    """Shape of the output gate, for complex_kda.

    ``"lowrank"`` factorises it through a bottleneck; ``"linear"`` is a single
    projection. This changes the parameter count, so it is part of what a
    parameter-matched comparison has to hold fixed."""

    linear_hybrid_attention: Literal['standard', 'gated_nope'] = 'standard'
    """What the FULL-ATTENTION layers of a complex_kda hybrid are.

    ``"standard"`` (default) leaves them as Megatron's own attention.

    ``"gated_nope"`` makes them output-gated attention without a position
    embedding, which is what the published hybrids in this family use: Kimi
    Linear interleaves NoPE full attention because the linear layers already
    carry position, and Qwen3-Next gates its attention output. The gate alone
    is ``hidden_size ** 2`` parameters per attention layer, so the two settings
    are different models and not a preference -- a parameter-matched comparison
    has to name which one it means."""

    linear_drop_qkv_silu: bool = False
    """Replace the q/k/v SiLU with the identity, for complex_kda.

    SiLU is bounded below at about -0.278, so it pushes q/k/v toward the
    non-negative orthant. ``k`` is the DIRECTION of the rank-1 update
    ``(I - beta k k^T)``, so leaving the SiLU in restricts which update
    directions are reachable -- which interacts with the signed gate and is
    therefore a term a signed-vs-unsigned comparison must set deliberately
    rather than inherit."""

    ckda_branch: Optional[Literal["attention", "kronlstm", "kvshare"]] = None
    """A second mixer in parallel to the complex_kda mixer of the layers ``ckda_branch_layers``
    (megatron/core/ssm/ckda_branch.py): ``out = alpha(t) * ckda(x) + m(t) * gamma * branch(x)``.
    ``"attention"`` is Megatron's own softmax attention as the hybrid's ``*`` layers build it
    (kv_channels, output gate, qk norm, XSA, NoPE) with ``ckda_branch_num_query_groups`` KV
    groups; ``"kronlstm"`` is the KronLSTM layer (the ``linear_kronlstm_*`` / ``linear_fla_*``
    settings); ``"kvshare"`` is that attention with its own query (and output gate) projection
    only, reading the keys / values of an earlier attention layer (``ckda_branch_kv_source_layers``):
    no KV cache of its own. ``gamma`` (one per layer, 0 at insertion) makes the branch start as a
    no-op; the branch's weights come from checkpoint surgery
    (scripts/korbi/production/add_ckda_branch.py)."""

    kv_share_layers: Optional[list[int]] = None
    """First-class ``V`` hybrid layers: 0-based layer indices, paired with ``kv_share_source_layers``."""
    kv_share_source_layers: Optional[list[int]] = None
    """For each ``kv_share_layers`` entry, the 0-based earlier attention layer whose keys / values
    the V layer reads. A V layer is a shared-KV attention layer in the pattern, not a ckda_branch."""

    v_block_gate_ramp: int = 0
    """Ramp length, in iterations, of the residual-level gate on every inserted ``V`` layer.

    0 (the default) gates nothing: the layer writes its whole mHC delta from step 0, which is
    what v4a does. A positive value writes ``streams + r(t) * (write - streams)`` with
    ``r(t) = clamp((t - v_block_gate_start_iteration) / ramp, 0, 1)``, so at ``r = 0`` the
    inserted layer is an exact identity -- no attention write and no ``h_res`` stream mixing --
    and both ramp in together. The gate is a schedule, not a parameter: nothing is added to the
    checkpoint, and the lerp is skipped once ``r`` reaches 1, so an export past the ramp carries
    no gate. See docs/v4b_plan.md.
    """

    v_block_gate_start_iteration: int = 0
    """Iteration the ``v_block_gate_ramp`` counts from: the step the V layers were inserted at."""

    v_block_learnable_gate: bool = False
    """Learnable gates on every inserted ``V`` layer instead of the ``v_block_gate_ramp`` schedule.

    The layer writes ``(1 - rho) * streams + rho * (h_res @ streams) + h_post^T (g_v * out)``:
    ``g_v`` (``v_gate.out_gate``) scales the attention write and ``rho`` (``v_gate.res_gate``) the
    ``h_res`` stream mixing. Both are one-element parameters, 0 at insertion, so the layer is an
    exact identity at step 0. Unlike a schedule, both gates get a gradient at step 0
    (``dL/dg_v = <delta, h_post^T out>`` with a copy-initialized branch whose output is not zero,
    ``dL/drho = <delta, h_res @ streams - streams>``), so they open themselves while the branch is
    already a working attention: 300 steps adapt a working path instead of bootstrapping a random
    one. A convex combination of two doubly stochastic mixers stays doubly stochastic, so the
    residual stays norm-preserving for every ``rho``. The gates are checkpoint tensors (Adam
    state); the export folds ``g_v`` into ``linear_proj`` and ``rho`` into the mixer's ``h_res``.
    Mutually exclusive with a positive ``v_block_gate_ramp``. See docs/v4b_plan.md.
    """

    ckda_branch_serial: bool = False
    """Run the ``ckda_branch`` after the complex_kda mixer instead of beside it.

    The branch then receives ``LayerNorm(ckda(x))`` and the layer computes
    ``out = ckda(x) + m(t) * gamma * branch(LayerNorm(ckda(x)))``.  ``gamma`` is
    still one learned scalar per layer and is 0 at insertion, so the layer is
    function-preserving at zero.  This is a serial *branch* inside the existing
    layer, not an extra depth layer: the layer count and the checkpoint layout
    are unchanged.  It exists so the post-stitch v4a variant can be evaluated
    without changing the model depth (docs/recall_surgery_ambitious.md §22).
    """

    ckda_branch_layers: Optional[list[int]] = None
    """0-based indices (in the decoder's layer list, as the checkpoint keys
    ``decoder.layers.<i>``) of the complex_kda layers that get the branch."""

    ckda_branch_num_query_groups: int = 2
    """KV groups of the attention branch (its query heads: num_attention_heads)."""

    ckda_branch_kv_source_layers: Optional[list[int]] = None
    """``ckda_branch="kvshare"``: per entry of ``ckda_branch_layers``, the 0-based index of the
    attention layer whose keys / values (after its k norm, as its own core attention gets them) the
    branch attends over. They are detached: the source layer's projections get no gradient from the
    branch (full-layer recompute runs the source's forward without autograd)."""

    ckda_branch_start_iteration: int = 0
    """The iteration the branch was inserted at; the schedules below count from it."""

    ckda_branch_alpha_hold: int = 25
    """Steps after insertion with alpha = 1 (the complex_kda mixer at full weight)."""

    ckda_branch_alpha_ramp: int = 175
    """Then alpha falls linearly to ``ckda_branch_alpha_end`` over this many steps."""

    ckda_branch_alpha_end: float = 0.0
    """alpha after the ramp (0: the layer is the branch alone)."""

    ckda_branch_m_start: float = 4.0
    """External multiplier m of the branch's output at insertion: the branch's contribution grows
    m times faster than its weights alone would move it."""

    ckda_branch_m_ramp: int = 200
    """m falls linearly from ``ckda_branch_m_start`` to 1 over this many steps."""

    ckda_branch_crossfade: bool = False
    """Crossfade instead of the additive gamma: ``out = alpha(t) * ckda + (1 - alpha(t)) * (1 + scale *
    gamma) * branch`` -- the two weights add up to 1 (gamma, 0 at insertion, a learnt correction of the
    branch's scale; m unused). The hand-over completes on the alpha schedule whatever gamma learns."""

    ckda_branch_calibrate: bool = False
    """Scale the branch to the complex_kda mixer's output RMS: a persistent per-layer buffer
    ``branch_mix.calib`` (0 in the surgery checkpoint = not yet measured) is set on the first training
    forward to RMS(ckda) / RMS(branch), the sums of squares all-reduced over every rank, and multiplies
    the branch's weight: ``(1 - alpha) * calib * (1 + scale * gamma)`` (crossfade). Needs pipeline
    parallel size 1 (every rank runs every layer)."""

    ckda_branch_gamma_scale: float = 1.0
    """The layer uses ``ckda_branch_gamma_scale * gamma`` (gamma the parameter): Adam moves gamma by
    about lr per step whatever its gradient's size, so this sets how fast the branch's share of the
    layer can grow (1: lr per step, 8.5e-4 in the main run, ~0.2 over a 200-step hand-over)."""

    attention_head_temperature: bool = False
    """A learned temperature per query head on the softmax-attention layers: the normalized query of head h is
    multiplied by ``head_temperature[h]`` (initialized to 1, so a checkpoint without it computes exactly what it
    computed before; a 1-D parameter, trained by the scalar optimizer) -- the logit scale of each head becomes
    learnable (small31 arm T, docs/recall_surgery_ambitious.md §14.8). Needs split q / k / v."""

    muon_scale_reference_ffn_hidden_size: Optional[int] = None
    """Muon-family optimizers scale a matrix's orthogonalized update by a factor of its shape (sqrt(max(m, n))
    for scale_mode spectral). With this set, the dense MLP's linear_fc1 / linear_fc2 weights get the update scale of
    the same matrices at this ffn_hidden_size instead of the actual one: a widened MLP (e.g. 3584 -> 4608 by
    checkpoint surgery) keeps the effective learning rate of the model it was widened from (small31 arm W',
    docs/recall_surgery_ambitious.md §14.8). Parameter groups are unchanged (a per-parameter factor in the
    optimizer's orthogonalization)."""

    ckda_branch_rest_dropout: float = 0.0
    """Dropout on everything but the ckda_branch branches ("the rest"), in training only: the complex_kda term of
    the branch layers (inside the branch mix, before the branch is added) and the outputs of every other
    attention, complex_kda and MLP sublayer (at the mHC write); the branches and the Engram layers are not
    dropped. Forces the model to carry information through the new branches while the rest is unreliable
    (small31 arm D, docs/recall_surgery_ambitious.md §14.8). Needs the mHC residual (mhc)."""

    ckda_branch_log_interval: int = 10
    """Every this many iterations, rank 0 prints per branch layer alpha, m, gamma and the RMS of
    both mixers' outputs (``[ckda_branch]`` lines; 0: never)."""

    linear_beta_adam: bool = False
    """complex_kda under a Muon-family optimizer: train the beta projection (``b_proj``,
    hidden -> one scalar per value head) with the scalar optimizer (Adam) instead of the
    matrix optimizer, as the MoE router. Its rows are independent per-head gates: an
    orthogonalized update moves every head's row by the same step whatever its gradient.
    The decay-gate (alpha) and output-gate projections produce a vector per head and stay
    on the matrix optimizer."""

    ####################
    # mLSTM
    ####################
    mlstm_backend: str = 'chunkwise--triton_xl_chunk'
    """mlstm_kernels sequence kernel used by the mLSTM attention variant."""

    mlstm_chunk_size: int = 128
    """Chunk size of the chunkwise-parallel mLSTM kernel. 128 is the fastest on H100/H200."""

    mlstm_gate_soft_cap: Optional[float] = 15.0
    """Soft cap for the mLSTM input/forget gate preactivations. None disables capping."""

    mlstm_igate_bias_init: float = -10.0
    """Initial value of the mLSTM input-gate bias (filled across all heads). Larger
    (less negative) values open the input gate earlier in training."""

    mlstm_conv1d: bool = False
    """Apply a short depthwise causal conv over q,k,v before the mLSTM cell
    (xLSTM conv branch / GatedDeltaNet-style, via FLA causal_conv1d). Kernel
    width is taken from ``linear_conv_kernel_dim``."""

    ####################
    # initialization
    ####################
    init_method: Optional[Callable] = None
    """Method to initialize weights. Note that bias is always set to zero. Should be a function that
    takes a single Tensor and initializes it. If None, will be set to
    megatron.core.utils.init_method_normal(init_method_std) which is torch nn init normal with
    mean=0.0 and std=init_method_std."""

    output_layer_init_method: Optional[Callable] = None
    """Method to initialize weights of the output layer of both attention and MLP blocks. If None,
    will be set to megatron.core.utils.scaled_init_method_normal(init_method_std) which is torch nn
    init normal with mean=0.0 and std=init_method_std / math.sqrt(2.0 * num_layers).
    Note: this does not control vocab readout/unembedding initialization."""

    init_method_std: float = 0.02
    """Standard deviation of the zero mean normal for the default initialization method, not used if
    init_method and output_layer_init_method are provided."""

    embedding_init_method: Optional[Callable] = None
    """
    Method to initialize weights of the embedding layer. If None, will be set as described 
    in init_method above.
    """

    embedding_init_method_std: Optional[float] = None
    """
    Standard deviation of the zero mean normal for the default initialization method for the 
    embedding layer. If None, will be set to init_method_std. Setting this to a value around
    1.0 may avoid loss spikes in training. Setting this to any value will also skip applying
    weight decay on embedding weights to avoid shrinkage towards zero.
    See https://arxiv.org/abs/2312.16903 for more details.
    """

    init_model_with_meta_device: bool = False
    """
    If True, initializes the model with the meta device. This is helpful for
    training of very large models. This feature is only works when megatron fsdp is turned on.
    """

    ####################
    # MuP (Maximal Update Parameterization)
    ####################
    use_mup: bool = False
    """
    Enable Maximal Update Parameterization (MuP) for hyperparameter transfer across
    model widths. When enabled, learning rates and initialization are scaled according
    to the width multiplier to ensure consistent training dynamics.
    """

    mup_width_mult: float = 1.0
    """
    Width multiplier for MuP scaling, computed as hidden_size / mup_base_hidden_size.
    This value is automatically computed in __post_init__ when use_mup is enabled.
    """

    mup_base_hidden_size: Optional[int] = None
    """
    Base hidden size for MuP width scaling. This is the reference width from which
    scaling factors are computed. Defaults to hidden_size if not specified (base model
    case where width_mult=1.0). Set this to your base/proxy model's hidden size when
    scaling up.
    """

    embedding_norm: bool = False
    """RMSNorm on the word-embedding output (after the lookup and any multiplier, before the first
    layer), with a learnable gain (init 1; a 1-D parameter: Adam, no weight decay). Fixes the first
    layers' residual stream at rms ~gain for every token, whatever the embedding rows' scale does
    over training -- unlike ``embedding_multiplier``, which scales with the rows and, under Adam,
    multiplies the embedding's effective lr. BLOOM's embedding LayerNorm, for stability. The LDM v3
    run's front stream stayed at rms ~0.02 (init std), where the first pre-norms' backward gain is
    ~1 / rms and the depth-memory reads dominated the front inputs."""

    embedding_multiplier: float = 1.0
    """Fixed scale on the word-embedding output (after the lookup, before the first layer), without
    muP (``mup_embedding_mult`` applies only with ``use_mup``). The embedding starts at init std
    ~0.02 and grows only lr-limited under Adam, so the first sublayers see a tiny residual stream:
    their pre-norm's backward gain ~1/rms is large there and, under Linear Depth Memory, the memory
    reads dominate the front inputs (the LDM v3 run's front-site instability). E.g. 50 brings the
    stream at the first site to rms ~1. Default 1.0 (no scaling)."""

    mup_embedding_mult: float = 1.0
    """
    Multiplier for embedding layer output. Applied after the embedding lookup.
    Default: 1.0 (no scaling).
    """

    mup_output_mult: float = 1.0
    """
    Multiplier for output logits before softmax. When MuP is enabled and this is left
    at 1.0, it is auto-set to 1/mup_width_mult to keep output variance stable across
    widths. Override to customize output scaling.
    Default: 1.0.
    """

    mup_base_head_dim: Optional[float] = None
    """
    Base head dimension for MuP attention scaling. When set,
    softmax_scale = sqrt(mup_base_head_dim) / (kv_channels ** mup_attn_scale_power).
    Set to base model's d_head (e.g., 64) to match standard 1/sqrt(d_head) scaling
    at the base width, ensuring non-MuP compatibility for that specific value.
    """

    mup_attn_scale_power: float = 1.0
    """
    Power for attention scaling: softmax_scale = 1 / (kv_channels ** mup_attn_scale_power).
    0.5 = standard attention (1/sqrt(d_head)), 1.0 = MuP attention (1/d_head).
    Default: 1.0 (MuP scaling when use_mup is True). Set to 0.5 for standard scaling.
    """

    ####################
    # mixed-precision
    ####################
    apply_query_key_layer_scaling: bool = False
    """If true, scale Q * K^T by 1 / layer-number. This improve numeric stability when training with
    fp16. Also sets `attention_softmax_in_fp32` to True."""

    attention_softmax_in_fp32: bool = True
    """If True, run attention masking and softmax in fp32. This should be True if
    apply_query_key_layer_scaling is True."""

    disable_bf16_reduced_precision_matmul: bool = False
    """If True, sets torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False to
    prevent matmul from using reduced precision accumulation when using BF16."""

    ####################
    # output layer (LM head)
    ####################
    final_logit_softcapping: Optional[float] = None
    """If set, soft-cap the final output-layer (LM head) logits with
    ``c * tanh(logits / c)`` where ``c`` is this value (e.g. 30.0 as in Gemma 2). Bounds the
    logits to ``(-c, c)``. Applied on the local tensor-parallel shard before the loss."""

    tweo_implementation: str = "fused"
    """TWEO adjoint backend; reference retains the original debug implementation."""

    tweo_diagnostics_interval: int = 100
    """Full TWEO moments every N updates; zero disables only diagnostics."""

    tweo_loss_coeff: float = 0.0
    """Target coefficient of post-residual TWEO; zero preserves the original path."""

    tweo_tau: float = 3.0
    """Activation scale in the fourth-moment penalty (paper default 3)."""

    tweo_start_step: int = 0
    """Absolute consumed-update coordinate at which coefficient ramp begins."""

    tweo_warmup_steps: int = 0
    """Linear coefficient ramp duration; independent of learning-rate warmup."""

    output_z_loss_coeff: Optional[float] = None
    """Scaling coefficient for the output (LM head) z-loss, an auxiliary loss
    ``coeff * mean(logsumexp(logits, dim=vocab) ** 2)`` that keeps the softmax log-normalizer
    close to zero for training stability (PaLM/Chinchilla). A starting value of 1e-4 is
    recommended. This is the LM-head analog of ``moe_z_loss_coeff`` for the router."""

    ####################
    # fusion
    ####################
    bias_activation_fusion: bool = False
    """If True, fuses bias addition and the activation function when possible."""

    masked_softmax_fusion: bool = False
    """If True, uses softmax fusion."""

    persist_layer_norm: bool = False
    """If True, uses the persistent fused layer norm kernel. This kernel only supports a fixed set
    of hidden sizes."""

    memory_efficient_layer_norm: bool = False
    """If True, and using local layers (not from TransformerEngine), tells Apex to use the memory
    efficient fused LayerNorm kernel. Ignored if not using LayerNorm."""

    bias_dropout_fusion: bool = False  # TODO: this should be bias_dropout_add_fusion?
    """If True, uses bias dropout fusion."""

    apply_rope_fusion: bool = False
    """If True, use fused RoPE kernel."""

    use_fused_weighted_squared_relu: bool = False
    """If True, uses fused weighted squared relu kernel when using MoE."""

    fused_single_qkv_rope: bool = False
    """If set, avoid splitting QKV before ROPE forward and avoid concatenating ROPE dgrads."""

    gdn_fused_out_norm: bool = False
    """Gated DeltaNet (G layers): the output RMSNorm and its silu gate as FLA's fused
    rms_norm_gated (one Triton kernel each way) instead of TE norm + eager gating."""

    fused_short_conv: bool = False
    """ShortConv (`C` layers): the gated depthwise causal convolution C * conv(B * x) as one
    Triton kernel each way (megatron/core/fusions/fused_short_conv.py); unpacked
    sequences without context parallelism (others keep the unfused path)."""

    swiglu_triton: bool = False
    """Bias-free SwiGLU through two Triton kernels (megatron/core/fusions/fused_swiglu_triton.py)
    instead of the torch.compile'd swiglu (only with bias_swiglu_fusion and no bias)."""

    fused_qk_norm_rope: bool = False
    """Self-attention with qk_layernorm (RMSNorm), with RoPE or NoPE: one Triton kernel from
    the fused QKV projection to normed (and, with RoPE, rotated) q / k and v, and one back
    (megatron/core/fusions/fused_qk_norm_rope.py) instead of split + two norms + two RoPEs
    (+ concat in the backward). Raises if a layer does not qualify (training only)."""

    fused_residual_rmsnorm: bool = False
    """If True, fuses residual connection and RMSNorm backward pass when TE is used."""

    use_transformer_engine_op_fuser: bool = False
    """If True, submodules may use Transformer Engine's operation fuser
    API to enable advanced fusions."""

    ####################
    # activation recomputation
    ####################
    recompute_granularity: Optional[Literal['full', 'selective']] = None
    """Determines which type of activation recompute to use.  Megatron-core supports 'selective'
    activation checkpointing where the submodules set in --recompute-modules is checkpointed.
    The default is "core_attn" which is the memory intensive part of attention.
    These memory intensive activations are also less compute intensive which makes activation
    checkpointing more efficient for LLMs (20B+).  See Reducing Activation Recomputation in Large
    Transformer Models (https://arxiv.org/abs/2205.05198) for more details.  'full' will checkpoint
    the entire transformer layer.  If None, no recompute is performed and all activations are saved.
    If set, must be 'selective' or 'full'. 'selective' always uses all layers.
    """

    recompute_method: Optional[Literal['uniform', 'block']] = None
    """Determines which transformer layers will be recomputed. uniform will uniformly divide the
    total number of transformer layers in a transformer block and recompute the input activation of
    each divided chunk at the specified granularity.  block will recompute the input activations for
    only a set number of transformer layers per pipeline stage.  The rest of the layers in the
    pipeline stage will not have any activations recomputed.  If None, and recompute is enabled, all
    layers will do recomputation. If set, must be 'uniform' or 'block'."""

    recompute_num_layers: Optional[int] = None
    """When recompute_method is uniform, recompute_num_layers is the number of transformer layers in
    each uniformly divided recompute unit.  When recompute_method is block, recompute_num_layers is
    the number of transformer layers to recompute within each pipeline stage.  Must be None for
    'selective' activation checkpointing."""

    distribute_saved_activations: Optional[bool] = False
    """If True, distribute recomputed activations across the model parallel group."""

    recompute_modules: Optional[List[str]] = None
    """The submodules to recompute.
    choices: "core_attn", "moe_act", "layernorm", "mla_up_proj", "mlp", "moe",
    "shared_experts", "gdn_norm_out".
    default: ["core_attn"].
    "core_attn": recompute the core attention part of the transformer layer.
    "moe_act": recompute the MoE MLP activation function.
    "layernorm": recompute the input_layernorm and pre_mlp_layernorm.
    "mla_up_proj": recompute the MLA up projection and RoPE applying parts.
    "mlp": recompute the dense MLP submodule.
    "moe": recompute the MoE layer.
    "shared_experts": recompute the shared experts in the MoE layer.
    "gdn_norm_out": recompute the GatedDeltaNet output norm and HP-to-CP all-to-all.
    "moe_act", "layernorm", "mla_up_proj", and "gdn_norm_out" use output-discarding checkpointing,
    "core_attn", "mlp", "moe", and "shared_experts" use normal checkpointing.
    """

    ####################
    # fp8 related
    ####################
    fp8: Optional[Literal['e4m3', 'hybrid']] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--fp8-format"]}}
    )
    """If set, enables the use of FP8 precision through Transformer Engine. There are 2 predefined
    choices (1) 'e4m3' uniformly uses e4m3 for all FP8 tensors, (2) 'hybrid' uses e4m3 for all FP8
    activation and weight tensors and e5m2 for all FP8 output activation gradient tensors."""

    fp8_recipe: Optional[Literal['tensorwise', 'delayed', 'mxfp8', 'blockwise', 'custom']] = (
        "delayed"
    )
    """If set, enables the use of FP8 precision through Transformer Engine. There are 5 predefined
    choices (1) 'tensorwise' uses per tensor current scaling recipe, (2) 'delayed'
    uses delayed scaling recipe, 3) 'mxfp8' for Blackwell architecture only,
    4) 'blockwise' for blockwise scaling recipe, 5) 'custom' for custom quantization recipe."""

    fp8_param: bool = False
    """If set, keep the parameters in fp8 precision to save memory. This option must be used
    together with fp8 mode (i.e., TransformerConfig.fp8 is not None). Note that not all parameters
    will be converted to fp8; for example, biases will remain unchanged. The parameters affected are
    primarily the weights of GEMMs. The specific parameters that will be converted to fp8 are
    determined by TE."""

    fp8_quantizer_factory: Optional[str] = None
    """Python import path to a callable quantizer factory, e.g., package.module.quantizer_factory.
    Required when fp8_recipe is custom."""

    fp8_margin: int = 0
    """Margin for the scaling factor computation."""

    fp8_interval: int = 1
    """DEPRECATED from TransformerEngine v1.8.0. This flag is ignored.
    Controls how often the scaling factor is recomputed.
    """

    fp8_amax_history_len: int = 1
    """The length of the amax history window used for scaling factor computation."""

    fp8_amax_compute_algo: Literal['most_recent', 'max'] = "most_recent"
    """Algorithm used for choosing the `amax` value for the scaling factor computation. There are 2
    predefined choices: `max` chooses the largest `amax` in the history window, while `most_recent`
    always chooses the most recently seen value.

    """

    fp8_wgrad: bool = True
    """When set to False, override FP8 config options and do the wgrad computation
    in higher precision."""

    fp8_output_proj: bool = False
    """If True, run the LM-head output projection with a TE ColumnParallelLinear
    under the MXFP8 autocast context. Only active when fp8=True and
    fp8_recipe='mxfp8'."""

    fp8_dot_product_attention: bool = False
    """When set to True, use the FP8 implementation of Dot Product Attention."""

    fp8_multi_head_attention: bool = False
    """When set to True, use the FP8 implementation of Multi Head Attention."""

    tp_only_amax_red: bool = False
    """When set to True, reduce the FP8 AMAX only in the TP or TP-CP domain"""

    first_last_layers_bf16: bool = False
    """If True, retains first and last N TransformerBlocks in BF16 as opposed to FP8."""

    fp8_experts_only: bool = False
    """Run only the routed experts (TEGroupedMLP) in fp8; every other layer (attention, linear
    mixers, shared experts, dense MLPs) stays bf16. For models whose dense GEMMs are too small
    to gain from fp8 while the grouped expert GEMMs do. Needs fp8 with a non-delayed recipe."""

    num_layers_at_start_in_bf16: int = 1
    """Number of layers at the start of the model to keep in BF16 precision when
    first_last_layers_bf16 is True."""

    num_layers_at_end_in_bf16: int = 1
    """Number of layers at the end of the model to keep in BF16 precision when
    first_last_layers_bf16 is True."""

    use_kitchen: bool = False
    """Use the kitchen extension for transformer quantization."""

    use_kitchen_attention: bool = False
    """Use the kitchen extension for attention (instead of TE's attention)."""

    kitchen_attention_backend: Literal["sdpa", "fa"] = "sdpa"
    """Which kitchen attention backend to use when use_kitchen_attention=True.
    "sdpa" for KitchenDotProductAttention, "fa" for KitchenFlashAttention."""

    ####################
    # fp4 related
    ####################
    fp4: Optional[Literal['e2m1']] = field(
        default=None, metadata={"argparse_meta": {"arg_names": ["--fp4-format"]}}
    )
    """If set, enables the use of FP4 precision through Transformer Engine. Currently only 
    supports 'nvfp4' which uses NVFP4BlockScaling recipe (requires TE >= 2.7.0.dev0)."""

    fp4_recipe: Optional[Literal['nvfp4', 'custom']] = "nvfp4"
    """If set, enables the use of FP4 precision through Transformer Engine. Currently only
    'nvfp4' is supported which uses NVFP4BlockScaling recipe for Blackwell+ architecture."""

    fp4_param: bool = field(
        default=False, metadata={"argparse_meta": {"arg_names": ["--fp4-param-gather"]}}
    )
    """If set, keep the parameters in fp4 precision to save memory. This option must be used
    together with fp4 mode (i.e., TransformerConfig.fp4 is not None). Note that not all parameters
    will be converted to fp4; for example, biases will remain unchanged."""

    fp4_quantizer_factory: Optional[str] = None
    """Python import path to a callable quantizer factory, e.g., package.module.quantizer_factory.
    Required when fp4_recipe is custom."""

    high_priority_a2a_comm_stream: bool = False
    """If True, the communication stream created by set_streams for combined 1f1b
    a2a overlap is created with CUDA high priority."""

    ####################
    # MoE related
    ####################
    moe_shared_expert_intermediate_size: Optional[int] = None
    """Shared expert total ffn hidden size.
    It should be equal to 'num_shared_experts * ffn_size_of_each_shared_expert' if
    there are multiple shared experts.
    None means no shared expert.
    By default, the shared experts execute before the router. However, when
    moe_shared_expert_overlap or overlap_moe_expert_parallel_comm is set,
    the shared experts execute after the router, before the routed experts.
    This makes the gradients from the router and the shared experts added in
    different orders to the hidden_states, causing minor numerical differences
    in the hidden_states gradient."""

    moe_shared_expert_gate: bool = False
    """Enable gate for shared expert. Only effective when 
    moe-shared-expert-intermediate-size is set."""

    moe_shared_expert_overlap: bool = False
    """Enable overlapping between shared expert computations and dispatcher communications.
    Without this, the shared experts execute before the router. 
    Only effective when moe-shared-expert-intermediate-size is set.
    """

    use_grouped_gemm_for_shared_expert: bool = False
    """Use GroupedLinear(num_groups=1) for the shared expert MLP to trigger the
    Transformer Engine grouped SwiGLU fusion path. Only effective when
    moe-shared-expert-intermediate-size is set.
    """

    moe_shared_expert_glu_interleave_size: Optional[int] = None
    """When set, GLU activations in the shared expert MLP will use a block
    interleaved format. This is only effective when
    use_grouped_gemm_for_shared_expert is set.
    """

    moe_layer_freq: Union[int, List[int]] = 1
    """Frequency between MoE layers and Dense layers. Accepts either:
    - An integer N: Represents a 1:N ratio, meaning one expert layer for every N-1 dense layers.
    - A list that defines a custom pattern, e.g.: [1,1,1,0,1,1,1,0,1,1,1,0]"""

    moe_ffn_hidden_size: Optional[int] = None
    """MoE Feed-Forward Network hidden size. If not specified, defaults to the ffn_hidden_size."""

    moe_router_load_balancing_type: Union[str, List[str]] = "aux_loss"
    """The load balancing strategy for the router.
    Options:
    - "aux_loss": Load balancing loss used in GShard and SwitchTransformer, calculated at
    micro-batch level.
    - "seq_aux_loss": Load balancing loss used in DeepSeekV2 and DeepSeekV3, computes loss
    for each individual sample.
    - "global_aux_loss": Load balancing loss calculated at global batch level.
    - "sinkhorn": Balancing algorithm used in S-BASE.
    - "quantile_balancing": Dual coordinate-descent quantile balancing (QB). Load balance is
    handled entirely by an internal per-expert bias update; auxiliary losses must be disabled
    (`moe_aux_loss_coeff` = 0) when QB is selected alone. In the list form QB routes and the
    listed auxiliary losses are added, e.g. ``[quantile_balancing, seq_aux_loss]`` with
    `moe_aux_loss_coeff` ``[0.0, 1e-4]`` (QB's entry 0): QB balances the global batch, the small
    sequence-level loss each sequence (DeepSeek-V3's complement to its bias).
    - "none": No load balancing.
    A list of strings can be provided to combine multiple aux-loss load balancing types.
    The default is "aux_loss".
    """

    moe_router_topk: int = 2
    """Number of experts to route to for each token."""

    moe_enable_routing_replay: bool = False
    """If True, enable the routing replay feature for MoE layers."""

    moe_router_topk_limited_devices: Optional[int] = None
    """Number of EP ranks to consider for each token in group-limited routing,
    DEPRECATED and replaced by moe_router_num_groups and moe_router_group_topk.
    """

    moe_router_padding_for_quantization: Optional[bool] = False
    """Whether to pad the routing_map to make sure the number of tokens each expert receives
    is a multiple of 16/32 for quantized precision (e.g., FP8, FP4). This can remove the explicit
    padding in the GroupedMLP layer."""

    moe_router_padding_for_fp8: Optional[bool] = False
    """[Compatibility alias for moe_router_padding_for_quantization]
    Enabling this will also enable moe_router_padding_for_quantization."""

    moe_router_num_groups: Optional[int] = None
    """Number of groups to divide experts into for group-limited routing.
    When using group-limited routing:
    1. Experts are divided into 'moe_router_num_groups' equal-sized groups
    2. For each token, 'moe_router_group_topk' groups are selected based on sum of
    top-('moe_router_topk'/'moe_router_group_topk') routing scores within each group
    3. From these selected groups, 'moe_router_topk' individual experts are chosen
    Two common use cases:
    - Device-limited routing: Set 'moe_router_num_groups' equal to expert parallel size (EP)
    to limit each token to experts on a subset of devices
    (See DeepSeek-V2: https://arxiv.org/pdf/2405.04434)
    - Node-limited routing: Set 'moe_router_num_groups' equal to number of nodes in EP group
    to limit each token to experts on a subset of nodes
    (See DeepSeek-V3: https://arxiv.org/pdf/2412.19437)
    """

    moe_router_group_topk: Optional[int] = None
    """Number of selected groups for group-limited routing."""

    moe_router_pre_softmax: bool = False
    """Enable pre-softmax(pre-sigmoid) routing for MoE, which means softmax is before the
    top-k selection.
    By default, softmax is done after top-k."""

    moe_router_topk_scaling_factor: Optional[float] = None
    """Scaling factor for routing score in top-k selection, only works when moe_router_pre_softmax
    enabled. Defaults to None, which means no scaling."""

    moe_router_score_function: Literal['softmax', 'sigmoid', 'sqrtsoftplus'] = "softmax"
    """Score function for MoE routing. Can be "softmax", "sigmoid" or "sqrtsoftplus"."""

    moe_router_dtype: Optional[Literal['fp32', 'fp64']] = None
    """Data type for routing and expert output weighted averaging. Using fp32 or fp64 can
    improve stability especially when the number of experts is large (e.g. finegrained-moe).
    None means no changes for dtype."""

    moe_router_enable_expert_bias: bool = False
    """TopK routing with dynamic per-expert bias in the aux-loss-free load balancing strategy.
    The routing decision is based on the sum of the routing scores and the expert bias.
    See https://arxiv.org/abs/2408.15664 for details."""

    moe_router_bias_update_rate: float = 1e-3
    """The expert bias is updated based on the number of assigned tokens to each expert
    in a global batch, where the bias is increased for the experts with less assigned tokens
    and decreased for the experts with more assigned tokens.
    The default value 1e-3 is same as that used in DeepSeekV3."""

    moe_router_quantile_balancing_ema: float = 0.0
    """EMA coefficient for the quantile-balancing per-expert bias (`qb_beta`), used only when
    `moe_router_load_balancing_type` is "quantile_balancing". At each global batch the bias is
    updated as `qb_beta = ema * qb_beta + (1 - ema) * local_quantile`. The default 0.0 means
    no memory: the bias is replaced by the latest global-batch quantile estimate each step."""

    moe_router_force_load_balancing: bool = False
    """[Experimental] Force load balancing with random logits for MoE router, supports naive topk 
    and group-limited topk. This is an experimental feature and only for benchmark."""

    moe_router_force_biased: Optional[float] = None
    """Apply random expert bias in normal distribution with specified std
    to router logits. Shared seed across all ranks ensures identical bias.
    If positive, generates new random bias each forward pass.
    If negative, generates bias once per layer and reuses it (abs value is std).
    This is an experimental feature for benchmarking purposes."""

    use_grouped_gemm_for_dense_mlp: bool = False
    """Use GroupedLinear(num_groups=1) for dense MLP to trigger the
    ForwardGroupedMLP_CuTeGEMMSwiGLU_MXFP8 fusion on SM100+ with MXFP8 recipe.
    Requires ``use_te_op_fuser=True`` and SwiGLU activation.
    """

    moe_grouped_gemm: bool = False
    """When there are multiple experts per rank, compress multiple local (potentially small) gemms
    in a single kernel launch to improve the utilization and performance by leveraging the Grouped
    GEMM feature introduced since CUTLASS 2.8 (https://github.com/fanshiqing/grouped_gemm).
    """

    moe_single_grouped_weight: bool = False
    """When using TE GroupedLinear for MoE experts, store expert weights as a single grouped
    parameter via Transformer Engine's `GroupedTensor`. Requires ``moe_grouped_gemm=True`` and
    ``use_transformer_engine_op_fuser=True``.
    """

    moe_single_grouped_bias: bool = False
    """When using TE GroupedLinear for MoE experts, store expert biases as a single grouped
    parameter via Transformer Engine's `GroupedTensor`. Requires ``moe_grouped_gemm=True``
    and ``add_bias_linear=True``."""

    moe_aux_loss_coeff: Union[float, List[float]] = 0.0
    """Scaling coefficient for the aux loss. A starting value of 1e-2 is recommended.
    If a list of load balancing types is provided for `moe_router_load_balancing_type`,
    a corresponding list of coefficients should be provided here."""

    moe_z_loss_coeff: Optional[float] = None  # 1e-3 would be a good start value for z-loss
    """Scaling coefficient for the z-loss. A starting value of 1e-3 is recommended."""

    moe_input_jitter_eps: Optional[float] = None
    """Add noise to the input tensor by applying jitter with a specified epsilon value."""

    moe_token_dropping: bool = False
    """This feature involves selectively dropping and padding tokens for each expert to achieve a
    specified capacity, similar to GShard, Switch-Transformer, and DeepSpeed-MoE. Note that this is
    currently unsupported so should remain False."""

    moe_token_dispatcher_type: Literal['allgather', 'alltoall', 'flex'] = "allgather"
    """The type of token dispatcher to use. The default is 'allgather'.
    Options are 'allgather','alltoall' and 'flex'."""

    moe_enable_deepep: bool = False
    """[Experimental] Enable DeepEP for efficient token dispatching and combine in MoE models."""

    moe_flex_dispatcher_backend: Literal['deepep', 'hybridep', 'ncclep', 'moonep'] = "deepep"
    """[Experimental] The backend to use for flex token dispatcher. The default is "deepep".
    Options are "deepep", "hybridep", "ncclep" and "moonep". Currently only "hybridep" backend
    supports the MNNVL case. "ncclep" uses NVIDIA NCCL Expert Parallelism via TransformerEngine's
    transformer_engine.pytorch.ep API. "moonep" (MoonshotAI MoonEP, NVLink only) balances the
    per-rank load with dynamically prefetched redundant experts; it replaces the experts module
    too (megatron/core/transformer/moe/moonep.py: SwiGLU, no bias, bf16)."""

    moe_permute_fusion_into_hybridep: bool = False
    """Fuse token rearrangement ops during token dispatching for HybridEP."""

    moe_hybridep_pad_uneven_dispatch_inputs: bool = False
    """Pad uneven HybridEP dispatch inputs to the group maximum before dispatch.
    Enable when local HybridEP input token counts can differ across ranks, for example
    with dynamically packed THD inputs. Leave disabled when dispatcher inputs are
    already padded to equal token counts.
    """

    moe_per_layer_logging: bool = False
    """Enable per-layer logging for MoE, currently supports auxiliary loss, z loss,
    router-score, and expert-utilization health metrics."""

    moe_expert_viability_metrics: bool = False
    """Enable opt-in per-layer routed-expert viability diagnostics.

    Requires ``moe_per_layer_logging`` because the diagnostics are emitted per MoE layer.
    """

    moe_masked_layer_validation: bool = False
    """Enable an opt-in paired validation probe that masks one routed MoE layer."""

    moe_masked_layer_eval_iters: int = 8
    """Dedicated validation batches used by each masked-layer probe."""

    moe_expert_capacity_factor: Optional[float] = None
    """moe_expert_capacity_factor (float): The capacity factor for each expert, None means no token
    will be dropped. The default is None."""

    moe_pad_expert_input_to_capacity: bool = False
    """moe_pad_expert_input_to_capacity (bool): If True, pads the input for each expert to match
    the expert capacity length, effective only after the moe_expert_capacity_factor is set. The
    default setting is False."""

    moe_pad_experts_for_cuda_graph_inference: bool = False
    """moe_pad_experts_for_cuda_graph_inference (bool): If True, the router will switch to dropping
    and padding during decode time which does not have a D2H sync. The capacity factor is set to the
    max that an expert could see during inference so no tokens are actually dropped. The default
    setting is False."""

    moe_token_drop_policy: Literal['probs', 'position'] = "probs"
    """The policy to drop tokens. Can be either "probs" or "position". If "probs", the tokens with
    the lowest probabilities will be dropped. If "position", tokens at the end of each batch will
    be dropped.
    """

    moe_layer_recompute: bool = False
    """Memory optimization: checkpointing moe_layer to save actiavtion memory."""

    moe_permute_fusion: bool = False
    """Fuse token rearrangement ops during token dispatching."""

    moe_router_fusion: bool = False
    """Enable fusion for MoE TopK routing and aux-loss computation. This is only
    supported in TransformerEngine 2.7.0 and above.
    """

    moe_apply_probs_on_input: bool = False
    """Apply probs on input of experts instead of applying after activation and glu."""

    moe_zero_expert_num: int = 0
    """Zero-computation experts (LongCat-Flash): the router also scores this many experts
    that cost nothing -- a token's top-k slots routed to them are not dispatched, and their
    gate weight multiplies the MoE input (moe_zero_expert_type="identity") or contributes
    nothing ("zero"). Tokens thus use a variable number of real experts; balancing (aux loss,
    expert bias) runs over all experts. alltoall / allgather dispatchers only."""

    moe_zero_expert_type: str = "identity"
    """Output of a zero-computation expert: "identity" (the input) or "zero"."""

    linear_te_projections: bool = False
    """Replace the projections of the fla-based linear mixers (complex_kda) -- plain nn.Linear --
    by Transformer Engine linears (megatron/core/ssm/fla_te_linear.py): weight-gradient
    accumulation fused into the wgrad GEMM (gradient_accumulation_fusion) instead of a separate
    add per micro-batch, and fp8-eligible. Same parameter names, shapes and init."""

    moe_latent_size: Optional[int] = None
    """Latent projection dimension for MoE. If None, MoE latent projections are not used."""

    moe_flex_dispatcher_num_sms: Optional[int] = None
    """Number of SMs for the flex token dispatcher's dispatch/combine communication, for all
    backends (deepep, hybridep, ncclep). None lets each backend use its own default. Unifies the
    deprecated per-backend moe_{deepep,hybridep}_num_sms knobs (routed in __post_init__)."""

    moe_deepep_num_sms: Optional[int] = None
    """DEPRECATED: use moe_flex_dispatcher_num_sms. Number of SMs to use for DeepEP (historical
    default 20). If set, routed to moe_flex_dispatcher_num_sms in __post_init__."""

    moe_hybridep_num_sms: Optional[int] = None
    """DEPRECATED: use moe_flex_dispatcher_num_sms. Number of SMs to use for HybridEP (None uses the
    default from DeepEP). If set, routed to moe_flex_dispatcher_num_sms in __post_init__."""

    moe_hybridep_num_blocks_permute: Optional[int] = None
    """Number of CUDA thread blocks for the permute part in HybridEP.
    When permute_fusion_into_hybridep is True, this sets the number
    of SMs for the permute part (only 1 block per SM)."""

    moe_hybridep_num_blocks_unpermute: Optional[int] = None
    """Number of CUDA thread blocks for the unpermute part in HybridEP.
    When permute_fusion_into_hybridep is True, this sets the number
    of SMs for the unpermute part (only 1 block per SM)."""

    moe_hybridep_num_sms_preprocessing: int = 108
    """Number of SMs to use for HybridEP preprocessing (metadata scan kernel)."""

    moe_ncclep_static_shape: bool = False
    """For the 'ncclep' flex dispatcher: feed the experts the full fixed-size receive buffer
    instead of narrowing to the (data-dependent) number of received tokens, removing the D2H sync
    and dynamic shapes from the dispatch (required for CUDA-graph capture of the MoE A2A and for the
    1F1B EP comm overlap). The fused grouped GEMM consumes the ragged per-expert counts on device
    and walks only the received tokens (no slack GEMM, no last-expert padding). This requires the
    CuTe DSL / device-offset grouped GEMM, so it is only supported with the fused op
    (use_transformer_engine_op_fuser, NVTE_CUTEDSL_FUSED_GROUPED_MLP=1) on sm100+ (Blackwell or
    later); the dispatcher asserts this. On older GPUs leave it False (dynamic shape). Defaults to
    False (narrow to the received tokens)."""

    moe_ncclep_zero_copy: bool = False
    """For the 'ncclep' flex dispatcher: use the NCCL symmetric-memory zero-copy IO path
    (ep_bootstrap zero_copy + symm-mem-backed receive/combine buffers) instead of the default HBM
    staged-copy path, saving one copy on the wire. Requires moe_ncclep_static_shape and the fused op
    (use_transformer_engine_op_fuser). Defaults to False."""

    moe_mlp_glu_interleave_size: Optional[int] = None
    """When set, GLU activations in the MoE grouped MLP layer will use a
    block interleaved format. Instead of interpreting the input tensor
    as a concatenation of gates and linear units, it will be
    interpreted as alternating blocks of gates and linear units.
    This data format is experimental and primarily intended to enable
    advanced fused kernels."""

    moe_expert_rank_capacity_factor: Optional[float] = None
    """moe_expert_rank_capacity_factor (float): The capacity factor for each expert rank, i.e. the
    per-rank token budget. None means no token will be dropped. The default is None.
    With the 'hybridep' backend, tokens exceeding this budget are dropped. With the 'ncclep'
    backend, exceeding the budget is a hard error (TransformerEngine/NCCL traps) — set it
    generously."""

    ##################
    # Context Parallel
    ##################
    cp_comm_type: Optional[Union[str, List[str]]] = None
    """Inter-gpu communication type for context parallelism.
    str: all layers share same communication type.
    List[str]: each layer has its separate communication type.
    cp_comm_type of each layer can be "p2p" or "all_gather" or "a2a" or "a2a+p2p".
    "p2p": Exchange KV chunks with P2P communications in ring topology. P2P is async and can be
    overlapped with attention compute.
    "all_gather": All-gather to get full sequence of KV before attention. The all-gather is not
    async, and cannot be overlapped.
    "a2a": Like DeepSpeed Ulysses, scatter attention heads across the CP group, and gather to get
    full sequence of QKV.
    "a2a+p2p": A hierarchical implementation of context parallelism to attention.
    It uses A2A communications in low-level CP groups (e.g., via NVLink),
    and P2P communications in high-level CP groups (e.g., via IBLink).
    """

    ##################
    # Cuda Graphs
    ##################
    enable_cuda_graph: bool = False
    """DEPRECATED and replaced by cuda_graph_impl.
    When set to true, either partial CUDA graph (1/many CUDA graph per layer) or full iteration
    CUDA graph (1 CUDA graph for whole iteration excluding optimizer) is enabled. cuda_graph_modules
    determines the scope of graph capture."""

    cuda_graph_use_single_mempool: bool = True
    """For cuda_graph_impl "local" with cuda_graph_scope "full_iteration" only.

    When True, full-iteration graph replay (training and evaluation) and optimizer graph
    capture/replay share the same CUDA graph memory pool."""

    cuda_graph_retain_backward_graph: bool = False
    """When set to true, cudagraph backward passes will be graph captured with 'retain_grad=True'
    This may enable cudagraphs for certain modules that are not completely cudagraph safe. For
    more details, see: https://pytorch.org/docs/stable/generated/torch.Tensor.backward.html."""

    cuda_graph_warmup_steps: int = 3
    """Number of warmup steps for CUDA graphs. Note: GTP (``gtp_weight_remat_size > 1``) forces a
    minimum of 2 per-graph warmup steps regardless of this value, because the first warmup builds
    the weight-prefetch chain and the second exercises the prefetch path before capture."""

    external_cuda_graph: bool = False
    """DEPRECATED and replaced by cuda_graph_impl.
    When set to true, TransformerLayer layers are swapped with user provided CUDA graphs."""

    cuda_graph_impl: Literal['none', 'local', 'transformer_engine', 'full_iteration'] = "none"
    """Determines the CUDA graph capture implementation.
    "none": no CUDA graph.
    "local": MCore CUDA graph implementation. During training, graphable modules own per-layer
    CUDA graphs controlled by cuda_graph_modules. During inference, graph ownership is controlled
    separately by inference_cuda_graph_scope.
    "transformer_engine": Transformer Engine CUDA graph implementation. During training, TE
    make_graphed_callables() creates per-layer CUDA graphs controlled by cuda_graph_modules.
    Inference CUDA graphs are not supported; inference_cuda_graph_scope must be "none".
    "full_iteration": full-iteration CUDA graph implementation for the training iteration
    (1 CUDA graph for the whole forward-backward path excluding the optimizer step). Inference
    CUDA graphs are not supported; inference_cuda_graph_scope must be "none".
    cuda_graph_modules has no effect when cuda_graph_impl="none" and must be empty when
    cuda_graph_impl="full_iteration"."""

    cuda_graph_modules: Union[str, CudaGraphModule, List[str], List[CudaGraphModule]] = "full"
    """Selects training capture coverage within per-layer CUDA graphs (local and
    transformer_engine implementations).
    Valid values are "attn", "mlp", "moe", "moe_router", "moe_preprocess", and "mamba":
    "attn": captures operations in TransformerLayer._forward_attention().
    "mlp": captures operations in TransformerLayer._forward_mlp() for a dense layer.
    "moe": captures operations in TransformerLayer._forward_mlp() for a MoE layer.
    "moe_router": captures operations in TransformerLayer._forward_mlp() up to MoELayer.router(),
    including the shared experts if they are not overlapped with EP comm.
    "moe_preprocess": captures operations in MoELayer.preprocess(). Must be used together with
    "moe_router".
    "mamba": captures the mamba layer.
    An empty list means capturing the whole Transformer layer.
    This field is meaningless when cuda_graph_impl="full_iteration" and must be empty.
    Backward compatibility: "full" is deprecated but kept for backward compatibility; it is
    transformed to an empty list in __post_init__. The deprecated values "full_iteration" and
    "full_iteration_inference" are also accepted and migrated to the new API in __post_init__."""

    inference_cuda_graph_scope: Optional[InferenceCudaGraphScope] = field(
        default=None,
        metadata={
            "argparse_meta": {
                "type": str,
                "choices": [scope.name for scope in InferenceCudaGraphScope],
            }
        },
    )
    """Controls the CUDA graph scope during inference.
    When unset, the effective default is derived from cuda_graph_impl:
    "local" -> "layer", all other impls -> "none".
    "none": inference runs in eager mode (no CUDA graphs).
    "layer": inference graphs are owned at the module/layer boundary, e.g. TransformerLayer or
    MambaLayer.
    "block": inference graphs are owned by the enclosing block, e.g. TransformerBlock or
    HybridBlock.
    Currently supported combinations are:
    cuda_graph_impl="local" -> "layer" or "block";
    all other cuda_graph_impl values -> "none"."""

    cuda_graph_scope: Optional[
        Union[
            str, CudaGraphModule, CudaGraphScope, List[Union[str, CudaGraphModule, CudaGraphScope]]
        ]
    ] = None
    """Deprecated: renamed to cuda_graph_modules. Accepted for backward compatibility and
    migrated to cuda_graph_modules in __post_init__. Will be removed in a future release.
    CudaGraphScope instances deserialized from pre-refactor checkpoints are converted to their
    string names before normalization so existing CUDA_GRAPH_MODULES_DEPRECATIONS handles them."""

    ####################
    # miscellaneous
    ####################
    clone_scatter_output_in_embedding: bool = True
    """When set to True, clone the output of scatter_to_sequence_parallel_region in embedding layer
    to facilitate garbage collection of input."""

    disable_parameter_transpose_cache: bool = False
    """When set to true, the parameter transposes are not cached for subsequent iterations."""

    config_logger_dir: str = ""
    """When non-empty, dumps entry-point configs to config_logger_dir"""

    flash_decode: bool = False
    """ Use the optimized flash decoding kernel during inference. """

    batch_invariant_mode: bool = False
    """If true, uses batch-invariant kernels that provide deterministic forward execution regardless
       of batch size. This ensures bitwise identical results when the same inputs are processed
       in different batch configurations. This will significantly affect speed of 
       training and inference as the kernels are not full optimized.
       Defaults to False."""

    use_te_activation_func: bool = False
    """Whether to use ffn activation functions implemented by TransformerEngine"""

    use_te_rng_tracker: bool = False
    """ Whether to use the TE or MCore version of the RNG tracker. """

    inference_rng_tracker: bool = False
    """ Whether we should instantiate a separate RNG tracker for inference. """

    inference_sampling_seed: int = 42
    """ Random seed to use for sampling during inference. """

    symmetric_ar_type: Optional[Literal['two_shot', "one_shot", "multimem_all_reduce"]] = None
    """What type of symmetric all reduce to use. The default is None
    which is no use of symmetric memory.
    """

    nccl_all_reduce_for_prefill: bool = False
    """If True, use NCCL all-reduce kernels when symmetric all-reduce is enabled."""

    use_inference_optimized_layers: bool = False
    """If True, use inference optimized transformer layers during inference."""

    inference_fuse_tp_communication: bool = False
    """ If true, uses a fused reduce-scatter-residual-norm-allgather kernel during inference. """

    inference_disable_triton_nvls_kernels: bool = False
    """ If true, disables the use of Triton NVLS kernels during inference. """

    inference_grouped_gemm_backend: Literal['flashinfer', 'torch', 'vllm'] = "vllm"
    """Specifies the backend to use for grouped GEMM operations during inference.
    Options:
    - 'flashinfer': Uses FlashInfer cutlass_fused_moe. Not compatible with MXFP8.
    - 'torch': Uses torch.nn.functional.grouped_mm (mcore_fused_moe with Triton kernels).
      Supports both BF16 and MXFP8.
    - 'vllm': Uses vLLM's Triton fused MoE kernel (BF16). Avoids physical token
      permutation via indirect addressing.
    """

    inference_moe_disable_fused_quant_kernels: bool = False
    """When False (default), use fused kernels that combine permute/activation with
    MXFP8 quantization + swizzle into a single kernel launch. Only applies when
    fp8_recipe='mxfp8'. Set to True to disable fusion and use separate kernel
    launches (useful for debugging)."""

    inference_moe_token_dispatcher_type: Literal['nccl', 'nvls'] = 'nvls'
    """Token dispatcher to use for MoE expert parallelism during inference.
    - 'nccl': AllGather/ReduceScatter via NCCL. Fixed token counts per rank; requires
      decode-only CUDA graphs (forced automatically).
    - 'nvls': Variable-count AllGather-V/ReduceScatter-V via NVLS multimem kernels.
      Requires Hopper+ GPUs with NVLink and symmetric memory. Default.
    Only applies when transformer_impl='inference_optimized' and EP > 1."""

    mrope_section: Optional[List[int]] = None
    """ Multimodal rope section is for channel dimension of temporal, height and width
    in rope calculation. """

    is_hybrid_model: bool = False
    """ Indicates whether this is a hybrid model. """

    mamba_state_dim: int = 128
    """The dimensionality of the state representation in Mamba layers."""

    mamba_head_dim: int = 64
    """The dimensionality of the heads in the Mamba layers."""

    mamba_chunk_size: Optional[int] = None
    """Chunk size of the Mamba2 SSD kernel (None: the mixer's default, 128). The chunk splits
    the work between the quadratic intra-chunk part and the inter-chunk state recurrence."""

    mamba_num_groups: int = 8
    """The number of groups used in Mamba layers."""

    mamba_num_heads: Optional[int] = None
    """The number of heads used in Mamba layers.
    If None, the number of heads will be hidden_size * expand // mamba_head_dim."""

    mamba_training_ssm_states_dtype: Optional[torch.dtype] = None
    """dtype of the materialized inter-chunk SSM states in Mamba training forwards and backwards.
    None causes the states to follow the activation dtype."""

    use_mamba_mem_eff_path: bool = field(
        default=True, metadata={"argparse_meta": {"arg_names": ["--disable-mamba-mem-eff-path"]}}
    )
    """Controls usage of the memory efficient path for Mamba layers."""

    mlp_chunks_for_prefill: int = 1
    """The number of chunks along the sequence dimension to use for MLP computation
    during prefill."""
    mlp_chunks_for_training: int = 1
    """The number of chunks along the sequence dimension to use for MLP computation
    during training."""

    heterogeneous_block_specs: bool = False
    """Whether to use heterogeneous block specs (nemotron-nas architecture)."""

    hetereogenous_dist_checkpoint: bool = False
    """Whether to use heterogenous layers in distributed checkpoint."""

    ####################
    # Quantization
    ####################
    quant_recipe: Optional[RecipeConfig] = None
    """Configuration of any per-module quantization settings to be applied to the model"""

    transformer_impl: Literal['local', 'transformer_engine', 'inference_optimized'] = (
        "transformer_engine"
    )
    """Transformer implementation to use.
    Options are 'transformer_engine' for Transformer Engine and 'local' for MCore."""

    #####################################
    # Fine-grained Activation Offloading
    #####################################
    fine_grained_activation_offloading: bool = False
    """If True, offload the input of the specified modules to the CPU.
    Fine-grained activation offloading is a module-level offloading method
    instead of a layer-level offloading method like cpu_offloading."""

    offload_modules: Optional[list[str]] = field(default_factory=list)
    """The submodules to offload its input.
    choices: "attn_norm", "qkv_linear", "core_attn", "attn_proj",
             "mlp_norm", "expert_fc1", "moe_act", "fused_group_mlp".
    "attn_norm": offload the input of the normalization in the attention part.
    "qkv_linear": offload the input of the qkv linear part.
    "core_attn": offload the input of the core attention part.
    "attn_proj": offload the input of the attn linear projection part.
    "mlp_norm": offload the input of the normalization in the mlp part.
    "expert_fc1": offload the input of the expert fc1 part.
    "moe_act": offload the input of the moe act part.
    "fused_group_mlp": offload the input of the whole fused grouped MLP.
    """
    min_offloaded_tensor_size: int = 1024 * 1024
    """The minimum size of the tensor to be offloaded."""

    delay_offload_until_cuda_graph: bool = False
    """If True, delay the offload until the CUDA graph is executed for minimal CPU overhead.
    For more details, see the documentation:
    https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/fine_grained_activation_offloading.md#cuda-graph-integration.
    """

    delta_offload_bytes_across_pp_ranks: int = 0
    """Difference of offload bytes across PP ranks to balance the offload load.
    For more details, see the documentation:
    https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/fine_grained_activation_offloading.md#tuning-parameters.
    """

    activation_offload_fraction: float = 1.0
    """Fraction of eligible activation offload groups to offload across configured modules.
    For details, see:
    https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/fine_grained_activation_offloading.md#activation-offload-fraction.
    """

    moe_paged_stash: bool = False
    """If True, enable paged stash for all routed-expert activations needed for backward"""

    moe_paged_stash_page_size: int = 64
    """Number of tokens per page for paged stash memory management."""

    moe_paged_stash_buffer_size_factor_cuda: float = 1.10
    """Scale factor for paged stash CUDA buffer allocation.

    Sign selects sizing: positive = avg-based, negative = actual-max. Magnitude is headroom
    (e.g. 1.10 = 10%)."""

    moe_paged_stash_buffer_size_factor_cpu: float = 0.0
    """Scale factor for paged stash host buffer. 0 disables host buffer.

    Same sign convention as moe_paged_stash_buffer_size_factor_cuda: positive = avg-based,
    negative = actual-max; scale = abs(factor)."""

    fine_grained_offloading_max_inflight_offloads: Optional[int] = None
    """Per fine-grained offloading group name, max number of inflight offloads for that name not
    yet joined on the main stream (wait_event on D2H). The same cap applies to every name (e.g.,
    ``moe_act`` and ``qkv_linear`` each have their own pending queue). 0 = wait after every
    offload for that name. 1 = at most one not-yet-waited offload per name, etc. None = do not
    insert these joins. This feature is particularly useful when using with full-iteration CUDA
    graphs"""

    ####################
    # nGPT (normalized transformer on the hypersphere)
    ####################
    ngpt: bool = False
    """Enable nGPT geometry (arXiv:2410.01131): the additive residual is replaced by a LERP
    toward the L2-normalized sublayer output, keeping hidden states on the unit hypersphere.
    All other nGPT knobs are inert when this is False, and the model is bit-identical to
    upstream Megatron."""

    ngpt_lerp_normalization: str = "approx"
    """How the LERP residual is renormalized. 'approx' is nGPT's closed form assuming an
    orthogonal update; 'analytic' is the exact factor using cos(theta) between the residual and
    the sublayer output (full-rank Jacobian); 'direct' applies an explicit L2 normalization;
    'both', 'direct_ste', 'both_ste' and 'approx_fwd' are ablation variants that decouple the
    forward normalization from the backward Jacobian."""

    ngpt_lerp_normalization_attn: str = ""
    """Overrides ngpt_lerp_normalization for the attention residual when non-empty."""

    ngpt_lerp_normalization_ffn: str = ""
    """Overrides ngpt_lerp_normalization for the MLP residual when non-empty."""

    ngpt_alpha_init_value: float = 0.05
    """Effective LERP step size (nGPT 'eigen learning rate') at initialization."""

    ngpt_base_scale: float = -1.0
    """Raw-parameter initialization for the alpha eigen-LR reparameterization.
    -1 selects 1/sqrt(hidden_size)."""

    ngpt_alpha_trainable: bool = True
    """Learn the LERP step alpha. False fixes it at ngpt_alpha_init_value (e.g. ~1 / depth), so
    every layer's write stays in the normalized stream instead of decaying by (1 - alpha) per
    later layer."""

    ngpt_alpha_activation: str = "abs"
    """Mapping from the raw alpha parameter to the effective LERP coefficient.
    'abs' is unbounded (nGPT default); 'half_sigmoid' and 'half_tanh_sq' cap alpha at the
    principled LERP ceiling of 0.5; 'tanh_smooth_bound' caps it at 0.95."""

    ngpt_post_layer_norm_attn: bool = True
    """L2-normalize the attention output before the LERP residual update."""

    ngpt_post_layer_norm_ffn: bool = True
    """L2-normalize the MLP output before the LERP residual update."""

    ngpt_post_layer_norm_floor: float = 0.0
    """Floor of the sublayer output's norm in the post-layer normalization, a / max(|a|, floor)
    (anGPT's "bound"; ngpt.NGPTResidual): outputs shorter than the floor are not stretched onto
    the sphere, so a sublayer can switch itself off without a 1 / |a| gradient. 0: plain L2 norm."""

    ngpt_use_sqk: bool = False
    """Learnable per-channel scalers on Q and K (nGPT's s_qk). Once Q/K are
    L2-normalized their dot product is a cosine, so the attention logits lose all
    scale; s_qk puts it back as a learned quantity. Pair with qk_l2_norm."""

    ngpt_use_suv: bool = False
    """Learnable per-channel scaler on the MLP intermediate (nGPT's s_uv). Takes
    the place of the fixed 1/sqrt(ffn/hidden) up-scale when the fc1 weights are
    row-normalized and can no longer carry that magnitude themselves."""

    ngpt_scaler_init: float = 1.0
    """Effective value of the nGPT scalers at initialization."""

    ngpt_scaler_base_scale: float = -1.0
    """Raw-parameter init for the scaler eigen-LR reparameterization; -1 selects
    1/sqrt(hidden_size). The optimizer sees a parameter of this scale while the
    effective value starts at ngpt_scaler_init, decoupling the two."""

    ####################
    # mHC (manifold-constrained hyper-connections)
    ####################
    mhc: bool = False
    """Enable mHC (arXiv:2512.24880): widen the residual into mhc_expansion_rate parallel
    streams mixed by a doubly stochastic matrix. Doubly stochastic mixing is non-expansive and
    closed under composition, so the composite depth mapping stays norm-preserving - this is
    what plain Hyper-Connections lose. Mutually exclusive with attn_res. Requires
    pipeline_model_parallel_size == 1 for now."""

    mhc_per_layer: bool = False
    """mHC per transformer layer instead of per sublayer (HybridStack): the layers up to and
    including each MLP / MoE layer form one block (e.g. ``L E``) with one stream read at its
    first layer and one write of the block's update at its last; plain residual inside. Halves
    the mHC applications of a mixer + MoE pattern. Requires mhc (dense, additive), or Linear
    Depth Memory in its stream form (one read of x + r per block and one fused write of the block's
    update + next read: the depth-memory steps halve too). See
    megatron/core/transformer/mhc_block.py."""

    mhc_expansion_rate: int = 4
    """Number of residual streams n. n=1 degenerates to a standard residual. The paper uses
    n=4, reporting 6.7% training-time overhead at that setting. Costs n-times the residual
    activation memory and n-times the pipeline inter-stage payload."""

    mhc_sinkhorn_iters: int = 20
    """Sinkhorn-Knopp sweeps used to project the stream mixer onto the Birkhoff polytope."""

    mhc_alpha_init: float = 0.01
    """Initial value of the learnable gates on the input-dependent (dynamic) part of the
    connection matrices. Small values keep the dynamic term near zero at init, so the static
    biases set the initial connectivity."""

    mhc_res_init: str = "identity"
    """Initial stream connectivity. 'identity' biases the Sinkhorn input toward the identity so
    the streams start independent and the identity mapping is preserved at init; 'uniform'
    starts from the uniform doubly stochastic matrix."""

    mhc_lerp: bool = False
    """Compose mHC with the nGPT LERP residual: mix the streams first (norm-preserving), then
    take a LERP step per stream toward the normalized sublayer output. Requires ngpt=True.
    Mixing must precede renormalization, since a convex combination of unit vectors is not
    itself unit norm."""

    mhc_routed_topk: int = 0
    """Routed residual streams (MoE-like residual sparsity, routed_residual.py): with k > 0
    each sublayer reads and writes only stream 0 plus the top k-1 of the other
    mhc_expansion_rate - 1 streams (chosen per token by a router on stream 0), with no stream
    mixing, so it moves (2k+1) of the n streams instead of all of them. 0 is dense mHC.
    Requires mhc=True. With mhc_lerp (and ngpt) the write is an nGPT LERP step of each
    selected stream, its step alpha scaled by the router's write weight (lerp normalization
    approx, analytic or direct; not with mhc_routed_mix)."""

    per_layer_embedding_dim: int = 0
    """Per-layer embeddings (PLE, Gemma 3n / Gemma 4; token_embeddings.py): each chosen layer
    of a HybridModel gets its own token table of this width, gated by the hidden state after
    the layer and added as an extra residual update h += Norm(W_up(act(W_gate h) * e[token])).
    0 disables."""

    per_layer_embedding_layers: str = "mlp"
    """Which HybridModel layers get a PLE: "mlp" (after every MLP / MoE layer, as Gemma
    adds it after the feed-forward) or "all"."""

    per_layer_embedding_activation: str = "gelu"
    """Activation of the PLE gate (gelu as Gemma, or silu)."""

    value_embedding: bool = False
    """Value embeddings (modded-nanogpt; token_embeddings.py): every self-attention layer of
    a HybridModel adds its own token table to its values, v <- l_v v + l_e ve[token]."""

    post_sublayer_norm: bool = False
    """Sandwich / peri-LN normalization: normalize every sublayer output (attention, MLP,
    MoE, Mamba, linear mixers, Engram, PKM) with a learnable gain before it enters the
    residual, h <- h + Norm(f(Norm(h))) (Gemma 2/3, OLMo 2). Unlike ngpt the residual stream
    stays unnormalized; with mHC / AttnRes / nGPT the normalized output is what they mix."""

    mhc_routed_mix: bool = False
    """Routed residual streams: also mix the k selected streams with a per-token doubly
    stochastic [k, k] matrix (mHC's H_res restricted to the selection), initialized near
    the identity. Memory traffic stays (2k+1) of the n streams."""

    mhc_routed_reversible: bool = False
    """Routed residual streams: keep per sublayer only the change it makes (its output and
    routing weights) and undo the writes in the backward to recover the streams its read
    and router saw, instead of saving the gathered rows and the router input. Exact up to
    the stream dtype's rounding, which reaches only the router gradients. Not with
    mhc_routed_mix."""

    mhc_routed_key_dim: int = 0
    """Routed residual streams: content-based routing. The router also reads the first
    mhc_routed_key_dim channels of every stream (a tag) and adds the score
    g <q(s_0), W_k tag_j> / sqrt(d) to the routing logits, with the gain g initialized to 0
    (so it starts as the positional router). Costs n * mhc_routed_key_dim more elements read
    per token and sublayer. 0 disables."""

    mhc_routed_balance_rate: float = 0.0
    """Routed residual streams: update rate of the aux-loss-free selection bias that
    balances how often each stream is picked (as moe_router_bias_update_rate; 1e-3 is
    DeepSeek-V3's). 0 disables."""

    mhc_routed_free: bool = False
    """Routed residual streams: pick all mhc_routed_topk streams by score instead of stream 0
    plus the top-(k-1) others, so topk 1 routes each sublayer to one of the n streams (the
    cheapest routed residual: 3 rows of stream state moved per token and sublayer). The write
    carries a straight-through gate exp(log p - sg(log p)) (p: the softmax over all n routing
    logits at the picked streams; value 1, computed in log space so a stream picked through the
    balancing bias with p ~ 0 stays finite), so the selection learns from the write also at topk 1, where the
    read weights are constant. Balancing then covers all n streams. Not with
    mhc_routed_reversible."""

    mhc_internal_attention: str = "none"
    """Internal attention over the mHC streams (Internal Attention Transformer, ICLR 2027
    submission "Internal Attention: Growing Token Representations Without Growing the FFN or the
    KV Cache"; internal_attention.py): after every mixer sublayer, the token's n streams of width
    h attend to each other (bidirectional, per token: no KV cache) with shared h x h Q / K / V /
    O maps and a learned position vector per stream, as a pre-norm residual over all n * h.
    'compute': the paper's x = (x_c, x_m) with every sublayer (mixer and MLP / MoE) reading and
    writing stream 0 only -- the compute part x_c, d = hidden_size -- the memory streams starting
    at zero and the head reading stream 0 (the paper's appendix-B variant: temporal mixing on x_c
    only). 'full': the paper's low-rank temporal mixing -- each mixer sublayer reads all n * h
    dims through a latent down-projection n h -> h and writes through an up-projection
    h -> n h (8 h^2 parameters per mixer; the mixer keeps width h), MLP / MoE on x_c as in
    'compute'. 'mhc': dense mHC (read / write / stream mixer) with the internal attention after each
    mixer sublayer's write. 'none' disables. Requires mhc (dense: no routed residual, no
    mhc_lerp, no mhc_per_layer)."""

    mhc_internal_attention_heads: int = 0
    """Heads of the internal attention (over the h-wide stream tokens); 0 = num_attention_heads."""

    ####################
    # Block Attention Residuals
    ####################
    attn_res: bool = False
    """Enable Block Attention Residuals (arXiv:2603.15031): replace the uniformly-weighted
    residual accumulation with learned softmax attention over depth. Bounds hidden-state
    magnitude, which otherwise grows as O(L) under PreNorm. Mutually exclusive with mhc.
    Requires pipeline_model_parallel_size == 1 for now."""

    attn_res_num_blocks: int = 8
    """Number of blocks N the layers are partitioned into. Each block is summed to a single
    representation, so memory and pipeline traffic are O(N*h) rather than O(L*h) - the same
    payload shape as mHC with expansion rate N. N=num_layers recovers Full AttnRes; N=1
    degenerates to a standard residual. The paper finds N~8 recovers most of the benefit."""

    attn_res_query_init_std: float = 0.0
    """Std of the normal used to initialize the learnable per-sublayer pseudo-query. 0 gives a
    zero query, i.e. uniform attention over depth at init - exactly the averaging a standard
    residual performs."""

    attn_res_impl: str = "state"
    """Block AttnRes implementation. "state": the sources as a Python list stashed on the layers
    (not CUDA-graph capturable). "streams": the sources as one [s, b, slots, h] tensor through the
    mHC plumbing, each sublayer reading a static slice and replacing one slot (HybridStack only,
    CUDA-graph capturable, pipeline_model_parallel_size == 1, no LERP)."""

    attn_res_lerp: bool = False
    """Compose Block AttnRes with the nGPT LERP residual: accumulate each block via a LERP step
    toward the normalized sublayer output instead of a plain sum, keeping block summaries on
    the unit sphere rather than growing with block size. Requires ngpt=True."""

    ####################
    # Linear Depth Memory
    ####################
    depth_memory: bool = False
    """Linear Depth Memory (LDM, arXiv:2610.18809, megatron/core/transformer/depth_memory.py):
    next to the residual stream, every token carries a matrix memory of the sublayer outputs
    over depth, fit by recursive least squares; every sublayer reads x + M q and writes its
    output. HybridStack only, pipeline_model_parallel_size == 1, no CUDA graphs, no full
    activation recompute. Mutually exclusive with mhc and attn_res."""

    depth_memory_key_dim: int = 8
    """LDM key / query width K per group (the paper's main setting: 8)."""

    depth_memory_groups: int = 16
    """LDM memory groups G (value width hidden_size / G per group; the paper: 16)."""

    depth_memory_hidden_dim: int = 32
    """Width H of LDM's address networks (the paper: 32 at 400M, 64 at 1.5B)."""

    depth_memory_lambda_init: float = 0.99
    """Initial forgetting factor of every LDM write (learned per group)."""

    depth_memory_alpha: float = 1.0
    """Initial inverse covariance P = alpha I (ridge 1 / alpha) of the LDM fit."""

    depth_memory_impl: str = "reference"
    """LDM implementation. "reference": every write's state is an autograd tensor, kept on the
    layers (no CUDA graphs). "torch": the state in a static workspace with the paper's unwinding
    backward (depth_memory_state.py), the residual as [s, b, 2, h] streams -- CUDA-graph
    capturable. "cute": the same with the paper's CuTe DSL kernels (cute_kernels cute_ldm;
    Hopper / Blackwell)."""

    depth_memory_sites: str = "all"
    """LDM stream form: the sublayers with a depth-memory read / write -- "all", "mixer"
    (attention, linear mixers, Mamba, Engram) or "mlp" (MLP / MoE); the others keep the plain
    residual and pass the pending read on to the next site (ablation of where the gain sits)."""

    depth_memory_segments: bool = False
    """LDM "torch" / "cute": carry the state (M, P) in the streams ([x, r, state slots]) across
    recompute chunks and pipeline stages, each chunk (or stage, without recompute) its own sequence
    of steps -- full activation recompute and pipeline parallelism (depth_memory_state.py,
    SegmentEnter / SegmentExit). Pipeline parallelism needs full recompute (one workspace per
    stage holds one segment's tapes)."""

    depth_memory_unwind: bool = False
    """LDM with full activation recompute and no pipeline parallelism: nothing of the state is
    checkpointed; the checkpoints carry only the [x, r] streams.
    "torch" (one layer per chunk): the forward updates (M, P) in place without a tape; a layer's
    recompute (in the backward, the state then at that layer's edge) reads from the current state
    and recovers the edge's update in closed form (kappa = P_e kbar, u = (vbar - M_e' kbar) /
    (1 - kappa . kbar)); the backward unwinds M, P to the previous edge
    (depth_memory_state.UnwindingDepthMemoryWorkspace). This inverse amplifies the rounding of
    the state across depth; the paper's kernels do not use it.
    "cute" (any chunk size): the paper's kernels, unchanged. Their per-edge tapes travel in the
    residual stream as records, one per edge of a recompute group, so Megatron checkpoints and
    offloads them with the stream as it does mHC's streams; a recomputed layer takes its read
    from the running state at its window's boundary (the read kernel), and the backward unwinds
    M by subtraction and P by addition from the FP32 running covariance
    (cute_ldm.workspace.CuteRecomputeWorkspace)."""

    depth_memory_lerp: bool = False
    """LDM "torch" / "cute" with the nGPT residual (requires ngpt): every write site takes nGPT's
    LERP step of the unit-norm stream toward the normalized sublayer output instead of
    ``x + out``, and writes the step's displacement ``x' - x`` into the memory
    (depth_memory.ldm_residual). The reads stay ``x + r``."""

    depth_memory_window: int = 4
    """LDM "cute": the window E of deferred writes (the paper: 4)."""

    depth_memory_covariance_dtype: str = "float32"
    """LDM "cute": dtype of the running covariance P ("float32" or "bfloat16"; the paper's BF16
    default can drift indefinite in deep stacks)."""

    depth_memory_storage_dtype: Optional[str] = None
    """LDM "cute": the 16-bit type of M, its gradient and the kernels' tapes ("bfloat16" or
    "float16"); None: the training type's (FP16 under ``fp16``, else BF16). "float16" under BF16
    training gives the M the backward unwinds by subtraction three more mantissa bits (~8x less
    unwinding error); the workspace then scales its backward's gradients into FP16's range
    itself (cute_kernels ``grad_scaling``), since there is no loss scale."""

    depth_memory_checkpoint_interval: int = 0
    """LDM "cute" with ``depth_memory_unwind``: every this many edges (a multiple of
    ``depth_memory_window``) the forward copies M and the backward restores it, so the unwinding
    by subtraction never runs across more than one interval -- a burst of large writes deep in the
    stack no longer degrades every state before it. 0: no checkpoints. Each holds
    tokens x hidden_size x depth_memory_key_dim x 2 bytes (2 GiB at 64k tokens per GPU, hidden
    2048, K 8)."""

    depth_memory_checkpoint_offload: bool = True
    """Keep the ``depth_memory_checkpoint_interval`` copies of M in pinned host memory (copied on
    a side stream) instead of on the GPU."""

    depth_memory_checkpoint_prefetch: bool = False
    """With offloaded checkpoints: copy the next checkpoint the backward needs into a GPU staging
    buffer (one checkpoint's size) an interval ahead, so the restore is a device copy instead of
    a host-to-device copy the backward waits for."""

    # ---- Looped (weight-tied) depth ----
    # A prelude/loop/coda stack: the middle block is built once and applied
    # ``loop_iterations`` times, so effective depth exceeds parameter depth. The
    # motivation is nGPT's LERP residual, which holds ||x|| constant with depth --
    # a repeated block then sees inputs from the same distribution at every
    # iteration, which is exactly what weight tying across depth requires.
    #
    # ``num_layers`` counts *unique* layers, so it must equal
    # prelude + block + coda. Effective depth is prelude + block*iterations + coda.
    loop_block_layers: int = 0
    """Number of unique layers in the looped block. 0 disables looping entirely."""

    loop_iterations: int = 1
    """How many times the looped block is applied. 1 is equivalent to no looping."""

    loop_prelude_layers: int = 0
    """Unique layers applied once before the loop, to get off the token embedding."""

    loop_coda_layers: int = 0
    """Unique layers applied once after the loop, before the final norm and head."""

    loop_group_size: int = 0
    """Where the recurrence sits inside the block, at identical parameters and FLOPs.

    0 (default) repeats the whole block -- outer recurrence. N>0 partitions the block
    into consecutive groups of N and repeats each group in place, so N=1 applies each
    layer ``loop_iterations`` times before moving on. Must divide loop_block_layers."""

    def __post_init__(self):
        """Python dataclass method that is used to modify attributes after initialization.
        See https://docs.python.org/3/library/dataclasses.html#post-init-processing for more
        details.
        """
        if self.mtp_parallel and not (self.mtp_latent and not self.mtp_use_repeated_layer):
            raise ValueError("mtp_parallel needs mtp_latent (and replaces mtp_use_repeated_layer)")

        if self.page_sparse_selector is not None:
            selectors = ("dense", "window", "page_mean", "quest", "oracle", "token_topk", "compress_mean",
                         "indexer", "page_maxpool", "nsa", "csa2", "lsa")
            if self.page_sparse_selector not in selectors:
                raise ValueError(f"page_sparse_selector must be one of {selectors}")
            if self.page_sparse_window % self.page_sparse_page:
                raise ValueError("page_sparse_window must be a multiple of page_sparse_page")
            if self.page_sparse_backend not in ("flex", "gathered", "token", "rowmask"):
                raise ValueError("page_sparse_backend must be flex, gathered, token or rowmask")
            if self.page_sparse_backend == "rowmask" and (self.page_sparse_page != 64
                                                          or self.page_sparse_flex_q_block != 64):
                raise ValueError("page_sparse_backend rowmask: page 64 and page_sparse_flex_q_block 64")
            if self.page_sparse_backend == "token" and (
                self.page_sparse_selector not in ("page_mean", "page_maxpool", "quest")
                or self.page_sparse_select_block != 1
            ):
                raise ValueError("page_sparse_backend token: per-token selection (page_sparse_select_block 1) of "
                                 "page_mean / page_maxpool / quest")
            if self.page_sparse_lsa_visibility not in ("window", "block"):
                raise ValueError("page_sparse_lsa_visibility must be window or block")
            if self.page_sparse_dense_forward and not (self.page_sparse_selector in ("indexer", "csa2")
                                                       or (self.page_sparse_selector == "lsa"
                                                           and self.page_sparse_lsa_latent)):
                raise ValueError("page_sparse_dense_forward is the indexer warm-up (indexer, csa2, latent lsa)")
            if self.page_sparse_share_source:
                if self.page_sparse_selector not in ("window", "page_mean", "quest", "oracle", "indexer",
                                                     "page_maxpool"):
                    raise ValueError("page_sparse_share_source: page selectors only")
                if self.pipeline_model_parallel_size > 1:
                    raise ValueError("page_sparse_share_source needs pipeline_model_parallel_size 1")
            if self.page_sparse_hier_group and self.page_sparse_selector not in (
                    "page_mean", "quest", "oracle", "indexer", "page_maxpool"):
                raise ValueError("page_sparse_hier_group: page selectors only (page_mean, quest, oracle, indexer)")

        if self.moe_expert_post_act_norm or self.mlp_post_act_norm:
            if self.use_te_activation_func:
                raise ValueError("post-activation norms need use_te_activation_func=False")
        if self.moe_expert_post_act_norm:
            if self.use_transformer_engine_op_fuser:
                raise ValueError("moe_expert_post_act_norm is not supported by the TE op fuser")
            etp = self.expert_tensor_parallel_size or self.tensor_model_parallel_size
            if etp != 1:
                raise ValueError("moe_expert_post_act_norm needs expert tensor parallel size 1")
        if self.mlp_post_act_norm and self.tensor_model_parallel_size != 1:
            raise ValueError("mlp_post_act_norm needs tensor_model_parallel_size 1")
        if self.post_act_norm_floor < 0.0:
            raise ValueError("post_act_norm_floor must be >= 0")
        if self.post_act_norm_smooth and not self.post_act_norm_floor > 0.0:
            raise ValueError("post_act_norm_smooth needs post_act_norm_floor > 0 (the cap)")
        super().__post_init__()

        if self.moe_zero_expert_num:
            if self.moe_zero_expert_type not in ("identity", "zero"):
                raise ValueError(
                    f"moe_zero_expert_type must be identity or zero, got {self.moe_zero_expert_type}"
                )
            if self.moe_token_dispatcher_type not in ("alltoall", "allgather"):
                raise ValueError("moe_zero_expert_num needs the alltoall or allgather dispatcher")
            if self.moe_pad_expert_input_to_capacity:
                raise ValueError("moe_zero_expert_num does not support padding to capacity")
            if self.cuda_graph_impl != "none" or self.enable_cuda_graph:
                raise ValueError("moe_zero_expert_num does not support CUDA graphs yet")
        ldm_streams = self.depth_memory and self.depth_memory_impl in ("torch", "cute")
        if self.mhc_per_layer and not ldm_streams and (
            not self.mhc or self.mhc_routed_topk or self.mhc_lerp
        ):
            raise ValueError(
                "mhc_per_layer requires mhc=True (no routed residual, no mhc_lerp) or Linear Depth "
                "Memory in its stream form (depth_memory_impl torch / cute)"
            )
        if self.mhc_per_layer and self.cuda_graph_impl == "local":
            # the block state (streams, read, coefficients) goes from a block's first layer to its
            # last through a Python object: a whole-layer graph of the first layer replays without
            # setting it (stale buffers in the last layer's write). The MoE router / preprocess
            # graphs run inside the layer's eager forward and are fine.
            whole = {str(getattr(m, "name", m)) for m in self.cuda_graph_modules or []} - {
                "moe_router", "moe_preprocess"
            }
            if whole:
                raise ValueError(
                    "mhc_per_layer supports CUDA graphs of the MoE router / preprocess only, got "
                    f"cuda_graph_modules {sorted(whole)} (whole-layer graphs would replay a block's "
                    "first layer without handing its state to the last)"
                )
        if self.depth_memory:
            if self.mhc or self.attn_res:
                raise ValueError("depth_memory is mutually exclusive with mhc and attn_res")
            if self.hidden_size % self.depth_memory_groups:
                raise ValueError(
                    f"depth_memory_groups ({self.depth_memory_groups}) must divide hidden_size "
                    f"({self.hidden_size})"
                )
            if self.depth_memory_segments and self.depth_memory_impl not in ("torch", "cute"):
                raise ValueError("depth_memory_segments needs depth_memory_impl torch or cute")
            if self.pipeline_model_parallel_size > 1 and not (
                self.depth_memory_segments and self.recompute_granularity == "full"
            ):
                raise ValueError(
                    "depth_memory with pipeline parallelism needs depth_memory_segments and full "
                    "activation recompute"
                )
            if self.depth_memory_lerp and not (
                self.ngpt and self.depth_memory_impl in ("torch", "cute")
            ):
                raise ValueError(
                    "depth_memory_lerp needs ngpt=True and depth_memory_impl torch or cute"
                )
            if self.depth_memory_sites not in ("all", "mixer", "mlp"):
                raise ValueError("depth_memory_sites must be all, mixer or mlp")
            if self.depth_memory_sites != "all" and self.mhc_per_layer:
                raise ValueError("depth_memory_sites with mhc_per_layer")
            if self.depth_memory_impl not in ("reference", "torch", "cute"):
                raise ValueError("depth_memory_impl must be reference, torch or cute")
            if self.depth_memory_impl == "reference" and (
                self.cuda_graph_impl != "none" or self.enable_cuda_graph
            ):
                raise ValueError(
                    "depth_memory_impl=reference keeps its state on the layers (not CUDA-graph "
                    "capturable); use depth_memory_impl torch or cute"
                )
            if self.depth_memory_unwind:
                if self.depth_memory_impl not in ("torch", "cute") or self.depth_memory_segments:
                    raise ValueError(
                        "depth_memory_unwind needs depth_memory_impl torch or cute, no segments"
                    )
                if not (self.recompute_granularity == "full" and self.recompute_method == "uniform"):
                    raise ValueError("depth_memory_unwind needs full, uniform recompute")
                if self.depth_memory_impl == "torch" and self.recompute_num_layers != 1:
                    raise ValueError(
                        "depth_memory_unwind with torch needs one layer per chunk (a layer is one "
                        "edge: its recompute reads the state at that edge)"
                    )
                if self.depth_memory_impl == "cute" and self.depth_memory_covariance_dtype != "float32":
                    raise ValueError("depth_memory_unwind with cute needs a float32 covariance")
                if self.depth_memory_impl == "cute" and self.depth_memory_sites != "all":
                    # a pass-through sublayer carries [x, r], not the record stream
                    raise ValueError("depth_memory_unwind with cute needs depth_memory_sites all")
                if self.pipeline_model_parallel_size > 1:
                    raise ValueError("depth_memory_unwind without pipeline parallelism")
            elif self.recompute_granularity == "full" and not self.depth_memory_segments:
                raise ValueError(
                    "depth_memory with full activation recompute needs depth_memory_segments"
                )
            if self.depth_memory_segments and self.recompute_granularity == "full" and (
                self.recompute_method != "uniform"
            ):
                raise ValueError("depth_memory_segments: recompute_method must be uniform")
            if not 0 < self.depth_memory_lambda_init < 1:
                raise ValueError("depth_memory_lambda_init must be in (0, 1)")
            if self.depth_memory_storage_dtype not in (None, "bfloat16", "float16"):
                raise ValueError("depth_memory_storage_dtype must be None, bfloat16 or float16")
            if self.depth_memory_storage_dtype is not None and self.depth_memory_impl != "cute":
                raise ValueError("depth_memory_storage_dtype needs depth_memory_impl cute")
            if self.depth_memory_checkpoint_interval:
                if not (self.depth_memory_impl == "cute" and self.depth_memory_unwind):
                    raise ValueError("depth_memory_checkpoint_interval needs depth_memory_impl "
                                     "cute and depth_memory_unwind")
                if (self.depth_memory_checkpoint_interval < 0
                        or self.depth_memory_checkpoint_interval % self.depth_memory_window):
                    raise ValueError("depth_memory_checkpoint_interval must be a positive multiple "
                                     "of depth_memory_window")
        if self.mhc_routed_topk:
            if not self.mhc:
                raise ValueError("mhc_routed_topk requires mhc=True")
            if not 1 <= self.mhc_routed_topk <= self.mhc_expansion_rate:
                raise ValueError(
                    f"mhc_routed_topk must be in [1, mhc_expansion_rate="
                    f"{self.mhc_expansion_rate}], got {self.mhc_routed_topk}"
                )
            if not 0 <= self.mhc_routed_key_dim <= self.hidden_size:
                raise ValueError(
                    f"mhc_routed_key_dim must be in [0, hidden_size={self.hidden_size}], "
                    f"got {self.mhc_routed_key_dim}"
                )
            if self.mhc_lerp:
                if self.mhc_routed_mix:
                    raise ValueError(
                        "mhc_lerp with mhc_routed_topk does not support mhc_routed_mix yet"
                    )
                from megatron.core.fusions.fused_routed_residual import LERP_WRITE_MODES

                modes = {
                    self.ngpt_lerp_normalization_attn or self.ngpt_lerp_normalization,
                    self.ngpt_lerp_normalization_ffn or self.ngpt_lerp_normalization,
                }
                if not modes <= set(LERP_WRITE_MODES):
                    raise ValueError(
                        f"mhc_lerp with mhc_routed_topk supports ngpt_lerp_normalization in "
                        f"{LERP_WRITE_MODES}, got {sorted(modes)}"
                    )
        elif (
            self.mhc_routed_mix
            or self.mhc_routed_balance_rate
            or self.mhc_routed_reversible
            or self.mhc_routed_key_dim
            or self.mhc_routed_free
        ):
            raise ValueError(
                "mhc_routed_mix / _balance_rate / _reversible / _key_dim / _free need "
                "mhc_routed_topk > 0"
            )
        if self.mhc_internal_attention not in ("none", "compute", "full", "mhc"):
            raise ValueError(
                f"mhc_internal_attention must be none / compute / full / mhc, got "
                f"{self.mhc_internal_attention!r}"
            )
        if self.mhc_internal_attention != "none":
            if not self.mhc or self.mhc_routed_topk or self.mhc_lerp or self.mhc_per_layer:
                raise ValueError(
                    "mhc_internal_attention requires dense mhc (no mhc_routed_topk, mhc_lerp, "
                    "mhc_per_layer)"
                )
            heads = self.mhc_internal_attention_heads or self.num_attention_heads
            if self.hidden_size % heads:
                raise ValueError(
                    f"mhc_internal_attention_heads {heads} does not divide hidden_size "
                    f"{self.hidden_size}"
                )
        if self.mhc_routed_free and self.mhc_routed_reversible:
            raise ValueError("mhc_routed_free does not combine with mhc_routed_reversible yet")
        if self.mhc_routed_topk:
            graphed = self.cuda_graph_impl != "none" or self.enable_cuda_graph
            if graphed and self.cuda_graph_impl != "local" and not os.environ.get(
                "MEGATRON_ROUTED_CUDA_GRAPHS"
            ):
                # The per-step routing state (and the shared gradient buffer) lives in
                # Python objects a captured graph freezes into static buffers. The per-layer
                # "local" graphs replay it exactly like eager (plain, content-key and
                # reversible routing: test_depth_residual_cuda_graphs.py); other graph
                # implementations only on request (MEGATRON_ROUTED_CUDA_GRAPHS=1).
                raise ValueError(
                    "mhc_routed_topk supports cuda_graph_impl='local' only (verified against "
                    "eager); set MEGATRON_ROUTED_CUDA_GRAPHS=1 to try others"
                )

        # The Liger fused LM-head + CE returns the loss before the logits exist,
        # so the logit softcap (applied to the logits) would be skipped without a
        # word; the z-loss is computed in the Liger kernel (fixed-chunk path).
        if self.liger_fused_linear_cross_entropy:
            assert self.final_logit_softcapping is None, (
                "liger_fused_linear_cross_entropy does not apply final_logit_softcapping"
            )
            # the z-loss is added in the Liger kernel on the fixed-chunk path only
            assert not self.output_z_loss_coeff or (
                self.liger_fused_linear_cross_entropy_chunk_size is not None
            ), (
                "the output z-loss under liger_fused_linear_cross_entropy needs "
                "liger_fused_linear_cross_entropy_chunk_size"
            )
        if self.loop_block_layers:
            unique = self.loop_prelude_layers + self.loop_block_layers + self.loop_coda_layers
            if unique != self.num_layers:
                raise ValueError(
                    "num_layers counts unique layers when looping, so it must equal "
                    f"loop_prelude_layers + loop_block_layers + loop_coda_layers "
                    f"({self.loop_prelude_layers} + {self.loop_block_layers} + "
                    f"{self.loop_coda_layers} = {unique}), got num_layers={self.num_layers}."
                )
            if self.loop_iterations < 1:
                raise ValueError(f"loop_iterations must be >= 1, got {self.loop_iterations}")
            if self.loop_group_size and self.loop_block_layers % self.loop_group_size:
                raise ValueError(
                    f"loop_group_size ({self.loop_group_size}) must divide "
                    f"loop_block_layers ({self.loop_block_layers}); otherwise the block "
                    "cannot be partitioned into equal groups."
                )
            if self.pipeline_model_parallel_size > 1:
                # The loop would have to be split across stages, and a tied layer
                # living on one stage cannot be applied on another.
                raise ValueError("Looped depth requires pipeline_model_parallel_size == 1.")

        # When fp32 residual connections are enabled, pipeline parallel communication must
        # use fp32 to match the dtype of the residual stream between pipeline stages.
        if self.fp32_residual_connection and self.pipeline_dtype is not None:
            if self.pipeline_dtype != torch.float:
                log_single_rank(
                    logger,
                    logging.WARNING,
                    f"fp32_residual_connection is enabled, overriding pipeline_dtype "
                    f"from {self.pipeline_dtype} to torch.float to match the "
                    f"residual stream dtype between pipeline stages.",
                )
            self.pipeline_dtype = torch.float

        if self.fp16 and self.bf16:
            raise ValueError(
                f"Only one of self.fp16: {self.fp16} and self.bf16 {self.bf16} should be True."
            )

        # Apply BF16 matmul precision setting if needed
        if self.bf16 and self.disable_bf16_reduced_precision_matmul:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        if self.num_attention_heads % self.tensor_model_parallel_size != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.ffn_hidden_size is None:
            self.ffn_hidden_size = 4 * self.hidden_size

        if self.kv_channels is None:
            self.kv_channels = self.hidden_size // self.num_attention_heads

        if self.num_query_groups is None:
            self.num_query_groups = self.num_attention_heads

        if (
            self.num_query_groups % self.tensor_model_parallel_size != 0
            and self.tensor_model_parallel_size % self.num_query_groups != 0
        ):
            raise ValueError(
                f"num_query_groups ({self.num_query_groups}) must be a multiple or divisor of "
                f"tensor_model_parallel_size ({self.tensor_model_parallel_size})."
            )

        if self.experimental_attention_variant == "complex_kda":
            # A hybrid model places its linear layers with the `L` pattern symbol.
            assert self.is_hybrid_model or (
                self.linear_attention_freq is not None
            ), "linear_attention_freq must be set for complex_kda."

            valid_gates = ("softplus", "sigmoid", "signed_sigmoid2", "signed_tanh")
            assert self.linear_gate_activation in valid_gates, (
                f"linear_gate_activation must be one of {valid_gates}, got "
                f"{self.linear_gate_activation!r}"
            )
            assert self.linear_hybrid_attention in ("standard", "gated_nope"), (
                f"linear_hybrid_attention must be 'standard' or 'gated_nope', "
                f"got {self.linear_hybrid_attention!r}"
            )
            assert self.linear_output_gate in ("lowrank", "linear"), (
                f"linear_output_gate must be 'lowrank' or 'linear', got "
                f"{self.linear_output_gate!r}"
            )
            assert self.linear_beta_max in (1.0, 2.0), (
                f"linear_beta_max must be 1.0 or 2.0 for complex_kda, got "
                f"{self.linear_beta_max}; the layer forms beta as "
                f"sigmoid(x) * linear_beta_max and only those two are tested"
            )
            # A spread initialisation needs two beta populations to spread
            # between, which only the extended range has.
            assert not (self.linear_gate_init_style == "spread" and self.linear_beta_max == 1.0), (
                "linear_gate_init_style='spread' needs linear_beta_max=2.0"
            )
            # THE POINT OF THE VARIANT IS A SIGNED TRANSITION. An unsigned gate
            # with the unextended beta is plain KDA -- which is a legitimate
            # baseline and is how the comparison arm is built, so this is not
            # an error. It is stated because "complex_kda" then names a model
            # that is not complex, and a run that reached it by forgetting a
            # flag should say so in its own log.
            if not self.linear_gate_activation.startswith("signed") and self.linear_beta_max == 1.0:
                warnings.warn(
                    "experimental_attention_variant='complex_kda' with "
                    f"linear_gate_activation={self.linear_gate_activation!r} and "
                    "linear_beta_max=1.0 has no signed factor: this is KDA, not "
                    "Complex KDA. Set a signed gate and/or linear_beta_max=2.0 "
                    "for the extended ranges."
                )

        if self.experimental_attention_variant == "gated_delta_net":
            # A hybrid model places its linear layers with the `L` pattern symbol.
            assert self.is_hybrid_model or (
                self.linear_attention_freq is not None
            ), f"linear_attention_freq must be set for linear gated_delta_net."

            # Check required parameters
            assert (
                self.linear_conv_kernel_dim is not None
            ), "linear_conv_kernel_dim must be set for gated delta net."
            assert (
                self.linear_key_head_dim is not None
            ), "linear_key_head_dim must be set for gated delta net."
            assert (
                self.linear_value_head_dim is not None
            ), "linear_value_head_dim must be set for gated delta net."
            assert (
                self.linear_num_key_heads is not None
            ), "linear_num_key_heads must be set for gated delta net."
            assert (
                self.linear_num_value_heads is not None
            ), "linear_num_value_heads must be set for gated delta net."
            assert self.linear_num_value_heads % self.linear_num_key_heads == 0, (
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be a multiple of "
                f"linear_num_key_heads ({self.linear_num_key_heads})."
            )

            # Check tensor parallelism compatibility
            tp_cp_size = self.tensor_model_parallel_size * self.context_parallel_size
            assert self.linear_num_key_heads % tp_cp_size == 0, (
                f"{self.linear_num_key_heads=} must be a multiple of "
                f"({self.tensor_model_parallel_size=} * {self.context_parallel_size=})."
            )
            assert self.linear_num_value_heads % tp_cp_size == 0, (
                f"{self.linear_num_value_heads=} must be a multiple of "
                f"({self.tensor_model_parallel_size=} * {self.context_parallel_size=})."
            )
        elif self.experimental_attention_variant == "mlstm":
            # A hybrid model places its linear layers with the `L` pattern symbol.
            assert self.is_hybrid_model or (
                self.linear_attention_freq is not None
            ), "linear_attention_freq must be set for the mlstm attention variant."
            assert (
                self.linear_key_head_dim is not None
            ), "linear_key_head_dim must be set for mlstm."
            assert (
                self.linear_value_head_dim is not None
            ), "linear_value_head_dim must be set for mlstm."
            # Grouped-query mode: q/k at num_key_heads, repeated to the value
            # heads inside the layer (the kernel itself has no GQA).
            assert self.linear_num_value_heads % self.linear_num_key_heads == 0, (
                f"mlstm requires linear_num_value_heads ({self.linear_num_value_heads}) to be "
                f"a multiple of linear_num_key_heads ({self.linear_num_key_heads})."
            )
            tp_cp_size = self.tensor_model_parallel_size * self.context_parallel_size
            assert self.linear_num_key_heads % tp_cp_size == 0, (
                f"{self.linear_num_key_heads=} must be a multiple of "
                f"({self.tensor_model_parallel_size=} * {self.context_parallel_size=})."
            )
            assert self.linear_num_value_heads % tp_cp_size == 0, (
                f"{self.linear_num_value_heads=} must be a multiple of "
                f"({self.tensor_model_parallel_size=} * {self.context_parallel_size=})."
            )
        elif self.experimental_attention_variant == "dsa":
            _validate_dsa_kernel_backend_dependencies(self.dsa_kernel_backend)
            if self.add_bias_linear:
                raise ValueError(
                    "DSA uses AbsorbedMLASelfAttention, which requires add_bias_linear=False. "
                    "Disable linear bias for DSA configs."
                )
            if self.dsa_indexer_topk_freq < 1:
                raise ValueError(
                    f"dsa_indexer_topk_freq must be positive, got {self.dsa_indexer_topk_freq}."
                )
            if self.dsa_indexer_skip_topk_offset < 0:
                raise ValueError(
                    "dsa_indexer_skip_topk_offset must be non-negative, got "
                    f"{self.dsa_indexer_skip_topk_offset}."
                )

        if self.fp8:
            # cannot support first last layer bf16 with delayed scaling
            if self.first_last_layers_bf16 and self.fp8_recipe == Fp8Recipe.delayed:
                raise ValueError("Delayed scaling does not support first / last layer in BF16.")

            # max bf16 layers per pipeline stage
            max_bf16_layers_per_pipeline_stage = (
                self.num_layers // self.pipeline_model_parallel_size
            )

            if self.fp8_experts_only and self.fp8_recipe == Fp8Recipe.delayed:
                raise ValueError("fp8_experts_only needs a non-delayed fp8 recipe")

            # check start/end bf16 layer counts are valid
            if self.first_last_layers_bf16:
                if (
                    self.num_layers_at_start_in_bf16 < 0
                    or self.num_layers_at_start_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_start_in_bf16 ({self.num_layers_at_start_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )
                if (
                    self.num_layers_at_end_in_bf16 < 0
                    or self.num_layers_at_end_in_bf16 > max_bf16_layers_per_pipeline_stage
                ):
                    raise ValueError(
                        f"num_layers_at_end_in_bf16 ({self.num_layers_at_end_in_bf16}) must be "
                        f"between 0 and number of layers per pipeline stage "
                        f"({max_bf16_layers_per_pipeline_stage})."
                    )

            if self.fp8_recipe == Fp8Recipe.custom:
                if not self.fp8_quantizer_factory:
                    raise ValueError(
                        "fp8_quantizer_factory must be provided when fp8_recipe is 'custom'. "
                        "Specify a Python import path (e.g., package.module.quantizer_factory) "
                        "via --fp8-quantizer-factory."
                    )

        if self.fp8_param and not self.fp8:
            raise ValueError("fp8_param must be used together with fp8 mode.")

        if self.fp8_output_proj:
            if not self.fp8:
                raise ValueError("fp8_output_proj must be used together with fp8 mode.")
            if self.fp8_recipe != Fp8Recipe.mxfp8:
                raise ValueError(
                    f"fp8_output_proj requires fp8_recipe='mxfp8', got " f"'{self.fp8_recipe}'."
                )

        # FP4 validation
        if self.fp4_param and not self.fp4:
            raise ValueError("fp4_param must be used together with fp4 mode.")

        if self.fp4 and self.fp8:
            raise ValueError("fp4 and fp8 cannot be used simultaneously. Please choose one.")

        if self.fp4 and self.fp4_recipe == Fp4Recipe.custom:
            if not self.fp4_quantizer_factory:
                raise ValueError(
                    "fp4_quantizer_factory must be provided when fp4_recipe is 'custom'. "
                    "Specify a Python import path (e.g., package.module.quantizer_factory) "
                    "via --fp4-quantizer-factory."
                )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        if self.expert_model_parallel_size > 1 and self.num_moe_experts is None:
            raise ValueError("num_moe_experts must be non None to use expert-parallel.")

        if self.transformer_impl == "inference_optimized" and self.num_moe_experts is not None:
            if self.expert_tensor_parallel_size > 1:
                raise ValueError(
                    "Inference-optimized MoE layers does not support expert tensor parallelism."
                )
            if self.moe_expert_capacity_factor is not None:
                raise ValueError("Inference-optimized MoE layers only support dropless MoE ")
            if self.moe_router_padding_for_quantization:
                raise ValueError(
                    "Inference-optimized MoE layers do not support padded "
                    "routing map for quantization."
                )
            if self.moe_router_dtype != "fp32":
                raise ValueError(
                    "--transformer-impl='inference_optimized' requires --moe-router-dtype=fp32 "
                    "to avoid costly dtype conversions during decode."
                )

            if self.gated_linear_unit:
                raise ValueError(
                    "--transformer-impl='inference_optimized' does not yet support "
                    "gated linear units (SwiGLU/GeGLU)."
                )

            if self.fp8 == "mxfp8":
                if not self.fp8_param:
                    raise ValueError(
                        "fp8_param must be enabled when using "
                        "--transformer-impl='inference_optimized' with --fp8-recipe='mxfp8'. "
                        "Please set --fp8-param-gather."
                    )

            try:
                self.inference_grouped_gemm_backend = InferenceGroupedGemmBackend(
                    self.inference_grouped_gemm_backend
                )
            except ValueError:
                raise ValueError(
                    f"inference_grouped_gemm_backend must be 'flashinfer', 'torch', or 'vllm', "
                    f"got '{self.inference_grouped_gemm_backend}'"
                )

            if (
                self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.FLASHINFER
                and self.fp8 == "mxfp8"
            ):
                raise ValueError(
                    "FlashInfer is not compatible with MXFP8 quantization. "
                    "Set inference_grouped_gemm_backend to 'torch'."
                )

            if (
                self.inference_grouped_gemm_backend == InferenceGroupedGemmBackend.VLLM
                and self.fp8 == "mxfp8"
            ):
                raise ValueError(
                    "vLLM Triton fused MoE only supports BF16. "
                    "Set inference_grouped_gemm_backend to 'torch' for MXFP8."
                )

        if self.num_moe_experts is not None and self.num_moe_experts <= 0:
            raise ValueError("num_moe_experts must be non-negative.")

        if self.num_moe_experts is not None and self.moe_ffn_hidden_size is None:
            self.moe_ffn_hidden_size = self.ffn_hidden_size
            warnings.warn("moe_ffn_hidden_size is not set, using ffn_hidden_size instead.")

        if self.num_moe_experts is None and self.moe_ffn_hidden_size is not None:
            is_mixed_model = (
                isinstance(self.moe_layer_freq, list) and 0 in self.moe_layer_freq
            ) or (isinstance(self.moe_layer_freq, int) and self.moe_layer_freq > 1)
            if is_mixed_model:
                warnings.warn(
                    "moe_ffn_hidden_size is set but num_moe_experts is None. "
                    "This is expected for dense layers in a mixed dense/MoE model "
                    "(moe_layer_freq indicates some layers remain dense). "
                    "moe_ffn_hidden_size will be ignored for this layer."
                )
                self.moe_ffn_hidden_size = None
            else:
                raise ValueError(
                    "moe_ffn_hidden_size is set but num_moe_experts is None. "
                    "Please set num_moe_experts or remove moe_ffn_hidden_size."
                )

        if self.moe_single_grouped_weight or self.moe_single_grouped_bias:
            if not self.moe_grouped_gemm:
                raise ValueError(
                    "moe_single_grouped_weight and moe_single_grouped_bias require "
                    "moe_grouped_gemm=True."
                )
            if not is_te_min_version("2.14.0"):
                raise ValueError(
                    "moe_single_grouped_weight and moe_single_grouped_bias require "
                    f"transformer-engine>=2.14.0, but your version is {get_te_version()}."
                )
        if self.moe_single_grouped_weight:
            # Single grouped weights are supported for high-precision primary weights
            # (BF16/FP16), MXFP8 primary weights, and NVFP4 primary weights.
            # Other quantized primary-weight paths need grouped partial-cast support
            # before they are safe to enable.
            if (self.fp8 and self.fp8_recipe != Fp8Recipe.mxfp8) or (
                self.fp4 and self.fp4_recipe != Fp4Recipe.nvfp4
            ):
                raise ValueError(
                    "moe_single_grouped_weight is currently supported with high-precision "
                    "primary weights, fp8_recipe='mxfp8', or fp4_recipe='nvfp4'."
                )
            if not self.use_transformer_engine_op_fuser:
                raise ValueError(
                    "moe_single_grouped_weight requires "
                    "use_transformer_engine_op_fuser=True. The non-op-fuser TE GroupedLinear "
                    "path splits the grouped parameter into per-expert tensors and does not "
                    "support single-grouped-weight training."
                )
        if self.moe_single_grouped_bias and not self.add_bias_linear:
            raise ValueError("moe_single_grouped_bias requires add_bias_linear=True.")

        if self.moe_enable_deepep:
            if self.moe_token_dispatcher_type != "flex":
                raise ValueError("DeepEP backend is only supported with flex token dispatcher.")
            if self.moe_flex_dispatcher_backend == "hybridep":
                raise ValueError("Only one backend is supported for flex token dispatcher.")
            self.moe_flex_dispatcher_backend = "deepep"
            warnings.warn(
                "moe_enable_deepep is deprecated."
                "Please use --moe-flex-dispatcher-backend=deepep instead."
            )

        if self.moe_token_dispatcher_type == "flex":
            if self.moe_pad_expert_input_to_capacity and (
                self.moe_enable_deepep or self.moe_flex_dispatcher_backend == "deepep"
            ):
                raise ValueError(
                    "Flex token dispatcher with deepep backend does not support "
                    "moe_pad_expert_input_to_capacity"
                )

        if self.moe_flex_dispatcher_backend == "ncclep":
            if self.moe_token_dispatcher_type != "flex":
                raise ValueError(
                    "moe_flex_dispatcher_backend='ncclep' requires "
                    "moe_token_dispatcher_type='flex'."
                )

        # moe_deepep_num_sms / moe_hybridep_num_sms are deprecated and unified into
        # moe_flex_dispatcher_num_sms. If either is set, route it (an explicit
        # moe_flex_dispatcher_num_sms takes precedence) and warn.
        _deprecated_num_sms = {
            name: getattr(self, name)
            for name in ("moe_deepep_num_sms", "moe_hybridep_num_sms")
            if getattr(self, name) is not None
        }
        if _deprecated_num_sms:
            warnings.warn(
                f"{', '.join(_deprecated_num_sms)} is deprecated. "
                "Use moe_flex_dispatcher_num_sms instead."
            )
            if self.moe_flex_dispatcher_num_sms is None:
                if len(set(_deprecated_num_sms.values())) > 1:
                    raise ValueError(
                        f"Conflicting deprecated SM-count knobs {_deprecated_num_sms}; set a "
                        "single moe_flex_dispatcher_num_sms instead."
                    )
                self.moe_flex_dispatcher_num_sms = next(iter(_deprecated_num_sms.values()))

        if self.moe_shared_expert_intermediate_size is not None:
            if self.moe_shared_expert_intermediate_size <= 0:
                raise ValueError(
                    f"moe_shared_expert_intermediate_size must be "
                    f"num_shared_experts * ffn_size_of_each_shared_expert, "
                    f"but got {self.moe_shared_expert_intermediate_size}"
                )
            if self.moe_shared_expert_overlap and self.moe_token_dispatcher_type not in [
                "alltoall",
                "flex",
            ]:
                raise ValueError(
                    f"moe_shared_expert_overlap only works with alltoall or flex token dispatcher."
                )

        if isinstance(self.moe_router_load_balancing_type, list):
            assert isinstance(self.moe_aux_loss_coeff, list) and len(
                self.moe_aux_loss_coeff
            ) == len(self.moe_router_load_balancing_type), (
                "moe_aux_loss_coeff must be a list of the same length as "
                "moe_router_load_balancing_type"
            )

        from megatron.core.transformer.moe.moe_utils import uses_quantile_balancing

        if uses_quantile_balancing(self.moe_router_load_balancing_type):
            if self.moe_router_enable_expert_bias:
                raise ValueError(
                    "quantile_balancing keeps its own per-expert bias (qb_beta): disable "
                    "moe_router_enable_expert_bias"
                )
            if isinstance(self.moe_router_load_balancing_type, list):
                for kind, coeff in zip(self.moe_router_load_balancing_type, self.moe_aux_loss_coeff):
                    if kind == "quantile_balancing" and coeff != 0:
                        raise ValueError(
                            "the moe_aux_loss_coeff entry of quantile_balancing must be 0 (QB "
                            "has no loss; the other entries weight the auxiliary losses)"
                        )
                    if kind not in ("quantile_balancing", "aux_loss", "seq_aux_loss",
                                    "global_aux_loss", "none"):
                        raise ValueError(
                            f"quantile_balancing combines only with auxiliary losses, not {kind}"
                        )

        if self.moe_expert_viability_metrics and not self.moe_per_layer_logging:
            raise ValueError("moe_expert_viability_metrics requires moe_per_layer_logging.")
        if self.moe_masked_layer_validation and not self.moe_expert_viability_metrics:
            raise ValueError("moe_masked_layer_validation requires moe_expert_viability_metrics.")
        if self.moe_masked_layer_eval_iters <= 0:
            raise ValueError("moe_masked_layer_eval_iters must be positive.")

        if self.moe_expert_capacity_factor is not None:
            if self.moe_expert_capacity_factor < 0:
                self.moe_expert_capacity_factor = None
            if isinstance(self.moe_router_load_balancing_type, list):
                for load_balancing_type in self.moe_router_load_balancing_type:
                    if load_balancing_type not in [
                        "aux_loss",
                        "seq_aux_loss",
                        "global_aux_loss",
                        "none",
                    ]:
                        raise ValueError(
                            "moe_expert_capacity_factor only works with aux_loss, "
                            "seq_aux_loss, global_aux_loss or none load balancing"
                        )
            elif self.moe_router_load_balancing_type not in [
                "aux_loss",
                "seq_aux_loss",
                "global_aux_loss",
                "none",
            ]:
                raise ValueError(
                    "moe_expert_capacity_factor only works with aux_loss, "
                    "seq_aux_loss, global_aux_loss or none load balancing"
                )

        if self.moe_pad_expert_input_to_capacity:
            if self.moe_expert_capacity_factor is None:
                raise ValueError(
                    "moe_expert_capacity_factor must be set to use moe_pad_expert_input_to_capacity"
                )

        if self.moe_expert_rank_capacity_factor is not None:
            if self.moe_flex_dispatcher_backend not in ("hybridep", "ncclep"):
                raise ValueError(
                    "moe_expert_rank_capacity_factor requires moe_flex_dispatcher_backend to be "
                    "'hybridep' or 'ncclep'."
                )
            if (
                self.moe_flex_dispatcher_backend == "hybridep"
                and not self.use_transformer_engine_op_fuser
            ):
                raise ValueError(
                    "moe_expert_rank_capacity_factor with the 'hybridep' backend requires "
                    "use_transformer_engine_op_fuser to be enabled."
                )

        if self.cpu_offloading and (
            self.cpu_offloading_num_layers < 0 or self.cpu_offloading_num_layers >= self.num_layers
        ):
            raise ValueError(
                f"CPU offloading can be done only for layers less than {self.num_layers}"
            )

        if self.cpu_offloading and self.pipeline_model_parallel_size > 1:
            raise ValueError(
                "Currently there is no support for Pipeline parallelism with CPU offloading"
            )

        if self.cpu_offloading and self.recompute_granularity is not None:
            raise ValueError(
                "CPU offloading does not work when activation recomputation is enabled"
            )

        if self.recompute_granularity is not None:
            if self.recompute_granularity not in ["full", "selective"]:
                raise ValueError(
                    f'When using recompute_granuarlity: {self.recompute_granularity} must be "full"'
                    'or "selective".'
                )

            if self.recompute_method is not None:
                if self.recompute_method not in ["block", "uniform"]:
                    raise ValueError(
                        f'recompute_method: {self.recompute_method} must be "block" or "uniform".'
                    )
            elif self.recompute_granularity != "selective":
                raise ValueError(
                    f"Using recompute_granularity: {self.recompute_granularity} so "
                    'recompute_method must be "block" or "uniform"'
                )

            if self.recompute_granularity != "selective" and self.recompute_num_layers is None:
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be between "
                    "1 and num_layers_per_pipeline_rank: "
                    f"{self.num_layers // self.pipeline_model_parallel_size}"
                )
            elif (
                self.recompute_granularity == "selective" and self.recompute_num_layers is not None
            ):
                raise ValueError(
                    f"When using recompute_granularity: {self.recompute_granularity} "
                    "recompute_num_layers must be None."
                )

            if self.distribute_saved_activations and self.sequence_parallel:
                raise ValueError(
                    f"distribute_saved_activations: {self.distribute_saved_activations} must be "
                    f"false when sequence parallel is enabled: {self.sequence_parallel}"
                )

        if self.recompute_modules is None:
            self.recompute_modules = ["core_attn"]

        if self.recompute_granularity == "selective":
            if len(self.recompute_modules) > 0:
                allowed_modules = {
                    "core_attn",
                    "moe_act",
                    "layernorm",
                    "mla_up_proj",
                    "mlp",
                    "moe",
                    "shared_experts",
                    "gdn_norm_out",
                }
                invalid_modules = set(self.recompute_modules) - allowed_modules
                assert not invalid_modules, (
                    f"Invalid choices for recompute_modules: {invalid_modules}. "
                    f"Allowed modules are: {allowed_modules}"
                )

            if "moe_act" in self.recompute_modules and not self.moe_grouped_gemm:
                raise ValueError(
                    "moe_act in recompute_modules is only supported with moe_grouped_gemm."
                )

            if "mla_up_proj" in self.recompute_modules and not self.multi_latent_attention:
                raise ValueError(
                    "mla_up_proj in recompute_modules is only supported with "
                    "multi_latent_attention."
                )

            if (
                "gdn_norm_out" in self.recompute_modules
                and self.experimental_attention_variant != "gated_delta_net"
            ):
                raise ValueError(
                    "gdn_norm_out in recompute_modules is only supported with "
                    "experimental_attention_variant='gated_delta_net'."
                )

            if "core_attn" in self.recompute_modules:
                warnings.warn(
                    "If you are using transformer_engine as the transformer implementation, "
                    "the core_attn is from transformer_engine and may be the fused version. "
                    "For fused attention, you have no need to set 'core_attn' to recompute. "
                    "Please check that the core_attn recompute is really needed."
                )

            if "shared_experts" in self.recompute_modules:
                if (
                    self.moe_shared_expert_intermediate_size is not None
                    and self.moe_shared_expert_overlap
                ):
                    raise ValueError(
                        "shared_experts recompute cannot work with --moe-shared-expert-overlap."
                    )

            if self.fp8:
                if "moe_act" in self.recompute_modules or "layernorm" in self.recompute_modules:
                    if self.fp8_recipe == 'delayed':
                        raise ValueError(
                            "Delayed scaling does not support moe_act and layernorm recompute "
                            "for fp8."
                        )
                    if not is_te_min_version("2.6.0dev0"):
                        raise ValueError(
                            "moe_act and layernorm recompute for fp8 needs "
                            "transformer-engine>=2.6.0dev0, "
                            f"but your version is {get_te_version()}."
                        )

        if self.moe_layer_recompute:
            warnings.warn(
                "--moe-layer-recompute is deprecated. "
                "Use --recompute-granularity selective --recompute-modules moe_layer instead."
            )
            if self.recompute_granularity == "full":
                raise ValueError(
                    "Do not set --moe-layer-recompute with full recompute granularity. "
                )
            self.recompute_granularity = "selective"
            if "moe" not in self.recompute_modules:
                self.recompute_modules.append("moe")

        if self.fine_grained_activation_offloading:
            assert (
                not self.cpu_offloading
            ), "fine_grained_activation_offloading cannot be enabled with cpu_offloading."
            assert self.offload_modules is not None and len(self.offload_modules) > 0
            allowed_modules = {
                "core_attn",
                "attn_proj",
                "expert_fc1",
                "fused_group_mlp",
                "moe_act",
                "attn_norm",
                "mlp_norm",
                "qkv_linear",
            }
            invalid_modules = set(self.offload_modules) - allowed_modules
            assert not invalid_modules, (
                f'Invalid choices for offload_modules: {invalid_modules}. '
                f'Allowed modules are: {allowed_modules}'
            )
            if "attn_proj" in self.offload_modules and "core_attn" not in self.offload_modules:
                raise ValueError(
                    "attn_proj cannot be set to offload_modules alone without core_attn "
                    "because the input of attn_proj is the output of core_attn, "
                    "which is needed in core_attn.backward()."
                )
            if self.recompute_granularity == "selective" and "moe" in self.recompute_modules:
                offload_inside_moe = {"moe_act", "expert_fc1", "fused_group_mlp"} & set(
                    self.offload_modules
                )
                assert not offload_inside_moe, (
                    f"Cannot offload {offload_inside_moe} while recomputing the entire MoE layer. "
                    f"'moe' in recompute_modules wraps the full MoE forward in a checkpoint, "
                    f"so offloading activations inside it is redundant and will cause errors. "
                    f"Either remove 'moe' from --recompute-modules or remove "
                    f"{offload_inside_moe} from --offload-modules."
                )
            assert (
                self.min_offloaded_tensor_size >= 0
            ), "min_offloaded_tensor_size must be non-negative."
            assert (
                self.activation_offload_fraction >= 0 and self.activation_offload_fraction <= 1
            ), "activation_offload_fraction must be in range [0, 1]."
            assert (
                self.delta_offload_bytes_across_pp_ranks >= 0
            ), "delta_offload_bytes_across_pp_ranks must be non-negative."

            if "fused_group_mlp" in self.offload_modules:
                if not self.use_transformer_engine_op_fuser:
                    raise ValueError("fused_group_mlp requires use_transformer_engine_op_fuser.")
                moe_partial_offload = {"expert_fc1", "moe_act"} & set(self.offload_modules)
                if moe_partial_offload:
                    raise ValueError(
                        "fused_group_mlp offloads the whole fused grouped MLP and cannot be "
                        f"combined with expert_fc1 or moe_act. Remove: {moe_partial_offload}"
                    )
        if self.moe_paged_stash:
            if self.cpu_offloading:
                raise ValueError("moe_paged_stash cannot be enabled with cpu_offloading.")
            if self.moe_expert_rank_capacity_factor is None:
                raise ValueError(
                    "moe_paged_stash requires moe_expert_rank_capacity_factor to be set; "
                    "there is no need to use paged stashing without it."
                )
            moe_offload_conflict = {"expert_fc1", "moe_act", "fused_group_mlp"} & set(
                self.offload_modules
            )
            if moe_offload_conflict:
                raise ValueError(
                    "When moe_paged_stash is enabled, offload_modules must not include "
                    f"expert_fc1, moe_act, or fused_group_mlp "
                    f"(paged stash covers those activations). "
                    f"Remove: {moe_offload_conflict}"
                )

        if (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ) and (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            raise ValueError(
                "num_layers_in_first_pipeline_stage and num_layers_in_last_pipeline_stage cannot be"
                "set at the same time with account_for_embedding_in_pipeline_split"
                "and account_for_loss_in_pipeline_split"
            )

        # PP layout
        if self.pipeline_model_parallel_layout is not None:
            # If pipeline layout is set, we will check the conflicts
            # with other pipeline layout arguments.
            any_conflict = (
                self.num_layers_in_first_pipeline_stage is not None
                or self.num_layers_in_last_pipeline_stage is not None
                or self.account_for_embedding_in_pipeline_split
                or self.account_for_loss_in_pipeline_split
            )
            if any_conflict:
                raise ValueError(
                    "pipeline_model_parallel_layout cannot be set"
                    " with other pipeline layout arguments."
                    f" {self.num_layers_in_first_pipeline_stage=},"
                    f" {self.num_layers_in_last_pipeline_stage=},"
                    f" {self.account_for_embedding_in_pipeline_split=},"
                    f" {self.account_for_loss_in_pipeline_split=}."
                )

            # Transfer pipeline_model_parallel_layout from str or list to
            # PipelineParallelLayerLayout
            if isinstance(self.pipeline_model_parallel_layout, str):
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout.from_str(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )
            elif isinstance(self.pipeline_model_parallel_layout, list):
                # Since list is not hashable, the initialization will not be cached.
                self.pipeline_model_parallel_layout = PipelineParallelLayerLayout(
                    layout=self.pipeline_model_parallel_layout,
                    pipeline_model_parallel_size=self.pipeline_model_parallel_size,
                )

            # Check whether the input VPP size conflicts with the PP layout
            detected_vpp_size = (
                self.pipeline_model_parallel_layout.virtual_pipeline_model_parallel_size
            )
            if self.virtual_pipeline_model_parallel_size is not None:
                assert self.virtual_pipeline_model_parallel_size == detected_vpp_size, (
                    f"virtual_pipeline_model_parallel_size conflicts with"
                    f" pipeline_model_parallel_layout,"
                    f" ({self.virtual_pipeline_model_parallel_size=}, "
                    f" {detected_vpp_size=})"
                )
            elif detected_vpp_size > 1:
                self.virtual_pipeline_model_parallel_size = detected_vpp_size

            # Check whether the layout is valid.
            self.mtp_standalone = self.pipeline_model_parallel_layout.validate_layer_layout(
                num_layers=self.num_layers, mtp_num_layers=self.mtp_num_layers
            )

        # Uneven PP
        elif (
            self.num_layers_in_first_pipeline_stage is not None
            or self.num_layers_in_last_pipeline_stage is not None
        ):
            pipeline_parallel_size = self.pipeline_model_parallel_size
            num_layers = self.num_layers

            if self.num_layers_in_first_pipeline_stage is not None:
                if self.num_layers_in_first_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_first_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_first_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at first stage: "
                            f"{self.num_layers_in_first_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_first_pipeline_stage
                pipeline_parallel_size -= 1

            if self.num_layers_in_last_pipeline_stage is not None:
                if self.num_layers_in_last_pipeline_stage <= 0:
                    raise ValueError("num_layers_in_last_pipeline_stage must be larger than 0")

                if self.virtual_pipeline_model_parallel_size is not None:
                    if (
                        self.num_layers_in_last_pipeline_stage
                        % self.virtual_pipeline_model_parallel_size
                        != 0
                    ):
                        raise ValueError(
                            f"number of layers at last stage: "
                            f"{self.num_layers_in_last_pipeline_stage}"
                            f"must be divisible by virtual pipeline"
                            f"parallel degree {self.virtual_pipeline_model_parallel_size}"
                        )
                num_layers -= self.num_layers_in_last_pipeline_stage
                pipeline_parallel_size -= 1

            # Ensure you either have middle pp stages and layers or none of them.
            if bool(num_layers) != bool(pipeline_parallel_size):
                raise ValueError(
                    f"Mismatch: {num_layers} middle layers remaining but {pipeline_parallel_size} "
                    f"middle PP stages available."
                )

            # Here pipeline_parallel_size is the number of middle PP stages. If there are middle
            # PP stages, check number of layers at middle stage is divisible by middle PP size.
            if pipeline_parallel_size and not num_layers % pipeline_parallel_size == 0:
                raise ValueError(
                    f"number of layers at middle stage: {num_layers} must be divisible by"
                    f"the middle pipeline model parallel size {pipeline_parallel_size}"
                )

            # If there are middle PP stages, check number of layers
            # on each middle PP rank is divisible by VPP size.
            if pipeline_parallel_size and self.virtual_pipeline_model_parallel_size is not None:
                num_layers_per_middle_pipeline_rank = num_layers // pipeline_parallel_size
                if (
                    not num_layers_per_middle_pipeline_rank
                    % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each middle pipeline rank:"
                        f"{num_layers_per_middle_pipeline_rank} must be divisible by virtual"
                        f"pipeline parallel degree {self.virtual_pipeline_model_parallel_size}"
                    )

        elif (
            self.account_for_embedding_in_pipeline_split or self.account_for_loss_in_pipeline_split
        ):
            if self.virtual_pipeline_model_parallel_size is None:
                num_layers = self.num_layers

                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"number of middle layers: {num_layers} must be divisible by "
                        f"middle pipeline_model_parallel_size {self.pipeline_model_parallel_size}"
                    )
            else:
                num_layers = self.num_layers
                if self.account_for_embedding_in_pipeline_split:
                    num_layers += 1

                if self.account_for_loss_in_pipeline_split:
                    num_layers += 1

                if not num_layers % self.pipeline_model_parallel_size == 0:
                    raise ValueError(
                        f"num_layers: {num_layers} after enable"
                        f"account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split must be divisible"
                        f"by pipeline_model_parallel_size "
                        f"{self.pipeline_model_parallel_size}"
                    )

                num_layers_per_pipeline_rank = num_layers // self.pipeline_model_parallel_size
                if (
                    not num_layers_per_pipeline_rank % self.virtual_pipeline_model_parallel_size
                    == 0
                ):
                    raise ValueError(
                        f"number of layers on each pipeline rank: {num_layers_per_pipeline_rank}"
                        f"(after enable account_for_embedding_in_pipeline_split or "
                        f"account_for_loss_in_pipeline_split) must be divisible by"
                        f"virtual_pipeline_model_parallel_size"
                        f"{self.virtual_pipeline_model_parallel_size}"
                    )

        if self.apply_query_key_layer_scaling:
            self.attention_softmax_in_fp32 = True

        if self.bias_activation_fusion:
            if self.activation_func not in [F.gelu, F.silu, quick_gelu]:
                raise ValueError(
                    "When bias_activation_fusion is True, activation function should be either "
                    "gelu, swiglu, or quick_geglu"
                )
            if (
                self.activation_func == F.gelu
                and not self.gated_linear_unit
                and not self.add_bias_linear
            ):
                raise ValueError(
                    "When bias_activation_fusion is True, gated_linear_unit is False "
                    "and activation function is gelu, add_bias_linear must also be True."
                )
            if self.activation_func == quick_gelu and not self.gated_linear_unit:
                raise ValueError(
                    "When bias_activation_fusion is True and activation function is quick_gelu, "
                    "gated_linear_unit must be True."
                )
            if self.glu_linear_offset != 0.0 and self.activation_func != quick_gelu:
                raise ValueError(
                    "When bias_activation_fusion is True and glu_linear_offset is non-zero, "
                    "activation function must be quick_gelu."
                )

            if self.use_te_activation_func:
                raise ValueError(
                    "bias_activation_fusion and use_te_activation_func cannot be both true. "
                    "If you use bias in MLP FC1, we recommend setting bias_activation_fusion "
                    "to True and use_te_activation_func to False."
                )

        if self.fused_residual_rmsnorm:
            if self.normalization != "RMSNorm":
                raise ValueError(
                    "fused_residual_rmsnorm is only supported when normalization is RMSNorm."
                )

        if self.use_te_activation_func:
            if self.activation_func not in (F.gelu, F.silu, F.relu):
                raise ValueError(
                    "TransformerEngine only support gelu, geglu, silu, swiglu, relu, reglu. "
                    "If you don't want to use TransformerEngine activation function, set "
                    "use_te_activation_func to False"
                )

        if self.activation_func_fp8_input_store:
            if self.activation_func != F.silu or not self.gated_linear_unit:
                raise ValueError("Storing activation input in FP8 is supported only for SwiGLU.")

        if self.apply_rope_fusion:
            if self.multi_latent_attention:
                warnings.warn(
                    "apply_rope_fusion for multi-latent attention only supports training. "
                    "It is experimental and may change in future versions."
                )
            else:
                if self.rotary_interleaved:
                    if not is_te_min_version("2.3.0"):
                        raise ValueError(
                            "rotary_interleaved does not work with apply_rope_fusion for "
                            "TE < 2.3.0. Please install TE >= 2.3.0"
                        )

                from megatron.core.models.common.embeddings.rope_utils import (
                    fused_apply_rotary_pos_emb,
                    fused_apply_rotary_pos_emb_thd,
                )

                if fused_apply_rotary_pos_emb is None and fused_apply_rotary_pos_emb_thd is None:
                    raise ValueError(
                        "apply_rope_fusion is not available. Please install TE >= 1.4."
                    )

        if self.fused_single_qkv_rope:
            if self.attention_output_gate:
                raise ValueError("fused_single_qkv_rope does not support gated attention for now.")

        if self.multi_latent_attention and self.rotary_interleaved:
            raise ValueError("rotary_interleaved does not work with multi_latent_attention.")

        # MuP (Maximal Update Parameterization) configuration
        if self.use_mup:
            # Default base_hidden_size to hidden_size (base model case, width_mult=1.0)
            if self.mup_base_hidden_size is None:
                self.mup_base_hidden_size = self.hidden_size
            assert self.mup_base_hidden_size > 0, "--mup-base-hidden-size must be positive."
            # Compute width multiplier
            self.mup_width_mult = self.hidden_size / self.mup_base_hidden_size

            # MuP attention scaling: 1/d_head instead of 1/sqrt(d_head).
            if self.softmax_scale is None:
                base_head_scale = (
                    1.0 if self.mup_base_head_dim is None else self.mup_base_head_dim**0.5
                )
                self.softmax_scale = base_head_scale / (self.kv_channels**self.mup_attn_scale_power)

            # MuP output scaling: scale logits by 1/width_mult to keep outputs O(1).
            # Only auto-set if user hasn't explicitly configured it.
            if self.mup_output_mult == 1.0 and self.mup_width_mult != 1.0:
                self.mup_output_mult = 1.0 / self.mup_width_mult

            overridden_init_methods = []
            if self.init_method is not None:
                overridden_init_methods.append("init_method")
            if self.output_layer_init_method is not None:
                overridden_init_methods.append("output_layer_init_method")
            if overridden_init_methods:
                overridden_init_methods_text = " and ".join(overridden_init_methods)
                verb = "is" if len(overridden_init_methods) == 1 else "are"
                warnings.warn(
                    "use_mup is enabled, but custom "
                    + overridden_init_methods_text
                    + f" {verb} set. This may break MuP initialization assumptions.",
                    UserWarning,
                )

        # attention temperature (recall surgery): a factor on the softmax scale of every softmax-attention layer
        if self.attention_logit_scale != 1.0:
            if self.attention_logit_scale <= 0:
                raise ValueError("attention_logit_scale must be positive")
            base = self.softmax_scale if self.softmax_scale is not None else 1.0 / math.sqrt(self.kv_channels)
            self.softmax_scale = base * self.attention_logit_scale

        # Set the embedding init method.
        # NOTE: This block must run AFTER the MuP block above but BEFORE the init_method
        # block below. When MuP is enabled and init_method is None (the common case),
        # embedding_init_method is set here using the unscaled init_method_std, while
        # init_method (set below) gets MuP width-scaling. This ordering ensures embeddings
        # use the base (unscaled) initialization as required by MuP.
        if self.embedding_init_method_std is None:
            # By default, use the same init std as you use for every other non-output layer.
            self.embedding_init_method_std = self.init_method_std

        if self.embedding_init_method is None:
            if self.init_method is None or (self.embedding_init_method_std != self.init_method_std):
                # In this case, we set both the init method and the embedding init method to
                #  whatever std value requested (or defaulted) for the embedding_init_layer
                self.embedding_init_method = init_method_normal(self.embedding_init_method_std)
            else:
                # Replicate the current behavior where if you are not changing the std of the
                #  embedding init differently and the init method is set, we fallback to the
                #  init method for this layer. Since we are here after an OR we know that
                #  init_method is not None
                self.embedding_init_method = self.init_method

        if self.init_method is None:
            if self.use_mup:
                # MuP: scale std by 1/sqrt(width_mult).
                self.init_method = init_method_normal(
                    self.init_method_std / math.sqrt(self.mup_width_mult)
                )
            else:
                self.init_method = init_method_normal(self.init_method_std)

        if self.output_layer_init_method is None:
            if self.use_mup:
                # MuP: depth and width scaling for output layers.
                self.output_layer_init_method = mup_scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    self.mup_width_mult,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )
            else:
                self.output_layer_init_method = scaled_init_method_normal(
                    self.init_method_std,
                    self.num_layers,
                    multiplier=2.0 if not self.is_hybrid_model else 1.0,
                )

        if self.num_moe_experts is not None and self.add_bias_linear:
            assert (
                self.expert_tensor_parallel_size == 1
            ), "Bias in Moe is only supported when ETP==1"

        if self.moe_router_enable_expert_bias and self.moe_router_score_function not in (
            "sigmoid",
            "sqrtsoftplus",
        ):
            raise ValueError(
                "Expert bias for aux-loss-free routing only supports 'sigmoid' and 'sqrtsoftplus' "
                "score functions. Please set --moe-router-score-function to 'sigmoid' or "
                "'sqrtsoftplus', or unset --moe-router-enable-expert-bias."
            )

        if self.num_moe_experts and self.fp8:
            # TE version below 1.7.0 will raise Error when handle zeros tokens for expert
            if not is_te_min_version("1.7.0.dev0"):
                raise ValueError(
                    "Only transformer-engine>=1.7.0 supports MoE FP8 training, "
                    f"but your version is {get_te_version()}."
                )

            if self.moe_grouped_gemm and not is_te_min_version("1.11.0"):
                raise ValueError(
                    "Only transformer-engine>=1.11.0 supports FP8 grouped gemm, "
                    f"but your version is {get_te_version()}."
                )

        if self.moe_router_padding_for_fp8:
            # enable moe_router_padding_for_quantization
            warnings.warn(
                "--moe-router-padding-for-fp8 is going to be deprecated. "
                "Use --moe-router-padding-for-quantization instead."
            )
            self.moe_router_padding_for_quantization = True

        if self.moe_router_padding_for_quantization:
            if self.fp8 is None and self.fp4 is None:
                raise ValueError(
                    "fp8/fp4 must be specified when moe_router_padding_for_quantization is True."
                )

            if self.moe_token_dispatcher_type in ["allgather", "alltoall_seq"]:
                raise ValueError(
                    "allgather and alltoall_seq dispatcher does not support "
                    "moe_router_padding_for_quantization."
                )

        if (
            self.moe_router_topk == 1
            and self.moe_router_score_function == "softmax"
            and not self.moe_router_pre_softmax
            and self.moe_router_load_balancing_type != "sinkhorn"
        ):
            # Requires applying softmax before selecting the top-k when k is 1,
            # since softmax on a [num_tokens, 1] would yield a zero gradient.
            raise ValueError("Please use --moe-router-pre-softmax when topk is 1.")

        if self.moe_router_group_topk:
            if self.moe_router_topk_limited_devices:
                raise ValueError(
                    "moe_router_topk_limited_devices is deprecated and replaced by "
                    "moe_router_group_topk and moe_router_num_groups."
                )
            if not self.moe_router_num_groups:
                raise ValueError(
                    "When using group limited routing, moe_router_num_groups must be specified."
                )
            else:
                assert self.num_moe_experts % self.moe_router_num_groups == 0, (
                    f"num_moe_experts ({self.num_moe_experts}) should be divisible by "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
                assert self.moe_router_group_topk <= self.moe_router_num_groups, (
                    f"moe_router_group_topk ({self.moe_router_group_topk}) should be smaller than "
                    f"moe_router_num_groups ({self.moe_router_num_groups})."
                )
        elif self.moe_router_topk_limited_devices:
            warnings.warn(
                "moe_router_topk_limited_devices is deprecated. Use moe_router_group_topk and "
                "moe_router_num_groups instead."
            )
            self.moe_router_group_topk = self.moe_router_topk_limited_devices
            self.moe_router_num_groups = self.expert_model_parallel_size

        if self.enable_cuda_graph or self.external_cuda_graph:
            assert (
                self.cuda_graph_impl == "none"
            ), "Do not use enable_cuda_graph or external_cuda_graph with cuda_graph_impl."
            assert (
                not self.enable_cuda_graph or not self.external_cuda_graph
            ), "enable_cuda_graph and external_cuda_graph cannot be enabled at the same time."

            if self.enable_cuda_graph:
                warnings.warn('enable_cuda_graph is deprecated, use cuda_graph_impl=local instead.')
                self.cuda_graph_impl = "local"
            if self.external_cuda_graph:
                warnings.warn(
                    'external_cuda_graph is deprecated, '
                    'use cuda_graph_impl=transformer_engine instead.'
                )
                self.cuda_graph_impl = "transformer_engine"

        if self.cuda_graph_scope is not None:
            assert self.cuda_graph_modules in (
                "full",
                None,
                [],
            ), "cuda_graph_scope and cuda_graph_modules cannot be set together."
            warnings.warn(
                "cuda_graph_scope is deprecated, use cuda_graph_modules instead.",
                DeprecationWarning,
                stacklevel=2,
            )

            # CudaGraphScope is preserved as a standalone class (not an alias of CudaGraphModule)
            # so pre-refactor checkpoint values deserialize with the correct member identity.
            # Convert to string names here so normalize_cuda_graph_modules handles them uniformly.
            def _scope_to_str(s):
                return s.name if isinstance(s, CudaGraphScope) else s

            scope = self.cuda_graph_scope
            if isinstance(scope, list):
                self.cuda_graph_modules = [_scope_to_str(s) for s in scope]
            else:
                self.cuda_graph_modules = _scope_to_str(scope)
            self.cuda_graph_scope = None

        normalized_scopes, deprecated_scopes, used_full_scope = normalize_cuda_graph_modules(
            self.cuda_graph_modules
        )
        validate_deprecated_cuda_graph_modules_migration_inputs(
            deprecated_scopes, self.cuda_graph_impl, self.inference_cuda_graph_scope
        )
        if used_full_scope:
            warnings.warn(
                "full scope is deprecated. "
                "Use empty cuda_graph_modules to capture the whole layer."
            )
        for scope, attr, value in deprecated_scopes:
            migration = get_deprecated_cuda_graph_modules_migration(
                scope, attr, value, self.cuda_graph_impl
            )
            if migration is None:
                warnings.warn(
                    f"cuda_graph_modules '{scope}' is deprecated and has no effect when "
                    "cuda_graph_impl='none'. Use cuda_graph_impl='local' with "
                    "inference_cuda_graph_scope='block' to enable inference CUDA graphs.",
                    DeprecationWarning,
                    stacklevel=2,
                )
                continue
            migration_attr, migration_value = migration
            warnings.warn(
                f"cuda_graph_modules '{scope}' is deprecated. "
                f"Use {migration_attr}={migration_value!r} instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            setattr(self, migration_attr, migration_value)
        self.cuda_graph_modules = normalized_scopes
        assert all(
            isinstance(scope, CudaGraphModule) for scope in self.cuda_graph_modules
        ), f"cuda_graph_modules must be a list of CudaGraphModule, got {self.cuda_graph_modules}."

        assert self.cuda_graph_impl in [
            "none",
            "transformer_engine",
            "local",
            "full_iteration",
        ], f"Invalid cuda graph implementation: {self.cuda_graph_impl}"

        self.inference_cuda_graph_scope = normalize_inference_cuda_graph_scope(
            self.inference_cuda_graph_scope, self.cuda_graph_impl
        )

        assert self.inference_cuda_graph_scope in ALLOWED_INFERENCE_SCOPES[self.cuda_graph_impl], (
            "Invalid inference CUDA graph scope "
            f"{self.inference_cuda_graph_scope.name!r} for cuda_graph_impl="
            f"{self.cuda_graph_impl!r}."
        )
        assert not (
            self.cuda_graph_impl == "full_iteration" and self.cuda_graph_modules
        ), 'cuda_graph_modules must be empty when cuda_graph_impl="full_iteration".'

        if self.cuda_graph_impl != "none":

            if self.cpu_offloading and self.cuda_graph_impl != "full_iteration":
                raise ValueError("CUDA graphs not supported with CPU offloading.")

            # Check cuda graph scopes for per-layer implementations.
            if self.cuda_graph_impl in ("local", "transformer_engine"):
                if self.cuda_graph_impl == "local":
                    # local impl doesn't currently distinguish between moe_preprocess or moe_router
                    # so just set both if either is specified.
                    if (
                        CudaGraphModule.moe_router in self.cuda_graph_modules
                        or CudaGraphModule.moe_preprocess in self.cuda_graph_modules
                    ):
                        if CudaGraphModule.moe_router not in self.cuda_graph_modules:
                            self.cuda_graph_modules.append(CudaGraphModule.moe_router)
                        if CudaGraphModule.moe_preprocess not in self.cuda_graph_modules:
                            self.cuda_graph_modules.append(CudaGraphModule.moe_preprocess)

                assert (
                    CudaGraphModule.moe not in self.cuda_graph_modules
                    or CudaGraphModule.moe_router not in self.cuda_graph_modules
                ), 'cuda_graph_modules must not contain both moe and moe_router.'
                if CudaGraphModule.moe_preprocess in self.cuda_graph_modules:
                    assert (
                        CudaGraphModule.moe_router in self.cuda_graph_modules
                    ), 'moe_preprocess cuda graph is only supported with moe_router cuda graph.'
                if self.num_moe_experts is None or self.num_moe_experts <= 1:
                    assert (
                        CudaGraphModule.moe not in self.cuda_graph_modules
                        and CudaGraphModule.moe_router not in self.cuda_graph_modules
                    ), 'moe cuda graph is only supported for MoE.'
                else:
                    if self.moe_layer_freq == 1 or (
                        isinstance(self.moe_layer_freq, list) and 0 not in self.moe_layer_freq
                    ):
                        assert CudaGraphModule.mlp not in self.cuda_graph_modules, (
                            'mlp cuda graph is only supported for dense layers, '
                            'but not found in the model.'
                        )
                    if (
                        self.moe_expert_capacity_factor is None
                        or not self.moe_pad_expert_input_to_capacity
                    ):
                        assert (
                            CudaGraphModule.moe not in self.cuda_graph_modules
                        ), 'moe cuda graph is only supported with drop-padding MoE.'
                        if self.moe_token_dispatcher_type == 'alltoall' and (
                            self.moe_expert_capacity_factor is not None
                            or self.moe_router_padding_for_fp8
                        ):
                            assert CudaGraphModule.moe_preprocess not in self.cuda_graph_modules, (
                                'moe_preprocess cuda graph is not supported when there are '
                                'DtoH copies and synchronizations in the preprocess step.'
                            )

            if self.recompute_granularity:
                if self.recompute_granularity != "selective":
                    assert (
                        self.cuda_graph_impl == "full_iteration"
                    ), "full recompute is only supported with full iteration CUDA graph."
                else:
                    # The recompute module should be inside or outside of the graph scope.
                    # Recompute module coverring graph scope is not allowed.
                    if (
                        self.cuda_graph_impl == "transformer_engine"
                        and "moe" in self.recompute_modules
                    ):
                        assert (
                            CudaGraphModule.moe_router not in self.cuda_graph_modules
                        ), "moe recompute is not supported with moe_router CUDA graph with: "
                        "--cuda-graph-impl transformer_engine."

                    # Graphed recompute module doesn't accept random number.
                    # full_cudagraph means either full_iteration impl or an empty per-layer scope
                    # (which captures the whole layer).
                    if self.cuda_graph_impl == "full_iteration" or not self.cuda_graph_modules:
                        full_cudagraph = True
                    else:
                        full_cudagraph = False
                    if self.attention_dropout != 0.0:
                        assert (
                            not full_cudagraph
                            and CudaGraphModule.attn not in self.cuda_graph_modules
                        ) or "core_attn" not in self.recompute_modules, (
                            "attention dropout is not supported with graphed attention "
                            "recomputation."
                        )
                    if self.hidden_dropout != 0.0:
                        assert (
                            (
                                not full_cudagraph
                                and CudaGraphModule.mlp not in self.cuda_graph_modules
                            )
                            or "mlp" not in self.recompute_modules
                        ) and (
                            (
                                not full_cudagraph
                                and CudaGraphModule.moe not in self.cuda_graph_modules
                            )
                            or "moe" not in self.recompute_modules
                        ), "hidden dropout is not supported with graphed MLP/MoE recomputation."
                    if self.moe_input_jitter_eps is not None:
                        assert (
                            not full_cudagraph
                            and CudaGraphModule.moe not in self.cuda_graph_modules
                        ) or "moe" not in self.recompute_modules, (
                            "moe_input_jitter_eps is not supported with graphed moe recomputation."
                        )

                    if (
                        self.gtp_weight_remat_size > 1
                        and self.cuda_graph_impl == "local"
                        and (self.fp8 is not None or self.fp4 is not None)
                        and self.moe_shared_expert_intermediate_size is not None
                        and not self.moe_shared_expert_overlap
                        and (
                            full_cudagraph
                            or CudaGraphModule.moe in self.cuda_graph_modules
                            or CudaGraphModule.moe_router in self.cuda_graph_modules
                        )
                    ):
                        assert "shared_experts" not in self.recompute_modules, (
                            "GTP + local CUDA graphs that capture shared_experts "
                            "(moe_router/moe scope) cannot recompute it under fp8/fp4: "
                            "te_checkpoint requires .backward(), but the local fwd-graph "
                            "warmup uses .grad(). Drop 'shared_experts' from "
                            "--recompute-modules (GTP-shard + offload instead), or use "
                            "--cuda-graph-impl full_iteration."
                        )

            if self.fine_grained_activation_offloading:
                offload_modules = set(self.offload_modules or [])
                if self.cuda_graph_impl == "local":
                    local_supported_offload_modules = {"expert_fc1", "moe_act", "fused_group_mlp"}
                    unsupported_offload_modules = offload_modules - local_supported_offload_modules
                    assert not unsupported_offload_modules, (
                        "fine-grained activation offloading with cuda_graph_impl='local' "
                        "only supports offload_modules 'expert_fc1', 'moe_act', and "
                        "'fused_group_mlp'. "
                        f"Unsupported offload_modules: {sorted(unsupported_offload_modules)}."
                    )
                    assert self.cuda_graph_modules, (
                        "fine-grained activation offloading with cuda_graph_impl='local' "
                        "is not supported with whole-layer CUDA graph capture."
                    )
                local_partial_moe_offload = (
                    self.cuda_graph_impl == "local"
                    and bool(offload_modules)
                    and offload_modules <= {"expert_fc1", "moe_act", "fused_group_mlp"}
                    and CudaGraphModule.moe not in self.cuda_graph_modules
                )
                assert (
                    self.cuda_graph_impl in ("transformer_engine", "full_iteration")
                    or local_partial_moe_offload
                ), (
                    "fine-grained activation offloading is only supported with "
                    "transformer_engine CUDA graph implementation or local CUDA graph "
                    "implementation with partial MoE offload. Local partial CUDA graphs "
                    "are supported only for expert_fc1, moe_act, or fused_group_mlp "
                    "offload when the full MoE module is not captured."
                )
                assert (
                    CudaGraphModule.moe not in self.cuda_graph_modules
                ), "Token-drop MoE is temporarily not supported with activation offloading."
                assert self.cuda_graph_warmup_steps > 0, (
                    "cuda_graph_warmup_steps must be greater than 0 when enabling "
                    "fine-grained activation offloading."
                )
                if self.cuda_graph_impl == "full_iteration":
                    assert (
                        self.fine_grained_offloading_max_inflight_offloads is not None
                        and self.fine_grained_offloading_max_inflight_offloads >= 0
                    ), (
                        "fine_grained_offloading_max_inflight_offloads must be a non-negative "
                        "integer when using fine-grained activation offloading with "
                        "full-iteration CUDA graphs"
                    )

        if self.moe_token_dispatcher_type in ["allgather"]:
            if self.variable_seq_lengths is True:
                raise ValueError(
                    f"Token dispatcher type: {self.moe_token_dispatcher_type} does not support "
                    f"variable sequence length, please use alltoall dispatcher instead."
                )

        if self.moe_permute_fusion:
            from megatron.core.transformer.moe.moe_utils import (
                fused_permute,
                fused_permute_with_probs,
                fused_sort_chunks_by_index,
                fused_sort_chunks_by_index_with_probs,
                fused_unpermute,
            )

            if (
                fused_permute is None
                or fused_permute_with_probs is None
                or fused_sort_chunks_by_index is None
                or fused_sort_chunks_by_index_with_probs is None
                or fused_unpermute is None
            ):
                raise ValueError("fused permutation is not available. Please install TE >= 2.1.0.")

        if self.overlap_moe_expert_parallel_comm:
            # TODO: remove this after we fix the hang issue with torch version < 2.6.0
            assert is_torch_min_version(
                "2.6.0"
            ), "A2A Overlap encounters hang issue with torch version < 2.6.0"
            if self.pipeline_model_parallel_size > 1:
                assert self.virtual_pipeline_model_parallel_size is not None, (
                    "If enabling EP A2A overlap, virtual_pipeline_model_parallel_size "
                    "must be specified when pipeline_model_parallel_size > 1"
                )
            # Expert model parallelism requirements
            assert (
                self.expert_model_parallel_size > 1
            ), 'overlap_moe_expert_parallel_comm is only supported with expert model parallelism'
            assert self.moe_token_dispatcher_type in [
                'alltoall',
                'flex',
            ], 'overlap_moe_expert_parallel_comm is supported with alltoall/flex token dispatcher'

            assert (
                self.recompute_granularity != 'full'
            ), 'disable full recomputation when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.recompute_method is None
            ), 'disable recomputation method when enabling overlap_moe_expert_parallel_comm'
            assert (
                self.recompute_num_layers is None
            ), 'recompute_num_layers must be None when enabling overlap_moe_expert_parallel_comm'
            assert (
                "moe" not in self.recompute_modules
            ), 'disable moe in recompute_modules when enabling overlap_moe_expert_parallel_comm'

            # Check if bf16 or fp16 is used
            assert (
                self.bf16 or self.fp16
            ), 'overlap_moe_expert_parallel_comm is only supported with bf16 or fp16 model'

            assert (
                not self.moe_shared_expert_overlap
            ), 'disable moe_shared_expert_overlap when enabling overlap_moe_expert_parallel_comm'
            assert self.mtp_num_layers in (
                None,
                0,
                1,
            ), 'MTP supports at most one layer when enabling overlap_moe_expert_parallel_comm.'

            # NCCL EP (ncclep flex backend) mirrors hybridep's comm/compute overlap, but a few
            # configs are not yet safe under the 1F1B split and are gated here.
            if (
                self.moe_token_dispatcher_type == 'flex'
                and self.moe_flex_dispatcher_backend == 'ncclep'
            ):
                if not self.moe_ncclep_static_shape:
                    warnings.warn(
                        'overlap_moe_expert_parallel_comm with ncclep and '
                        'moe_ncclep_static_shape=False: get_permuted_hidden_states_by_experts '
                        'does a device-to-host sync that serializes the 1F1B overlap (correct, '
                        'but loses the overlap benefit). Set moe_ncclep_static_shape=True for '
                        'the overlapped path (needs the fused op on sm100+).'
                    )
                assert not (
                    self.fine_grained_activation_offloading
                    and 'expert_fc1' in (self.offload_modules or [])
                ), (
                    "overlap_moe_expert_parallel_comm with ncclep does not support offloading "
                    "'expert_fc1': it forces expert FC1 to save the raw bf16 input, which the "
                    'overlap path eagerly frees.'
                )

            if self.cuda_graph_impl != "none":
                if self.cuda_graph_impl == "transformer_engine":
                    assert (
                        CudaGraphModule.moe not in self.cuda_graph_modules
                        and CudaGraphModule.mlp not in self.cuda_graph_modules
                    ), (
                        'CUDA graph scope on moe and mlp is not '
                        'supported with overlap_moe_expert_parallel_comm'
                    )

        # Check delay_wgrad_compute compatibility
        if self.delay_wgrad_compute:
            assert (
                self.overlap_moe_expert_parallel_comm
            ), 'overlap_moe_expert_parallel_comm must be enabled when enabling delay_wgrad_compute'
            if self.cuda_graph_impl == "transformer_engine":
                assert is_te_min_version("2.10.0"), (
                    'TE version >= 2.10.0 is required for delay_wgrad_compute with '
                    'partial cuda graph'
                )

        if self.overlap_dispatch_backward_with_experts_wgrad:
            assert not self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be disabled when enabling '
                'overlap_dispatch_backward_with_experts_wgrad.'
            )
            assert is_te_min_version(
                "2.3.0"
            ), 'TE version >= 2.3.0 is required for overlap_dispatch_backward_with_experts_wgrad'
            assert not self.delay_wgrad_compute, (
                'delay_wgrad_compute and overlap_dispatch_backward_with_experts_wgrad '
                'are mutually exclusive; use only one'
            )

        if self.ep_overlap_early_attn_memory_release:
            assert self.overlap_moe_expert_parallel_comm, (
                'overlap_moe_expert_parallel_comm must be enabled when enabling '
                'ep_overlap_early_attn_memory_release'
            )

        if self.context_parallel_size > 1 and self.cp_comm_type is not None:
            if isinstance(self.cp_comm_type, list):
                assert len(self.cp_comm_type) == self.num_layers, (
                    f"Length of cp_comm_type ({len(self.cp_comm_type)}) should equal to "
                    f"the total number of transformer layers ({self.num_layers})!"
                )
            else:
                assert isinstance(
                    self.cp_comm_type, str
                ), "Unsupported communication type for context parallelism!"

        assert (
            self.pipeline_model_parallel_size > 0
        ), f"Pipeline model parallel size must be larger than 0 \
            when enable --standalone-embedding-stage and --standalone-loss-stage"

        if (
            self.num_moe_experts is not None
            and self.num_moe_experts >= 32
            and not self.moe_router_dtype
        ):
            warnings.warn(
                "Using a large number of experts (e.g. >=32) without fp32 routing. "
                "Consider enabling moe_router_dtype for better numerical stability."
            )
        if self.symmetric_ar_type is not None:
            if not HAVE_PACKAGING:
                raise ImportError(
                    "packaging is not installed. Please install it with `pip install packaging`."
                )
            assert is_torch_min_version("2.7.0a0"), "Must have at least torch version 2.7 or higher"
            assert is_te_min_version("2.3.0") or get_te_version() == PkgVersion(
                "2.3.0.dev0+39c0e70"
            ), "Must have at least TE version 2.3 or higher to use symmetric memory all reduce"

        if self.no_rope_freq:
            assert not self.flash_decode, "flash_decode cannot be used with no_rope."
            if isinstance(self.no_rope_freq, int):
                assert self.num_layers % self.no_rope_freq == 0, (
                    f"no_rope_freq={self.no_rope_freq} should be "
                    f"divisible by num_layers={self.num_layers}."
                )
                # Convert integer pattern to list pattern
                # e.g. no_rope=4 with num_layers=8 becomes [0,0,0,1,0,0,0,1]
                pattern = [0] * (self.no_rope_freq - 1) + [1]
                self.no_rope_freq = pattern * (self.num_layers // self.no_rope_freq)
            else:
                assert len(self.no_rope_freq) == self.num_layers, (
                    f"Length of no_rope list ({len(self.no_rope_freq)}) must match "
                    f"the number of layers ({self.num_layers})"
                )

        if self.transformer_impl == "inference_optimized":
            assert self.normalization == "RMSNorm"
            assert not self.layernorm_zero_centered_gamma
            assert not self.add_bias_linear
            assert not self.add_qkv_bias
            assert not self.use_kitchen

        if self.experimental_attention_variant == "dsa":
            assert not self.apply_rope_fusion, "RoPE fusion is not supported for DSAttention"
            if self.context_parallel_size > 1:
                cp_comm_types = (
                    self.cp_comm_type
                    if isinstance(self.cp_comm_type, list)
                    else [self.cp_comm_type]
                )
                assert all(
                    cp_comm_type is not None
                    and cp_comm_type.replace("_", "").lower() == "allgather"
                    for cp_comm_type in cp_comm_types
                ), (
                    "DSAttention context parallelism currently supports "
                    "cp_comm_type=allgather only."
                )

        if self.inference_fuse_tp_communication:
            assert self.transformer_impl == "inference_optimized", (
                "inference_fuse_tp_communication is only supported "
                "for inference_optimized transformer implementation."
            )
            assert (
                self.num_moe_experts is None
            ), "--inference-fuse-tp-communication is not supported for MoE models."

        if self.inference_disable_triton_nvls_kernels:
            assert self.transformer_impl == "inference_optimized", (
                "inference_disable_triton_nvls_kernels is only supported "
                "for inference_optimized transformer implementation."
            )

        if self.flash_attention_version is not None:
            assert self.flash_attention_version in (2, 3, 4), (
                "flash_attention_version must be one of 2, 3, or 4, got "
                f"{self.flash_attention_version}"
            )

        if self.batch_invariant_mode:
            assert (
                self.attention_backend == AttnBackend.flash
            ), "Batch invariant mode only supports FlashAttention (--attention-backend flash)"
            # The training (TransformerEngine) and inference attention paths must run
            # the same FlashAttention kernel, so the version cannot be left to each
            # path's autodetection. FlashAttention-2 is excluded because it does not
            # expose the fixed num_splits schedule the batch-invariant kernels require.
            assert self.flash_attention_version in (3, 4), (
                "Batch invariant mode requires --flash-attention-version 3 or 4 so the "
                "training and inference attention paths run the same batch-invariant "
                f"FlashAttention kernel (got {self.flash_attention_version})."
            )
            # Context parallelism routes through TE's FA2 fwd/bwd kernels directly, which
            # cannot be pinned to another version; dropout is not batch-invariant.
            assert (
                self.context_parallel_size == 1
            ), "Batch invariant mode does not support context parallelism"
            assert (
                self.attention_dropout == 0.0
            ), "Batch invariant mode does not support attention dropout"


@dataclass
class MLATransformerConfig(TransformerConfig):
    """Configuration object for megatron-core Multi-Latent Attention (MLA) transformers.

    The initialization function has an argument for each parameter, including those in
    ModelParallelConfig. Included YaRN RoPE parameters that is fused in MLA.
    """

    multi_latent_attention: bool = True
    """Whether to use Multi-Latent Attention."""

    q_lora_rank: int = 512
    """Rank of Query tensor's low rank representation."""

    kv_lora_rank: int = 512
    """Rank of Key and Value tensors' low rank representation."""

    qk_head_dim: int = 128
    """Dimension of the head in the QK projection. q_head_dim = qk_head_dim + qk_pos_emb_head_dim"""

    qk_pos_emb_head_dim: int = 64
    """Dimension of the position embedding in the QK projection."""

    v_head_dim: int = 128
    """Dimension of the head in the V projection."""

    normalization: str = "RMSNorm"
    """Default normalization layer for MLA models is RMSNorm."""

    rope_type: str = "yarn"
    """Type of RoPE to use. Default to yarn, options are rope and yarn."""

    rotary_base: float = 10000
    """Rotary base for the rotary embeddings, used by rope and yarn."""

    rotary_percent: float = 1.0
    """Rotary percent for the rotary embeddings, used by rope."""

    rotary_scaling_factor: float = 40
    """Rotary scaling factor for the rotary embeddings, used by yarn."""

    original_max_position_embeddings: int = 4096
    """Original maximum position embeddings for the original model, used by yarn."""

    beta_fast: float = 32
    """Beta fast for YaRN RoPE, used by yarn."""

    beta_slow: float = 1
    """Beta slow for YaRN RoPE, used by yarn."""

    mscale: float = 1.0
    """Mscale for YaRN RoPE in Multi-Latent Attention, used by yarn."""

    mscale_all_dim: float = 0.0
    """Mscale all dimensions for YaRN RoPE in Multi-Latent Attention, used by yarn."""

    cache_mla_latents: bool = False
    """Cache the low dimensional tensors for MLA rather than full KV cache.
       This is only for the dynamic inference backend and requires that 
       Flash MLA is installed."""

    mla_down_proj_fusion: bool = False
    """Enable fused q/kv down-projection and fused input layernorm when backend supports.
       Otherwise fall back to the unfused MLA.
    """

    mla_num_query_groups: Optional[int] = None
    """Grouped-query MLA: the number of key/value heads the KV latent is up-projected to
    (each shared by num_attention_heads / mla_num_query_groups query heads). None = one per
    query head (standard MLA). Separate from num_query_groups, which configures the
    standard-attention layers of a hybrid. qk_pos_emb_head_dim = 0 makes MLA NoPE (no
    decoupled RoPE key)."""

    def __post_init__(self):
        super().__post_init__()
        if self.multi_latent_attention and self.apply_rope_fusion and self.rope_type != "yarn":
            raise ValueError("apply_rope_fusion for MLA only works with YARN RoPE.")

        if self.mla_num_query_groups is not None:
            if self.num_attention_heads % self.mla_num_query_groups:
                raise ValueError(
                    f"num_attention_heads ({self.num_attention_heads}) must be a multiple of "
                    f"mla_num_query_groups ({self.mla_num_query_groups})"
                )
            if self.qk_clip:
                raise NotImplementedError("qk_clip is not implemented for grouped-query MLA")
        if self.qk_pos_emb_head_dim == 0 and self.apply_rope_fusion:
            raise ValueError("NoPE MLA (qk_pos_emb_head_dim=0) has no RoPE to fuse")
        extensions = {
            "attention_output_gate": self.attention_output_gate,
            "exclusive_self_attention": self.exclusive_self_attention,
            "mla_num_query_groups": self.mla_num_query_groups is not None,
            "qk_pos_emb_head_dim=0": self.qk_pos_emb_head_dim == 0,
        }
        if self.cache_mla_latents and any(extensions.values()):
            raise NotImplementedError(
                "cache_mla_latents (the absorbed MLA decode path) does not support "
                + ", ".join(k for k, v in extensions.items() if v)
            )

        if self.cache_mla_latents:
            assert (
                self.apply_rope_fusion is False
            ), "Rope Fusion is not compatible with caching latents"
