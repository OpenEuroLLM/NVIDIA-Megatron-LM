# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""OELLM --log-loss-groups NAME=REGEX ...: the training loss per group of blend datasets.

Every training sample of a BlendedDataset comes from one of its datasets (``dataset_id`` in the
sample dict; a packing-plan sequence reports the dataset of its first segment). A group is the set
of blend datasets whose path matches its regex (first matching group wins; unmatched datasets are
only in the plain ``lm loss``). Per micro-batch, loss_func adds ``lm loss [NAME]`` = [masked loss
sum, unmasked tokens] of the group's samples to its report, which training.py reduces like ``lm
loss`` (token-weighted over the global batch). A group with no tokens in an iteration logs NaN.

Per-token attribution (a packing plan with "token_dataset_ids", packing_plan.py): when the micro-batch
carries ``token_dataset_id`` (the dataset of every label position) and context parallelism is off, each
loss token counts for its own dataset's group -- a chat sequence whose gap is filled with text reports
the chat tokens as chat and the filler as text. Otherwise the sample's dataset_id decides.

Plumbing: the reading rank pushes each micro-batch's dataset ids when it reads it (_read_microbatch
/ get_batch, also the packed-doc-attention prefetch), forward_step pops them in the same order and
binds them to loss_func. Groups are reported in training mode only (validation has its own per-set
losses), always with the same keys; a micro-batch without dataset_id (a single-dataset training set)
counts in no group. Needs tensor-parallel size 1 for the groups to reach the logging rank (only TP
rank 0 reads the data).
"""

import math
import re
from collections import defaultdict, deque
from typing import Dict, List, Optional

import torch

_names: List[str] = []
_patterns: List = []
_ds_group: Optional[torch.Tensor] = None  # blend dataset index -> group (-1: none), on CPU
_fifo: Dict = defaultdict(lambda: deque(maxlen=4096))
_configured = False


def configure(specs: Optional[List[str]]) -> None:
    global _names, _patterns, _configured
    _names, _patterns, _configured = [], [], True
    for spec in specs or []:
        name, sep, regex = spec.partition("=")
        assert sep and name and regex, f"--log-loss-groups entry {spec!r}: expected NAME=REGEX"
        _names.append(name)
        _patterns.append(re.compile(regex))


def enabled() -> bool:
    if not _configured:  # every rank configures from the args, whether or not it builds datasets
        try:
            from megatron.training.global_vars import get_args

            configure(getattr(get_args(), "log_loss_groups", None))
        except Exception:  # args not initialized (unit tests): stay off until configure()
            return False
    return bool(_names)


def names() -> List[str]:
    return list(_names)


def bind_datasets(train_ds) -> Optional[List[int]]:
    """Map the training blend's datasets to groups (call after the datasets are built)."""
    global _ds_group
    if not enabled() or train_ds is None:
        return None
    ds = train_ds
    while hasattr(ds, "dataset") and not hasattr(ds, "datasets"):  # PackingPlanDataset wraps the blend
        ds = ds.dataset
    members = list(getattr(ds, "datasets", None) or [ds])
    groups = []
    for m in members:
        path = getattr(m, "dataset_path", None) or ""
        g = next((i for i, p in enumerate(_patterns) if p.search(path)), -1)
        groups.append(g)
    _ds_group = torch.tensor(groups, dtype=torch.long)
    return groups


def push(vp_stage, batch) -> None:
    """At read time (tp rank 0): remember this micro-batch's dataset ids (or None)."""
    if not enabled():
        return
    did = batch.get("dataset_id") if isinstance(batch, dict) else None
    tid = batch.get("token_dataset_id") if isinstance(batch, dict) else None
    if tid is not None and _context_parallel_size() == 1:
        did = tid  # per label position (the CP split would cut the losses, not this copy)
    # BlendedDataset's dataset_index is int16: index with int64
    _fifo[vp_stage].append(None if did is None else torch.as_tensor(did).detach().view(-1).cpu().long())


def _context_parallel_size() -> int:
    try:
        from megatron.training.global_vars import get_args

        return int(getattr(get_args(), "context_parallel_size", 1) or 1)
    except Exception:  # args not initialized (unit tests)
        return 1


def pop(vp_stage):
    """In forward_step after get_batch: the group ids of the micro-batch's samples, or None."""
    if not enabled():
        return None
    q = _fifo[vp_stage]
    if not q:
        return None
    did = q.popleft()
    if did is None or _ds_group is None:
        return None
    return _ds_group[did.clamp(min=0, max=len(_ds_group) - 1)]


def report(losses: torch.Tensor, loss_mask: torch.Tensor, sample_groups) -> Dict[str, torch.Tensor]:
    """{'lm loss [NAME]': [loss sum, unmasked tokens]} of this micro-batch per group; ``losses``
    and ``loss_mask`` are flat over the micro-batch's samples (equal lengths). ``sample_groups`` has
    one entry per sample, or one per token (per-token dataset ids, same length as ``losses``)."""
    if sample_groups is None or not enabled():
        return {}
    n = sample_groups.numel()
    if n == losses.numel():  # per token
        per_sample_loss, per_sample_tok = losses * loss_mask, (loss_mask != 0).float()
    else:
        per_sample_loss = (losses * loss_mask).view(n, -1).sum(dim=1)
        per_sample_tok = (loss_mask != 0).view(n, -1).sum(dim=1).float()
    g = sample_groups.to(losses.device)
    out = {}
    for i, name in enumerate(_names):
        sel = (g == i).float()
        out[f"lm loss [{name}]"] = torch.stack(
            [(per_sample_loss * sel).sum(), (per_sample_tok * sel).sum()]
        ).detach()
    return out


def floored_token_count(loss_mask: torch.Tensor, num_tokens: torch.Tensor, fraction: float) -> torch.Tensor:
    """OELLM --loss-token-floor F: the divisor of a micro-batch's summed loss, max(loss tokens,
    ceil(F x label positions of the micro-batch)). The report keeps the true token count; only the
    gradient normalization changes. F = 0: unchanged (per-micro-batch mean over loss tokens). F = 1:
    every loss token weighs 1 / label positions, i.e. a token mean with a constant denominator
    (equivalent to --calculate-per-token-loss up to a constant factor, but the MoE aux / z / MTP
    loss scaling stays the per-micro-batch one). In between, a sparsely masked sample (a short answer
    after a long prompt) is up-weighted per token by at most 1 / F relative to a full sample."""
    if not fraction:
        return num_tokens
    floor = int(math.ceil(fraction * loss_mask.numel()))
    return torch.clamp(num_tokens, min=floor)
