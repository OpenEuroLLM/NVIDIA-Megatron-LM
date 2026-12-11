# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

import contextlib
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from math import ceil
from typing import Dict, Optional, Tuple

import numpy
import torch

from megatron.core import packed_doc_static
from megatron.core.datasets.blended_megatron_dataset_config import BlendedMegatronDatasetConfig
from megatron.core.datasets.index_bundle import in_bundle, load_cached_index
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.megatron_dataset import MegatronDataset
from megatron.core.datasets.object_storage_utils import ObjectStorageConfig, is_object_storage_path
from megatron.core.datasets.utils import (
    Split,
    atomic_numpy_save,
    atomic_write_text,
    cache_entry_lock,
)
from megatron.core.safe_globals import safe_numpy_load
from megatron.core.tokenizers import MegatronTokenizerBase
from megatron.core.utils import log_single_rank

logger = logging.getLogger(__name__)


@dataclass
class GPTDatasetConfig(BlendedMegatronDatasetConfig):
    """Configuration object for Megatron Core GPT datasets"""

    reset_position_ids: Optional[bool] = None
    """Option to reset the position IDs in the dataset at an interval"""

    reset_attention_mask: Optional[bool] = None
    """Option to reset the attention mask from the dataset"""

    eod_mask_loss: Optional[bool] = None
    """Option to enable the EOD mask loss"""

    create_attention_mask: bool = True
    """Option to enable the attention masks generation. Can be disabled if attention kernel
       generates masks by itself.
    """

    drop_last_partial_validation_sequence: bool = True
    """Option to drop the last partial validation sequence"""

    add_extra_token_to_sequence: bool = True
    """Option to draw sequences with one extra token to ensure the sample input tokens and sample
       output tokens are both of the desired sequence length
    """

    object_storage_cache_path: Optional[str] = None
    """Path for caching indices for s3 or msc dataloading."""

    data_parallel_size: int = 1
    """Option to enable data parallelism"""

    sequence_parallel_size: int = 0
    """Option to indicate the sequence parallelism size when using TP
    Set to 0 if sequence parallel is not enabled regardless of TP size.
    """

    hybrid_context_parallel: bool = False
    """Option to enable hybrid context parallelism. When setting this to True, 
    each sample should be divisible by the data parallel size * context parallel size * 2.
    If sequence parallel is enabled, it should be divisible by the 
    data parallel size * context parallel size * sequence parallel size * 2.
    """

    sequences_per_dataset: Optional[Dict[str, int]] = None
    """If provided, the sequence and document counts for each dataset. 
       Check --per-dataset-sequences-path
    """

    token_dtype_code: Optional[int] = field(init=False, default=None)
    """The dtype code for the token ids. 4 for int32, 8 for uint16."""

    context_parallel_size: Optional[int] = None
    """The size of the context parallel group. Needed for padding in packed sequences."""

    inter_document_masking: bool = False
    """When True, return cu_seqlens marking document boundaries within each sample so
    that attention is restricted to individual documents."""

    add_bos: bool = False
    """Prepend the tokenizer's BOS token to every document at load time (the tokenized data
    carries only an EOD at each document end): each document reads as [BOS] + tokens, its
    length +1 in the sample index, so samples and document boundaries (cu_seqlens) include it.
    Part of the dataset's cache key only when set (existing caches stay valid)."""

    document_segment_length: Optional[int] = None
    """With inter_document_masking: also put a document boundary (and a position reset) at every
    multiple of this many tokens, so a k x N-token sample is exactly k contiguous N-token samples
    packed into one micro-batch (context length N)."""

    loss_mask_sidecar: bool = False
    """OELLM: multiply the loss mask by per-token loss weights read from ``<prefix>.lossmask`` (+
    ``.lossmask.json``) wherever a dataset has that sidecar (loss_mask_sidecar.py): masked chat
    documents (assistant-only loss) blended with plain documents. Datasets without a sidecar are
    unchanged; not part of the cache key."""

    def __post_init__(self) -> None:
        """Do asserts and set fields post init"""
        super().__post_init__()

        assert self.tokenizer is not None

        assert self.reset_position_ids is not None
        assert self.reset_attention_mask is not None
        assert self.eod_mask_loss is not None

        self.token_dtype_code = (
            None
            if self.tokenizer.vocab_size is None
            else (4 if self.tokenizer.vocab_size > numpy.iinfo(numpy.uint16).max + 1 else 8)
        )
        if self.sequences_per_dataset is not None:
            assert (
                self.token_dtype_code is not None
            ), "Tokenizer vocab size is not set, deactivate --per-dataset-sequences-path or \
            fix the tokenizer."


class GPTDataset(MegatronDataset):
    """The base GPT dataset

    Args:
        indexed_dataset (IndexedDataset): The IndexedDataset around which to build the GPTDataset

        dataset_path (Optional[str]): The real path on disk to the dataset, for bookkeeping

        indexed_indices (numpy.ndarray): The set of the documents indices to expose

        num_samples (Optional[int]): The number of samples to draw from the indexed dataset. When
            None, build as many samples as correspond to one epoch.

        index_split (Split): The indexed_indices Split

        config (GPTDatasetConfig): The config
    """

    def __init__(
        self,
        indexed_dataset: IndexedDataset,
        dataset_path: Optional[str],
        indexed_indices: numpy.ndarray,
        num_samples: Optional[int],
        index_split: Split,
        config: GPTDatasetConfig,
    ) -> None:
        super().__init__(
            indexed_dataset, dataset_path, indexed_indices, num_samples, index_split, config
        )
        self._bos = None
        if getattr(self.config, "add_bos", False):
            self._bos = self.config.tokenizer.bos
            assert self._bos is not None, "add_bos needs a tokenizer with a BOS token"
            # in the cache key only when set: indices built with and without BOS never mix,
            # and every cache built before this option keeps its key
            self.unique_identifiers["add_bos"] = True
            self.unique_description = json.dumps(
                self.unique_identifiers, indent=4, default=lambda obj: obj.unique_identifiers
            )
            self.unique_description_hash = hashlib.md5(
                self.unique_description.encode("utf-8"), usedforsecurity=False
            ).hexdigest()
        self._loss_weights = None
        if getattr(self.config, "loss_mask_sidecar", False) and dataset_path:
            self._loss_weights = _open_loss_weights(dataset_path, self.dataset, self._bos)
        self.masks_and_position_ids_are_cacheable = not any(
            [
                self.config.reset_position_ids,
                self.config.reset_attention_mask,
                self.config.eod_mask_loss,
            ]
        )
        self.masks_and_position_ids_are_cached = False
        self.cached_attention_mask = None
        self.cached_loss_mask = None
        self.cached_position_ids = None

        (self.document_index, self.sample_index, self.shuffle_index) = (
            self._build_document_sample_shuffle_indices()
        )
        # The split's document ids (numpy.arange over every document of the split) are only read
        # while the indices above are built: release them (as --dataloader-fast-cache-load never
        # builds them). Across a blend's datasets they are 4 bytes per document per rank -- 42 GB
        # per rank with the 904 datasets of the flag mix, which ran the nodes out of host memory.
        if not self.config.defer_npy_index_mmap:  # (__len__ recomputes from them in that mode)
            self.indices = None

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: IndexedDataset) -> int:
        """Abstract method implementation

        For GPT, the underlying IndexedDataset should be split by sequence, as opposed to, say,
        BERT, which should be split by document

        Args:
            low_level_dataset (IndexedDataset): The underlying IndexedDataset

        Returns:
            int: The number of unique elements in the underlying IndexedDataset
        """
        return low_level_dataset.sequence_lengths.shape[0]

    @staticmethod
    def build_low_level_dataset(dataset_path: str, config: GPTDatasetConfig) -> IndexedDataset:
        """Abstract method implementation

        Args:
            dataset_path (str): The real path prefix to the IndexedDataset .bin and .idx files

            config (GPTDatasetConfig): The config

        Returns:
            IndexedDataset: The underlying IndexedDataset
        """
        if is_object_storage_path(dataset_path):
            assert config.object_storage_cache_path is not None
            return IndexedDataset(
                dataset_path,
                multimodal=False,
                mmap=config.mmap_bin_files,
                object_storage_config=ObjectStorageConfig(
                    path_to_idx_cache=config.object_storage_cache_path
                ),
            )
        sequences_per_dataset = None
        if config.sequences_per_dataset:
            sequences_per_dataset = config.sequences_per_dataset[dataset_path]
        return IndexedDataset(
            dataset_path,
            multimodal=False,
            mmap=config.mmap_bin_files,
            fast_cache_load=config.fast_cache_load,
            sequences_per_dataset=sequences_per_dataset,
            dtype_code=config.token_dtype_code,
        )

    def __len__(self) -> int:
        """Abstract method implementation

        Returns:
            int: The length of the dataset
        """
        if self.config.defer_npy_index_mmap:
            # NOTE(asolergi-nv): We need the number of samples of every GPTDataset to build/hit the BlendedDataset cache # pylint: disable=C0301
            # NOTE(asolergi-nv): Uses logic from megatron/core/datasets/helpers.cpp::build_sample_idx to compute the number of samples # pylint: disable=C0301
            num_tokens_per_epoch = self._get_num_tokens_per_epoch()
            num_epochs = self._get_num_epochs(num_tokens_per_epoch)

            drop_last_partial_sequence = True
            if self.index_split == Split.valid:
                drop_last_partial_sequence = self.config.drop_last_partial_validation_sequence

            if drop_last_partial_sequence:
                return (
                    num_epochs * num_tokens_per_epoch - self.config.add_extra_token_to_sequence
                ) // self.config.sequence_length
            else:
                return ceil(
                    float(
                        num_epochs * num_tokens_per_epoch - self.config.add_extra_token_to_sequence
                    )
                    / self.config.sequence_length
                )
        return self.sample_index.shape[0] - 1

    def __getitem__(self, idx: Optional[int]) -> Dict[str, torch.Tensor]:
        """Abstract method implementation

        Args:
            idx (Optional[int]): The index into the dataset

        Returns:
            Dict[str, torch.Tensor]: The sample information wrapped in a dictionary
        """
        if idx is None:
            # Batch padding sequence so the index does not matter
            text, _, document_lengths = self._query_document_sample_shuffle_indices(0)
        else:
            text, _, document_lengths = self._query_document_sample_shuffle_indices(idx)
        weights = None
        if self._loss_weights is not None and idx is not None:
            weights = self._sample_weights(idx)
        return self._sample_from_text(
            text, document_lengths, padding=idx is None, token_weights=weights
        )

    def _sample_from_text(
        self,
        text: numpy.ndarray,
        document_lengths: list,
        padding: bool = False,
        token_weights: Optional[numpy.ndarray] = None,
    ) -> Dict[str, torch.Tensor]:
        """The sample dict of ``sequence_length + add_extra_token_to_sequence`` tokens whose document
        parts have ``document_lengths`` (summing to len(text)); ``padding``: a batch padding sample
        (loss masked). Also used by packing_plan.PackingPlanDataset for precomputed sequences.
        ``token_weights`` (OELLM, len(text)): the loss weight of predicting each token of ``text``
        (loss_mask_sidecar.py); the label at position i is text[i + 1], so it takes weight i + 1."""
        document_lengths = list(document_lengths)
        text = torch.from_numpy(numpy.asarray(text)).long()
        if self.config.add_extra_token_to_sequence:
            tokens = text[:-1].contiguous()
            labels = text[1:].contiguous()
        else:
            tokens = text
            labels = torch.roll(text, shifts=-1, dims=0)
            labels[-1] = self._pad_token_id

        if (
            not self.masks_and_position_ids_are_cacheable
            or not self.masks_and_position_ids_are_cached
        ):
            attention_mask, loss_mask, position_ids = _get_ltor_masks_and_position_ids(
                tokens,
                self.config.tokenizer.eod,
                self.config.reset_position_ids,
                self.config.reset_attention_mask,
                self.config.eod_mask_loss,
                self.config.create_attention_mask,
            )
            if self.masks_and_position_ids_are_cacheable:
                self.cached_attention_mask = attention_mask
                self.cached_loss_mask = loss_mask
                self.cached_position_ids = position_ids
                self.masks_and_position_ids_are_cached = True
        else:
            attention_mask = self.cached_attention_mask
            loss_mask = self.cached_loss_mask.clone()
            position_ids = self.cached_position_ids

        # For padded sequences, mask the loss
        loss_mask[labels == self._pad_token_id] = 0.0

        # For padded sequences, ensure the embedding layer can map the token ID
        tokens[tokens == self._pad_token_id] = 0
        labels[labels == self._pad_token_id] = 0

        if token_weights is not None:
            w = torch.from_numpy(numpy.asarray(token_weights, dtype=numpy.float32))
            assert w.numel() == text.numel(), f"{w.numel()} token weights for {text.numel()} tokens"
            if self.config.add_extra_token_to_sequence:
                w = w[1:]
            else:
                w = torch.roll(w, shifts=-1, dims=0)
                w[-1] = 0.0
            loss_mask = loss_mask * w

        # Batch padding sequence so we mask the loss
        if padding:
            loss_mask = torch.zeros_like(loss_mask)

        if self.config.inter_document_masking:
            # document_lengths come from _query_document_sample_shuffle_indices
            # which fetches sequence_length + add_extra_token_to_sequence tokens
            # total. The extra token is appended to the last document part (used
            # to produce the shifted labels), so subtract it before computing
            # cu_seqlens which should index into the sequence_length-sized tokens
            # tensor.
            if self.config.add_extra_token_to_sequence:
                document_lengths[-1] -= 1
                if document_lengths[-1] == 0:
                    document_lengths.pop()
            # If the sample was padded (e.g., the last validation sample),
            # fold the padding into the last document so cu_seqlens[-1]
            # equals sequence_length.
            shortfall = self.config.sequence_length - sum(document_lengths)
            if shortfall > 0:
                if document_lengths:
                    document_lengths[-1] += shortfall
                else:
                    document_lengths.append(shortfall)
            seg = self.config.document_segment_length
            if seg:
                # cut at every multiple of seg as well: k contiguous seg-token samples in one
                bounds = set(numpy.cumsum([0] + document_lengths).tolist())
                bounds.update(range(0, self.config.sequence_length + 1, seg))
                bounds = sorted(b for b in bounds if b <= self.config.sequence_length)
                document_lengths = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
            cu_seqlens = torch.tensor(numpy.cumsum([0] + document_lengths), dtype=torch.int32)

            max_seqlen = (cu_seqlens[1:] - cu_seqlens[:-1]).max()

            # Reset position IDs per document.
            position_ids = position_ids.clone()
            for i in range(1, cu_seqlens.numel()):
                start = cu_seqlens[i - 1].item()
                end = cu_seqlens[i].item()
                position_ids[start:end] = torch.arange(end - start, dtype=torch.long)

            # Pad cu_seqlens to a fixed length so that default_collate can
            # stack samples with different numbers of documents. Trailing
            # entries are filled with sequence_length; the merge helper
            # strips them later -- except in static mode
            # (PACKED_DOC_STATIC_SEGMENTS), where the merge keeps them so that
            # the merged length is the same for every microbatch.
            n_pad = packed_doc_static.padded_length(self.config.sequence_length)
            assert cu_seqlens.numel() <= n_pad, (
                f"cu_seqlens for this sample has {cu_seqlens.numel()} entries but "
                f"PACKED_DOC_STATIC_SEGMENTS={packed_doc_static.STATIC_SEGMENTS} allows "
                f"{n_pad}: raise the bound or set document_segment_length"
            )
            padded_cu_seqlens = torch.full(
                (n_pad,), self.config.sequence_length, dtype=torch.int32
            )
            padded_cu_seqlens[: cu_seqlens.numel()] = cu_seqlens

            result = {
                "tokens": tokens,
                "labels": labels,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
                "cu_seqlens": padded_cu_seqlens,
                "max_seqlen": max_seqlen,
            }
        elif self.config.create_attention_mask:
            result = {
                "tokens": tokens,
                "labels": labels,
                "attention_mask": attention_mask,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
            }
        else:
            result = {
                "tokens": tokens,
                "labels": labels,
                "loss_mask": loss_mask,
                "position_ids": position_ids,
            }

        return result

    def _get_document(self, doc: int, offset: int = 0, length: Optional[int] = None):
        """Tokens ``[offset, offset + length)`` of document ``doc`` -- with add_bos, of the virtual
        document [BOS] + tokens (offsets shift by one, offset 0 is the BOS)."""
        if self._bos is None:
            return self.dataset.get(doc, offset=offset, length=length)
        if offset > 0:
            return self.dataset.get(doc, offset=offset - 1, length=length)
        if length is not None and length <= 1:
            dtype = self.dataset.get(doc, offset=0, length=1).dtype
            return numpy.array([self._bos], dtype=dtype)[: max(length, 0)]
        inner = self.dataset.get(doc, offset=0, length=None if length is None else length - 1)
        return numpy.concatenate([numpy.array([self._bos], dtype=inner.dtype), inner])

    def _sample_parts(self, idx: int) -> Tuple[list, list]:
        """(document ids, [(document, offset, length or None = to its end)]) of sample ``idx``."""
        if self.shuffle_index is None:
            # NOTE(asolergi-nv): Lazy memmap the indexes
            self.shuffle_index = safe_numpy_load(
                self.path_to_shuffle_index, allow_pickle=True, mmap_mode='r'
            )
            self.sample_index = safe_numpy_load(
                self.path_to_sample_index, allow_pickle=True, mmap_mode='r'
            )
            self.document_index = safe_numpy_load(
                self.path_to_document_index, allow_pickle=True, mmap_mode='r'
            )

        # Do the shuffle mapping
        idx = self.shuffle_index[idx]

        # Get the beginning and end documents and offsets
        doc_index_beg, doc_index_beg_offset = self.sample_index[idx]
        doc_index_end, doc_index_end_offset = self.sample_index[idx + 1]

        document_ids = []
        parts = []
        if doc_index_beg == doc_index_end:
            # Sample spans a single document
            document_ids.append(self.document_index[doc_index_beg])
            parts.append((
                self.document_index[doc_index_beg],
                int(doc_index_beg_offset),
                int(
                    doc_index_end_offset
                    - doc_index_beg_offset
                    + self.config.add_extra_token_to_sequence
                ),
            ))
        else:
            # Sample spans multiple documents
            for i in range(doc_index_beg, doc_index_end + 1):
                document_ids.append(self.document_index[i])
                offset = 0 if i > doc_index_beg else doc_index_beg_offset
                length = (
                    None
                    if i < doc_index_end
                    else int(doc_index_end_offset + self.config.add_extra_token_to_sequence)
                )
                parts.append((self.document_index[i], int(offset), length))
        return document_ids, parts

    def _get_document_weights(self, doc: int, offset: int = 0, length: Optional[int] = None):
        """OELLM: loss weights of ``_get_document(doc, offset, length)`` (the BOS added by add_bos
        weighs 0)."""
        lw = self._loss_weights
        n = int(self.dataset.sequence_lengths[doc])
        if self._bos is None:
            return lw.get(doc, offset, length, doc_length=n)
        if offset > 0:
            return lw.get(doc, offset - 1, length, doc_length=n)
        if length is not None and length <= 1:
            return numpy.zeros(max(length, 0), dtype=numpy.float32)
        inner = lw.get(doc, 0, None if length is None else length - 1, doc_length=n)
        return numpy.concatenate([numpy.zeros(1, dtype=numpy.float32), inner])

    def _sample_weights(self, idx: int) -> numpy.ndarray:
        """OELLM: per-token loss weights of sample ``idx`` (aligned with its text, padding 0). A
        document part that starts inside its document (cut at the previous sample's end) weighs 0
        when the sidecar says drop_continued: a chat turn is never trained without its prompt."""
        _, parts = self._sample_parts(idx)
        out = []
        for doc, offset, length in parts:
            w = self._get_document_weights(doc, offset=offset, length=length)
            if offset > 0 and self._loss_weights.drop_continued:
                w = numpy.zeros_like(w)
            out.append(w)
        n = self.config.sequence_length + self.config.add_extra_token_to_sequence
        total = sum(len(w) for w in out)
        if total < n:
            out.append(numpy.zeros(n - total, dtype=numpy.float32))
        return numpy.concatenate(out).astype(numpy.float32, copy=False)

    def _query_document_sample_shuffle_indices(
        self, idx: int
    ) -> Tuple[numpy.ndarray, numpy.ndarray, list]:
        """Get the text (token ids) and document ids for a given index

        Args:
            idx (int): The index into the dataset

        Returns:
            Tuple[numpy.ndarray, numpy.ndarray, list]: The text ids, document ids,
                and per-document token counts (before any padding).
        """
        document_ids, parts = self._sample_parts(idx)
        sample_parts = [
            self._get_document(doc, offset=offset, length=length) for doc, offset, length in parts
        ]
        assert len(document_ids) == len(
            sample_parts
        ), f"len(document_ids) ({len(document_ids)}) != len(sample_parts) ({len(sample_parts)})"

        length = sum(map(len, sample_parts))

        document_lengths = [len(p) for p in sample_parts]

        # Pad the sample if necessary
        if length < (self.config.sequence_length + self.config.add_extra_token_to_sequence):
            sample_parts.append(
                [self._pad_token_id]
                * (self.config.sequence_length + self.config.add_extra_token_to_sequence - length)
            )

        return (
            numpy.concatenate(sample_parts, dtype=numpy.int64),
            numpy.array(document_ids, dtype=numpy.int64),
            document_lengths,
        )

    def _build_document_sample_shuffle_indices(
        self,
    ) -> Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Build the document index, the sample index, and the shuffle index

        The document index:
            -- 1-D
            -- An ordered array of document ids

        The sample index:
            -- 2-D
            -- The document indices and offsets which mark the start of every sample

        The shuffle index:
            -- 1-D
            -- A random permutation of index range of the sample index

        Returns:
            Tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]: The document index, the sample
            index, and the shuffle index
        """
        if self.config.defer_npy_index_mmap:
            # NOTE(asolergi-nv): Direct path to lazy memmap the indexes
            base = f"{self.unique_description_hash}-{type(self).__name__}-{self.index_split.name}"
            get_path_to = lambda affix: os.path.join(self.config.path_to_cache, f"{base}-{affix}")
            self.path_to_document_index = get_path_to("document_index.npy")
            self.path_to_sample_index = get_path_to("sample_index.npy")
            self.path_to_shuffle_index = get_path_to("shuffle_index.npy")
            return None, None, None

        path_to_cache = self.config.path_to_cache
        if path_to_cache is None and not self.config.mock:
            path_to_cache = os.path.join(
                self.dataset.path_prefix, "cache", f"{type(self).__name__}_indices"
            )

        if path_to_cache:
            base = f"{self.unique_description_hash}-{type(self).__name__}-{self.index_split.name}"
            get_path_to = lambda affix: os.path.join(path_to_cache, f"{base}-{affix}")
            path_to_description = get_path_to("description.txt")
            path_to_document_index = get_path_to("document_index.npy")
            path_to_sample_index = get_path_to("sample_index.npy")
            path_to_shuffle_index = get_path_to("shuffle_index.npy")
            cache_hit = (
                True
                if self.config.fast_cache_load
                or in_bundle(
                    self.config.index_bundle,
                    [path_to_document_index, path_to_sample_index, path_to_shuffle_index],
                )
                else all(
                    map(
                        os.path.isfile,
                        [
                            path_to_description,
                            path_to_document_index,
                            path_to_sample_index,
                            path_to_shuffle_index,
                        ],
                    )
                )
            )
        else:
            cache_hit = False

        build = not path_to_cache or (
            not cache_hit
            and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0)
        )
        with contextlib.ExitStack() as stack:
            if build and path_to_cache and not self.config.fast_cache_load:
                # another job may be building the same entry: wait for it, then re-check
                stack.enter_context(cache_entry_lock(path_to_cache, base))
                build = not all(
                    map(
                        os.path.isfile,
                        [
                            path_to_description,
                            path_to_document_index,
                            path_to_sample_index,
                            path_to_shuffle_index,
                        ],
                    )
                )
            if build:
                log_single_rank(
                    logger,
                    logging.INFO,
                    f"Build and save the {type(self).__name__} {self.index_split.name} indices",
                )
                t_beg = time.time()

                sequence_length = self.config.sequence_length
                num_tokens_per_epoch = self._get_num_tokens_per_epoch()
                num_epochs = self._get_num_epochs(num_tokens_per_epoch)

                if num_epochs == 1:
                    separate_final_epoch = False
                else:
                    # Get the number of samples for the last epoch
                    num_samples_sans_final_epoch = (
                        (num_epochs - 1) * num_tokens_per_epoch
                        - self.config.add_extra_token_to_sequence
                    ) // sequence_length
                    num_samples_from_final_epoch = self.num_samples - num_samples_sans_final_epoch
                    num_samples_per_epoch = (
                        num_tokens_per_epoch - self.config.add_extra_token_to_sequence
                    ) // sequence_length

                    # num_samples_from_final_epoch should be non-negative
                    assert num_samples_from_final_epoch >= 0

                    # num_samples_from_final_epoch should not exceed max value
                    assert num_samples_from_final_epoch <= num_samples_per_epoch + 1

                    # Separate the final epoch if it falls below the threshold
                    threshold = 0.80
                    separate_final_epoch = num_samples_from_final_epoch < int(
                        threshold * num_samples_per_epoch
                    )

                    log_single_rank(
                        logger,
                        logging.DEBUG,
                        f"> num_samples_from_final_epoch: {num_samples_from_final_epoch}",
                    )
                    log_single_rank(logger, logging.DEBUG, f"> threshold: {threshold}")
                    log_single_rank(
                        logger, logging.DEBUG, f"> num_samples_per_epoch: {num_samples_per_epoch}"
                    )

                log_single_rank(
                    logger, logging.DEBUG, f"> separate_final_epoch: {separate_final_epoch}"
                )

                numpy_random_state = numpy.random.RandomState(self.config.random_seed)

                # Build the document index
                document_index = _build_document_index(
                    self.indices, num_epochs, numpy_random_state, separate_final_epoch
                )

                # Build the sample index
                from megatron.core.datasets import helpers

                if self.index_split == Split.valid:
                    drop_last_partial_sequence = self.config.drop_last_partial_validation_sequence
                else:
                    drop_last_partial_sequence = True

                assert document_index.dtype == numpy.int32
                assert self.dataset.sequence_lengths.dtype == numpy.int32
                if self._bos is not None:
                    # every document one token longer: its BOS
                    sequence_lengths_for_cpp = (self.dataset.sequence_lengths + 1).astype(numpy.int32)
                elif len(document_index) * 2 > len(self.dataset.sequence_lengths):
                    # If "access density" of sequence_lengths is high, force load the mmap-ed array
                    # into memory by making a copy.
                    #
                    # System performance benefits come from two aspects:
                    #   1. We sequentially pre-load the whole file, most of which we expect to read
                    #   2. The GIL is held when entering the c++ program, improving the speed of which
                    #      improves parallelism
                    sequence_lengths_for_cpp = self.dataset.sequence_lengths.copy()
                else:
                    sequence_lengths_for_cpp = self.dataset.sequence_lengths
                sample_index = helpers.build_sample_idx(
                    sequence_lengths_for_cpp,
                    document_index,
                    sequence_length,
                    num_epochs,
                    num_tokens_per_epoch,
                    drop_last_partial_sequence,
                    self.config.add_extra_token_to_sequence,
                )

                # Build the shuffle index
                if separate_final_epoch:
                    shuffle_index = _build_shuffle_index(
                        num_samples_sans_final_epoch, sample_index.shape[0] - 1, numpy_random_state
                    )
                else:
                    shuffle_index = _build_shuffle_index(
                        sample_index.shape[0] - 1, sample_index.shape[0] - 1, numpy_random_state
                    )

                if path_to_cache:
                    os.makedirs(path_to_cache, exist_ok=True)
                    # atomic, the description last (see datasets/utils.py: shared caches)
                    atomic_numpy_save(path_to_document_index, document_index)
                    atomic_numpy_save(path_to_sample_index, sample_index)
                    atomic_numpy_save(path_to_shuffle_index, shuffle_index)
                    atomic_write_text(path_to_description, self.unique_description)
                else:
                    log_single_rank(
                        logger,
                        logging.WARNING,
                        f"Unable to save {type(self).__name__} indexes because path_to_cache is None",
                    )

                t_end = time.time()
                log_single_rank(logger, logging.DEBUG, f"\t> time elapsed: {t_end - t_beg:4f} seconds")

                log_single_rank(
                    logger, logging.INFO, f"> total number of samples: {sample_index.shape[0] - 1}"
                )
                log_single_rank(logger, logging.INFO, f"> total number of epochs: {num_epochs}")

                return document_index, sample_index, shuffle_index

        log_single_rank(
            logger, logging.INFO, f"Load the {type(self).__name__} {self.index_split.name} indices"
        )

        log_single_rank(
            logger,
            logging.INFO,
            f"\tLoad the document index from {os.path.basename(path_to_document_index)}",
        )
        t_beg = time.time()
        document_index = load_cached_index(path_to_document_index, self.config.index_bundle)
        t_end = time.time()
        log_single_rank(logger, logging.DEBUG, f"\t> time elapsed: {t_end - t_beg:4f} seconds")

        log_single_rank(
            logger,
            logging.INFO,
            f"\tLoad the sample index from {os.path.basename(path_to_sample_index)}",
        )
        t_beg = time.time()
        sample_index = load_cached_index(path_to_sample_index, self.config.index_bundle)
        t_end = time.time()
        log_single_rank(logger, logging.DEBUG, f"\t> time elapsed: {t_end - t_beg:4f} seconds")

        log_single_rank(
            logger,
            logging.INFO,
            f"\tLoad the shuffle index from {os.path.basename(path_to_shuffle_index)}",
        )
        t_beg = time.time()
        shuffle_index = load_cached_index(path_to_shuffle_index, self.config.index_bundle)
        t_end = time.time()
        log_single_rank(logger, logging.DEBUG, f"\t> time elapsed: {t_end - t_beg:4f} seconds")

        log_single_rank(
            logger, logging.INFO, f"> total number of samples: {sample_index.shape[0] - 1}"
        )

        return document_index, sample_index, shuffle_index

    def _get_num_tokens_per_epoch(self) -> int:
        """Calculate the number of tokens in a single epoch

        Returns:
            int: The number of tokens in a single epoch
        """
        bos = len(self.indices) if self._bos is not None else 0  # one BOS per document
        return int(numpy.sum(self.dataset.sequence_lengths[self.indices])) + bos

    def _get_num_epochs(self, num_tokens_per_epoch: int) -> int:
        """Calculate the number of epochs

        Args:
            num_tokens_per_epoch (int): The number of tokens in a single epoch

        Returns:
            int: The number of epochs
        """
        num_epochs = 1
        num_tokens = num_tokens_per_epoch
        if self.num_samples is None:
            return num_epochs
        else:
            num_tokens_requested = (
                self.num_samples * self.config.sequence_length
            ) + self.config.add_extra_token_to_sequence
            while num_tokens < num_tokens_requested:
                num_epochs += 1
                num_tokens += num_tokens_per_epoch
        return num_epochs


def _open_loss_weights(dataset_path: str, indexed_dataset, bos):
    """OELLM: the LossMaskSidecar of ``dataset_path``, or None when it has none."""
    from megatron.core.datasets.loss_mask_sidecar import LossMaskSidecar, has_sidecar

    if is_object_storage_path(dataset_path) or not has_sidecar(dataset_path):
        return None
    index = indexed_dataset.index
    # the whole .bin, not the documents this .idx lists: a view (.idx subset, .bin + sidecar linked)
    # keeps the original byte offsets
    num_tokens = os.path.getsize(dataset_path + ".bin") // index.dtype_size
    lw = LossMaskSidecar(dataset_path, index.sequence_pointers, index.dtype_size, num_tokens)
    assert not (bos is not None and lw.bos_stored), (
        f"{dataset_path}: the documents already start with BOS (bos_stored) and --dataloader-add-bos "
        "adds another one: rebuild without BOS, or drop the flag"
    )
    if bos is None and not lw.bos_stored:
        logger.warning("%s: masked documents without BOS (no --dataloader-add-bos)", dataset_path)
    log_single_rank(logger, logging.INFO, f"loss-mask sidecar: {dataset_path} "
                    f"({lw.meta.get('num_docs')} documents, weights {lw.weights.tolist()})")
    return lw


def _build_document_index(
    documents: numpy.ndarray,
    num_epochs: int,
    numpy_random_state: numpy.random.RandomState,
    separate_final_epoch: bool,
) -> numpy.ndarray:
    """Build an array with length = num epochs * num documents

    Args:
        documents (numpy.ndarray): the subset of exposed document indices

        num_epochs (int): The number of epochs

        numpy_random_state (numpy.random.RandomState): The NumPy random state

        separate_final_epoch (bool): Whether to exclude the last epoch from the global shuffle

    Returns:
        numpy.ndarray: The document index
    """

    if not separate_final_epoch or num_epochs == 1:
        document_index = numpy.mgrid[0:num_epochs, 0 : len(documents)][1]
        document_index[:] = documents
        document_index = document_index.reshape(-1)
        document_index = document_index.astype(numpy.int32)
        numpy_random_state.shuffle(document_index)
        return document_index

    doc_idx_first = _build_document_index(documents, num_epochs - 1, numpy_random_state, False)
    doc_idx_last = _build_document_index(documents, 1, numpy_random_state, False)
    return numpy.concatenate((doc_idx_first, doc_idx_last))


def _build_shuffle_index(
    num_samples: int, total_size: int, numpy_random_state: numpy.random.RandomState
) -> numpy.ndarray:
    """Build the range [0, size) and shuffle

    Args:
        num_samples (int): The size of the first shuffle range [0, num_samples)

        total_size (int): The size of the entire index. If larger than 'num_samples', it defines
            the second shuffle range [num_samples, total_size)

        numpy_random_state (numpy.random.RandomState): The NumPy random state

    Returns:
        numpy.ndarray: The shuffle index
    """

    dtype_ = numpy.uint32
    if total_size >= (numpy.iinfo(numpy.uint32).max - 1):
        dtype_ = numpy.int64

    shuffle_idx_first = numpy.arange(start=0, stop=num_samples, step=1, dtype=dtype_)
    numpy_random_state.shuffle(shuffle_idx_first)
    if num_samples == total_size:
        return shuffle_idx_first

    shuffle_idx_last = numpy.arange(start=num_samples, stop=total_size, step=1, dtype=dtype_)
    numpy_random_state.shuffle(shuffle_idx_last)

    return numpy.concatenate((shuffle_idx_first, shuffle_idx_last))


def _get_ltor_masks_and_position_ids(
    data: torch.Tensor,
    eod_token: int,
    reset_position_ids: bool,
    reset_attention_mask: bool,
    eod_mask_loss: bool,
    create_attention_mask: bool,
):
    """Build masks and position id for left to right model.

    Args:
        data (torch.Tensor): The data tenor that holds the tokens from the dataset

        eod_token (int): ID of the token to that is considered the EOD

        reset_position_ids (bool): Switch to reset the document position ID's

        reset_attention_mask (bool): Switch to reset the attention mask

        eod_mask_loss (bool): Switch to enable the EOD mask loss

        create_attention_mask (bool): Switch to enable the attention masks generation. Can be
            disabled if attention kernel generates masks by itself.

    Returns:
        torch.Tensor: Attention mask needed to be used for Attention

        torch.Tensor: The mask used for loss value during training

        torch.Tensor: The position ID's of the token
    """
    seq_length = data.numel()

    if create_attention_mask:
        attention_mask = torch.tril(
            torch.ones((seq_length, seq_length), device=data.device)
        ).unsqueeze(0)
    else:
        attention_mask = None

    # Loss mask.
    loss_mask = torch.ones(seq_length, dtype=torch.float, device=data.device)
    if eod_mask_loss:
        loss_mask[data == eod_token] = 0.0

    # Position ids.
    position_ids = torch.arange(seq_length, dtype=torch.long, device=data.device)
    # We need to clone as the ids will be modifed based on batch index.
    if reset_position_ids:
        position_ids = position_ids.clone()

    if reset_position_ids or reset_attention_mask:
        # Find indices where EOD token is.
        eod_index = position_ids[data == eod_token]
        # Detach indices from positions if going to modify positions.
        if reset_position_ids:
            eod_index = eod_index.clone()

        # Loop through EOD indices:
        prev_index = 0
        for j in range(eod_index.numel()):
            i = eod_index[j]
            # Mask attention loss.
            if reset_attention_mask and attention_mask is not None:
                attention_mask[0, (i + 1) :, : (i + 1)] = 0
            # Reset positions.
            if reset_position_ids:
                position_ids[(i + 1) :] -= i + 1 - prev_index
                prev_index = i + 1

    if attention_mask is not None:
        # Convert attention mask to binary:
        attention_mask = attention_mask < 0.5

    return attention_mask, loss_mask, position_ids


class MockGPTLowLevelDataset:
    """The mock GPT low level dataset

    This class is meant to generate tokenized data in the classic "Megatron-LM" GPT style. Notably,
    we add the end of document token to each element indexed in __getitem__

    Args:
        tokenizer (MegatronTokenizerBase): The tokenizer the special token information of which
        we use to augment the mock data.
    """

    seed: int = 0
    """The hard-coded random seed to use to set the NumPy RNG"""

    size: int = 100000
    """The hard-coded number of samples to generate"""

    max_sequence_length: int = 4096
    """The hard-coded max sequence length of the random generated sequences"""

    def __init__(self, tokenizer: MegatronTokenizerBase) -> None:
        self.vocab_size = tokenizer.vocab_size
        self.eod_token = tokenizer.eod
        rng = numpy.random.default_rng(seed=self.seed)
        self.sequence_lengths = rng.integers(
            low=1, high=self.max_sequence_length, size=self.size, dtype=numpy.int32
        )

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> numpy.number:
        length = self.sequence_lengths[idx]
        sample = numpy.int64(
            numpy.concatenate([(numpy.arange(length - 1) + 1) % self.vocab_size, [self.eod_token]])
        )
        return sample

    def get(self, idx: int, offset: int = 0, length: Optional[int] = None) -> numpy.ndarray:
        """This function is an abstraction over __getitem__ with support for slicing

        Args:
            idx (int): The index into the dataset

            offset (int): The integer token offset in the sequence

            length (Optional[int]): The number of tokens to grab from the sequence

        Returns:
            numpy.ndarray: The sequence tokens at the index
        """
        if length is None:
            length = self.sequence_lengths[idx] - offset
        return self[idx][offset : offset + length]


class MockGPTDataset(GPTDataset):
    """The mock GPT dataset

    Args:
        dataset (MockGPTLowLevelDataset): The MockGPTLowLevelDataset around which to build
            the MockGPTDataset

        dataset_path (Optional[str]): This argument is of no consequence for the MockGPTDataset

        indices (numpy.ndarray): The set of the dataset indices to expose

        num_samples (int): The number of samples to draw from the dataset

        index_split (Split): The indices Split

        config (GPTDatasetConfig): The config
    """

    def __init__(
        self,
        dataset: MockGPTLowLevelDataset,
        dataset_path: Optional[str],
        indices: numpy.ndarray,
        num_samples: int,
        index_split: Split,
        config: GPTDatasetConfig,
    ) -> None:
        assert config.mock

        super().__init__(
            dataset,  # type: ignore[arg-type]
            dataset_path,
            indices,
            num_samples,
            index_split,
            config,
        )

    @staticmethod
    def numel_low_level_dataset(low_level_dataset: MockGPTLowLevelDataset) -> int:
        """Abstract method implementation

        Args:
            low_level_dataset (MockGPTLowLevelDataset): The underlying MockGPTLowLevelDataset

        Returns:
            int: The number of unique elements in the underlying MockGPTLowLevelDataset
        """
        return len(low_level_dataset)

    @staticmethod
    def build_low_level_dataset(  # type: ignore[override]
        dataset_path: Optional[str], config: GPTDatasetConfig
    ) -> MockGPTLowLevelDataset:
        """Abstract method implementation

        Args:
            dataset_path (Optional[str]): This argument is of no consequence for the
                MockGPTLowLevelDataset

            config (GPTDatasetConfig): The config

        Returns:
            MockGPTLowLevelDataset: The underlying MockGPTLowLevelDataset
        """
        return MockGPTLowLevelDataset(config.tokenizer)
