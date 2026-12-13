# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""--dataloader-loss-mask-sidecar: per-token loss weights (<prefix>.lossmask + .lossmask.json) of masked chat
documents, applied to the GPTDataset / PackingPlanDataset loss mask; plain datasets and the cache key unchanged;
--log-loss-groups' per-group report."""

import json
import os
import tempfile

import numpy
import pytest
import torch

from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.datasets.indexed_dataset import DType, IndexedDataset, IndexedDatasetBuilder
from megatron.core.datasets.loss_mask_sidecar import LossMaskWriter, sidecar_paths
from megatron.core.datasets.packing_plan import PackingPlanDataset
from megatron.core.datasets.utils import Split, compile_helpers
from megatron.training import loss_groups

BOS, EOD, PAD, VOCAB = 1, 2, 0, 2000
LENGTHS = [7, 13, 5, 21, 9, 17, 3, 11, 30, 6]
WEIGHTS = [0.0, 1.0, 0.25]


def _doc(i, n):
    return [10 + 60 * i + j for j in range(n - 1)] + [EOD]


def _levels(i, n):
    # a deterministic mix of masked (0), full (1) and down-weighted (2) tokens, EOD trained
    lv = [(j // 3 + i) % 3 for j in range(n - 1)] + [1]
    return lv


class _Tok:
    bos, eod, pad, vocab_size = BOS, EOD, PAD, VOCAB
    unique_identifiers = {"class": "stub"}


def _write(d, name, masked, bos_stored=False, drop_continued=True):
    prefix = os.path.join(d, name)
    b = IndexedDatasetBuilder(prefix + ".bin", dtype=DType.optimal_dtype(VOCAB))
    w = LossMaskWriter(prefix, WEIGHTS, bos_stored=bos_stored, drop_continued=drop_continued) if masked else None
    for i, n in enumerate(LENGTHS):
        b.add_document(numpy.array(_doc(i, n)), [n])
        if w:
            w.add_document(_levels(i, n))
    b.finalize(prefix + ".idx")
    if w:
        w.finalize(source="unit test")
    return prefix


@pytest.fixture(scope="module")
def tmp():
    compile_helpers()
    return tempfile.mkdtemp()


def _ds(prefix, d, add_bos, sidecar, seq=16, cache="cache"):
    cfg = GPTDatasetConfig(
        random_seed=1234, sequence_length=seq, split="100,0,0", tokenizer=_Tok(),
        reset_position_ids=False, reset_attention_mask=False, eod_mask_loss=False,
        create_attention_mask=False, inter_document_masking=True, add_bos=add_bos,
        loss_mask_sidecar=sidecar, path_to_cache=os.path.join(d, cache))
    return GPTDataset(IndexedDataset(prefix), prefix, numpy.arange(len(LENGTHS)), None, Split.train, cfg)


def _token_info():
    """token id -> (document, position in the document)"""
    info = {}
    for i, n in enumerate(LENGTHS):
        for j, t in enumerate(_doc(i, n)[:-1]):
            info[t] = (i, j)
    return info


def _expected_weights(sample, add_bos):
    """The expected loss mask of a sample from its text (tokens[0] + labels): the weight of each label token
    (BOS / pad 0, EOD level 1, document tokens their level), and 0 for the part before the first document start
    when the sample begins inside a document (cut at the previous sample)."""
    tokens, labels = sample["tokens"].numpy(), sample["labels"].numpy()
    text = numpy.concatenate([tokens[:1], labels])
    info = _token_info()

    def is_start(t):
        return t == BOS if add_bos else (t in info and info[t][1] == 0)

    w = numpy.zeros(len(text), numpy.float32)
    for q, t in enumerate(text):
        t = int(t)
        if t == EOD:
            w[q] = WEIGHTS[1]
        elif t in info:
            i, j = info[t]
            w[q] = WEIGHTS[_levels(i, LENGTHS[i])[j]]
    if not is_start(int(text[0])):
        first = next((q for q, t in enumerate(text) if is_start(int(t))), len(text))
        w[:first] = 0.0
    return w[1:]


@pytest.mark.parametrize("add_bos", [True, False])
@pytest.mark.parametrize("seq", [8, 16, 64])
def test_weights_follow_labels(tmp, add_bos, seq):
    prefix = _write(tmp, "chat", masked=True)
    ds = _ds(prefix, tmp, add_bos, True, seq=seq, cache=f"c_{add_bos}_{seq}")
    assert ds._loss_weights is not None
    seen_partial = seen_down = 0
    for i in range(len(ds)):
        s = ds[i]
        got = s["loss_mask"].numpy()
        exp = _expected_weights(s, add_bos)
        # the EOD -> next document label: only the BOS case is checked by value; with no BOS the next document's
        # first token is the label, weighed by its own level
        numpy.testing.assert_allclose(got, exp, err_msg=f"sample {i}")
        seen_partial += int(((got > 0) & (got < 1)).any())
        seen_down += int((got == 0).any() and (got > 0).any())
    assert seen_partial and seen_down


def test_flag_off_and_plain_datasets_unchanged(tmp):
    chat = _write(tmp, "chat2", masked=True)
    plain = _write(tmp, "plain", masked=False)
    off = _ds(chat, tmp, True, False, cache="off")
    on_plain = _ds(plain, tmp, True, True, cache="plainon")
    off_plain = _ds(plain, tmp, True, False, cache="plainoff")
    assert off._loss_weights is None and on_plain._loss_weights is None
    for i in range(len(off)):
        numpy.testing.assert_array_equal(on_plain[i]["loss_mask"].numpy(), off_plain[i]["loss_mask"].numpy())
        assert (off[i]["loss_mask"].numpy() == 1).all()  # no pads at seq 16 in epoch 0 here
    # the cache key does not depend on the flag
    on = _ds(chat, tmp, True, True, cache="off")
    assert on.unique_description_hash == off.unique_description_hash
    # same tokens with and without the flag
    for i in range(len(off)):
        numpy.testing.assert_array_equal(on[i]["tokens"].numpy(), off[i]["tokens"].numpy())


def test_drop_continued_off_keeps_tails(tmp):
    prefix = _write(tmp, "chat3", masked=True, drop_continued=False)
    ds = _ds(prefix, tmp, True, True, seq=8, cache="dc")
    tails = 0
    for i in range(len(ds)):
        s = ds[i]
        if int(s["tokens"][0]) != BOS and s["loss_mask"].sum() > 0:
            tails += 1
    assert tails > 0


def test_checks(tmp):
    prefix = _write(tmp, "bosd", masked=True, bos_stored=True)
    with pytest.raises(AssertionError, match="bos_stored"):
        _ds(prefix, tmp, True, True, cache="b")
    prefix = _write(tmp, "short", masked=True)
    mask, meta = sidecar_paths(prefix)
    with open(mask, "ab") as f:
        f.write(b"\x01")
    with pytest.raises(AssertionError, match="bytes"):
        _ds(prefix, tmp, True, True, cache="s")
    with pytest.raises(AssertionError, match="no weight"):
        LossMaskWriter(os.path.join(tmp, "bad"), [0.0, 1.0]).add_document([0, 1, 2])


def test_packing_plan_weights(tmp):
    chat = _write(tmp, "chat4", masked=True)
    ds = _ds(chat, tmp, True, True, seq=16, cache="plan")
    p = os.path.join(tmp, "plan")
    os.makedirs(p, exist_ok=True)
    # one sequence: doc 3 from its BOS (8 tokens), doc 1 from (virtual) offset 2 (5 tokens: a continued part),
    # doc 5 from its BOS (4 tokens) = 17
    seg = dict(ds=[0, 0, 0], doc=[3, 1, 5], off=[0, 2, 0], len=[8, 5, 4], group=[0, 0, 1])
    numpy.save(os.path.join(p, "slot_bidx.npy"), numpy.asarray([0], numpy.int64))
    numpy.save(os.path.join(p, "slot_seq.npy"), numpy.zeros(1, numpy.int64))
    numpy.save(os.path.join(p, "seq_ptr.npy"), numpy.asarray([0, 3], numpy.int64))
    for k, v in seg.items():
        numpy.save(os.path.join(p, f"seg_{k}.npy"), numpy.asarray(v, numpy.int64))
    with open(os.path.join(p, "meta.json"), "w") as f:
        json.dump({"format": 1, "blend_md5": ds.unique_description_hash, "seq_length": 16}, f)
    pds = PackingPlanDataset(ds, [p], boundaries="doc")
    s = pds[0]
    w = s["loss_mask"].numpy()
    # text weights: doc 3 = [0 (BOS)] + levels[:7]; doc 1 part: zeros (continued); doc 5: [0] + levels[:3]
    lv3 = [WEIGHTS[x] for x in _levels(3, LENGTHS[3])[:7]]
    lv5 = [WEIGHTS[x] for x in _levels(5, LENGTHS[5])[:3]]
    text_w = numpy.asarray([0.0] + lv3 + [0.0] * 5 + [0.0] + lv5, numpy.float32)
    numpy.testing.assert_allclose(w, text_w[1:])
    # unplanned indices fall through to the dataset (its own weights)
    numpy.testing.assert_allclose(pds[1]["loss_mask"].numpy(), ds[1]["loss_mask"].numpy())


def test_loss_group_report():
    loss_groups.configure(["chat=chat_sft", "web=web"])

    class _M:
        def __init__(self, path):
            self.dataset_path = path

    class _Blend:
        datasets = [_M("/d/web/a"), _M("/d/chat_sft/b"), _M("/d/code/c")]

    assert loss_groups.bind_datasets(_Blend()) == [1, 0, -1]
    loss_groups.push(None, {"dataset_id": torch.tensor([1, 0, 2], dtype=torch.int16)})  # BlendedDataset's dtype
    loss_groups.push(None, {"tokens": torch.zeros(1)})
    g = loss_groups.pop(None)
    assert g.tolist() == [0, 1, -1]
    assert loss_groups.pop(None) is None
    losses = torch.arange(12, dtype=torch.float)
    mask = torch.tensor([1, 1, 0, 0.5, 1, 1, 1, 1, 0, 0, 1, 1])
    r = loss_groups.report(losses, mask, g)
    assert r["lm loss [chat]"].tolist() == [0 + 1 + 1.5, 3]
    assert r["lm loss [web]"].tolist() == [4 + 5 + 6 + 7, 4]
    loss_groups.configure(None)
    assert loss_groups.report(losses, mask, g) == {}


@pytest.mark.parametrize("fraction", [0.0, 0.25, 1.0])
def test_loss_token_floor(fraction):
    """--loss-token-floor: the divisor is max(loss tokens, ceil(F x label positions)); per-token
    gradient of a sparse sample (4 loss tokens of 64) vs a full one, as the schedule divides."""
    L = 64
    sparse = torch.zeros(L)
    sparse[-4:] = 1.0
    full = torch.ones(L)
    grads = {}
    for name, mask in (("sparse", sparse), ("full", full)):
        losses = torch.rand(L, requires_grad=True)
        n = (mask != 0).sum().to(torch.int)
        d = loss_groups.floored_token_count(mask, n, fraction)
        assert int(d) == max(int(n), int(numpy.ceil(fraction * L)))
        (torch.sum(losses * mask) / torch.clamp(d, min=1)).backward()
        grads[name] = losses.grad[-1].item()
    assert grads["full"] == pytest.approx(1 / L)
    expect = {0.0: 1 / 4, 0.25: 1 / 16, 1.0: 1 / L}[fraction]
    assert grads["sparse"] == pytest.approx(expect)
    # F = 0 returns the count object unchanged (no-op path)
    n = torch.tensor(7, dtype=torch.int)
    assert loss_groups.floored_token_count(full, n, 0.0) is n


def test_loss_group_report_per_token():
    """token_dataset_id (a chat-aware packing plan: whole conversations + text filler in one sequence) attributes
    every loss token to its own dataset's group; it takes precedence over the sample's dataset_id."""
    loss_groups.configure(["chat=chat_sft", "web=web"])

    class _M:
        def __init__(self, path):
            self.dataset_path = path

    class _Blend:
        datasets = [_M("/d/web/a"), _M("/d/chat_sft/b"), _M("/d/code/c")]

    loss_groups.bind_datasets(_Blend())
    tid = torch.tensor([[1, 1, 1, 1, 0, 0], [2, 2, 1, 1, 1, 0]], dtype=torch.int16)  # [mbs 2, seq 6]
    loss_groups.push(None, {"dataset_id": torch.tensor([1, 2]), "token_dataset_id": tid})
    g = loss_groups.pop(None)
    assert g.tolist() == [0, 0, 0, 0, 1, 1, -1, -1, 0, 0, 0, 1]
    losses = torch.arange(12, dtype=torch.float)
    mask = torch.tensor([0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1], dtype=torch.float)
    r = loss_groups.report(losses, mask, g)
    assert r["lm loss [chat]"].tolist() == [1 + 2 + 3 + 9 + 10, 5]
    assert r["lm loss [web]"].tolist() == [4 + 5 + 11, 3]
    loss_groups.configure(None)
