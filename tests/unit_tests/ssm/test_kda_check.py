# Copyright (c) 2026, OpenEuroLLM. All rights reserved.
"""megatron/core/ssm/kda_check.py around a stand-in chunk_kda (CPU): gradients pass through unchanged, a non-finite
gradient and a spike after the warm-up each save the call."""

import torch

from megatron.core.ssm import kda_check


def _fake_chunk_kda(q, k, v, g, beta, cu_seqlens=None, **kwargs):
    o = (q * k).sum(-1, keepdim=True) * v * torch.exp(g).mean(-1, keepdim=True) * beta.unsqueeze(-1)
    return o, None


def _inputs(seed=0, scale=1.0):
    gen = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    return [x.requires_grad_(True) for x in (r(1, 8, 2, 4) * scale, r(1, 8, 2, 4), r(1, 8, 2, 4),
                                               -r(1, 8, 2, 4).abs(), r(1, 8, 2))]


def _setup(monkeypatch, tmp_path, factor=0.0, warmup=400):
    monkeypatch.setattr(kda_check, "_ORIGINAL", _fake_chunk_kda)
    monkeypatch.setattr(kda_check, "_CFG", {"dir": str(tmp_path), "spike_factor": factor, "warmup": warmup,
                                            "max_saves": 2, "iterations": None})
    monkeypatch.setattr(kda_check, "_baseline", {})
    monkeypatch.setattr(kda_check, "_saves", 0)


def _grads(fn, xs, w):
    o, _ = fn(q=xs[0], k=xs[1], v=xs[2], g=xs[3], beta=xs[4], scale=0.5)
    return torch.autograd.grad((o * w).sum(), xs)


def test_gradients_unchanged(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    xs = _inputs()
    w = torch.randn(1, 8, 2, 4)
    for a, b in zip(_grads(_fake_chunk_kda, xs, w), _grads(kda_check.checked_chunk_kda, xs, w)):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert not list(tmp_path.iterdir())


def test_nonfinite_gradient_saves_call(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path)
    xs = _inputs()
    w = torch.randn(1, 8, 2, 4)
    w[0, 5] = float("nan")  # tokens 5 of the upstream gradient
    _grads(kda_check.checked_chunk_kda, xs, w)
    files = sorted(tmp_path.iterdir())
    assert len(files) == 1 and files[0].name.startswith("kda_bwd_")
    rec = torch.load(files[0], weights_only=False)
    assert rec["hits"]["do"][0] == "non-finite" and rec["hits"]["do"][1] == (5, 1)
    torch.testing.assert_close(rec["inputs"]["q"], xs[0].detach())
    assert rec["kwargs"] == {"scale": 0.5} and torch.isnan(rec["do"][0, 5]).all()


def test_saves_only_the_flagged_document(monkeypatch, tmp_path):
    """With cu_seqlens the save holds the flagged document only (cu_seqlens [0, L]); iterations gate the saves."""
    _setup(monkeypatch, tmp_path)
    monkeypatch.setitem(kda_check._CFG, "iterations", {7})
    monkeypatch.setattr(kda_check, "_iteration", lambda: 6)
    xs = _inputs()
    cu = torch.tensor([0, 3, 8])
    w = torch.randn(1, 8, 2, 4)
    w[0, 5] = float("nan")

    def call():
        o, _ = kda_check.checked_chunk_kda(q=xs[0], k=xs[1], v=xs[2], g=xs[3], beta=xs[4], cu_seqlens=cu)
        torch.autograd.grad((o * w).sum(), xs)

    call()  # iteration 6: logged, not saved
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(kda_check, "_iteration", lambda: 7)
    call()
    (f,) = tmp_path.iterdir()
    rec = torch.load(f, weights_only=False)
    assert rec["document"] == (3, 8) and rec["inputs"]["q"].shape[1] == 5
    assert rec["kwargs"]["cu_seqlens"].tolist() == [0, 5] and rec["do"].shape[1] == 5
    torch.testing.assert_close(rec["inputs"]["v"], xs[2].detach()[:, 3:8])


def test_spike_after_warmup_saves_call(monkeypatch, tmp_path):
    _setup(monkeypatch, tmp_path, factor=30.0, warmup=3)
    w = torch.randn(1, 8, 2, 4)
    for seed in range(3):  # the warm-up: no trigger
        _grads(kda_check.checked_chunk_kda, _inputs(seed), w)
    _grads(kda_check.checked_chunk_kda, _inputs(5), w)  # normal call after the warm-up
    assert not list(tmp_path.iterdir())
    _grads(kda_check.checked_chunk_kda, _inputs(6, scale=1e3), w)  # q x 1000: output and gradients spike
    names = sorted(f.name for f in tmp_path.iterdir())
    assert names and names[0].startswith("kda_") and len(names) <= 2
    rec = torch.load(tmp_path / names[0], weights_only=False)
    assert any(reason.startswith("spike") for reason, _ in rec["hits"].values())
