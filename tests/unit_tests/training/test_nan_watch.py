# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Tests for megatron/training/nan_watch.py -- device-side per-layer finiteness slots, read only on a
NaN loss. Runnable with pytest or as a script (the training container has torch but no pytest):

    python submodules/Megatron-LM/tests/unit_tests/training/test_nan_watch.py
"""

import importlib.util
import pathlib
import traceback

import torch

_MEGATRON = pathlib.Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "nan_watch_under_test", _MEGATRON / "megatron" / "training" / "nan_watch.py"
)
nan_watch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(nan_watch)

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class _Poison(torch.nn.Module):
    """Writes NaN from token position ``start`` on (the shape of the v4b events)."""

    def __init__(self):
        super().__init__()
        self.start = None

    def forward(self, x):
        if self.start is None:
            return x
        x = x.clone()
        x[:, self.start:] = float("nan")
        return x


class _Layer(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mixer = torch.nn.Linear(width, width)
        self.poison = _Poison()
        self.mlp = torch.nn.Linear(width, width)

    def forward(self, x):
        return x + self.mlp(self.poison(self.mixer(x)))


class _Decoder(torch.nn.Module):
    def __init__(self, width, n):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer(width) for _ in range(n))
        self.final_norm = torch.nn.LayerNorm(width)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.final_norm(x)


class _Model(torch.nn.Module):
    def __init__(self, width=8, n=4):
        super().__init__()
        self.embedding = torch.nn.Linear(width, width)
        self.decoder = _Decoder(width, n)
        self.output_layer = torch.nn.Linear(width, 3)

    def forward(self, x):
        return self.output_layer(self.decoder(self.embedding(x)))


class _Wrapper(torch.nn.Module):  # the DDP / FSDP / Float16Module prefixes ("module.module.")
    def __init__(self, inner):
        super().__init__()
        self.module = inner

    def forward(self, x):
        return self.module(x)


def _model():
    torch.manual_seed(0)
    return _Wrapper(_Wrapper(_Model())).to(_DEVICE)


def test_selection_by_depth():
    assert nan_watch.selected("module.module.decoder.layers.3", 0)
    assert not nan_watch.selected("module.module.decoder.layers.3.mixer", 0)
    assert nan_watch.selected("module.module.decoder.layers.3.mixer", 1)
    assert not nan_watch.selected("module.module.decoder.layers.3.mixer.linear_qkv", 1)
    assert nan_watch.selected("module.module.embedding", 1)
    assert nan_watch.selected("module.module.output_layer", 1)
    assert nan_watch.selected("module.module.decoder.final_norm", 0)
    assert not nan_watch.selected("module.module.decoder", 1)
    assert not nan_watch.selected("module.module.decoder.layers", 1)


def test_clean_forward_reports_all_finite():
    model = _model()
    watch = nan_watch.NanWatch(model, depth=1)
    watch.arm()
    model(torch.randn(2, 16, 8, device=_DEVICE))
    watch.disarm()
    lines = watch.report()
    assert "all" in lines[0] and "finite" in lines[0], lines
    watch.remove()


def test_origin_is_the_first_bad_module_in_forward_order():
    model = _model()
    inner = model.module.module
    inner.decoder.layers[2].poison.start = 5
    watch = nan_watch.NanWatch(model, depth=1)
    watch.arm()
    model(torch.randn(2, 16, 8, device=_DEVICE))
    watch.disarm()
    text = "\n".join(watch.report(rank=7))
    assert "ORIGIN" in text, text
    origin = [line for line in text.splitlines() if "ORIGIN" in line][0]
    assert "decoder.layers.2.poison" in origin, text
    assert "[rank7]" in origin
    # the module before it (layers.2.mixer) was still finite
    assert "last finite before it: 'module.module.decoder.layers.2.mixer'" in text, text
    watch.remove()


def test_disarmed_watch_does_not_overwrite_the_forward():
    """The recompute in the backward runs the layers again; after disarm() the slots keep the
    forward's values (the NaN was in the forward, the recompute here is clean)."""
    model = _model()
    poison = model.module.module.decoder.layers[1].poison
    poison.start = 0
    watch = nan_watch.NanWatch(model, depth=1)
    watch.arm()
    model(torch.randn(2, 16, 8, device=_DEVICE))
    watch.disarm()
    poison.start = None
    model(torch.randn(2, 16, 8, device=_DEVICE))  # a "recompute" while disarmed
    assert "decoder.layers.1.poison" in "\n".join(watch.report())
    watch.arm()  # the next forward starts clean
    model(torch.randn(2, 16, 8, device=_DEVICE))
    watch.disarm()
    assert "finite" in watch.report()[0]
    watch.remove()


def test_hook_does_not_synchronise_or_keep_references():
    """Per forward the hooks only launch reductions into preallocated slots; nothing is kept but
    the slot index order and (once) the module's class and shape."""
    model = _model()
    watch = nan_watch.NanWatch(model, depth=1)
    before = watch.sums.data_ptr()
    watch.arm()
    model(torch.randn(2, 16, 8, device=_DEVICE))
    watch.disarm()
    assert watch.sums.data_ptr() == before, "the slot buffer must not be reallocated"
    assert all(isinstance(v, tuple) and isinstance(v[1], tuple) for v in watch.meta.values())
    assert len(watch.order) == len(set(watch.order))
    watch.remove()


def test_install_is_process_wide_and_resettable():
    nan_watch.reset()
    model = _model()
    first = nan_watch.install(model)
    assert nan_watch.install(model) is first
    assert nan_watch.get() is first
    nan_watch.reset()
    assert nan_watch.get() is None


def test_inject_poisons_one_module_in_one_forward(monkeypatch=None):
    import os

    os.environ["NAN_WATCH_INJECT"] = "decoder.layers.1.mixer:0:2"
    try:
        model = _model()
        watch = nan_watch.NanWatch(model, depth=1)
    finally:
        del os.environ["NAN_WATCH_INJECT"]
    x = torch.randn(2, 16, 8, device=_DEVICE)
    for forward in (1, 2, 3):
        watch.arm()
        out = model(x)
        watch.disarm()
        text = "\n".join(watch.report())
        if forward == 2:
            assert not torch.isfinite(out).all()
            assert "ORIGIN" in text and "decoder.layers.1.mixer'" in text, text
        else:
            assert torch.isfinite(out).all(), forward
            assert "finite" in text.splitlines()[0], text
    watch.remove()


def test_inject_several_forwards():
    import os

    os.environ["NAN_WATCH_INJECT"] = "decoder.layers.0.mlp:0:1+2"
    try:
        model = _model()
        watch = nan_watch.NanWatch(model, depth=1)
    finally:
        del os.environ["NAN_WATCH_INJECT"]
    x = torch.randn(2, 16, 8, device=_DEVICE)
    finite = []
    for _ in range(3):
        watch.arm()
        finite.append(bool(torch.isfinite(model(x)).all()))
        watch.disarm()
    assert finite == [False, False, True], finite
    watch.remove()


def test_capture_saves_the_origin_and_its_children_in_the_next_forward():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        model = _model()
        poison = model.module.module.decoder.layers[2].poison
        watch = nan_watch.NanWatch(model, depth=1, capture_dir=tmp)
        x = torch.randn(2, 16, 8, device=_DEVICE)
        poison.start = 4
        watch.arm()
        model(x)
        watch.disarm()
        assert "decoder.layers.2.poison" in "\n".join(watch.report())
        assert watch._capture_slot is not None, "the origin is marked for capture"
        watch.arm()  # the in-place rerun of the same micro-batch
        model(x)
        watch.disarm()
        assert watch.captures == 1 and not watch._capture_handles, "one-shot"
        (path,) = watch._capture_files
        record = torch.load(path, weights_only=False)
        assert record["origin"].endswith("decoder.layers.2.poison")
        entry = record["modules"][record["origin"]]
        assert entry["type"] == "_Poison"
        out = entry["output"]
        assert torch.is_tensor(out) and not torch.isfinite(out).all()
        assert torch.is_tensor(entry["args"][0]) and torch.isfinite(entry["args"][0]).all()
        # a third NaN forward captures nothing more (capture_max 1)
        watch.arm()
        model(x)
        watch.disarm()
        watch.report()
        watch.arm()
        model(x)
        watch.disarm()
        assert len(watch._capture_files) == 1
        watch.remove()


def test_capture_of_a_layer_includes_children_params():
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        model = _model()
        layer = model.module.module.decoder.layers[1]
        watch = nan_watch.NanWatch(model, depth=0, capture_dir=tmp)
        layer.poison.start = 0
        x = torch.randn(2, 16, 8, device=_DEVICE)
        for _ in range(2):
            watch.arm()
            model(x)
            watch.disarm()
            watch.report()
        record = torch.load(watch._capture_files[0], weights_only=False)
        names = set(record["modules"])
        assert record["origin"].endswith("decoder.layers.1")
        assert {record["origin"] + ".mixer", record["origin"] + ".mlp"} <= names, names
        params = record["modules"][record["origin"] + ".mixer"]["params"]
        assert set(params) == {"weight", "bias"}
        assert torch.equal(params["weight"], layer.mixer.weight.detach().cpu())
        watch.remove()


if __name__ == "__main__":
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)
