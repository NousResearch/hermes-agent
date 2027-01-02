"""Unified-memory hardware budget: prompt-cache sizing on every UMA host, and the
``local_runtime.uma_headroom_fraction`` knob.

macOS and Linux unified memory never produce a live reading (``launch_budget`` has no Windows commit
room to read there), so before this the prompt cache was only ever sized on Windows — llama-server's
own 8 GiB default sat on top of the model in the same pool. Measured on a 24 GiB M4 Mac mini: a
9B model at the native 256K window (11.0 GB fresh footprint) grew a 5.9 GB prompt cache during a
long session (16.9 GB, 5.3 GB of it swapped) while the preset had no ``cache-ram`` key.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from hermes_cli import config as hermes_config
from hermes_cli.local_runtime import hardware as hw
from hermes_cli.local_runtime import presets
from hermes_cli.local_runtime.estimator import HardwareBudget, LayerKind, ModelProfile
from hermes_cli.local_runtime.hardware import prompt_cache_bytes, usable_beside_prompt_cache

GIB = 1 << 30


def _uma(usable_gib: float, **kw) -> HardwareBudget:
    usable = int(usable_gib * GIB)
    return HardwareBudget(usable_vram_bytes=usable, total_device_bytes=usable,
                          ram_available_bytes=0, uma=True, **kw)


def _knob(monkeypatch, value) -> float:
    monkeypatch.setattr(hermes_config, "load_config_readonly",
                        lambda: {"local_runtime": {"uma_headroom_fraction": value}})
    return hw.uma_headroom_fraction()


def test_usable_beside_prompt_cache_handles_unknown_commit_room() -> None:
    """`usable_beside_prompt_cache` falls back to usable_vram_bytes when commit_room_bytes is None."""
    budget = HardwareBudget(
        usable_vram_bytes=8 * 1024**3,
        total_device_bytes=16 * 1024**3,
        ram_available_bytes=32 * 1024**3,
        commit_room_bytes=None,
    )
    assert usable_beside_prompt_cache(budget) == 8 * 1024**3


# ── prompt cache on macOS/Linux unified memory ───────────────────────────────


def test_prompt_cache_takes_what_the_model_leaves_on_macos_uma():
    """No commit room, but unified memory: the cache comes out of the pool the model leaves."""
    live = _uma(19.2)
    # A 13.02 GiB plan (a 9B model at its 256K window) leaves 6.18 GiB of the 19.2 GiB budget.
    assert prompt_cache_bytes(live, int(13.02 * GIB)) == pytest.approx((19.2 - 13.02) * GIB, rel=1e-6)
    # Never more than llama-server's own default.
    assert prompt_cache_bytes(live, int(2 * GIB)) == 8 * GIB


def test_prompt_cache_off_when_the_pool_is_almost_full():
    live = _uma(10.0)
    assert prompt_cache_bytes(live, int(9.6 * GIB)) == 0  # 0.4 GiB left, under the 512 MiB floor


def test_resident_models_share_the_uma_pool():
    live = _uma(19.2)
    each = prompt_cache_bytes(live, int(6 * GIB), residents=2)
    assert each > 0
    assert 2 * (each + 6 * GIB) <= 19.2 * GIB


def test_a_discrete_card_leaves_the_engine_default():
    """The cache is host RAM outside a discrete card's budget: no cache-ram key."""
    discrete = HardwareBudget(int(24 * GIB), int(24 * GIB), 0, uma=False)
    assert prompt_cache_bytes(discrete, int(13 * GIB)) is None
    assert prompt_cache_bytes(None, int(13 * GIB)) is None


# ── local_runtime.uma_headroom_fraction ──────────────────────────────────────


def test_headroom_fraction_reads_the_config_and_defaults_to_a_fifth(monkeypatch):
    monkeypatch.setattr(hermes_config, "load_config_readonly", dict)
    assert hw.uma_headroom_fraction() == 0.20
    assert _knob(monkeypatch, 0.50) == 0.50
    assert _knob(monkeypatch, "0.35") == 0.35
    assert _knob(monkeypatch, None) == 0.20
    assert _knob(monkeypatch, "lots") == 0.20  # junk falls back to the default
    assert _knob(monkeypatch, float("nan")) == 0.20
    assert _knob(monkeypatch, 1.5) == 0.90  # clamped, never an exception
    assert _knob(monkeypatch, -1) == 0.05


def test_headroom_fraction_survives_a_config_read_failure(monkeypatch):
    def boom():
        raise RuntimeError("no config here")

    monkeypatch.setattr(hermes_config, "load_config_readonly", boom)
    assert hw.uma_headroom_fraction() == 0.20


def test_the_headroom_knob_scales_the_uma_budget(monkeypatch):
    monkeypatch.setattr(hw, "uma_headroom_fraction", lambda: 0.20)
    assert hw._uma_budget(24 * GIB, 24 * GIB).usable_vram_bytes == int(24 * GIB * 0.80)
    monkeypatch.setattr(hw, "uma_headroom_fraction", lambda: 0.50)
    budget = hw._uma_budget(24 * GIB, 24 * GIB)
    assert budget.usable_vram_bytes == 12 * GIB
    assert budget.uma is True


def test_the_headroom_knob_scales_usable_beside_the_prompt_cache(monkeypatch):
    live = _uma(16, commit_room_bytes=20 * GIB)
    monkeypatch.setattr(hw, "uma_headroom_fraction", lambda: 0.20)
    default = usable_beside_prompt_cache(live)
    monkeypatch.setattr(hw, "uma_headroom_fraction", lambda: 0.50)
    assert usable_beside_prompt_cache(live) < default


def test_the_headroom_knob_does_not_inflate_the_windows_commit_charge(monkeypatch):
    """The commit charge is a measured Windows ratio; the headroom knob must not touch it."""
    baseline = hw.model_commit_bytes(8 * GIB)
    monkeypatch.setattr(hw, "uma_headroom_fraction", lambda: 0.50)
    assert hw.model_commit_bytes(8 * GIB) == baseline == int(8 * GIB / 0.8)


def test_the_config_default_carries_the_knob():
    from hermes_cli.config_defaults import DEFAULT_CONFIG

    assert DEFAULT_CONFIG["local_runtime"]["uma_headroom_fraction"] == 0.20


# ── the preset a UMA host with no live reading gets ──────────────────────────


def _staged(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    gguf = tmp_path / "model.gguf"
    gguf.touch()
    monkeypatch.setattr(presets, "read_gguf_header",
                        lambda p: SimpleNamespace(path=p, sampling_defaults={}))
    monkeypatch.setattr(presets, "profile_from_gguf", lambda h: ModelProfile(
        name="model", weights_bytes=int(5.28 * GIB), embd_table_bytes=0, n_ctx_train=262144,
        layers=[(LayerKind.FULL, 4096)] * 8 + [(LayerKind.RECURRENT, 0)] * 24))
    return gguf


def test_a_uma_host_without_a_live_reading_still_gets_a_cache_size(tmp_path, monkeypatch):
    gguf = _staged(tmp_path, monkeypatch)
    capacity = HardwareBudget(int(24 * GIB), int(24 * GIB), 0, uma=True)
    entry = presets.preset_for_model(gguf, capacity, set())
    assert entry.refusal is None
    assert 0 < int(entry.keys["cache-ram"]) <= 8192
    # The cache is sized after the window, from what the window's footprint leaves.
    assert int(entry.keys["cache-ram"]) << 20 <= capacity.usable_vram_bytes


def test_a_larger_headroom_shrinks_the_window(tmp_path, monkeypatch):
    gguf = _staged(tmp_path, monkeypatch)
    wide = presets.preset_for_model(
        gguf, HardwareBudget(int(19.2 * GIB), int(24 * GIB), 0, uma=True), set())
    narrow = presets.preset_for_model(
        gguf, HardwareBudget(int(10.0 * GIB), int(24 * GIB), 0, uma=True), set())
    assert narrow.refusal is None
    assert narrow.window < wide.window
