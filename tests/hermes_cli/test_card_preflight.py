"""Unit tests for hermes_cli.local_runtime.card_preflight.

The preflight probes real GPUs with the real engine binary, so every test here
monkeypatches the subprocess-facing helpers (``_probe_cli``, ``_list_devices``,
``_probe_card``) and the disk-cache path to stay fast, deterministic, and clear
of the hermes-home I/O guard. The one real file touched is the bundled probe
model asset (read-only), which sits under the repo root that the guard allows.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import types
from pathlib import Path

import pytest

from hermes_cli.local_runtime import card_preflight as cp


@pytest.fixture(autouse=True)
def _clear_memory_cache():
    cp._MEMORY_CACHE.clear()
    yield
    cp._MEMORY_CACHE.clear()


def _engine(backend: str = "cuda") -> types.SimpleNamespace:
    # usable_cuda_cards only reads .binary and .backend — a plain namespace is
    # enough and avoids importing the real Engine.
    return types.SimpleNamespace(
        binary=Path("/tmp/llamacpp-cuda-12969-linux-x64/llama-server"),
        backend=backend,
    )


# ---------------------------------------------------------------- parse_visible_devices


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, frozenset()),
        ("", frozenset()),
        ("0", frozenset({0})),
        ("0,1", frozenset({0, 1})),
        (" 0 , 1 , 2 ", frozenset({0, 1, 2})),
        ("0,,1", frozenset({0, 1})),
        ("0,abc,2", frozenset({0, 2})),
        ("-1", frozenset({-1})),
    ],
)
def test_parse_visible_devices(raw, expected):
    assert cp.parse_visible_devices(raw) == expected


# ------------------------------------------------------------------ probe model asset


def test_probe_model_asset_sha_matches_blessed_value():
    # Guards the bundled asset and the blessed constant against drift: if the
    # generator or the asset changes, both must be re-blessed together.
    digest = hashlib.sha256(cp.probe_model_path().read_bytes()).hexdigest()
    assert digest == cp.PROBE_MODEL_SHA256


def test_probe_model_asset_is_present():
    assert cp.probe_model_path().is_file()
    assert cp.probe_model_path().stat().st_size > 0


# ------------------------------------------------------------------- usable_cuda_cards


def test_usable_cuda_cards_user_pin_wins_without_preflight(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    # A user pin is returned verbatim — even a card the probe would have
    # rejected — and never triggers a preflight.
    assert cp.usable_cuda_cards(_engine()) == frozenset({2})


def test_usable_cuda_cards_empty_pin_means_no_devices(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert cp.usable_cuda_cards(_engine()) == frozenset()


def test_usable_cuda_cards_engine_none_returns_none(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert cp.usable_cuda_cards(None) is None


def test_usable_cuda_cards_returns_verified_subset(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(cp, "_preflight_cards", lambda binary, backend: frozenset({0, 1}))
    assert cp.usable_cuda_cards(_engine()) == frozenset({0, 1})


# --------------------------------------------------------------------- pinned_server_env


def test_pinned_server_env_user_pin_wins_untouched(monkeypatch):
    base = {"CUDA_VISIBLE_DEVICES": "2", "PATH": "/bin"}
    # Even a pin the probe would reject is the user's choice and passes through.
    assert cp.pinned_server_env(Path("/x/llama-server"), base) == dict(base)


def test_pinned_server_env_pins_to_verified_cards(monkeypatch):
    monkeypatch.setattr(cp, "_preflight_cards", lambda binary, backend: frozenset({0, 1}))
    base = {"PATH": "/bin", "OMP_NUM_THREADS": "4"}
    out = cp.pinned_server_env(Path("/x/llama-server"), base)
    assert out["CUDA_VISIBLE_DEVICES"] == "0,1"
    # Untouched keys pass through verbatim (security: runtime env is preserved).
    assert out["PATH"] == "/bin"
    assert out["OMP_NUM_THREADS"] == "4"
    # The input mapping is not mutated.
    assert "CUDA_VISIBLE_DEVICES" not in base


def test_pinned_server_env_no_subset_returns_base(monkeypatch):
    monkeypatch.setattr(cp, "_preflight_cards", lambda binary, backend: None)
    base = {"PATH": "/bin"}
    assert cp.pinned_server_env(Path("/x/llama-server"), base) == dict(base)


def test_pinned_server_env_all_cards_failed_returns_base(monkeypatch):
    # An empty verified set (no card could run) means "leave it unpinned".
    monkeypatch.setattr(cp, "_preflight_cards", lambda binary, backend: frozenset())
    base = {"PATH": "/bin"}
    assert cp.pinned_server_env(Path("/x/llama-server"), base) == dict(base)


# ----------------------------------------------------------------------------- cache key


def test_cache_key_embeds_build_and_device_signature():
    binary = Path("/tmp/llamacpp-cuda-12969-linux-x64/llama-server")
    key = cp._cache_key(binary, [(0, "RTX 5060 Ti"), (1, "RTX 5060 Ti"), (2, "RTX 2070")])
    assert key == "llamacpp-cuda-12969-linux-x64|0:RTX 5060 Ti-1:RTX 5060 Ti-2:RTX 2070"
    # A different device set yields a different key (invalidates the stored result).
    other = cp._cache_key(binary, [(0, "RTX 5060 Ti")])
    assert other != key


# ------------------------------------------------------------------- cache round-trip


def test_cache_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "_cache_path", lambda: tmp_path / "card_preflight.json")
    cp._store_cache("k1", [0, 1])
    assert cp._load_cache("k1") == [0, 1]
    assert cp._load_cache("missing") is None
    # Multiple keys coexist in one file.
    cp._store_cache("k2", [2])
    assert cp._load_cache("k1") == [0, 1]
    assert cp._load_cache("k2") == [2]


def test_cache_corrupt_is_a_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "_cache_path", lambda: tmp_path / "card_preflight.json")
    (tmp_path / "card_preflight.json").write_text("not json", encoding="utf-8")
    assert cp._load_cache("k") is None


def test_cache_nonlist_value_is_a_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(cp, "_cache_path", lambda: tmp_path / "card_preflight.json")
    (tmp_path / "card_preflight.json").write_text(
        json.dumps({"entries": {"k": "not-a-list"}}), encoding="utf-8")
    assert cp._load_cache("k") is None


# ----------------------------------------------------------------- preflight flow


def test_preflight_single_device_short_circuits_without_probe(monkeypatch):
    # A single visible card needs no probe — it is trivially the usable set.
    monkeypatch.setattr(cp, "_probe_cli", lambda binary: Path("/x/llama-cli"))
    monkeypatch.setattr(cp, "_list_devices", lambda binary: [(0, "RTX 5060 Ti")])
    calls = []
    monkeypatch.setattr(cp, "_probe_card", lambda *a, **k: calls.append(a) or True)
    assert cp._preflight_cards(Path("/x/llama-server"), "cuda") == frozenset({0})
    assert calls == []  # no per-card probe ran


def test_preflight_non_cuda_backend_is_noop(monkeypatch):
    monkeypatch.setattr(cp, "_probe_cli", lambda binary: Path("/x/llama-cli"))
    assert cp._preflight_cards(Path("/x/llama-server"), "vulkan") is None


def test_preflight_missing_cli_is_noop(monkeypatch):
    monkeypatch.setattr(cp, "_probe_cli", lambda binary: None)
    assert cp._preflight_cards(Path("/x/llama-server"), "cuda") is None


def test_preflight_missing_devices_is_noop(monkeypatch):
    # No CUDA<idx>: lines (a Vulkan/Metal/CPU build) -> cannot preflight.
    monkeypatch.setattr(cp, "_probe_cli", lambda binary: Path("/x/llama-cli"))
    monkeypatch.setattr(cp, "_list_devices", lambda binary: None)
    assert cp._preflight_cards(Path("/x/llama-server"), None) is None


def _real_probe_file(tmp_path: Path) -> Path:
    p = tmp_path / "probe.gguf"
    p.write_bytes(b"dummy-probe")  # content is irrelevant: _probe_card is stubbed
    return p


def test_preflight_keeps_only_passing_cards(monkeypatch, tmp_path):
    devices = [(0, "A"), (1, "B"), (2, "C")]
    monkeypatch.setattr(cp, "_probe_cli", lambda binary: Path("/x/llama-cli"))
    monkeypatch.setattr(cp, "_list_devices", lambda binary: devices)
    monkeypatch.setattr(cp, "probe_model_path", lambda: _real_probe_file(tmp_path))
    monkeypatch.setattr(cp, "_cache_path", lambda: tmp_path / "c.json")
    passing = {0: True, 1: True, 2: False}
    monkeypatch.setattr(cp, "_probe_card", lambda binary, cli, model, idx: passing[idx])
    assert cp._preflight_cards(Path("/x/llama-server"), "cuda") == frozenset({0, 1})


def test_preflight_all_cards_failed_returns_none(monkeypatch, tmp_path):
    devices = [(0, "A"), (1, "B")]
    monkeypatch.setattr(cp, "_probe_cli", lambda binary: Path("/x/llama-cli"))
    monkeypatch.setattr(cp, "_list_devices", lambda binary: devices)
    monkeypatch.setattr(cp, "probe_model_path", lambda: _real_probe_file(tmp_path))
    monkeypatch.setattr(cp, "_cache_path", lambda: tmp_path / "c.json")
    monkeypatch.setattr(cp, "_probe_card", lambda binary, cli, model, idx: False)
    assert cp._preflight_cards(Path("/x/llama-server"), "cuda") is None


def test_preflight_uses_disk_cache_on_second_call(monkeypatch, tmp_path):
    devices = [(0, "A"), (1, "B")]
    cache_file = tmp_path / "card_preflight.json"
    monkeypatch.setattr(cp, "_probe_cli", lambda binary: Path("/x/llama-cli"))
    monkeypatch.setattr(cp, "_list_devices", lambda binary: devices)
    monkeypatch.setattr(cp, "probe_model_path", lambda: _real_probe_file(tmp_path))
    monkeypatch.setattr(cp, "_cache_path", lambda: cache_file)
    probes = []

    def fake_probe(binary, cli, model, idx):
        probes.append(idx)
        return idx != 1

    monkeypatch.setattr(cp, "_probe_card", fake_probe)
    assert cp._preflight_cards(Path("/x/llama-server"), "cuda") == frozenset({0})
    assert probes == [0, 1]  # first call probes every card
    # Second call hits the disk cache (memory cache cleared by the fixture) — no re-probe.
    cp._MEMORY_CACHE.clear()
    assert cp._preflight_cards(Path("/x/llama-server"), "cuda") == frozenset({0})
    assert probes == [0, 1]  # unchanged: the cache served the result


# --------------------------------------------------------------- list_devices parsing


def test_list_devices_parses_cuda_lines(monkeypatch):
    class FakeCompleted:
        returncode = 0
        stdout = (
            "  CUDA0: NVIDIA GeForce RTX 5060 Ti (16283 MiB, 16000 MiB free)\n"
            "  CUDA1: NVIDIA GeForce RTX 5060 Ti (16283 MiB, 16000 MiB free)\n"
            "  CUDA2: NVIDIA GeForce RTX 2070 (8192 MiB, 8000 MiB free)\n"
            "  CPU: Intel Xeon\n"
        )
        stderr = ""

    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: FakeCompleted())
    devices = cp._list_devices(Path("/x/llama-server"))
    assert devices == [
        (0, "NVIDIA GeForce RTX 5060 Ti"),
        (1, "NVIDIA GeForce RTX 5060 Ti"),
        (2, "NVIDIA GeForce RTX 2070"),
    ]


def test_list_devices_non_cuda_build_returns_none(monkeypatch):
    class FakeCompleted:
        returncode = 0
        stdout = "  Vulkan0: Some GPU (8192 MiB, 8000 MiB free)\n"
        stderr = ""

    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: FakeCompleted())
    assert cp._list_devices(Path("/x/llama-server")) is None


def test_list_devices_nonzero_exit_returns_none(monkeypatch):
    class FakeCompleted:
        returncode = 1
        stdout = ""
        stderr = "error"

    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: FakeCompleted())
    assert cp._list_devices(Path("/x/llama-server")) is None


def test_list_devices_spawn_error_returns_none(monkeypatch):
    def boom(*a, **k):
        raise OSError("no such binary")

    monkeypatch.setattr(cp.subprocess, "run", boom)
    assert cp._list_devices(Path("/x/llama-server")) is None


# ------------------------------------------------------------------------ probe_cli


def test_probe_cli_finds_unextended_llama_cli(tmp_path):
    (tmp_path / "llama-server").write_text("")
    (tmp_path / "llama-cli").write_text("")
    assert cp._probe_cli(tmp_path / "llama-server") == tmp_path / "llama-cli"


def test_probe_cli_finds_windows_extended_llama_cli(tmp_path):
    # Regression (Windows): the cli ships next to the server as llama-cli.exe.
    # A hardcoded unextended name made preflight bail out, which fell the VRAM
    # display back to the full nvidia-smi total (all cards, not just usable).
    (tmp_path / "llama-server.exe").write_text("")
    (tmp_path / "llama-cli.exe").write_text("")
    assert cp._probe_cli(tmp_path / "llama-server.exe") == tmp_path / "llama-cli.exe"


def test_probe_cli_none_when_missing(tmp_path):
    (tmp_path / "llama-server").write_text("")
    assert cp._probe_cli(tmp_path / "llama-server") is None


# ------------------------------------------------------------------------ probe_card


def test_probe_card_true_on_clean_exit(monkeypatch):
    class FakeProc:
        returncode = 0

    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: FakeProc())
    assert cp._probe_card(Path("/x/llama-server"), Path("/x/llama-cli"), Path("/x/m.gguf"), 0) is True


def test_probe_card_false_on_abort(monkeypatch):
    class FakeProc:
        returncode = 134  # SIGABRT — the incompatible-card failure

    monkeypatch.setattr(cp.subprocess, "run", lambda *a, **k: FakeProc())
    assert cp._probe_card(Path("/x/llama-server"), Path("/x/llama-cli"), Path("/x/m.gguf"), 2) is False


def test_probe_card_false_on_spawn_error(monkeypatch):
    def boom(*a, **k):
        raise OSError("no such binary")

    monkeypatch.setattr(cp.subprocess, "run", boom)
    assert cp._probe_card(Path("/x/llama-server"), Path("/x/llama-cli"), Path("/x/m.gguf"), 0) is False


def test_probe_card_passes_single_card_visible_devices(monkeypatch):
    captured = {}

    def fake_run(args, **kwargs):
        captured["env"] = kwargs.get("env")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(cp.subprocess, "run", fake_run)
    cp._probe_card(Path("/x/llama-server"), Path("/x/llama-cli"), Path("/x/m.gguf"), 2)
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "2"
    # The prompt byte is piped in to force a full forward pass.
    assert captured["env"] is not None
