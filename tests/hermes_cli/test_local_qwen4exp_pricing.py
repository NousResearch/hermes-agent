"""A catalog model is priced from what the engine reserved for that model.

Two models of one architecture do not share buffer sizes. Measured on an RTX 5090 with llama.cpp
b12969 through the router's production flags (unified KV, q8_0 cache, MTP at depth 2, the BF16
projector), from the engine's own buffer lines:

- Qwen4-35B-A3B reserved at most 14.9 window-scaled compute bytes per microbatch token and context
  (64K to 486K, ``-ub`` 512 and 2048, weights on the GPU or experts on the CPU). Flash Next, the
  other qwen4exp model, reserved 24.0 at 64K with its experts on the CPU, and 46 on the build its
  price was measured on.
- Each QSA layer keeps one pooled cell for every four cells beside K and V: the KV lines read
  680 + 170 MiB at 64K. The file's header declares K and V only.
"""

from __future__ import annotations

import struct
from dataclasses import replace

from hermes_cli.local_runtime import catalog, presets
from hermes_cli.local_runtime.estimator import HardwareBudget, footprint_bytes, kv_dtype_factor

GIB = 1 << 30
MIB = 1 << 20
# A 32 GB card as the capacity probe budgets it (RTX 5090: 32,607 MiB less the desktop margin).
CARD_32GB = HardwareBudget(usable_vram_bytes=31113735046, total_device_bytes=34190917632,
                           ram_available_bytes=256 * GIB)
# nvidia-smi's rise loading Qwen4-35B-A3B UD-IQ4_XS at -c 65536 and -ub 512 with everything on the
# GPU, projector and MTP context included; it decoded at 171 and 177 tok/s.
MEASURED_64K = 23103 * MIB
# A card the staged stand-in below fits at the entry's measurement and not at the architecture's.
SMALL_CARD = HardwareBudget(usable_vram_bytes=int(3.5 * GIB), total_device_bytes=4 * GIB,
                            ram_available_bytes=64 * GIB)


def _gguf_str(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def _stage_qwen4exp(path) -> None:
    """Header-only GGUF v3: eight blocks, every fourth one full attention with 2 KV heads of
    256 + 256 dims, and one 16 MiB tensor."""
    arch = "qwen4exp"
    metadata = {"general.architecture": arch, f"{arch}.block_count": 8,
                f"{arch}.context_length": 1048576, f"{arch}.full_attention_interval": 4,
                f"{arch}.attention.head_count": 16, f"{arch}.attention.head_count_kv": 2,
                f"{arch}.attention.key_length": 256, f"{arch}.attention.value_length": 256}
    out = b"GGUF" + struct.pack("<IQQ", 3, 1, len(metadata))
    for key, value in metadata.items():
        out += _gguf_str(key)
        out += struct.pack("<I", 8) + _gguf_str(value) if isinstance(value, str) else struct.pack("<II", 4, value)
    out += _gguf_str("blk.0.attn_q.weight") + struct.pack("<IQIQ", 1, 4 << 20, 0, 0)
    path.write_bytes(out)


def _measured_entry():
    # No projector: the stand-in has no companion files on disk.
    return replace(catalog.catalog_by_id()["qwen4-35b-a3b"], mmproj=None)


def test_qwen4_35b_a3b_runs_on_a_32_gb_card_without_spilling_and_is_priced_as_measured():
    entry = catalog.catalog_by_id()["qwen4-35b-a3b"]

    plan = entry.launch_plan(entry.variants[0], CARD_32GB)
    priced = footprint_bytes(plan.profile, 65536, overhead_bytes=plan.overhead_bytes)

    assert plan.decision.window >= 65536 and not plan.decision.spilled
    assert MEASURED_64K <= priced <= MEASURED_64K * 1.1


def test_an_entry_without_a_measurement_pays_the_architectures_window_compute():
    measured = catalog.catalog_by_id()["qwen4-35b-a3b"]
    unmeasured = replace(measured, window_compute_bytes=0)

    def per_window_token(entry) -> int:
        return entry.launch_plan(entry.variants[0], CARD_32GB).profile.window_compute_per_token

    assert 0 < per_window_token(measured) < per_window_token(unmeasured)


def test_a_downloaded_catalog_model_is_planned_with_its_entrys_measurement(tmp_path, monkeypatch):
    """The file's header names only the architecture, so the preset takes the model's own figure
    from its entry: where the architecture's price spills, the measured one stays on the card."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    gguf = tmp_path / "model.gguf"
    _stage_qwen4exp(gguf)
    measured = _measured_entry()

    def planned(entry):
        monkeypatch.setattr(catalog, "entry_for_model", lambda model_id: entry)
        return presets.preset_for_model(gguf, SMALL_CARD, set())

    assert planned(replace(measured, window_compute_bytes=0)).spilled
    assert not planned(measured).spilled


def test_a_downloaded_catalog_model_keeps_the_per_layer_cache_its_entry_measured(tmp_path, monkeypatch):
    """The header gives K and V (2,048 bytes a token for each of the stand-in's two attention
    layers); the entry carries what the engine kept, pooled cells included."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    gguf = tmp_path / "model.gguf"
    _stage_qwen4exp(gguf)
    measured = _measured_entry()

    def footprint(entry) -> int:
        monkeypatch.setattr(catalog, "entry_for_model", lambda model_id: entry)
        return presets.resident_footprint(gguf, SMALL_CARD, 65536)

    extra = footprint(measured) - footprint(replace(measured, per_layer_f16=2048))
    # Two layers, at the q8_0 cache and with the MTP context's share on top.
    expected = 2 * (measured.per_layer_f16 - 2048) * kv_dtype_factor(True) * 1.2 * 65536

    assert measured.per_layer_f16 > 2048
    assert abs(extra - expected) <= 2
