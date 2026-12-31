"""NemoChonk Nano is a 1M-context hybrid whose attention cache is K and V plus the indexer's keys.

Measured on an M5 Max (128 GB unified memory, Metal) with llama.cpp b13518 through the preset's
posture (q8_0 cache, flash attention on, 8 full-attention layers of 40), from the engine's own
buffer lines:

- llama_kv_cache: 544 MiB for 131,072 cells at q8_0 (K 272 + V 272) plus a second K-only cache of
  136 MiB for the sparse-attention indexer, over 8 layers. That is 680 B a token a layer at q8_0
  against the 544 the header declares as K and V (1,024 f16 bytes): the indexer keeps 256 f16 bytes
  a token beside every full layer.
- The window-scaled compute buffers reserved at most 11.9 bytes per microbatch token per window
  token and context across 64K and 128K at ``-ub`` 512 and 2048 (device and host summed), the same
  with the MTP head loaded as a second context and with one slot as with four.
"""

from __future__ import annotations

from hermes_cli.local_runtime import catalog
from hermes_cli.local_runtime.estimator import HardwareBudget

GIB = 1 << 30
# A 128 GB unified-memory Mac as the capacity probe budgets it (80% pool).
UNIFIED_128 = HardwareBudget(usable_vram_bytes=int(128 * GIB * 0.80), total_device_bytes=128 * GIB,
                             ram_available_bytes=0, uma=True)


def test_the_entry_prices_the_indexer_keys_beside_k_and_v():
    entry = catalog.catalog_by_id()["nemochonk-nano"]
    # 2 * 1 KV head * 256 dims * 2 f16 bytes = 1,024 for K and V; the indexer adds 256.
    assert entry.per_layer_f16 == 1280
    assert entry.full_layers == 8 and entry.recurrent_layers == 32


def test_a_128_gb_unified_machine_runs_it_resident_at_the_native_window():
    entry = catalog.catalog_by_id()["nemochonk-nano"]
    plan = entry.launch_plan(entry.variants[0], UNIFIED_128)
    assert plan.decision.window == 1048576 and not plan.decision.spilled


def test_the_compute_rate_is_the_measured_one():
    entry = catalog.catalog_by_id()["nemochonk-nano"]
    assert entry.window_compute_bytes == 12
