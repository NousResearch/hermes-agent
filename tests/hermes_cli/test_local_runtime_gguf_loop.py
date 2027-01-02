"""A looped model keeps a cache for every pass over its loop, and the planner prices each one.

Inkling 2 Mini's file declares 24 layers and a loop over layers 6 to 17 that runs three times.
llama.cpp b12969 gives every pass after the first its own cache slots: its load log reports 8
full-attention layers at 136.00 MiB per 8,192 cells of q8_0 cache, and 40 sliding-window layers.
"""

from __future__ import annotations

from hermes_cli.local_runtime.estimator import LayerKind, ctx_bytes, profile_from_gguf
from hermes_cli.local_runtime.gguf import GGUFHeader

_ARCH = "inkling2_loop"
_MIB = 1 << 20


def _header(**loop) -> GGUFHeader:
    metadata = {
        "general.architecture": _ARCH,
        f"{_ARCH}.block_count": 24,
        f"{_ARCH}.context_length": 1048576,
        f"{_ARCH}.attention.head_count_kv": [8] * 24,
        f"{_ARCH}.attention.key_length": 128,
        f"{_ARCH}.attention.value_length": 128,
        f"{_ARCH}.attention.key_length_swa": 128,
        f"{_ARCH}.attention.value_length_swa": 128,
        f"{_ARCH}.attention.sliding_window": 1024,
        # Five sliding-window layers, then one full-attention layer, four times over.
        f"{_ARCH}.attention.sliding_window_pattern": [True, True, True, True, True, False] * 4,
        **{f"{_ARCH}.loop.{key}": value for key, value in loop.items()},
    }
    return GGUFHeader(path="looped.gguf", version=3, metadata=metadata)


def _kinds(profile) -> dict:
    kinds = [kind for kind, _ in profile.layers]
    return {kind: kinds.count(kind) for kind in (LayerKind.FULL, LayerKind.SWA)}


def test_each_pass_over_the_loop_keeps_its_own_cache():
    profile = profile_from_gguf(_header(start=6, end=18, count=3))

    assert _kinds(profile) == {LayerKind.FULL: 8, LayerKind.SWA: 40}
    # The sliding-window caches stop growing at their window, so the difference between two
    # windows is the full-attention cache alone: the engine's 136 MiB per 8,192 cells.
    assert ctx_bytes(profile, 16384) - ctx_bytes(profile, 8192) == 136 * _MIB


def test_a_file_without_a_loop_counts_each_layer_once():
    profile = profile_from_gguf(_header())

    assert _kinds(profile) == {LayerKind.FULL: 4, LayerKind.SWA: 20}
    assert ctx_bytes(profile, 16384) - ctx_bytes(profile, 8192) == 68 * _MIB
