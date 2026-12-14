"""A looped transformer is priced by the engine's cache slots, not the file's blocks.

inkling2_loop runs blocks [loop.start, loop.end) loop.count times with shared weights. llama.cpp
(src/models/inkling2-loop.cpp) expands the model to n_block + (count - 1) * (end - start) cache
slots, each with its own KV, so pricing the file's blocks alone misses the extra passes' KV.
Round-tripped through the real binary parser.
"""

from __future__ import annotations

import struct
from pathlib import Path

from hermes_cli.local_runtime.estimator import LayerKind, ctx_bytes, profile_from_gguf
from hermes_cli.local_runtime.gguf import read_gguf_header

_STRING, _ARRAY, _U32, _BOOL = 8, 9, 4, 7
_SCALAR_FMT = {_U32: "<I", _BOOL: "<?"}
_ARCH = "inkling2_loop"


def _pack_value(vtype: int, value) -> bytes:
    if vtype == _STRING:
        raw = value.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw
    if vtype == _ARRAY:
        etype, items = value
        return struct.pack("<IQ", etype, len(items)) + b"".join(_pack_value(etype, i) for i in items)
    return struct.pack(_SCALAR_FMT[vtype], value)


def _write_gguf(path: Path, metadata: dict) -> None:
    body = b"".join(struct.pack("<Q", len(k.encode())) + k.encode() + struct.pack("<I", vt) +
                    _pack_value(vt, v) for k, (vt, v) in metadata.items())
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata)) + body)


def _metadata(**loop) -> dict:
    # Six blocks, full attention at 2 and 5; the rest slide over a 1024-token window.
    meta = {
        "general.architecture": (_STRING, _ARCH),
        f"{_ARCH}.block_count": (_U32, 6),
        f"{_ARCH}.context_length": (_U32, 1048576),
        f"{_ARCH}.attention.head_count_kv": (_ARRAY, (_U32, [8] * 6)),
        f"{_ARCH}.attention.key_length": (_U32, 128),
        f"{_ARCH}.attention.value_length": (_U32, 128),
        f"{_ARCH}.attention.sliding_window": (_U32, 1024),
        f"{_ARCH}.attention.sliding_window_pattern": (
            _ARRAY, (_BOOL, [True, True, False, True, True, False])),
    }
    meta.update({f"{_ARCH}.loop.{k}": (_U32, v) for k, v in loop.items()})
    return meta


def test_each_extra_loop_pass_keeps_its_own_kv(tmp_path):
    path = tmp_path / "loop.gguf"
    _write_gguf(path, _metadata(start=1, end=4, count=3))
    profile = profile_from_gguf(read_gguf_header(path))

    kinds = [kind for kind, _ in profile.layers]
    assert len(kinds) == 6 + (3 - 1) * (4 - 1)
    # Block 2 (full) sits in the loop core, so it gets two more slots; block 5 does not.
    assert kinds.count(LayerKind.FULL) == 2 + 2
    assert kinds.count(LayerKind.SWA) == 4 + 2 * 2

    single = tmp_path / "plain.gguf"
    _write_gguf(single, _metadata())
    plain = profile_from_gguf(read_gguf_header(single))
    window = 131072
    full_layer = plain.layers[2][1]
    assert (ctx_bytes(profile, window, flash_attention=False)
            - ctx_bytes(plain, window, flash_attention=False)
            == 2 * full_layer * window + 4 * full_layer * 1024)


def test_a_file_without_a_valid_loop_keeps_one_slot_per_block(tmp_path):
    for loop in ({}, {"start": 1, "end": 4, "count": 1}, {"start": 4, "end": 9, "count": 3}):
        path = tmp_path / "m.gguf"
        _write_gguf(path, _metadata(**loop))
        assert len(profile_from_gguf(read_gguf_header(path)).layers) == 6, loop
