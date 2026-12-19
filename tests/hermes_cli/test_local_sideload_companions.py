"""Companions (vision projector, MTP head) for GGUFs the catalog does not know.

A model from "Find more models" or "Add model file" has no catalog entry, so nothing attached
its mmproj: it ran text-only, and a hand-added ``mmproj =`` line in presets.ini was wiped the
next time the router regenerated the file. Its companions now come from a declaration file
Hermes never regenerates, or from a co-located file whose name names the model.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.local_runtime import bootstrap, capabilities, catalog, presets, sideload
from hermes_cli.local_runtime.catalog import AssetFile, CatalogEntry, QuantVariant
from hermes_cli.local_runtime.estimator import HardwareBudget

GIB = 1 << 30
UNIFIED_128 = HardwareBudget(usable_vram_bytes=int(128 * GIB * 0.8), total_device_bytes=128 * GIB,
                             ram_available_bytes=0, uma=True)

MODEL = "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
PROJECTOR = "mmproj-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf"

_BUILD = QuantVariant(quant="Q4_K_M", files=(AssetFile("m/Shape-Q4_K_M.gguf", 20 * GIB),))
_SHAPE = CatalogEntry(
    id="shape", display_name="Shape", description="", repo="org/Shape-GGUF", variants=(_BUILD,),
    n_ctx_train=262144, full_layers=12, recurrent_layers=36, per_layer_f16=2048, moe=True,
    n_vocab=248320)


@pytest.fixture
def sideloaded(monkeypatch):
    """Every staged file reads as an uncatalogued model with a plausible header."""
    monkeypatch.setattr(catalog, "entry_for_model", lambda model_id: None)
    monkeypatch.setattr(presets, "read_gguf_header", lambda p: SimpleNamespace(sampling_defaults={}))
    monkeypatch.setattr(presets, "profile_from_gguf", lambda h: _SHAPE.profile(_BUILD))
    models = bootstrap.models_dir()
    models.mkdir(parents=True, exist_ok=True)
    return models


def _write_gguf(path, metadata: dict):
    """Minimal GGUF v3 header with uint32/string metadata and no tensors."""
    def text(v: str) -> bytes:
        return struct.pack("<Q", len(v.encode())) + v.encode()

    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata))
    for key, value in metadata.items():
        out += text(key) + (struct.pack("<I", 8) + text(value) if isinstance(value, str)
                            else struct.pack("<II", 4, value))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


def _model(path, width):
    return _write_gguf(path, {"general.architecture": "qwen35", "qwen35.embedding_length": width})


def _projector(path, width):
    return _write_gguf(path, {"general.architecture": "clip", "clip.vision.projection_dim": width,
                              "clip.vision.embedding_length": 1152})


def _touch(path, size=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\0" * size)
    return path


def test_a_companion_beside_the_models_is_not_listed_as_a_model(sideloaded):
    _touch(sideloaded / MODEL)
    _touch(sideloaded / PROJECTOR)
    _touch(sideloaded / "mtp-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf")

    assert [p.name for p in bootstrap.staged_in(sideloaded)] == [MODEL]


def test_a_colocated_projector_attaches_only_to_the_model_it_names_or_unambiguously(sideloaded):
    gguf = _touch(sideloaded / MODEL)
    _touch(sideloaded / "mmproj-F16.gguf")
    assert presets.preset_for_model(gguf, UNIFIED_128, set()).keys["mmproj"].endswith("mmproj-F16.gguf")

    # A second model makes the generic projector ambiguous; another model's projector never fits.
    _touch(sideloaded / "Other-Model-Q4_K_M.gguf")
    _touch(sideloaded / "mmproj-Other-Model-f16.gguf")
    assert "mmproj" not in presets.preset_for_model(gguf, UNIFIED_128, set()).keys
    projector = _touch(sideloaded / PROJECTOR, size=4096)
    assert presets.preset_for_model(gguf, UNIFIED_128, set()).keys["mmproj"] == str(projector)
    assert presets._companions(None, gguf).nbytes == 4096


def test_a_declared_projector_survives_every_regeneration(sideloaded, tmp_path):
    gguf = _touch(sideloaded / MODEL)
    projector = _touch(tmp_path / "elsewhere" / "vision.gguf")
    sideload.declare(gguf.stem, "mmproj", projector)
    ini = tmp_path / "presets.ini"

    for _ in range(2):
        presets.generate_presets(sideloaded, UNIFIED_128, ini)
        written = presets.read_preset_decisions(ini)
        assert written[gguf.stem].keys["mmproj"] == str(projector)
    assert json.loads(sideload.sideload_assets_path().read_text(encoding="utf-8-sig"))[gguf.stem] == {"mmproj": str(projector)}


def test_an_mtp_head_beside_a_sideloaded_model_turns_mtp_on(sideloaded):
    gguf = _touch(sideloaded / MODEL)
    before = presets.preset_for_model(gguf, UNIFIED_128, set())
    head = _touch(sideloaded / "mtp-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf")

    after = presets.preset_for_model(gguf, UNIFIED_128, set())

    assert "spec-type" not in before.keys and "model-draft" not in before.keys
    assert after.keys["model-draft"] == str(head)
    assert after.keys["spec-type"] == "draft-mtp"
    assert after.keys["backend-sampling"] == "on"


def test_add_model_file_declares_the_companions_beside_the_original(sideloaded, tmp_path):
    src_dir = tmp_path / "downloads" / "qwen"
    src = _touch(src_dir / MODEL)
    projector = _touch(src_dir / "mmproj-F16.gguf")

    found = sideload.adopt_beside(src, src.stem)

    assert found == {"mmproj": projector}
    assert sideload.declared_companion(src.stem, "mmproj") == projector.resolve()


def test_browsing_picks_one_projector_and_head_for_the_chosen_model():
    listing = ["Model-Q4_K_M.gguf", "Model-Q8_0.gguf", "mmproj-Model-BF16.gguf",
               "mmproj-Model-F16.gguf", "mmproj-Model-F32.gguf", "mtp-Model-Q8_0.gguf", "README.md"]
    assert sideload.pick_repo_companions(listing, "Model-Q4_K_M.gguf") == {
        "mmproj": "mmproj-Model-F16.gguf", "mtp_head": "mtp-Model-Q8_0.gguf"}
    assert sideload.pick_repo_companions(["A-Q4_K_M.gguf", "mmproj-B-F16.gguf"], "A-Q4_K_M.gguf") == {}
    assert sideload.pick_repo_companions(["sub/A-Q4_K_M.gguf", "mmproj-F16.gguf", "sub/mmproj-BF16.gguf"],
                                         "sub/A-Q4_K_M.gguf") == {"mmproj": "sub/mmproj-BF16.gguf"}
    # ggml-org's repos ship llama.cpp's default projector name, which names no model.
    assert sideload.pick_repo_companions(["gemma-3-4b-it-Q4_K_M.gguf", "mmproj-model-f16.gguf"],
                                         "gemma-3-4b-it-Q4_K_M.gguf") == {"mmproj": "mmproj-model-f16.gguf"}


def test_deleting_a_model_takes_only_the_companions_hermes_fetched_for_it(sideloaded, tmp_path):
    fetched = _touch(bootstrap.assets_dir() / "a.mmproj-F16.gguf")
    shared = _touch(bootstrap.assets_dir() / "a.mtp-Q8_0.gguf")
    # A catalog model's projector in assets/, declared by hand for a finetune of it.
    catalogs = _touch(bootstrap.assets_dir() / "mmproj-Qwen3.8-27B-BF16.gguf")
    users_own = _touch(tmp_path / "keep" / "mmproj.gguf")
    sideload.declare("a", "mmproj", fetched.name)
    sideload.declare("a", "mtp_head", shared.name)
    sideload.declare("b", "mtp_head", shared.name)
    sideload.declare("c", "mmproj", users_own)
    sideload.declare("d", "mmproj", catalogs.name)

    assert sideload.forget("a") == [fetched]
    assert sideload.forget("c") == []
    assert sideload.forget("d") == []
    assert set(sideload.load_declared()) == {"b"}


def test_a_sideloaded_model_with_a_projector_reports_vision(sideloaded, monkeypatch):
    gguf = _touch(sideloaded / MODEL)
    monkeypatch.setattr(capabilities, "_props_modalities", lambda model_id: None)
    assert capabilities.managed_model_supports_vision(gguf.stem) is None
    _touch(sideloaded / PROJECTOR)
    assert capabilities.managed_model_supports_vision(gguf.stem) is True


def test_a_projector_of_another_width_is_skipped_rather_than_breaking_the_load(sideloaded):
    """llama.cpp refuses a projector whose output width differs from the model's embedding
    width, and the model then fails to load at all. A co-located one that cannot fit is skipped."""
    gguf = _model(sideloaded / MODEL, 2048)
    _projector(sideloaded / "mmproj-F16.gguf", 4096)
    assert "mmproj" not in presets.preset_for_model(gguf, UNIFIED_128, set()).keys

    fitting = _projector(sideloaded / "mmproj-BF16.gguf", 2048)
    assert presets.preset_for_model(gguf, UNIFIED_128, set()).keys["mmproj"] == str(fitting)
