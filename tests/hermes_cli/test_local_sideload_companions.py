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


def test_names_tell_a_companion_from_a_model():
    assert sideload.companion_kind(PROJECTOR) == "mmproj"
    assert sideload.companion_kind("Qwen3.6-VL-mmproj-BF16.gguf") == "mmproj"
    assert sideload.companion_kind("mtp-Qwen3.8-Flash-Next-Q8_0.gguf") == "mtp_head"
    assert sideload.companion_kind(MODEL) is None
    # A model whose name mentions its built-in MTP layers is still a model, and so is one whose
    # name merely starts with those letters when no model it could belong to sits beside it.
    assert sideload.companion_kind("Qwen3.6-27B-MTP-Q4_K_M.gguf") is None
    assert not sideload.is_companion_file("mtp-fit.gguf", [Path("mtp-fit.gguf")])
    assert sideload.is_companion_file("mtp-Fit-Q8_0.gguf", [Path("mtp-Fit-Q8_0.gguf"), Path("Fit-Q4_K_M.gguf")])
    assert sideload.name_base(PROJECTOR) == sideload.name_base(MODEL) != ""
    assert sideload.name_base("mmproj-F16.gguf") == ""
    assert sideload.name_base("Big-UD-Q4_K_XL-00001-of-00003.gguf") == sideload.name_base("mmproj-Big-BF16.gguf")


def test_a_companion_beside_the_models_is_not_listed_as_a_model(sideloaded):
    _touch(sideloaded / MODEL)
    _touch(sideloaded / PROJECTOR)
    _touch(sideloaded / "mtp-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf")

    assert [p.name for p in bootstrap.staged_in(sideloaded)] == [MODEL]


def test_a_projector_named_for_the_model_is_attached_and_priced(sideloaded):
    gguf = _touch(sideloaded / MODEL)
    _touch(sideloaded / "Other-Model-Q4_K_M.gguf")
    without = presets.preset_for_model(gguf, UNIFIED_128, set())
    projector = _touch(sideloaded / PROJECTOR, size=4096)
    _touch(sideloaded / "mmproj-Other-Model-f16.gguf")

    entry = presets.preset_for_model(gguf, UNIFIED_128, set())

    assert "mmproj" not in without.keys
    assert entry.keys["mmproj"] == str(projector)
    assert presets._companions(None, gguf).nbytes == 4096


def test_a_generic_projector_attaches_only_where_one_model_could_own_it(sideloaded, tmp_path):
    gguf = _touch(sideloaded / MODEL)
    _touch(sideloaded / "mmproj-F16.gguf")
    assert presets.preset_for_model(gguf, UNIFIED_128, set()).keys["mmproj"].endswith("mmproj-F16.gguf")

    _touch(sideloaded / "Other-Model-Q4_K_M.gguf")
    assert "mmproj" not in presets.preset_for_model(gguf, UNIFIED_128, set()).keys


def test_a_declared_projector_survives_every_regeneration(sideloaded, tmp_path):
    gguf = _touch(sideloaded / MODEL)
    projector = _touch(tmp_path / "elsewhere" / "vision.gguf")
    sideload.declare(gguf.stem, "mmproj", projector)
    ini = tmp_path / "presets.ini"

    for _ in range(2):
        presets.generate_presets(sideloaded, UNIFIED_128, ini)
        written = presets.read_preset_decisions(ini)
        assert written[gguf.stem].keys["mmproj"] == str(projector)
    assert json.loads(sideload.sideload_assets_path().read_text())[gguf.stem] == {"mmproj": str(projector)}


def test_a_declared_name_resolves_in_assets_and_a_missing_one_is_ignored(sideloaded):
    gguf = _touch(sideloaded / MODEL)
    sideload.declare(gguf.stem, "mmproj", "gone.gguf")
    assert "mmproj" not in presets.preset_for_model(gguf, UNIFIED_128, set()).keys

    projector = _touch(bootstrap.assets_dir() / "gone.gguf")
    assert presets.preset_for_model(gguf, UNIFIED_128, set()).keys["mmproj"] == str(projector)


def test_a_malformed_declaration_file_reads_as_empty(sideloaded):
    path = sideload.sideload_assets_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    assert sideload.load_declared() == {}
    path.write_text(json.dumps({"m": {"mmproj": "a.gguf", "unknown": "x"}, "n": "flat"}))
    assert sideload.load_declared() == {"m": {"mmproj": "a.gguf"}}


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


def test_a_named_projector_is_checked_too_and_the_fitting_one_wins(sideloaded):
    gguf = _model(sideloaded / MODEL, 2048)
    _projector(sideloaded / PROJECTOR, 5120)
    fitting = _projector(sideloaded / PROJECTOR.replace("-f16", "-bf16"), 2048)

    assert presets.preset_for_model(gguf, UNIFIED_128, set()).keys["mmproj"] == str(fitting)


def test_an_mtp_head_of_another_width_is_skipped(sideloaded):
    gguf = _model(sideloaded / MODEL, 2048)
    _model(sideloaded / "mtp-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q8_0.gguf", 4096)
    assert "model-draft" not in presets.preset_for_model(gguf, UNIFIED_128, set()).keys


def test_widths_come_from_the_header_and_unknown_ones_do_not_block(tmp_path):
    assert sideload.embedding_width(_projector(tmp_path / "p.gguf", 2048), "mmproj") == 2048
    assert sideload.embedding_width(_model(tmp_path / "m.gguf", 4096), None) == 4096
    # A projector that records no projection dim, or a file that is not a GGUF, is unknown.
    bare = _write_gguf(tmp_path / "bare.gguf", {"general.architecture": "clip"})
    assert sideload.embedding_width(bare, "mmproj") is None
    assert sideload.embedding_width(_touch(tmp_path / "junk.gguf", 8), None) is None
    assert sideload.fits_model(bare, "mmproj", tmp_path / "m.gguf")


def test_a_declared_projector_is_the_users_choice_and_is_not_second_guessed(sideloaded, tmp_path):
    gguf = _model(sideloaded / MODEL, 2048)
    declared = _projector(tmp_path / "mine" / "vision.gguf", 4096)
    sideload.declare(gguf.stem, "mmproj", declared)

    assert presets.preset_for_model(gguf, UNIFIED_128, set()).keys["mmproj"] == str(declared)
