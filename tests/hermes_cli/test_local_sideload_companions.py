"""Companions (vision projector, MTP head) for GGUFs the catalog does not know.

A model from "Find more models" or "Add model file" has no catalog entry, so nothing attached
its mmproj: it ran text-only, and a hand-added ``mmproj =`` line in presets.ini was wiped the
next time the router regenerated the file. Its companions now come from a declaration file
Hermes never regenerates, or from a co-located file whose name names the model.
"""

from __future__ import annotations

import asyncio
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


def _declare_fetched(model_id, kind, path):
    """Declare ``path`` as a companion the browsed fetch itself created, with its size/mtime record."""
    st = path.stat()
    sideload.declare(model_id, kind, path.name, fetched=(st.st_size, st.st_mtime_ns))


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
    other = _touch(sideloaded / "Other-Q4_K_M.gguf")
    sideload.declare(other.stem, "mmproj", "~no_such_user_hx/projector.gguf")  # a bad hand edit is skipped
    ini = tmp_path / "presets.ini"

    for _ in range(2):
        presets.generate_presets(sideloaded, UNIFIED_128, ini)
        written = presets.read_preset_decisions(ini)
        assert written[gguf.stem].keys["mmproj"] == str(projector)
    assert json.loads(sideload.sideload_assets_path().read_text(encoding="utf-8-sig"))[gguf.stem] == {"mmproj": str(projector)}
    # A file that no longer parses is the user's to fix: never overwritten.
    corrupt = b'{"mine": {"mmproj": "x.gguf"},}'
    sideload.sideload_assets_path().write_bytes(corrupt)
    sideload.declare("Another", "mmproj", "y.gguf")
    sideload.forget(gguf.stem)
    assert sideload.sideload_assets_path().read_bytes() == corrupt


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
    # With two models in the repo a generic projector could be either's: only a named one is taken.
    two = ["A-Q4_K_M.gguf", "B-Q4_K_M.gguf", "mmproj-F16.gguf"]
    assert sideload.pick_repo_companions(two + ["mmproj-A-BF16.gguf"], "A-Q4_K_M.gguf") == {"mmproj": "mmproj-A-BF16.gguf"}
    assert sideload.pick_repo_companions(two, "A-Q4_K_M.gguf") == {}
    assert sideload.pick_repo_companions(["sub/A-Q4_K_M.gguf", "mmproj-F16.gguf", "sub/mmproj-BF16.gguf"],
                                         "sub/A-Q4_K_M.gguf") == {"mmproj": "sub/mmproj-BF16.gguf"}
    # ggml-org's repos ship llama.cpp's default projector name, which names no model.
    assert sideload.pick_repo_companions(["gemma-3-4b-it-Q4_K_M.gguf", "mmproj-model-f16.gguf"],
                                         "gemma-3-4b-it-Q4_K_M.gguf") == {"mmproj": "mmproj-model-f16.gguf"}


@pytest.mark.parametrize("deleted, path, kept, declaration_kept", [
    ("Zed", "Zed.mmproj-F16.gguf", False, False),  # fetched for Zed, nobody else loads it: goes with it
    ("Orion", "Orion.custom.gguf", True, False),   # not a fetched name: the user's own file stays
    ("Qwen3.8-27B-UD-Q4_K_M", "mmproj-Qwen3.8-27B-BF16.gguf", False, True),  # a catalog delete, as on main
])
def test_deleting_a_model_takes_only_its_fetched_companions(sideloaded, monkeypatch, deleted, path, kept,
                                                            declaration_kept):
    """A sideloaded model's delete drops its file, declaration and fetched companions; a catalog
    delete is main's."""
    from hermes_cli.web_routers import local_models

    monkeypatch.setattr(local_models, "_refresh_runtime", lambda *a, **k: None)
    assets = bootstrap.assets_dir()
    for name in ("Zed", "Orion", "Qwen3.8-27B-UD-Q4_K_M", "Custom"):
        _touch(sideloaded / f"{name}.gguf")
    for name in ("Zed.mmproj-F16.gguf", "Orion.custom.gguf", "mmproj-Qwen3.8-27B-BF16.gguf"):
        _touch(assets / name)
    _declare_fetched("Zed", "mmproj", assets / "Zed.mmproj-F16.gguf")
    sideload.declare("Orion", "mmproj", "Orion.custom.gguf")
    sideload.declare("Custom", "mtp_head", "bad\0path")  # a hand edit no path can name: skipped, kept
    sideload.declare("Qwen3.8-27B-UD-Q4_K_M", "mmproj", "hand-written.gguf")

    asyncio.run(local_models.local_models_delete(deleted))

    assert not (sideloaded / f"{deleted}.gguf").exists()
    assert (assets / path).exists() is kept
    # A sideloaded model's declaration goes with it; a catalog delete leaves the file alone, as main.
    declared = sideload._load_raw() or {}
    assert (deleted in declared) is declaration_kept and "Custom" in declared


def test_a_fetched_projector_lent_to_another_quant_goes_with_the_last_user(sideloaded, monkeypatch):
    """Deleting the quant a projector was fetched for hands it to the quant still loading it
    (declared for it with the fetch record, the file itself unmoved); deleting that one takes it."""
    from hermes_cli.web_routers import local_models

    monkeypatch.setattr(local_models, "_refresh_runtime", lambda *a, **k: None)
    assets = bootstrap.assets_dir()
    _touch(sideloaded / "Zed-Q4_K_M.gguf")
    _touch(sideloaded / "Zed-Q8_0.gguf")
    projector = _touch(assets / "Zed-Q4_K_M.mmproj-F16.gguf")
    _declare_fetched("Zed-Q4_K_M", "mmproj", projector)

    asyncio.run(local_models.local_models_delete("Zed-Q4_K_M"))

    assert projector.exists()
    assert sideload.load_declared() == {"Zed-Q8_0": {"mmproj": "Zed-Q4_K_M.mmproj-F16.gguf"}}
    assert sideload.fetched_companions("Zed-Q8_0")["mmproj"][0] == projector

    asyncio.run(local_models.local_models_delete("Zed-Q8_0"))

    assert not projector.exists()
    assert sideload.load_declared() == {}


def test_a_fetched_projector_shared_by_two_models_survives_until_the_last_delete(sideloaded, monkeypatch):
    """Two remaining models declared on the same fetched file both keep it: the hand-over moves
    the declaration and record, never the file, so neither is left pointing at a renamed-away name."""
    from hermes_cli.web_routers import local_models

    monkeypatch.setattr(local_models, "_refresh_runtime", lambda *a, **k: None)
    assets = bootstrap.assets_dir()
    for name in ("Zed", "Yeti", "Xenon"):
        _touch(sideloaded / f"{name}.gguf")
    projector = _touch(assets / "Zed.mmproj-F16.gguf")
    _declare_fetched("Zed", "mmproj", projector)
    sideload.declare("Yeti", "mmproj", projector.name)
    sideload.declare("Xenon", "mmproj", projector.name)

    asyncio.run(local_models.local_models_delete("Zed"))

    assert projector.exists()
    assert sideload.declared_companion("Yeti", "mmproj") == projector
    assert sideload.declared_companion("Xenon", "mmproj") == projector

    asyncio.run(local_models.local_models_delete("Yeti"))

    assert projector.exists()
    assert sideload.declared_companion("Xenon", "mmproj") == projector

    asyncio.run(local_models.local_models_delete("Xenon"))

    assert not projector.exists()
    assert sideload.load_declared() == {}


def test_a_users_own_file_at_the_fetched_name_is_never_deleted(sideloaded, monkeypatch):
    """A file already at the fetched name when the fetch ran, and a fetched file the user later
    replaced, are the user's own: deleting the model leaves both."""
    from hermes_cli.local_runtime import hf_browse
    from hermes_cli.web_routers import local_models

    monkeypatch.setattr(local_models, "_refresh_runtime", lambda *a, **k: None)
    monkeypatch.setattr(hf_browse, "list_repo_tree", lambda repo: [{"path": "Zed.gguf"}, {"path": "mmproj-F16.gguf"}])
    assets = bootstrap.assets_dir()
    _touch(sideloaded / "Zed.gguf")
    mine = _touch(assets / "Zed.mmproj-F16.gguf", size=7)
    # The downloader accepts the file already there; the fetch creates nothing.
    monkeypatch.setattr(local_models, "_download_optional", lambda job, plan: True)
    local_models._fetch_browsed_companions(local_models._job("model-download", "Zed"), "org/Zed", "Zed.gguf", "Zed")
    assert sideload.load_declared() == {"Zed": {"mmproj": "Zed.mmproj-F16.gguf"}}
    assert sideload.fetched_companions("Zed") == {}

    asyncio.run(local_models.local_models_delete("Zed"))

    assert mine.exists()

    # Fetched by Hermes, then replaced by the user's own projector at the same path.
    _touch(sideloaded / "Yeti.gguf")
    fetched = _touch(assets / "Yeti.mmproj-F16.gguf", size=7)
    _declare_fetched("Yeti", "mmproj", fetched)
    fetched.write_bytes(b"\1" * 9)

    asyncio.run(local_models.local_models_delete("Yeti"))

    assert fetched.read_bytes() == b"\1" * 9


def test_deleting_a_browsed_model_takes_its_fetched_head_not_the_users_projector(sideloaded, monkeypatch, tmp_path):
    """The fetched MTP head (relative fetched name) goes; a projector declared by absolute
    path is the user's own and stays, wherever it lives."""
    from hermes_cli.web_routers import local_models

    monkeypatch.setattr(local_models, "_refresh_runtime", lambda *a, **k: None)
    assets = bootstrap.assets_dir()
    _touch(sideloaded / "Browsed.gguf")
    _declare_fetched("Browsed", "mtp_head", _touch(assets / "Browsed.mtp-Browsed-Q8_0.gguf"))
    mine = _touch(tmp_path / "my-mmproj.gguf")
    sideload.declare("Browsed", "mmproj", mine)

    asyncio.run(local_models.local_models_delete("Browsed"))

    assert not (assets / "Browsed.mtp-Browsed-Q8_0.gguf").exists()
    assert mine.exists()
    assert sideload.load_declared() == {}


def test_a_companion_landing_after_its_model_was_deleted_is_not_declared(sideloaded, monkeypatch):
    from hermes_cli.local_runtime import hf_browse
    from hermes_cli.web_routers import local_models

    monkeypatch.setattr(hf_browse, "list_repo_tree", lambda repo: [{"path": "Gone.gguf"}, {"path": "mmproj-F16.gguf"}])
    monkeypatch.setattr(local_models, "_download_optional", lambda job, plan: [_touch(d) for _, d, _ in plan])
    model = _touch(sideloaded / "Gone.gguf")

    def fetch():
        local_models._fetch_browsed_companions(local_models._job("model-download", "Gone"), "org/Gone", "Gone.gguf", "Gone")

    fetch()
    assert sideload.load_declared()["Gone"] == {"mmproj": "Gone.mmproj-F16.gguf"}
    sideload.forget("Gone")
    model.unlink()  # the delete landed while the transfer ran
    fetch()
    assert "Gone" not in sideload.load_declared()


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
