"""SDK import fallback uses the real import system and exact PM feature mapping."""
import importlib
import os
import sys
import types
from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest

import pm
from tools import tts_tool


@pytest.fixture(autouse=True)
def _drop_modules_imported_from_tmp(tmp_path_factory):
    """Take back every module the test imported out of the pytest tmp tree.

    Importing a fake package installs module objects the import system owns, so ``monkeypatch``
    never recorded them and cannot restore them: the entry outlives the test and makes every
    later ``pm.extras.available()`` call in the process read the SDK as installed.

    Provenance is the rule, not a list the test has to remember to extend. A forgotten
    declaration is invisible — nothing can assert on a cleanup that never ran — so the previous
    opt-in shape decayed silently the first time someone added a test without it.
    """
    before = set(sys.modules)
    tmp_root = str(tmp_path_factory.getbasetemp())
    try:
        yield
    finally:
        _purge_modules_imported_from_tmp(before, tmp_root)


def _purge_modules_imported_from_tmp(before: set[str], tmp_root: str) -> list[str]:
    """Drop added ``sys.modules`` entries whose ``__file__`` lives under ``tmp_root``."""
    prefix = os.path.join(os.path.realpath(tmp_root), "")
    purged: list[str] = []
    for name in sorted(set(sys.modules) - before):
        origin = getattr(sys.modules.get(name), "__file__", None)
        if origin and os.path.realpath(origin).startswith(prefix):
            del sys.modules[name]
            purged.append(name)
    return purged


@pytest.mark.parametrize("importer,module,attribute,feature", [
    (tts_tool._import_edge_tts, "edge_tts", None, "edge-tts"),
    (tts_tool._import_elevenlabs, "elevenlabs.client", "ElevenLabs", "tts-premium"),
    (tts_tool._import_mistral_client, "mistralai.client", "Mistral", "mistral"),
])
@pytest.mark.parametrize("missing,install_fails", [(False, False), (False, True), (True, True)])
def test_sdk_import_fallback(tmp_path, monkeypatch, importer, module, attribute, feature, missing, install_fails):
    parts = module.split(".")
    for name in list(sys.modules):
        if name == parts[0] or name.startswith(parts[0] + "."):
            monkeypatch.delitem(sys.modules, name)
    if missing:
        monkeypatch.setitem(sys.modules, parts[0], None)
    else:
        package = tmp_path / parts[0]
        package.mkdir()
        (package / "__init__.py").write_text("marker = 'installed outside venv'\n", encoding="utf-8")
        if attribute:
            (package / "client.py").write_text(f"class {attribute}: pass\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
    ensure = MagicMock(side_effect=pm.InstallError(feature, "fixture refusal") if install_fails else None)
    monkeypatch.setattr(pm, "ensure_import", ensure)
    with pytest.raises(ImportError) if missing else nullcontext():
        result = importer()
        loaded = importlib.import_module(module)
        assert result is (getattr(loaded, attribute) if attribute else loaded)
        assert str(tmp_path) in loaded.__file__
    ensure.assert_called_once_with(feature)


def test_mistral_stt_fallback_reads_audio_and_requires_key(tmp_path, monkeypatch):
    from speech.transcription import transcriber as transcription_tools

    audio = tmp_path / "speech.wav"
    audio.write_bytes(b"fixture-audio")
    calls = []

    def complete(**kwargs):
        calls.append((kwargs["model"], kwargs["file"]["content"].read()))
        return {"text": "hello"}

    client = MagicMock()
    client.return_value.__enter__.return_value.audio.transcriptions.complete.side_effect = complete
    module = type(sys)("mistralai.client")
    module.Mistral = client
    monkeypatch.setitem(sys.modules, "mistralai.client", module)
    ensure = MagicMock(side_effect=pm.InstallError("mistral", "fixture refusal"))
    monkeypatch.setattr(pm, "ensure_import", ensure)
    monkeypatch.setattr(transcription_tools, "_resolve_provider_key", lambda *a: "test-key")
    result = transcription_tools._transcribe_mistral(str(audio), "fixture-model")
    assert result["success"] and result["transcript"] == "hello"
    assert calls == [("fixture-model", b"fixture-audio")]
    client.assert_called_once_with(api_key="test-key")
    ensure.assert_called_once_with("mistral")
    monkeypatch.setattr(transcription_tools, "_resolve_provider_key", lambda *a: "")
    assert "MISTRAL_API_KEY not set" in transcription_tools._transcribe_mistral(str(audio), "fixture-model")["error"]
    assert len(calls) == 1


def test_tmp_import_teardown_is_not_opt_in(request):
    """The teardown must run for tests that declare nothing; that was the whole defect."""
    assert "_drop_modules_imported_from_tmp" in request.fixturenames


def test_teardown_drops_modules_imported_out_of_the_tmp_tree(tmp_path, monkeypatch):
    """A fake SDK imported from ``tmp_path`` goes back out without anything naming it."""
    package = tmp_path / "edge_tts_provenance"
    package.mkdir()
    (package / "__init__.py").write_text("marker = 'installed outside venv'\n", encoding="utf-8")
    before = set(sys.modules)
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.import_module("edge_tts_provenance")
    assert "edge_tts_provenance" in sys.modules

    purged = _purge_modules_imported_from_tmp(before, str(tmp_path))

    assert purged == ["edge_tts_provenance"]
    assert "edge_tts_provenance" not in sys.modules


def test_teardown_keeps_modules_that_live_outside_the_tmp_tree(tmp_path, monkeypatch):
    """Provenance must not reach into the repo, the venv or the stdlib."""
    outside = types.ModuleType("_hermes_outside_tmp_probe")
    outside.__file__ = "/usr/lib/python3/site.py"
    monkeypatch.setitem(sys.modules, "_hermes_outside_tmp_probe", outside)

    assert _purge_modules_imported_from_tmp(set(), str(tmp_path)) == []
    assert "_hermes_outside_tmp_probe" in sys.modules


_UNDECLARED_SDK_IMPORTED: list[str] = []


def test_an_undeclared_tmp_import_is_undone_by_the_next_test(tmp_path, monkeypatch):
    """A test that imports a fake SDK and declares nothing at all must not leak it onward.

    The three tests above call the helper directly, so they pin what the purge *does* but not
    that the autouse fixture ever *calls* it: wire the purge to a root that never matches and
    they stay green. This pair pins the wiring end to end — the import happens with no
    declaration, and the next test in the file is the witness. Delete the purge call, or point
    it at the wrong root, and ``test_the_undeclared_import_did_not_outlive_its_test`` fails.
    """
    package = tmp_path / "undeclared_fake_sdk"
    package.mkdir()
    (package / "__init__.py").write_text("marker = 'installed outside venv'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))

    importlib.import_module("undeclared_fake_sdk")
    assert "undeclared_fake_sdk" in sys.modules
    _UNDECLARED_SDK_IMPORTED.append("undeclared_fake_sdk")


def test_the_undeclared_import_did_not_outlive_its_test():
    """Witness for the test above; skipped when run on its own so it can never pass vacuously."""
    if not _UNDECLARED_SDK_IMPORTED:
        pytest.skip("needs the preceding test to import the fake SDK first")
    leaked = [name for name in _UNDECLARED_SDK_IMPORTED if name in sys.modules]
    assert leaked == [], f"fake SDK outlived the test that imported it: {leaked}"
