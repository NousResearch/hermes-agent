"""A dependency stamp that drifted from the tree must not flip a working provider to unavailable."""

from hermes_cli import web_server_memory as wsm


def _stub_manifest(monkeypatch, *, inputs):
    monkeypatch.setattr(
        wsm,
        "_memory_provider_setup_manifest",
        lambda name: (
            {
                "pip_dependencies": [],
                "python_dependencies_declared": bool(inputs),
                "external_dependencies": [],
                "required_env": [],
            },
            inputs,
        ),
    )


def _stub_external_ok(monkeypatch):
    monkeypatch.setattr(
        wsm, "_memory_provider_external_dependencies_installed", lambda setup: True
    )


def test_drifted_stamp_falls_back_to_runtime_importability(monkeypatch):
    """PM says not current, but the provider imports here: report it ready (#168059)."""
    _stub_manifest(monkeypatch, inputs={"extras": [], "plugins": None})
    monkeypatch.setattr("pm.venv_is_current", lambda **kwargs: False)
    monkeypatch.setattr(wsm, "_memory_provider_loadable", lambda name: True)
    _stub_external_ok(monkeypatch)

    info = wsm._memory_provider_setup_info("mnemosyne")

    assert info["dependencies_installed"] is True


def test_unimportable_provider_stays_unavailable(monkeypatch):
    """A provider that neither matches the stamp nor imports is still unavailable."""
    _stub_manifest(monkeypatch, inputs={"extras": [], "plugins": None})
    monkeypatch.setattr("pm.venv_is_current", lambda **kwargs: False)
    monkeypatch.setattr(wsm, "_memory_provider_loadable", lambda name: False)
    _stub_external_ok(monkeypatch)

    info = wsm._memory_provider_setup_info("mnemosyne")

    assert info["dependencies_installed"] is False


def test_matching_stamp_does_not_probe_import(monkeypatch):
    """The fallback must not run when the recorded state agrees with the tree."""
    _stub_manifest(monkeypatch, inputs={"extras": [], "plugins": None})
    monkeypatch.setattr("pm.venv_is_current", lambda **kwargs: True)

    def _explode(name):
        raise AssertionError("import probe should not run for a current stamp")

    monkeypatch.setattr(wsm, "_memory_provider_loadable", _explode)
    _stub_external_ok(monkeypatch)

    info = wsm._memory_provider_setup_info("mnemosyne")

    assert info["dependencies_installed"] is True


def test_no_declared_inputs_is_ready_without_probe(monkeypatch):
    """A provider that declares no dependencies never consults PM."""
    _stub_manifest(monkeypatch, inputs={})

    def _explode(name):
        raise AssertionError("import probe should not run without declared inputs")

    monkeypatch.setattr(wsm, "_memory_provider_loadable", _explode)
    _stub_external_ok(monkeypatch)

    info = wsm._memory_provider_setup_info("mnemosyne")

    assert info["dependencies_installed"] is True
