"""``hermes model`` → Local models runs the desktop's Local Models setup in the terminal."""

from __future__ import annotations

import pytest


def _picker_keys(config: dict) -> list[str]:
    from hermes_cli.main_provider_setup import _build_provider_picker_rows

    return [key for key, _, _ in _build_provider_picker_rows(config, "", {}, {})[0]]


def test_local_models_row_follows_the_engine_pin_and_exclusions():
    from hermes_cli.local_runtime import binaries

    assert ("llamacpp" in _picker_keys({})) == (binaries.unavailable_reason("cpu") is None)
    assert "llamacpp" not in _picker_keys({"model_catalog": {"excluded_providers": ["llama.cpp"]}})


@pytest.mark.parametrize("active", ["my-quant", "sideloaded", "without-projector"])
@pytest.mark.parametrize("enabled, stopped", [
    (True, None), (True, "current"), (False, None), (True, "other"), (False, "other"),
])
def test_local_model_recovery_installs_only_the_engine_for_the_downloaded_variant(
    monkeypatch, tmp_path, capsys, active, enabled, stopped,
):
    from hermes_cli import main_provider_setup, setup
    from hermes_cli.model_setup_flows_local import _model_flow_local
    from hermes_cli.web_routers import local_models as lm

    home = tmp_path / "profiles" / "installer"
    home.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(lm.bootstrap, "_SUPERVISOR", None)
    lm._set_runtime_enabled(enabled)
    # A stop before this explicit request must not veto it, but another stop during it must.
    with lm._config_profile_scope("default"):
        lm._stop_server()
    monkeypatch.setattr(lm, "local_models_hardware", dict)
    monkeypatch.setattr(lm, "local_models_status", lambda: {
        "runtime_installed": False, "configured_tag": "b1", "active_model_id": active, "enabled": enabled,
        "models": [{"id": "my-quant"}, {"id": "sideloaded", "size_label": "2 GB"},
                   {"id": "without-projector", "size_label": "3 GB"}]})
    monkeypatch.setattr(lm, "local_models_catalog", lambda: {"models": [{
        "id": "family", "display_name": "Model", "size_label": "4 GB", "fits": True,
        "downloaded": True, "downloaded_model_id": "my-quant", "model_id": "another-quant"}, {
        # The GGUF can run even when the catalog is missing its vision projector.
        "id": "vision", "display_name": "Vision", "size_label": "4 GB", "fits": True,
        "downloaded": False, "downloaded_model_id": None, "model_id": "without-projector"}]})
    monkeypatch.setattr(main_provider_setup, "_prompt_provider_choice", lambda labels, default, title: default)
    monkeypatch.setattr(setup, "prompt_yes_no", lambda *args: True)
    monkeypatch.setattr(lm, "local_models_quickstart", lambda body: pytest.fail("would reselect the quant"))
    actions = []

    def install(job, backend):
        actions.append("install")
        if stopped == "current":
            lm._set_runtime_enabled(False)
        elif stopped == "other":
            with lm._config_profile_scope("default"):
                lm._stop_server()
        return lm.binaries.Engine(backend, "b1", tmp_path / "llama-server")

    monkeypatch.setattr(lm, "_runtime_target", lambda requested: ("b1", "cpu"))
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend: None)
    monkeypatch.setattr(lm, "_install_engine_job", install)
    monkeypatch.setattr(lm.bootstrap, "staged_model_ids", lambda: [active])
    monkeypatch.setattr(lm, "_ensure_server", lambda *a, **kw: actions.append("start"))
    monkeypatch.setattr(lm, "_assign_default", lambda job, model_id: actions.append(model_id))
    _model_flow_local({})
    assert actions == (["install"] if stopped else ["install", "start", active])
    if stopped:
        assert "turned off during installation" in capsys.readouterr().out
    assert lm._runtime_section()["enabled"] is (enabled if stopped == "other" else not stopped)


@pytest.mark.parametrize("installed", [True, False])
def test_managed_pick_refuses_before_install_or_activation(monkeypatch, capsys, installed):
    from hermes_cli import main_provider_setup, setup
    from hermes_cli.model_setup_flows_local import _model_flow_local
    from hermes_cli.web_routers import local_models as lm

    monkeypatch.setenv("HERMES_MANAGED", "nixos")
    monkeypatch.setattr(lm, "local_models_hardware", dict)
    monkeypatch.setattr(lm, "local_models_status", lambda: {
        "runtime_installed": installed, "configured_tag": "b1", "tag": "b1", "runtime_backend": "cpu",
        "enabled": True, "models": [{"id": "mine"}], "active_model_id": "mine"})
    monkeypatch.setattr(lm, "local_models_catalog", lambda: {"models": [{
        "id": "family", "display_name": "Model", "size_label": "2 GB", "fits": True,
        "downloaded": True, "downloaded_model_id": "mine", "model_id": "mine"}]})
    monkeypatch.setattr(main_provider_setup, "_prompt_provider_choice", lambda labels, default, title: default)
    monkeypatch.setattr(setup, "prompt_yes_no", lambda *args: True)
    monkeypatch.setattr(lm.bootstrap, "staged_model_ids", lambda: ["mine"])
    monkeypatch.setattr(lm, "_runtime_target", lambda requested: ("b1", "cpu"))
    monkeypatch.setattr(lm.binaries, "installed_engine", lambda backend: None)
    monkeypatch.setattr(lm, "_spawn_job", lambda job, name, *a, **kw: pytest.fail(f"queued {name}"))

    _model_flow_local({})
    out, err = capsys.readouterr()
    assert "managed by" in out + err


@pytest.mark.parametrize("outcome", ["done", "error"])
def test_picked_model_runs_the_quickstart_job_and_reports_how_it_ended(monkeypatch, capsys, outcome):
    """The CLI starts the same quickstart job the desktop's button does and reports that job's
    terminal state; only a finished job claims the default changed."""
    import hermes_cli.main_provider_setup as provider_setup
    from hermes_cli import setup
    from hermes_cli.model_setup_flows_local import _model_flow_local
    from hermes_cli.web_routers import local_models as lm

    row = {"id": "tiny", "display_name": "Tiny", "fits": True, "needs_engine": False, "recommended": True,
           "downloaded": False, "size_label": "1.0 GB", "fit_summary": "runs fully on your GPU"}
    monkeypatch.setattr(lm, "local_models_hardware", lambda: {"gpu_name": "GPU", "vram_label": "8.0 GB"})
    monkeypatch.setattr(lm, "local_models_status", lambda: {
        "runtime_installed": True, "tag": "b1", "runtime_backend": "cpu", "models": [], "active_model_id": None})
    monkeypatch.setattr(lm, "local_models_catalog", lambda: {"models": [row]})
    started = []

    def quickstart(body):
        started.append(body.model_id)
        job = lm._job("quickstart", "Tiny", model_id=body.model_id)

        def run():
            lm._step(job, "downloading", "Downloading Tiny")
            if outcome == "error":
                raise RuntimeError("disk full")
            lm._finish(job, "Tiny is ready — new chats use it")

        lm._spawn_job(job, "test-quickstart", run, resumable=True)
        return {"job_id": job["job_id"]}

    monkeypatch.setattr(lm, "local_models_quickstart", quickstart)
    monkeypatch.setattr(provider_setup, "_prompt_provider_choice", lambda labels, default=0, title="": default)
    monkeypatch.setattr(setup, "prompt_yes_no", lambda question, default=True: True)

    _model_flow_local({}, "")

    out = capsys.readouterr().out
    assert started == ["tiny"]
    if outcome == "done":
        assert "✓ Tiny is ready" in out and "Default model set to: Tiny" in out
    else:
        assert "✗ disk full" in out and "Default model set to" not in out


@pytest.mark.parametrize(("missing", "server", "expected"), [
    (True, None, ["Deleted-Q4", "no longer on disk"]),
    (False, "http://127.0.0.1:8080/v1", ["Deleted-Q4", "http://127.0.0.1:8080/v1"]),
    (False, None, []),
])
def test_terminal_setup_says_what_happens_to_a_default_without_a_file(monkeypatch, capsys, missing, server, expected):
    import hermes_cli.main_provider_setup as provider_setup
    from hermes_cli.model_setup_flows_local import _model_flow_local
    from hermes_cli.web_routers import local_models as lm

    monkeypatch.setattr(lm, "local_models_hardware", dict)
    monkeypatch.setattr(lm, "local_models_status", lambda: {
        "runtime_installed": True, "tag": "b1", "runtime_backend": "cpu", "models": [],
        "active_model_id": "Deleted-Q4", "active_model_missing": missing,
        "active_model_detected_url": server})
    monkeypatch.setattr(lm, "local_models_catalog", lambda: {"models": []})
    monkeypatch.setattr(provider_setup, "_prompt_provider_choice", lambda *a, **kw: None)

    _model_flow_local({})
    out = capsys.readouterr().out
    assert all(text in out for text in expected)
    assert ("Default:" in out) is bool(expected)
