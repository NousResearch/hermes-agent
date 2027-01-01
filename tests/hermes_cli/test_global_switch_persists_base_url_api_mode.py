"""Regression tests for #25106: CLI `/model <name> --global` never persisted
``model.base_url``/``model.api_mode`` to config.yaml, so a global provider
switch left the PREVIOUS provider's endpoint/wire-protocol on disk. The next
`hermes` launch re-read the stale base_url and routed the new model at the
old host.

Both ``_handle_model_switch`` (typed ``/model <name>``) and
``_apply_model_switch_result`` (interactive picker) shared the same gap: the
persistence block wrote ``model.default``/``model.provider`` but never
touched ``base_url``/``api_mode`` at all. Fix: sync both on every global
switch, clearing to ``None`` when the resolved result doesn't need them — now the
canonical ``hermes_cli.model_switch.persist_model_selection`` shape shared by every
surface.
"""

from unittest.mock import MagicMock, patch

import pytest

from hermes_cli.model_switch import ModelSwitchResult


@pytest.fixture(autouse=True)
def model_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    path = tmp_path / "config.yaml"
    path.write_text(
        "model:\n  default: old-model\n  provider: copilot\n"
        "  base_url: https://api.githubcopilot.com\n  api_mode: chat_completions\n",
        encoding="utf-8",
    )
    return path


def _saved_model():
    from hermes_cli.config import read_user_config_raw
    return {f"model.{key}": value for key, value in read_user_config_raw()["model"].items()}


def _make_result(*, base_url="https://api.minimax.io/v1", api_mode="chat_completions", provider_changed=True):
    return ModelSwitchResult(
        success=True,
        new_model="MiniMax-M3",
        target_provider="custom:minimax",
        provider_changed=provider_changed,
        api_key="sk-minimax",
        base_url=base_url,
        api_mode=api_mode,
        warning_message="",
        provider_label="MiniMax (custom)",
        resolved_via_alias=False,
        capabilities=None,
        model_info=None,
        is_global=True,
    )


class _StubCLI:
    """Minimum attrs/methods `_handle_model_switch` reads or calls on self."""
    def _stage_and_swap_model(self, result, old_model):
        # Staging + in-place swap lives in a helper; run the real one on this stub.
        import cli as _cli_mod
        return _cli_mod.HermesCLI._stage_and_swap_model(self, result, old_model)


    agent = None
    model = "old-model"
    provider = "copilot"
    requested_provider = "copilot"
    api_key = "sk-old"
    base_url = "https://api.githubcopilot.com"
    api_mode = "chat_completions"
    _explicit_api_key = ""
    _explicit_base_url = ""
    conversation_history = []
    _pending_model_switch_note = ""

    def _confirm_expensive_model_switch(self, result) -> bool:
        return True

    def _confirm_and_apply_cli_model_switch(
        self, result, persist_global, one_turn, custom_provs=None
    ):
        import cli as cli_mod

        return cli_mod.HermesCLI._confirm_and_apply_cli_model_switch(
            self, result, persist_global, one_turn, custom_provs
        )

    def _open_model_picker(self, *a, **k):
        raise AssertionError("picker should not open when a model name is given")


def _run_switch(monkeypatch, result, cmd="/model MiniMax-M3 --global"):
    import cli as cli_mod

    monkeypatch.setattr(cli_mod, "_cprint", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **kw: result)
    monkeypatch.setattr(
        "hermes_cli.inventory.load_picker_context",
        lambda: (_ for _ in ()).throw(RuntimeError("no picker context in test")),
    )
    cli_mod.HermesCLI._handle_model_switch(_StubCLI(), cmd)
    return _saved_model()


def test_global_switch_persists_base_url_and_api_mode(monkeypatch):
    """The core #25106 fix: a --global switch to a new provider/endpoint must
    write the newly resolved base_url and api_mode, not just default/provider."""
    saved = _run_switch(monkeypatch, _make_result())

    assert saved["model.default"] == "MiniMax-M3"
    assert saved["model.provider"] == "custom:minimax"
    assert saved["model.base_url"] == "https://api.minimax.io/v1"
    assert saved["model.api_mode"] == "chat_completions"


def test_session_only_switch_does_not_touch_config(monkeypatch, model_config):
    """--session must not write config.yaml at all — persistence stays
    entirely in-memory."""
    import cli as cli_mod

    monkeypatch.setattr(cli_mod, "_cprint", lambda *a, **k: None)
    original = model_config.read_bytes()
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **kw: _make_result())
    monkeypatch.setattr(
        "hermes_cli.inventory.load_picker_context",
        lambda: (_ for _ in ()).throw(RuntimeError("no picker context in test")),
    )

    cli_mod.HermesCLI._handle_model_switch(_StubCLI(), "/model MiniMax-M3 --session")

    assert model_config.read_bytes() == original


def _run_apply(monkeypatch, result, persist_global=True):
    """Drives `_apply_model_switch_result` directly — the interactive-picker
    sibling of `_handle_model_switch`. Unlike the tests above, and unlike
    `test_apply_model_switch_result_context.py` (which only ever calls this
    method with `persist_global=False`), this exercises the `persist_global=True`
    branch that actually writes to config.yaml."""
    import cli as cli_mod

    monkeypatch.setattr(cli_mod, "_cprint", lambda *a, **k: None)
    cli_mod.HermesCLI._apply_model_switch_result(_StubCLI(), result, persist_global)
    return _saved_model()


def test_picker_global_switch_persists_base_url_and_api_mode(monkeypatch):
    saved = _run_apply(monkeypatch, _make_result())
    assert saved["model.default"] == "MiniMax-M3"
    assert saved["model.provider"] == "custom:minimax"
    assert saved["model.base_url"] == "https://api.minimax.io/v1"
    assert saved["model.api_mode"] == "chat_completions"






def test_global_switch_on_bad_yaml_keeps_the_session_switch_and_says_nothing_was_saved(monkeypatch, model_config):
    import cli as cli_mod

    model_config.write_text("model: [unclosed\n", encoding="utf-8")
    printed = []
    monkeypatch.setattr(cli_mod, "_cprint", lambda text="", *a, **k: printed.append(str(text)))
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **kw: _make_result())
    monkeypatch.setattr(
        "hermes_cli.inventory.load_picker_context",
        lambda: (_ for _ in ()).throw(RuntimeError("no picker context in test")),
    )
    stub = _StubCLI()

    cli_mod.HermesCLI._handle_model_switch(stub, "/model MiniMax-M3 --global")

    assert stub.model == "MiniMax-M3"
    shown = "\n".join(printed)
    assert "has a formatting error" in shown and "so this change was not saved" in shown
    assert model_config.read_text(encoding="utf-8") == "model: [unclosed\n"


def test_picker_global_switch_on_bad_yaml_keeps_the_session_switch(monkeypatch, model_config):
    import cli as cli_mod

    model_config.write_text("model: [unclosed\n", encoding="utf-8")
    printed = []
    monkeypatch.setattr(cli_mod, "_cprint", lambda text="", *a, **k: printed.append(str(text)))
    stub = _StubCLI()

    cli_mod.HermesCLI._apply_model_switch_result(stub, _make_result(), True)

    assert stub.model == "MiniMax-M3"
    assert "so this change was not saved" in "\n".join(printed)
    assert model_config.read_text(encoding="utf-8") == "model: [unclosed\n"
