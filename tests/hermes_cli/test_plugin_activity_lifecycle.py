"""Every selection or removal surface restarts the changed plugin's activity window, and only after
the mutation committed: a picker disable -> re-enable or a remove -> reinstall with no listing in
between must never carry the old observations, and plugins the write did not touch keep theirs."""

from __future__ import annotations

import pytest

from hermes_cli import plugin_activity, plugins_cmd
from hermes_cli.config import load_config, save_config
from hermes_cli.plugins_cmd_toggle import _persist_plugin_selection

DAY = 86400.0


@pytest.fixture
def home(tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes-home"
    for name in ("alpha", "beta"):
        pdir = hermes_home / "plugins" / name
        pdir.mkdir(parents=True)
        (pdir / "plugin.yaml").write_text(f"name: {name}\nversion: '1.0'\n", encoding="utf-8")
        (pdir / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    (hermes_home / "config.yaml").write_text("plugins:\n  enabled: [alpha, beta]\n  disabled: []\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    refuse = {"on": False}

    def admit(enabled, disabled, **_kwargs):
        from hermes_cli.plugins_admission import AdmissionRefused
        if refuse["on"]:
            raise AdmissionRefused("fixture refusal")
        cfg = load_config()
        cfg["plugins"] = {"enabled": sorted(enabled), "disabled": sorted(disabled)}
        save_config(cfg)

    # Selection keys are under test here; PM's real publication has its own integration tests.
    monkeypatch.setattr("hermes_cli.plugins_admission.admit_plugin_set_change", admit)
    plugin_activity.reconcile(["alpha", "beta"], now=DAY)
    for key in ("alpha", "beta"):
        plugin_activity.record_hook(key, "on_session_start", now=2 * DAY)
    return refuse


def _picker(turn_off: bool) -> None:
    keys = [entry[5] for entry in plugins_cmd._discover_all_plugins()]
    alpha = {keys.index("alpha")}
    initial, chosen = (alpha, set()) if turn_off else (set(), alpha)
    _persist_plugin_selection(keys, chosen, plugins_cmd._get_disabled_set(), initial)


def test_picker_disable_and_reenable_restart_only_the_changed_plugin(home):
    from hermes_cli.plugins_admission import AdmissionRefused

    home["on"] = True
    with pytest.raises(AdmissionRefused):
        _picker(turn_off=True)
    assert set(plugin_activity.load()["plugins"]) == {"alpha", "beta"}  # refused: nothing forgotten

    home["on"] = False
    _picker(turn_off=True)
    plugin_activity.record_hook("alpha", "on_session_start", now=3 * DAY)  # a process still holding it
    _picker(turn_off=False)  # re-enabled with no listing in between
    data = plugin_activity.load()
    assert "alpha" not in data["plugins"]
    assert plugin_activity.classify("alpha", data=data, now=4 * DAY)["last_used"] is None
    assert plugin_activity.classify("beta", data=data, now=4 * DAY)["last_used"] == 2 * DAY


def test_cli_remove_forgets_the_removed_plugin_only(home):
    plugins_cmd.cmd_remove("alpha")
    data = plugin_activity.load()
    assert "alpha" not in data["plugins"]
    assert plugin_activity.classify("beta", data=data, now=4 * DAY)["last_used"] == 2 * DAY
