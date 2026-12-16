"""An entry-point plugin's ``module:attr`` is an identifier, never a directory to read (#170767).

On Windows, stat-ing it raises WinError 123. POSIX allows ``:`` in file names, so a directory of
that name in the CWD makes any such read observable there.
"""

import pytest

from hermes_cli import plugins_cmd, web_server_dashboard
from hermes_cli.plugins_cmd_listing import cmd_show
from hermes_cli.plugins_settings.cli import cmd_config

_TARGET = "demo_plugin:register"
_DECOY = "provides_tools: [decoy_tool]\nemits: [decoy.event]\nconfig_schema:\n  decoy_setting: {type: string}\n"


def _hub(capsys):
    web_server_dashboard._merged_plugins_hub(force_refresh=True)
    web_server_dashboard._invalidate_plugins_hub_cache()


def _show(capsys):
    cmd_show("ep-demo")
    assert "decoy.event" not in capsys.readouterr().out


def _config(capsys):
    cmd_config("ep-demo")
    assert "decoy_setting" not in capsys.readouterr().out


@pytest.mark.platforms("posix")  # the decoy directory name is illegal on Windows
@pytest.mark.parametrize("surface", [_hub, _show, _config])
def test_entrypoint_identifier_is_never_read_as_a_plugin_dir(surface, monkeypatch, tmp_path, capsys):
    (tmp_path / _TARGET).mkdir()
    (tmp_path / _TARGET / "plugin.yaml").write_text(_DECOY, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    row = ("ep-demo", "1.0", "demo", "entrypoint", _TARGET, "ep-demo")
    monkeypatch.setattr(plugins_cmd, "_discover_all_plugins", lambda: [row])
    read = []
    real_read = plugins_cmd._read_manifest
    monkeypatch.setattr(plugins_cmd, "_read_manifest", lambda d: read.append(str(d)) or real_read(d))

    surface(capsys)

    assert read == []
