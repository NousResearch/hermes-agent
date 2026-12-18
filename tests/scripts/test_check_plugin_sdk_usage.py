"""An SDK removal and a new native package both reach the diff guard."""

import json
import subprocess

from scripts import check_plugin_sdk_usage as guard


def test_sdk_contract_and_new_packages_are_checked_against_git(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "ROOT", tmp_path)

    def git(*args):
        subprocess.run(
            [
                "git",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "user.name=Test",
                *args,
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    api = tmp_path / "hermes_cli/data/plugin_api.json"
    api.parent.mkdir(parents=True)
    api.write_text(json.dumps({"groups": [{"entries": ["hermes_sdk"]}]}))
    sdk = tmp_path / "hermes_sdk"
    sdk.mkdir()
    (sdk / "__init__.py").write_text("__all__ = ['Plugin', 'ToolCall']")
    (sdk / "plugin.py").write_text("class Plugin:\n    def tool(self): pass")
    old = tmp_path / "plugins/old"
    old.mkdir(parents=True)
    (old / "plugin.yaml").write_text("name: old")
    (old / "__init__.py").write_text("def register(ctx): pass")
    git("add", ".")
    git("commit", "-qm", "base")
    assert not guard.check("HEAD")
    (sdk / "__init__.py").write_text("__all__ = ['Plugin']")
    (sdk / "plugin.py").write_text("class Plugin: pass")
    new = tmp_path / "plugins/new"
    new.mkdir()
    (new / "plugin.yaml").write_text("name: new")
    (new / "__init__.py").write_text("def register(ctx): pass")
    git("add", ".")
    failures = guard.check("HEAD")
    assert any("hermes_sdk.ToolCall" in message for message in failures)
    assert any("Plugin.tool" in message for message in failures)
    assert any(
        "plugins/new" in message and "register(ctx)" in message for message in failures
    )
    assert all("plugins/old" not in message for message in failures)
