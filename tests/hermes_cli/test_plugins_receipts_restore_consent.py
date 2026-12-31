"""A restored receipt that would run the moment it is published (this profile already enables it, it is
a default-on model provider, or this profile already grants it capabilities) is installed only after
the user approves exactly that; a decline or a session nobody can answer installs nothing.

Real installer, real git over a local HTTPS server (fixtures shared with ``test_plugins_receipts_apply``).
"""

from __future__ import annotations

from pathlib import Path

import pytest

import hermes_yaml as yaml
from tests.hermes_cli.test_plugins_receipts_apply import _git, _repo, _restore, git_http as git_http, home as home  # noqa: PLC0414 -- fixture re-export
from tests.pm._fixtures import client as client, isolated_python as isolated_python  # noqa: PLC0414 -- fixture re-export

CONFIG = {"plugins": {"enabled": ["selected"], "disabled": [],
                      "entries": {"granted": {"granted_capabilities": ["conversation.cards"]}}}}


def _plugin(tmp_path: Path, git_http: str, name: str, kind: str = "") -> dict:
    work = _repo(tmp_path, name)
    manifest = {"name": name, "version": "1.0.0", **({"kind": kind} if kind else {})}
    (work / "plugin.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")
    (work / "__init__.py").write_text("def register(ctx):\n    pass\n", encoding="utf-8")
    _git(work, "add", ".")
    _git(work, "commit", "-qm", "v1")
    _git(work, "push", "-q", "origin", "HEAD:main")
    return {"name": name, "origin": f"{git_http}/{name}.git", "revision": _git(work, "rev-parse", "HEAD")}


def _receipts(tmp_path, git_http, home) -> list:
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(yaml.safe_dump(CONFIG), encoding="utf-8")
    return [_plugin(tmp_path, git_http, "plain"), _plugin(tmp_path, git_http, "selected"),
            _plugin(tmp_path, git_http, "provider", "model-provider"), _plugin(tmp_path, git_http, "granted")]


def _installed(home: Path) -> list:
    plugins = home / "plugins"
    return sorted(p.name for p in plugins.iterdir() if not p.name.startswith(".")) if plugins.exists() else []


def test_unanswerable_restore_refuses_live_on_publish_receipts(home, git_http, tmp_path, capsys):
    from hermes_cli.plugins_cmd_git import _read_install_metadata

    receipts = _receipts(tmp_path, git_http, home)
    config_before = (home / "config.yaml").read_text(encoding="utf-8-sig")

    rc = _restore(tmp_path, receipts)
    out = " ".join(capsys.readouterr().out.split())  # one line: the console wraps long messages

    assert rc == 1 and "Installed 1 of 4; not installed: selected, provider, granted." in out
    assert out.count("nobody could approve that (non-interactive); nothing was installed") == 3
    # The plain receipt still installs as a regular install; the refused ones leave nothing behind.
    assert _installed(home) == ["plain"] and set(_read_install_metadata()) == {"plain"}
    assert (home / "config.yaml").read_text(encoding="utf-8-sig") == config_before


@pytest.mark.parametrize("approve", [False, True])
def test_restore_publishes_live_receipts_only_on_explicit_approval(home, git_http, tmp_path, capsys,
                                                                   monkeypatch, approve):
    from hermes_cli import plugins_cmd
    from hermes_cli.plugin_capabilities import granted_capabilities

    receipts = _receipts(tmp_path, git_http, home)[1:]
    asked: list = []

    def answer(prompt, reader=input):
        asked.append(prompt)
        return approve and "let it run with these settings" in prompt

    monkeypatch.setattr(plugins_cmd, "_is_tty", lambda: True)
    monkeypatch.setattr(plugins_cmd, "_ask_yes", answer)
    monkeypatch.setattr("builtins.input", lambda *_a: "n")  # every other question: no

    rc = _restore(tmp_path, receipts)
    out = " ".join(capsys.readouterr().out.split())

    assert sum("let it run with these settings" in p for p in asked) == 3
    assert "this profile's config already turns it on" in out and "model-provider plugin" in out
    assert "already grants 'granted': conversation.cards" in out
    if approve:
        # Past the question every receipt goes on to the normal publication. The two that run at once
        # need a PM dependency sync this test home cannot do (the live A/B publishes them); the one
        # carrying only a grant publishes here.
        assert "declined" not in out and "nobody could approve" not in out
        assert "granted" in _installed(home)
    else:
        assert rc == 1 and _installed(home) == [] and out.count("you declined running it") == 3
    # Approval never adds a grant; the existing one is left exactly as it was.
    assert granted_capabilities("granted") == frozenset({"conversation.cards"})
    assert granted_capabilities("selected") == frozenset()
