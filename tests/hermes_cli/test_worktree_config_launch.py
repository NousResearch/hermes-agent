"""`worktree: true` was read only on the classic CLI path, so the documented key did nothing on the
surface most people run: a TUI or desktop launch with no flag created no tree. The TUI launcher now
resolves the request as `flag or config` — `--worktree` stays the explicit override — and the key is
registered in DEFAULT_CONFIG so the documented default is the actual default."""
from __future__ import annotations

from pathlib import Path

from hermes_cli import main_tui_launch, session_worktree
from hermes_cli import config as hermes_config
from hermes_cli.config_defaults import DEFAULT_CONFIG


def _launch(monkeypatch, config: dict, worktree_flag: bool, *, stub_config: bool = True) -> tuple[list[bool], dict]:
    """Run the TUI launcher with the child and the worktree call stubbed.

    -> (whether the launcher asked for a session worktree, env the child was handed).
    With ``stub_config=False`` the real resolution runs, so the caller must point ``HERMES_HOME``
    at a directory holding the ``config.yaml`` under test.
    """
    # The launcher repairs a cwd that is not a real directory, so the stub has to make the tree it
    # claims — the same thing `session_worktree.create()` does for real.
    tree = Path.cwd() / ".worktrees" / "hermes-test"
    tree.mkdir(parents=True)
    asked: list[bool] = []
    seen: dict = {}

    def fake_create():
        asked.append(True)
        return {"path": str(tree), "branch": "hermes-test", "repo_root": str(Path.cwd()), "base": "main"}

    monkeypatch.setattr(session_worktree, "create", fake_create)
    monkeypatch.setattr(session_worktree, "finish", lambda *_a, **_k: None)
    monkeypatch.setattr(main_tui_launch, "_make_tui_argv", lambda *_a, **_k: (["node"], Path(".")))
    monkeypatch.setattr(main_tui_launch, "_print_tui_exit_summary", lambda *_a, **_k: None)
    monkeypatch.setattr(main_tui_launch.subprocess, "call", lambda *_a, cwd=None, env=None: seen.update({"env": env}) or 0)
    if stub_config:
        monkeypatch.setattr(hermes_config, "load_config", lambda: config)
        monkeypatch.setattr(hermes_config, "load_config_readonly", lambda: config)

    try:
        main_tui_launch._launch_tui(worktree=worktree_flag)
    except SystemExit as exc:  # the launcher exits with the child's code
        assert exc.code == 0
    return asked, seen.get("env") or {}


def test_config_only_key_creates_the_tree_on_a_tui_launch(tmp_path, monkeypatch):
    """`worktree: true` in config.yaml, no flag: the TUI launch gets its own tree."""
    monkeypatch.chdir(tmp_path)
    asked, env = _launch(monkeypatch, {"worktree": True}, worktree_flag=False)
    assert asked, "the documented `worktree: true` key created no tree on the TUI path"
    tree = str(tmp_path / ".worktrees" / "hermes-test")
    assert env.get("HERMES_CWD") == tree
    assert env.get("TERMINAL_CWD") == tree


def test_a_real_config_yaml_is_honoured_end_to_end(tmp_path, monkeypatch):
    """The resolution path, not a stubbed dict: a real config.yaml in an isolated HERMES_HOME.

    The other tests stub `load_config`, so they prove the launcher's branch and nothing about
    whether the key survives YAML parsing and the DEFAULT_CONFIG merge. This one writes the file.
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text("worktree: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)

    asked, env = _launch(monkeypatch, {}, worktree_flag=False, stub_config=False)
    assert asked, "a real config.yaml with `worktree: true` created no tree"
    assert env.get("HERMES_CWD") == str(work / ".worktrees" / "hermes-test")


def test_flag_still_wins_over_a_false_config_key(tmp_path, monkeypatch):
    """`--worktree` is the explicit override: a key left false does not veto the flag."""
    monkeypatch.chdir(tmp_path)
    asked, env = _launch(monkeypatch, {"worktree": False}, worktree_flag=True)
    assert asked, "--worktree must still create the tree when the config key is false"
    assert env.get("HERMES_CWD") == str(tmp_path / ".worktrees" / "hermes-test")


def test_no_tree_when_neither_flag_nor_config_asks(tmp_path, monkeypatch):
    """The default stays default: a plain `hermes --tui` launches where the user stood."""
    monkeypatch.chdir(tmp_path)
    asked, env = _launch(monkeypatch, {}, worktree_flag=False)
    assert not asked
    assert env.get("HERMES_CWD") == str(tmp_path)


def test_a_string_true_in_config_counts(tmp_path, monkeypatch):
    """A YAML value written as a string still reads as the documented `true`."""
    monkeypatch.chdir(tmp_path)
    asked, _env = _launch(monkeypatch, {"worktree": "true"}, worktree_flag=False)
    assert asked


def test_worktree_key_is_registered_in_default_config():
    """The key is read through the merged config, so it must exist in the defaults — off."""
    assert "worktree" in DEFAULT_CONFIG
    assert DEFAULT_CONFIG["worktree"] is False
