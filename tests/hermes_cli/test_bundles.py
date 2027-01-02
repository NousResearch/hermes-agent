"""Tests for hermes_cli/bundles.py — the `hermes bundles` CLI subcommand."""

import argparse

import pytest
from rich.console import Console

from agent.skill_bundles import get_bundle
from hermes_cli.bundles import (
    bundles_command,
    register_cli,
)


@pytest.fixture
def bundles_env(tmp_path, monkeypatch):
    bundles_dir = tmp_path / "skill-bundles"
    monkeypatch.setenv("HERMES_BUNDLES_DIR", str(bundles_dir))
    # Reset module-level cache between tests.
    import agent.skill_bundles as mod
    mod._bundles_cache = {}
    mod._bundles_cache_mtime = None
    return bundles_dir


@pytest.fixture
def wide_console(monkeypatch):
    """Render without wrapping, so assertions never depend on the terminal width."""
    monkeypatch.setattr("hermes_cli.bundles._console", lambda: Console(width=200))


def _parse(argv):
    parser = argparse.ArgumentParser()
    register_cli(parser)
    return parser.parse_args(argv)


class TestBundlesCli:



    def test_create_refuses_overwrite(self, bundles_env, capsys):
        bundles_command(_parse(["create", "dup", "--skill", "s1"]))
        capsys.readouterr()
        with pytest.raises(SystemExit) as ei:
            bundles_command(_parse(["create", "dup", "--skill", "s2"]))
        assert ei.value.code == 1
        out = capsys.readouterr().out
        assert "already exists" in out.lower() or "--force" in out.lower()


    @pytest.mark.parametrize("force", [[], ["--force"]])
    @pytest.mark.parametrize("name", ["review", "Debug", "reset", "gateway"])
    def test_create_refuses_a_builtin_command_name(self, bundles_env, wide_console, capsys, name, force):
        with pytest.raises(SystemExit) as ei:
            bundles_command(_parse(["create", name, "--skill", "s1", *force]))
        assert ei.value.code == 1
        out = capsys.readouterr().out
        assert f"/{name.lower()} is reserved by a built-in command" in out
        assert "Invoke with" not in out
        assert not bundles_env.exists() or not any(bundles_env.iterdir())

    @pytest.mark.parametrize("name,file,invokable", [
        ("review", "review.yaml", False), ("browser", "browser.yaml", True), ("start", "start.yaml", True),
        ("Review", "review.yml", False), ("review", "myreview.yaml", False)])
    def test_force_still_updates_an_existing_bundle_a_builtin_command_shares(
            self, bundles_env, wide_console, capsys, name, file, invokable):
        bundles_env.mkdir()
        (bundles_env / file).write_text(f"name: {name.lower()}\nskills:\n  - old\n")
        with pytest.raises(SystemExit) as ei:
            bundles_command(_parse(["create", name, "--skill", "new"]))
        assert ei.value.code == 1 and f"already exists at {bundles_env / file}" in capsys.readouterr().out
        bundles_command(_parse(["create", name, "--skill", "new", "--skill", "new2", "--force"]))
        out = capsys.readouterr().out
        assert f"shadowed by built-in /{name.lower()}" in out
        assert ("Invoke with" in out) is invokable
        assert [p.name for p in bundles_env.iterdir()] == [file]
        assert get_bundle(name)["skills"] == ["new", "new2"]

    def test_force_does_not_turn_another_bundle_file_into_a_reserved_name(self, bundles_env, wide_console, capsys):
        bundles_env.mkdir()
        (bundles_env / "review.yaml").write_text("name: backend\nskills:\n  - s1\n")
        with pytest.raises(SystemExit) as ei:
            bundles_command(_parse(["create", "review", "--skill", "s2", "--force"]))
        assert ei.value.code == 1
        assert "/review is reserved by a built-in command" in capsys.readouterr().out
        assert get_bundle("review") is None and get_bundle("backend")["skills"] == ["s1"]

    def test_list_names_where_a_builtin_command_shadows_a_bundle(self, bundles_env, wide_console, capsys):
        bundles_env.mkdir()
        for name in ("review", "browser", "start", "gateway"):
            (bundles_env / f"{name}.yaml").write_text(f"name: {name}\nskills:\n  - s1\n")
        bundles_command(_parse(["create", "backend", "--skill", "s1"]))
        capsys.readouterr()
        bundles_command(_parse(["list"]))
        notes = [line.split("│")[1].strip() for line in capsys.readouterr().out.splitlines()
                 if "shadowed by" in line]
        assert sorted(notes) == [
            "shadowed by built-in /browser except on messaging platforms",
            "shadowed by built-in /review",
            "shadowed by built-in /start except in the classic CLI",
            "shadowed by retired command /gateway",
        ]

    def test_create_requires_skills(self, bundles_env, capsys, monkeypatch):
        # Simulate user pressing Ctrl-D immediately at the interactive prompt.
        monkeypatch.setattr("builtins.input", lambda *_a, **_kw: (_ for _ in ()).throw(EOFError()))
        with pytest.raises(SystemExit):
            bundles_command(_parse(["create", "empty"]))


