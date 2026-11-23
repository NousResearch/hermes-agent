"""F3 tests: trash-before-delete (tools/trash.py + ShellFileOperations.delete_file).

Unit tests cover config resolution (default ON, config/env overrides, env wins,
trash root precedence) and the snippet/marker helpers. Integration tests run
the real local shell like test_file_operations_delete.py and verify the file
lands in the trash dir with a .trashinfo sidecar, or is hard-deleted when
disabled.
"""

import json
import subprocess

import pytest

from tools.file_operations import ShellFileOperations, _trash_config
from tools import file_operations as fo_mod
from tools.trash import (
    ENV_DIR,
    ENV_ENABLED,
    TRASH_MARKER,
    build_trash_snippet,
    parse_trashed_path,
    trash_enabled,
    trash_root,
)


class _SubprocessEnv:
    """Minimal local backend: runs each command for real via bash, so the
    delete/trash snippets execute exactly as in production without the
    LocalEnvironment home_io_guard (this repo lives under the real Hermes home)."""

    env_type = "local"

    def __init__(self, cwd: str):
        self.cwd = cwd

    def execute(self, command, cwd=None, timeout=None, stdin_data=None):
        import base64
        import re
        import sys
        m = re.match(
            r"^\S+ -c \"import base64; exec\(base64\.b64decode\('([A-Za-z0-9+/=]+)'\)\.decode\(\)\)\"$",
            command)
        if m:  # _exec_python_snippet: run the real snippet with the real interpreter
            snippet = base64.b64decode(m.group(1)).decode("utf-8")
            proc = subprocess.run(
                [sys.executable, "-c", snippet], cwd=cwd or self.cwd,
                capture_output=True, text=True, errors="replace", timeout=timeout or 120,
                check=False)
        else:
            proc = subprocess.run(
                ["bash", "-c", command], cwd=cwd or self.cwd,
                capture_output=True, text=True, errors="replace", timeout=timeout or 120,
                check=False)
        return {"returncode": proc.returncode,
                "output": (proc.stdout or "") + (proc.stderr or "")}


@pytest.fixture()
def ops(tmp_path):
    return ShellFileOperations(_SubprocessEnv(str(tmp_path)), cwd=str(tmp_path))


@pytest.fixture(autouse=True)
def _clean_trash_env(monkeypatch):
    monkeypatch.delenv(ENV_ENABLED, raising=False)
    monkeypatch.delenv(ENV_DIR, raising=False)
    monkeypatch.delenv("HERMES_HOME", raising=False)


# --- unit: trash_enabled -----------------------------------------------------


def test_enabled_default_true():
    assert trash_enabled(None) is True
    assert trash_enabled({}) is True


def test_enabled_config_false():
    assert trash_enabled({"trash_on_delete": False}) is False
    assert trash_enabled({"trash_on_delete": "off"}) is False
    assert trash_enabled({"trash_on_delete": True}) is True


def test_enabled_env_wins_over_config(monkeypatch):
    monkeypatch.setenv(ENV_ENABLED, "0")
    assert trash_enabled({"trash_on_delete": True}) is False
    monkeypatch.setenv(ENV_ENABLED, "1")
    assert trash_enabled({"trash_on_delete": False}) is True


def test_enabled_garbage_env_falls_back_to_config(monkeypatch):
    monkeypatch.setenv(ENV_ENABLED, "maybe")
    assert trash_enabled({"trash_on_delete": False}) is False
    assert trash_enabled(None) is True


# --- unit: trash_root --------------------------------------------------------


def test_root_default_under_hermes_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    assert trash_root(None) == str(tmp_path / "hh" / "trash")


def test_root_precedence_config_over_env_over_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    monkeypatch.setenv(ENV_DIR, str(tmp_path / "envtrash"))
    assert trash_root(None) == str(tmp_path / "envtrash")
    assert trash_root({"trash_dir": str(tmp_path / "cfgtrash")}) == str(tmp_path / "cfgtrash")


# --- unit: snippet + marker --------------------------------------------------


def test_snippet_bakes_path_and_trash_dir(tmp_path):
    p = str(tmp_path / "a.txt")
    t = str(tmp_path / "trash")
    snip = build_trash_snippet(p, t)
    assert "TRASHED " in snip
    assert ".trashinfo" in snip
    assert "is a directory" in snip
    assert json.dumps(p) in snip
    assert json.dumps(t) in snip


def test_parse_trashed_path():
    assert parse_trashed_path(f"{TRASH_MARKER}/t/x.txt\n") == "/t/x.txt"
    assert parse_trashed_path("some other output") is None
    assert parse_trashed_path("") is None


def test_trash_config_fail_safe(monkeypatch):
    def boom():
        raise RuntimeError("no config")
    monkeypatch.setattr(fo_mod, "load_config_readonly", boom, raising=False)
    # _trash_config imports lazily; force the failure via the lazy import path
    import hermes_cli.config as hcfg
    monkeypatch.setattr(hcfg, "load_config_readonly", boom)
    assert _trash_config() == {}


# --- integration: real local shell -------------------------------------------


def test_delete_moves_to_trash_with_trashinfo(ops, tmp_path, monkeypatch):
    trash = tmp_path / "trash"
    monkeypatch.setattr(fo_mod, "_trash_config", lambda: {"trash_dir": str(trash)})
    target = tmp_path / "doomed.txt"
    target.write_text("bye", encoding="utf-8")

    result = ops.delete_file(str(target))

    assert result.error is None
    assert not target.exists()
    assert "trash" in (result.warning or "")
    moved = list(trash.rglob("doomed.txt"))
    assert len(moved) == 1
    assert moved[0].read_text(encoding="utf-8") == "bye"
    info = moved[0].parent / "doomed.txt.trashinfo"
    text = info.read_text(encoding="utf-8")
    assert "[Trash Info]" in text
    assert f"Path={target}" in text
    assert "DeletionDate=" in text


def test_delete_twice_same_name_gets_distinct_trash_entries(ops, tmp_path, monkeypatch):
    trash = tmp_path / "trash"
    monkeypatch.setattr(fo_mod, "_trash_config", lambda: {"trash_dir": str(trash)})
    target = tmp_path / "dup.txt"
    target.write_text("one", encoding="utf-8")
    assert ops.delete_file(str(target)).error is None
    target.write_text("two", encoding="utf-8")
    assert ops.delete_file(str(target)).error is None
    moved = [m for m in trash.rglob("dup.txt") if not m.name.endswith(".trashinfo")]
    assert len(moved) == 2
    assert len({str(m) for m in moved}) == 2
    assert sorted(m.read_text(encoding="utf-8") for m in moved) == ["one", "two"]


def test_delete_disabled_hard_deletes(ops, tmp_path, monkeypatch):
    trash = tmp_path / "trash"
    monkeypatch.setattr(
        fo_mod, "_trash_config",
        lambda: {"trash_dir": str(trash), "trash_on_delete": False})
    target = tmp_path / "gone.txt"
    target.write_text("bye", encoding="utf-8")

    # F4: trash off = irreversible -> first call only issues a nonce
    r1 = ops.delete_file(str(target))
    assert r1.error and "IRREVERSIBLE DELETE" in r1.error
    assert target.exists()
    import re as _re
    nonce = _re.search(r"# confirm=([0-9a-f]{16})", r1.error).group(1)

    result = ops.delete_file(str(target), confirm=nonce)

    assert result.error is None
    assert result.warning is None
    assert not target.exists()
    assert not trash.exists() or not list(trash.rglob("*"))


def test_delete_env_disable_wins(ops, tmp_path, monkeypatch):
    trash = tmp_path / "trash"
    monkeypatch.setattr(fo_mod, "_trash_config", lambda: {"trash_dir": str(trash)})
    monkeypatch.setenv(ENV_ENABLED, "0")
    target = tmp_path / "envgone.txt"
    target.write_text("x", encoding="utf-8")

    # F4: env-disabled trash -> irreversible -> nonce required (see test_delete_confirm)
    r1 = ops.delete_file(str(target))
    assert r1.error and "IRREVERSIBLE DELETE" in r1.error
    assert target.exists()
    import re as _re
    nonce = _re.search(r"# confirm=([0-9a-f]{16})", r1.error).group(1)

    result = ops.delete_file(str(target), confirm=nonce)

    assert result.error is None
    assert not target.exists()
    assert not list(trash.rglob("*")) if trash.exists() else True


def test_delete_directory_still_refused(ops, tmp_path, monkeypatch):
    monkeypatch.setattr(fo_mod, "_trash_config", lambda: {"trash_dir": str(tmp_path / "trash")})
    target = tmp_path / "dir"
    target.mkdir()
    (target / "keep.txt").write_text("still here", encoding="utf-8")

    result = ops.delete_file(str(target))

    assert result.error is not None
    assert "is a directory" in result.error
    assert target.exists()


def test_delete_missing_file_is_noop(ops, tmp_path, monkeypatch):
    monkeypatch.setattr(fo_mod, "_trash_config", lambda: {"trash_dir": str(tmp_path / "trash")})
    result = ops.delete_file(str(tmp_path / "never_existed.txt"))
    assert result.error is None
