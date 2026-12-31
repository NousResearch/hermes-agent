"""``_startup_fast.live_profile_home``: the ``-p`` answer without importing ``hermes_cli.profiles``."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import _startup_fast, profiles

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    for name in ("work", "deleted", "sudo"):
        home = root / "profiles" / name
        home.mkdir(parents=True)
        (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    (root / "profiles" / "shell").mkdir()  # no identity file: not a profile
    from hermes_constants import mark_named_profile_deleted
    mark_named_profile_deleted(root / "profiles" / "deleted")
    monkeypatch.setenv("HERMES_HOME", str(root))
    return root


def _full(name):
    try:
        return profiles.resolve_profile_env(name)
    except (FileNotFoundError, ValueError):
        return None


@pytest.mark.parametrize("name", [
    "default", "Default", " default ", "work", "WORK", " work", "missing", "deleted", "shell",
    "", "  ", "bad name", "../work", "work\n", "a" * 65, "w\0", *sorted(profiles._RESERVED_NAMES)])
@pytest.mark.parametrize("shape", ["root", "profile", "alias", "unset", "pardir"])
def test_answers_exactly_what_the_full_resolver_does(root, tmp_path, monkeypatch, name, shape):
    (tmp_path / "alias").symlink_to(root)
    monkeypatch.setattr("hermes_constants._get_platform_default_hermes_home", lambda: root)
    monkeypatch.setenv("HERMES_HOME", {
        "root": str(root), "profile": f"{root}/profiles/work", "pardir": f"{root}/profiles/x/../work",
        "alias": str(tmp_path / "alias"), "unset": ""}[shape])
    assert _startup_fast.live_profile_home(name) == _full(name)


def test_reserved_names_match_the_profile_manager():
    assert _startup_fast._RESERVED_PROFILE_NAMES | {"default"} == profiles._RESERVED_NAMES


def _override(root, *argv):
    """``_apply_profile_override`` in a fresh interpreter, stopped right after it returns."""
    probe = (
        "import json, os, sys\n"
        "import hermes_cli.gateway_runtime_cli as cli\n"
        "def stop(argv):\n"
        "    print(json.dumps([os.environ['HERMES_HOME'], argv, 'hermes_cli.profiles' in sys.modules]))\n"
        "    raise SystemExit(0)\n"
        "cli.answer_service_status_early = stop\n"
        "import hermes_cli.main\n"
    )
    env = {**os.environ, "HERMES_HOME": str(root)}
    for var in ("HERMES_SUPERVISED_CHILD", "HERMES_S6_SUPERVISED_CHILD", "INVOCATION_ID"):
        env.pop(var, None)
    return subprocess.run([sys.executable, "-c", probe, *argv, "gateway", "service-status"], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=60, check=False)


@pytest.mark.parametrize("argv, sticky, sub", [
    (("--profile", "default"), None, ""), (("-p", "work"), None, "profiles/work"), ((), "work", "profiles/work")])
def test_a_live_profile_start_does_not_import_the_profile_manager(root, argv, sticky, sub):
    if sticky:
        (root / "active_profile").write_text(sticky, encoding="utf-8")
    result = _override(root, *argv)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [str(root / sub), ["gateway", "service-status"], False]


@pytest.mark.parametrize("name", ["missing", "sudo", "deleted"])
def test_an_unresolvable_profile_keeps_the_full_resolvers_error(root, name):
    with pytest.raises((FileNotFoundError, ValueError)) as expected:
        profiles.resolve_profile_env(name)
    result = _override(root, "-p", name)
    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr.strip() == f"Error: {expected.value}"
