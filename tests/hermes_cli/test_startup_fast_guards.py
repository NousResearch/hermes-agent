"""Guards for hermes_cli._startup_fast — the pre-import version fast path.

Two invariants, each of which has been broken before:

1. IMPORT WEIGHT: _startup_fast must stay stdlib-only. The whole point of
   the module is to run before main.py's heavy import wall; one careless
   ``from hermes_cli.config import ...`` silently makes `hermes --version`
   slow again for everyone (the regression would be invisible — everything
   still works, just 40x slower).

2. OUTPUT PARITY / LIVENESS: the fast path must actually produce version
   output and exit 0 in a real subprocess, on and off Termux. This is the
   test that would have caught eb4040242, which changed the canonical
   version output to reference the PROJECT_ROOT module constant inside the
   fast function — a name that doesn't exist yet at the fast exit point —
   NameError-ing the Termux fast path in production for weeks.
"""

import json
import os
import runpy
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Modules that must NEVER be imported by the fast path. Each one either
# pulls yaml/argparse/logging config or is itself a god-module.
_FORBIDDEN_MODULES = (
    "hermes_cli.config",
    "hermes_cli.main",
    "yaml",
    "argparse",
    "cli",
    "run_agent",
    "tools.schemas",
    "httpx",
    "openai",
)


@pytest.mark.platforms("linux")
def test_cli_starts_from_a_deleted_cwd(tmp_path):
    """A child spawned into a directory that was removed since (a cron delivery from a reaped
    kanban workspace) must still reach argv parsing: a relative ``sys.path`` entry made
    ``ensure_project_root_on_path`` die in ``realpath`` → ``getcwd`` (#102941)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    gone = tmp_path / "scratch"
    gone.mkdir()
    # The child needs the checkout on sys.path by absolute name; the cwd is exactly what is gone.
    env = {**os.environ, "HERMES_HOME": str(home), "TERMUX_VERSION": "",
           "PYTHONPATH": os.pathsep.join(p for p in (str(REPO_ROOT), os.environ.get("PYTHONPATH")) if p)}
    env.pop("HERMES_DEV", None)
    fd = os.open(gone, os.O_RDONLY)
    try:
        gone.rmdir()
        # ``cwd=`` of a removed path is refused by Popen, so start in the dead dir via a
        # preexec fchdir onto its still-open handle — the shape a reaped workspace leaves behind.
        result = subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "--version"],
            capture_output=True, text=True, timeout=60, env=env,
            cwd=REPO_ROOT, preexec_fn=lambda: os.fchdir(fd), check=False)
    finally:
        os.close(fd)
    assert result.returncode == 0, result.stderr
    assert "Hermes Agent v" in result.stdout
    assert "FileNotFoundError" not in result.stderr


def test_startup_fast_import_weight():
    """Importing _startup_fast must not drag in any heavy module."""
    probe = (
        "import sys, json\n"
        "import hermes_cli._startup_fast\n"
        "print(json.dumps(sorted(sys.modules.keys())))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        cwd=REPO_ROOT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    loaded = set(json.loads(result.stdout))
    offenders = [m for m in _FORBIDDEN_MODULES if m in loaded]
    assert not offenders, (
        f"hermes_cli._startup_fast imported heavy modules: {offenders} — "
        "the fast path must stay stdlib-only (see module docstring)."
    )


# A dead local proxy: every HTTP(S) call (GitHub's API, a git https fetch) fails at once.
_OFFLINE = {"HTTPS_PROXY": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9",
            "https_proxy": "http://127.0.0.1:9", "http_proxy": "http://127.0.0.1:9",
            "NO_PROXY": "", "no_proxy": ""}


@pytest.mark.parametrize("package", ["hermes_cli", "hermes_agent/hermes_cli"])
def test_project_root_is_the_folder_that_holds_hermes_agent(tmp_path, package):
    """The install-root owner gives the same answer before and after hermes_cli moves into the package."""
    (tmp_path / "hermes_agent" / "compat").mkdir(parents=True)
    (tmp_path / package).mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "hermes_cli" / "_startup_fast.py", tmp_path / package / "_startup_fast.py")
    owner = runpy.run_path(str(tmp_path / package / "_startup_fast.py"))["project_root_str"]
    assert owner() == os.path.realpath(tmp_path)


def _run_version(env_overrides: dict, argv: tuple[str, ...] = ("--version",)) -> subprocess.CompletedProcess:
    # --version's update check is not under test; offline it answers at once instead of
    # waiting out GitHub's 30 s API and 60 s ls-remote timeouts (the test's own budget).
    env = {**os.environ, **_OFFLINE, **env_overrides}
    env.pop("HERMES_DEV", None)
    return subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", *argv],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=REPO_ROOT,
        env=env,
        check=False,
    )


@pytest.mark.parametrize("prefix", [(), ("-p", "work")], ids=["fast-path", "profile"])
def test_version_command_is_the_version_flag(tmp_path, prefix):
    """Third-party installers run ``hermes version`` and treat a non-zero exit as a failed install."""
    home = tmp_path / ".hermes"
    (home / "profiles" / "work").mkdir(parents=True)
    (home / "profiles" / "work" / "config.yaml").write_text("{}\n", encoding="utf-8")
    flag, command = (_run_version({"HERMES_HOME": str(home)}, (*prefix, word)) for word in ("--version", "version"))
    assert command.returncode == flag.returncode == 0, command.stderr
    assert command.stdout == flag.stdout
    assert "Hermes Agent v" in command.stdout


def test_fast_version_parity_on_termux(tmp_path):
    """The historical Termux path — the one eb4040242 broke."""
    home = tmp_path / ".hermes"
    home.mkdir()
    result = _run_version(
        {"HERMES_HOME": str(home), "TERMUX_VERSION": "0.118"}
    )
    assert result.returncode == 0, result.stderr
    assert "Hermes Agent v" in result.stdout
    assert "Traceback" not in result.stderr


def test_fast_version_reports_install_method_stamp(tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / ".install_method").write_text("git\n", encoding="utf-8")
    result = _run_version({"HERMES_HOME": str(home)})
    assert result.returncode == 0, result.stderr
    assert "Install method: git" in result.stdout


def test_literal_tilde_hermes_home_expands_before_any_reader(tmp_path):
    """A literal ``~`` in HERMES_HOME (fish, or any quoted value) is expanded at process entry.

    Before the fix ``Path("~/.x")`` was relative, so the real CLI resolved it against cwd and
    scaffolded a full home under ``<cwd>/~/.x``. The negative assertion on cwd is the
    reporter's own acceptance criterion.
    """
    fake_home = tmp_path / "home"
    cwd = tmp_path / "project"
    fake_home.mkdir()
    cwd.mkdir()
    env = {**os.environ, "HOME": str(fake_home), "USERPROFILE": str(fake_home), "HERMES_HOME": "~/.x"}
    env.pop("HERMES_DEV", None)
    env["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, "-m", "hermes_cli.main", "config", "path"],
        capture_output=True, text=True, timeout=120, cwd=cwd, env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(fake_home / ".x" / "config.yaml")
    assert not (cwd / "~").exists(), sorted(p.name for p in cwd.iterdir())

    # Raw-reader observable: the ~30 ``os.environ["HERMES_HOME"]`` readers in hermes_cli/ never
    # call the resolver, so the entry-point hunk in main.py (not hermes_constants) must have
    # rewritten the env var by the time the module import finishes.
    probe = subprocess.run(
        [sys.executable, "-c", "import hermes_cli.main, os; print(os.environ['HERMES_HOME'])"],
        capture_output=True, text=True, timeout=120, cwd=cwd, env=env,
        check=False,
    )
    assert probe.returncode == 0, probe.stderr
    assert probe.stdout.strip() == str(fake_home / ".x")


def test_normalize_hermes_home_env_rewrites_tilde_and_leaves_absolute_alone(tmp_path, monkeypatch):
    from hermes_cli import _startup_fast

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", "~/.x")
    _startup_fast.normalize_hermes_home_env()
    assert os.environ["HERMES_HOME"] == str(tmp_path / ".x")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "abs"))
    _startup_fast.normalize_hermes_home_env()
    assert os.environ["HERMES_HOME"] == str(tmp_path / "abs")

    monkeypatch.delenv("HERMES_HOME")
    _startup_fast.normalize_hermes_home_env()
    assert "HERMES_HOME" not in os.environ


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("remove_cwd", [False, True], ids=["live", "deleted"])
def test_bootstrap_preserves_live_cwd_and_recovers_deleted_cwd(tmp_path, remove_cwd):
    cwd = tmp_path / "workspace"
    cwd.mkdir()
    probe = (
        "import os, sys\n"
        "os.chdir(sys.argv[1])\n"
        "if sys.argv[2] == 'deleted':\n"
        "    os.rmdir(sys.argv[1])\n"
        "import hermes_bootstrap\n"
        "print(os.getcwd())\n"
    )
    env = {**os.environ, "HERMES_HOME": str(tmp_path / ".hermes"),
           "PYTHONPATH": str(REPO_ROOT)}
    env.pop("HERMES_DEV", None)
    result = subprocess.run(
        [sys.executable, "-c", probe, str(cwd), "deleted" if remove_cwd else "live"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=60, cwd=REPO_ROOT, env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(REPO_ROOT if remove_cwd else cwd)
    assert "Traceback" not in result.stderr


def test_fast_version_parity(tmp_path):
    home = tmp_path / ".hermes"
    home.mkdir()
    result = _run_version({"HERMES_HOME": str(home)})
    assert result.returncode == 0, result.stderr
    out = result.stdout
    for field in ("Hermes Agent v", "Install directory:", "Python:", "OpenAI SDK:"):
        assert field in out, f"fast --version output missing {field!r}:\n{out}"
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("argv", [["update"], ["pm", "doctor"], ["gateway", "status"]])
def test_termux_chat_shortcut_leaves_subcommands_to_dispatch(monkeypatch, argv):
    from hermes_cli import main

    monkeypatch.setenv("PREFIX", "/data/data/com.termux/files/usr")
    monkeypatch.delenv("HERMES_TERMUX_DISABLE_FAST_CLI", raising=False)
    monkeypatch.setattr(sys, "argv", ["hermes", *argv])
    assert main._try_termux_fast_cli_launch() is False


def _write_hpkg(archive_path: Path, members: dict[str, bytes]) -> Path:
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for rel, data in members.items():
            zf.writestr(rel, data)
    return archive_path


def test_read_openai_version_from_hpkg_archive(tmp_path, monkeypatch):
    from hermes_cli import _startup_fast

    corrupt = tmp_path / "corrupt.hpkg"
    corrupt.write_bytes(b"not a zip archive")
    other = _write_hpkg(tmp_path / "anthropic.hpkg", {"anthropic/__init__.py": b""})
    openai_hpkg = _write_hpkg(
        tmp_path / "openai.hpkg",
        {"openai/_version.py": b'\xef\xbb\xbf__version__ = "2.54.0"  # x-release-please-version\n'},
    )

    monkeypatch.setattr(sys, "path", [str(corrupt), str(other), str(openai_hpkg)])
    assert _startup_fast.read_openai_version() == "2.54.0"

    loose_dir = tmp_path / "loose"
    (loose_dir / "openai").mkdir(parents=True)
    (loose_dir / "openai" / "_version.py").write_text('__version__ = "1.99.0"\n', encoding="utf-8")

    monkeypatch.setattr(sys, "path", [str(loose_dir), str(openai_hpkg)])
    assert _startup_fast.read_openai_version() == "1.99.0"

    monkeypatch.setattr(sys, "path", [str(openai_hpkg), str(loose_dir)])
    assert _startup_fast.read_openai_version() == "2.54.0"

    prefixed = _write_hpkg(
        tmp_path / "bundle.zip",
        {"vendor/openai/_version.py": b'__version__ = "2.60.1"\n'},
    )
    monkeypatch.setattr(sys, "path", [f"{prefixed}{os.sep}vendor"])
    assert _startup_fast.read_openai_version() == "2.60.1"


def test_fast_version_reports_openai_sdk_from_hpkg_via_pth(tmp_path):
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()
    _write_hpkg(site_dir / "anthropic.hpkg", {"anthropic/__init__.py": b""})
    _write_hpkg(
        site_dir / "openai.hpkg",
        {"openai/_version.py": b'__version__ = "2.54.0"  # x-release-please-version\n'},
    )
    (site_dir / "_hermes_hpkg.pth").write_text("anthropic.hpkg\nopenai.hpkg\n", encoding="utf-8")
    home = tmp_path / ".hermes"
    home.mkdir()

    probe = (
        "import site, sys\n"
        "site.addsitedir(sys.argv[1])\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "from hermes_cli import _startup_fast\n"
        "_startup_fast.print_fast_version_info(check_updates=False)\n"
        "assert 'openai' not in sys.modules\n"
    )
    env = {**os.environ, **_OFFLINE, "HERMES_HOME": str(home)}
    env.pop("HERMES_DEV", None)
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", probe, str(site_dir), str(REPO_ROOT)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=tmp_path,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "OpenAI SDK: 2.54.0" in result.stdout, result.stdout
    assert "OpenAI SDK: Not installed" not in result.stdout, result.stdout
