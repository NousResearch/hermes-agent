"""Real-home guards are exercised against disposable protected roots only."""
from __future__ import annotations

import io
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import textwrap

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def protected_home(tmp_path, monkeypatch):
    from tests import conftest

    root = tmp_path / "protected"
    root.mkdir()
    (root / "file.txt").write_text("unchanged", encoding="utf-8")
    (root / "empty").mkdir()
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [root])
    yield root
    # Restore access before tmp_path/pytest cleanup even when an assertion fails.
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])


def _open_close(path):
    with open(path, encoding="utf-8"):
        pass


def _io_open_close(path):
    # io.open is a separate guarded entry point from builtins.open (HomeIOGuard wraps both);
    # bare `open` would only re-exercise the builtin-open case above.
    with io.open(path, encoding="utf-8"):  # noqa: UP020 — exercise io.open separately
        pass


def _os_open_close(path):
    descriptor = os.open(path, os.O_RDONLY)
    os.close(descriptor)


_OPERATIONS = {
    "builtin-open": _open_close,
    "io-open": _io_open_close,
    "os-open": _os_open_close,
    "read-text": lambda path: path.read_text(encoding="utf-8"),
    "write-text": lambda path: path.write_text("changed", encoding="utf-8"),
    "read-bytes": lambda path: path.read_bytes(),
    "write-bytes": lambda path: path.write_bytes(b"changed"),
    "stat": lambda path: path.stat(),
    "lstat": lambda path: path.lstat(),
    "unlink": lambda path: path.unlink(),
    "remove": lambda path: os.remove(path),
    "rename-out": lambda path: path.rename(path.parent.parent / "moved.txt"),
    "replace-out": lambda path: path.replace(path.parent.parent / "replaced.txt"),
    "mkdir": lambda path: (path.parent / "new").mkdir(),
    "makedirs": lambda path: os.makedirs(path.parent / "deep" / "child"),
    "rmdir": lambda path: (path.parent / "empty").rmdir(),
    "rmtree": lambda path: shutil.rmtree(path.parent),
    "listdir": lambda path: os.listdir(path.parent),
    "scandir": lambda path: list(os.scandir(path.parent)),
    "sqlite": lambda path: sqlite3.connect(path.parent / "state.db").close(),
}


@pytest.mark.parametrize("operation", _OPERATIONS, ids=_OPERATIONS)
def test_io_guard_denies_protected_roots_before_mutation(protected_home, operation):
    with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
        _OPERATIONS[operation](protected_home / "file.txt")


def test_payload_manifest_probe_reads_are_exempt_and_writes_are_not(tmp_path, monkeypatch):
    """A default install lives inside the home, so pm's sealed-payload probe reads
    ``<home>/manifest.json`` from every test that imports the bootstrap. Only that exact read is
    exempt: writing it, removing it, or touching any sibling in the home stays refused."""
    import json
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    manifest = home / "manifest.json"
    sibling = home / "config.yaml"
    manifest.write_text('{"repo": "hermes-agent"}', encoding="utf-8")  # before the root is guarded
    sibling.write_text("model: real", encoding="utf-8")
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr(
        "tests.home_io_guard._PAYLOAD_MANIFEST_PROBE", os.path.normcase(str(manifest)))
    try:
        assert json.loads(manifest.read_text(encoding="utf-8"))["repo"] == "hermes-agent"
        for change in (lambda: manifest.write_text("clobbered", encoding="utf-8"),
                       lambda: manifest.unlink(),
                       lambda: sibling.write_text("clobbered", encoding="utf-8"),
                       lambda: shutil.rmtree(home)):
            with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
                change()
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])
    # Checked with the root unguarded again: any read of a guarded path is itself refused, and the
    # refusals above must have left both files untouched.
    assert manifest.is_file() and sibling.read_text(encoding="utf-8") == "model: real"


def test_payload_manifest_probe_exemption_does_not_follow_a_symlink(tmp_path, monkeypatch):
    """The exemption is a path, not a promise: a symlink planted at it must not smuggle home state."""
    from tests import conftest

    home = tmp_path / "protected"
    home.mkdir()
    state = home / "sessions.jsonl"
    state.write_text("user state", encoding="utf-8")
    manifest = home / "manifest.json"
    try:
        manifest.symlink_to(state)
    except OSError:  # Windows without Developer Mode
        pytest.skip("platform cannot create symlinks")
    monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [home])
    monkeypatch.setattr(
        "tests.home_io_guard._PAYLOAD_MANIFEST_PROBE", os.path.normcase(str(manifest)))
    try:
        with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
            manifest.read_text(encoding="utf-8")
    finally:
        monkeypatch.setattr(conftest, "_REAL_HERMES_ROOT_CANDIDATES", [])


def test_rename_cannot_overwrite_a_protected_destination(protected_home, tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("external", encoding="utf-8")
    with pytest.raises((AssertionError, pytest.fail.Exception), match="REAL hermes home"):
        source.replace(protected_home / "file.txt")
    assert source.read_text(encoding="utf-8") == "external"


def test_installed_desktop_app_can_be_read_but_never_changed(tmp_path, monkeypatch):
    from tests import conftest

    app = tmp_path / "Applications" / "Hermes.app"
    (app / "Contents").mkdir(parents=True)
    plist = app / "Contents" / "Info.plist"
    plist.write_text("unchanged", encoding="utf-8")
    replacement = tmp_path / "Hermes.app.new"
    replacement.mkdir()
    changes = [lambda: shutil.rmtree(app), plist.unlink, lambda: replacement.replace(app),
               lambda: plist.write_text("clobbered", encoding="utf-8")]
    try:  # Windows without Developer Mode cannot create symlinks
        (tmp_path / "linked").symlink_to(app.parent, target_is_directory=True)
        changes.append(lambda: shutil.rmtree(tmp_path / "linked" / "Hermes.app"))
    except OSError:
        pass
    monkeypatch.setattr(conftest, "_REAL_INSTALLED_GUI_APPS", [os.path.normcase(os.path.realpath(app))])
    assert plist.read_text(encoding="utf-8") == "unchanged"
    for change in changes:
        with pytest.raises(pytest.fail.Exception, match="REAL installed Hermes desktop app"):
            change()
    assert plist.read_text(encoding="utf-8") == "unchanged"


def test_unprotected_paths_and_open_descriptors_still_work(protected_home, tmp_path):
    target = tmp_path / "allowed" / "file.txt"
    target.parent.mkdir()
    target.write_text("ok", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "ok"
    fd = os.open(target, os.O_RDONLY)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        assert stream.read() == "ok"
    moved = target.replace(target.with_name("moved.txt"))
    assert list(moved.parent.iterdir()) == [moved]
    moved.unlink()
    moved.parent.rmdir()
    connection = sqlite3.connect(tmp_path / "allowed.db")
    connection.close()


@pytest.mark.allow_real_home_io
def test_explicit_opt_out_allows_only_the_disposable_canary(protected_home):
    target = protected_home / "file.txt"
    target.write_text("opted out", encoding="utf-8")
    assert target.read_text(encoding="utf-8") == "opted out"


def test_close_keeps_a_reused_descriptors_new_owner(tmp_path, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    first, second = tmp_path / "first", tmp_path / "second"
    first.touch()
    second.touch()
    original_close = os.close
    reopened = []

    def close_and_reopen(fd):
        original_close(fd)
        reopened.append(os.open(second, os.O_RDONLY))

    guard = HomeIOGuard(list)
    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(os, "close", close_and_reopen)
            guard.install(patcher)
            fd = os.open(first, os.O_RDONLY)
            os.close(fd)
            assert reopened == [fd], "the test must exercise descriptor reuse"
            assert guard.directories[fd] == second
    finally:
        for fd in reopened:
            original_close(fd)


def test_path_metadata_exemption_tracks_path_changes(protected_home, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    target = protected_home / "file.txt"
    guard = HomeIOGuard(lambda: [protected_home])
    monkeypatch.setenv("PATH", str(protected_home))
    guard.check(target, metadata=True)  # executable lookup, not a state read
    monkeypatch.setenv("PATH", str(protected_home.parent))
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(target, metadata=True)


def test_relative_path_metadata_exemption_tracks_working_directory(protected_home, tmp_path, monkeypatch):
    from tests.home_io_guard import HomeIOGuard

    target = protected_home / "file.txt"
    guard = HomeIOGuard(lambda: [protected_home])
    other = tmp_path / "other"
    other.mkdir()
    (other / "nested").mkdir()
    monkeypatch.setenv("PATH", "../protected")
    monkeypatch.chdir(other)
    guard.check(target, metadata=True)
    monkeypatch.chdir(other / "nested")
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(target, metadata=True)


def test_resolving_a_path_entry_under_the_home_is_command_lookup(protected_home, monkeypatch):
    """Command resolution realpath()s a PATH entry under the home (``~/.hermes/tools/<tool>``)
    to tell Hermes-managed bin dirs apart; that lstats the entry and each of its ancestors."""
    from tests.home_io_guard import HomeIOGuard

    entry = protected_home / "tools" / "npm" / "bin"
    guard = HomeIOGuard(lambda: [protected_home])
    monkeypatch.setenv("PATH", str(entry))
    guard.check(entry, metadata=True)
    guard.check(entry.parent, metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(protected_home / "tools" / "other", metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(entry.parent, metadata=False)


def test_pm_tool_store_binary_can_be_read_but_never_changed(tmp_path, monkeypatch):
    """The PM tool store (the managed interpreter's ``tools`` sibling) holds install machinery,
    not user state: the doctor PM-store probe hashes the launched ripgrep and reads it back
    through a fixture symlink, content reads the guard must allow. Destructive ops and
    user-state siblings stay refused; an arbitrary <root>/tools dir is not the managed store."""
    from tests import home_io_guard
    from tests.home_io_guard import HomeIOGuard

    root = tmp_path / "home"
    store = root / "tools"
    tool = store / "ripgrep-15.2.0-linux-x64" / "rg"
    tool.parent.mkdir(parents=True)
    tool.write_bytes(b"ripgrep-binary")
    monkeypatch.setattr(home_io_guard, "_PM_TOOL_STORE_STRS", (os.path.normcase(str(store)),))
    guard = HomeIOGuard(lambda: [root])
    guard.check(tool)                 # open / read_bytes / read_text
    guard.check(tool, metadata=True)  # stat / access
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(tool, destructive=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(root / "auth.json")
    link = tmp_path / "link-rg"
    link.symlink_to(tool)
    guard.check(link)  # a fixture symlink resolving into the tool store is readable too
    with monkeypatch.context() as patcher:
        guard.install(patcher)
        assert tool.read_bytes() == b"ripgrep-binary"
        assert link.read_bytes() == b"ripgrep-binary"
        with pytest.raises(AssertionError, match="REAL hermes home"):
            tool.write_bytes(b"clobbered")
        with pytest.raises(AssertionError, match="REAL hermes home"):
            tool.unlink()
    assert tool.read_bytes() == b"ripgrep-binary"


def test_unlinking_a_fixture_symlink_into_a_guarded_root_removes_only_the_link(tmp_path, monkeypatch):
    """Entry-modifying ops act on the directory entry, not a symlink's target: removing a
    fixture symlink that points into the guarded root deletes the link and leaves the target
    untouched. Removing the guarded target itself is still refused."""
    from tests.home_io_guard import HomeIOGuard

    root = tmp_path / "home"
    root.mkdir()
    target = root / "file.txt"
    target.write_text("unchanged", encoding="utf-8")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    guard = HomeIOGuard(lambda: [root])
    with monkeypatch.context() as patcher:
        guard.install(patcher)
        link.unlink()  # removes the link, not the guarded target
        with pytest.raises(AssertionError, match="REAL hermes home"):
            target.unlink()
    assert not link.exists()
    assert target.read_text(encoding="utf-8") == "unchanged"


def test_checkout_inside_a_guarded_root_is_not_hermes_state():
    """The default install checks the repo out INSIDE the home (install.sh:
    INSTALL_DIR=$HERMES_HOME/hermes-agent): the checkout, its .venv and test
    data are exempt even when the guarded root contains them; siblings under
    that root are still refused."""
    from tests.home_io_guard import HomeIOGuard

    guard = HomeIOGuard(lambda: [PROJECT_ROOT.parent])
    guard.check(PROJECT_ROOT / "tests" / "home_io_guard.py")
    guard.check(PROJECT_ROOT / ".venv" / "bin" / "python", metadata=True)
    with pytest.raises(AssertionError, match="REAL hermes home"):
        guard.check(PROJECT_ROOT.parent / "config.yaml")


@pytest.mark.parametrize("kind", ["environments", "test-environment"])
def test_pm_generation_dir_around_the_running_venv_is_the_interpreter(tmp_path, kind):
    """scripts/run_tests.sh runs ``<home>/installs/<key>/<kind>/<gen>/venv`` with HOME pointed at the
    run's fake home, so that venv sits under the guarded root. `hermes update` probes
    ``<venv>/../hermes_cli/main.py`` (update_owning_install) and must not trip the guard."""
    from tests.home_io_guard import _pm_generation_dirs

    generation = tmp_path / ".hermes" / "installs" / "0123456789abcdef" / kind / "gen-1"
    venv = generation / "venv"
    venv.mkdir(parents=True)
    assert _pm_generation_dirs([venv]) == {generation.resolve()}
    # Only a generation venv: a checkout's .venv or a venv elsewhere adds nothing new.
    assert _pm_generation_dirs([tmp_path / "checkout" / ".venv", tmp_path / "other" / "venv"]) == set()


def test_hermes_exported_scratch_tmp_is_not_the_test_temp_root(tmp_path):
    """A Hermes-launched shell hands pytest TMPDIR=<home>/cache/scratch (tagged by
    HERMES_SCRATCH_DIR). With that home guarded, honoring it would put the session
    sandbox, basetemp and every tempfile default inside the guarded root; the
    conftest must drop Hermes' own export before anything allocates temp space."""
    home = tmp_path / "home"
    scratch = home / "cache" / "scratch"
    scratch.mkdir(parents=True)
    probe = tmp_path / "test_probe.py"
    probe.write_text(textwrap.dedent(f"""
        import tempfile
        from pathlib import Path

        def test_temp_root_is_outside_the_honored_home():
            home = Path({str(home)!r}).resolve()
            assert not Path(tempfile.gettempdir()).resolve().is_relative_to(home)
            with tempfile.TemporaryDirectory() as made:
                assert not Path(made).resolve().is_relative_to(home)
        """), encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("TMPDIR", "TMP", "TEMP", "HERMES_SCRATCH_DIR", "HERMES_TEST_SANDBOX_HOME")}
    env.update(HERMES_HOME=str(home), TMPDIR=str(scratch), HERMES_SCRATCH_DIR=str(scratch))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.conftest", "-p", "no:cacheprovider", "-q", str(probe)],
        cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
