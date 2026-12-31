"""Data deletion respects declared runtime ownership, confirmation and scope."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import uninstall


@pytest.fixture
def layout(tmp_path, monkeypatch):
    user = tmp_path / "user"
    user.mkdir()
    home = user / "hermes-data"
    source = home / "workspace" / "custom-source"
    store = home / "machine" / "tool-store"
    userdata = user / "desktop-data"
    witnesses = [source / "hermes_cli" / "__init__.py", store / "python" / "python.exe",
                 home / "installs" / "other-install" / "facts.json", home / "bin" / "hermes.cmd",
                 home / "profiles" / "sibling" / "config.yaml",
                 home / "cache" / "partials" / ".locks" / "other-profile-transfer"]
    for path in witnesses:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("keep", encoding="utf-8")
    data = [home / "config.yaml", home / "sessions" / "session.json", home / "workspace" / "notes.txt",
            home / ".env", home / "logs" / "file"]
    for path in data:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if path.suffix in {".yaml", ".json"} else "user data", encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: user)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setattr(uninstall, "get_project_root", lambda: source)
    monkeypatch.setattr(uninstall, "get_hermes_home", lambda: home)
    monkeypatch.setattr("hermes_cli.gui_uninstall.desktop_userdata_dir", lambda: userdata)
    return home, witnesses, data


@pytest.mark.parametrize("mode", ["confirmed", "cancel", "dry-run"])
def test_data_only_preserves_runtime_and_sibling_homes(layout, monkeypatch, mode):
    import json
    from pm.environments import install_state_dir, runtime_facts_path, selected_venv

    monkeypatch.delattr(Path, "is_junction", raising=False)
    home, witnesses, data = layout
    source = uninstall.get_project_root()
    generation = install_state_dir(source) / "environments" / "selected"
    generation.mkdir(parents=True)
    (generation / "pyvenv.cfg").write_text("include-system-site-packages = false", encoding="utf-8")
    runtime_facts_path(source).write_text(json.dumps({"packages": {"venv": {"environment": str(generation)}}}), encoding="utf-8")
    monkeypatch.setattr("builtins.input", lambda *args: "no")
    uninstall.run_data_uninstall(SimpleNamespace(yes=mode != "cancel", dry_run=mode == "dry-run"))
    assert selected_venv(source) == generation
    assert all(path.read_text(encoding="utf-8") == "keep" for path in witnesses)
    assert all(path.exists() is (mode != "confirmed") for path in data)
    assert home.is_dir()


def test_data_only_reports_a_failed_removal(layout, monkeypatch, capsys):
    home, witnesses, _ = layout
    real = uninstall.shutil.rmtree

    def refuse(path, *args, **kwargs):
        if Path(path) == home / "sessions":
            raise PermissionError("fixture holds sessions")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(uninstall.shutil, "rmtree", refuse)
    with pytest.raises(SystemExit) as failure:
        uninstall.run_data_uninstall(SimpleNamespace(yes=True, dry_run=False))
    assert failure.value.code != 0
    output = capsys.readouterr().out
    assert "Hermes data removed" not in output
    assert str(home / "sessions") in output
    assert all(path.exists() for path in witnesses)


def test_named_home_does_not_erase_siblings_or_desktop_data(layout, monkeypatch):
    home, witnesses, _ = layout
    active = home / "profiles" / "active"
    active.mkdir()
    config = active / "config.yaml"
    config.write_text("model: selected", encoding="utf-8")
    userdata = home.parent / "desktop-data"
    userdata.mkdir()
    (userdata / "preferences.json").write_text("keep", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(active))
    monkeypatch.setattr(uninstall, "get_hermes_home", lambda: active)
    uninstall.run_data_uninstall(SimpleNamespace(yes=True))
    assert not config.exists()
    assert all(path.exists() for path in witnesses)
    assert (userdata / "preferences.json").read_text(encoding="utf-8") == "keep"


def _default_home(layout, monkeypatch, target=None):
    """``(platform default home, desktop data beside it)``, the home a link to ``target`` when given."""
    default, userdata = layout[0].parent / ".hermes", layout[0].parent / "desktop-data"
    userdata.mkdir()
    if target is not None:
        try:
            default.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"native symlink creation unavailable: {exc}")
    monkeypatch.setenv("HERMES_HOME", str(default))
    monkeypatch.setattr(uninstall, "get_hermes_home", lambda: default)
    return default, userdata


@pytest.mark.parametrize("linked", [False, True])
def test_data_only_removes_desktop_data_left_without_a_home(layout, tmp_path, monkeypatch, linked):
    """Also when the default home links to a missing folder whose own path looks like a named profile."""
    target = tmp_path / "other" / ".hermes" / "profiles" / "local-data"
    _, userdata = _default_home(layout, monkeypatch, target if linked else None)
    uninstall.run_data_uninstall(SimpleNamespace(yes=True))
    assert not userdata.exists()


@pytest.mark.parametrize("kind", ["root", "linked root", "named"])
def test_data_only_never_recreates_a_home_gone_during_confirmation(layout, tmp_path, monkeypatch, kind):
    target = tmp_path / "other" / ".hermes" / "profiles" / "local-data"
    default, userdata = _default_home(layout, monkeypatch, target if kind == "linked root" else None)
    home = {"root": default, "linked root": target, "named": default / "profiles" / "active"}[kind]
    home.mkdir(parents=True)
    (home / "config.yaml").write_text("model: selected", encoding="utf-8")
    if kind == "named":
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setattr(uninstall, "get_hermes_home", lambda: home)
    moved = home.with_name("elsewhere")

    def confirm(*_args):
        home.rename(moved)
        return "yes"
    monkeypatch.setattr("builtins.input", confirm)
    with pytest.raises(SystemExit):
        uninstall.run_data_uninstall(SimpleNamespace(yes=False))
    assert (moved / "config.yaml").exists() and userdata.exists()
    assert not home.exists()


def test_only_a_missing_root_is_planned_as_one(layout, monkeypatch):
    from hermes_cli.data_cleanup import plan_data_removal

    default, _ = _default_home(layout, monkeypatch)
    project = uninstall.get_project_root()
    assert plan_data_removal(default, project).missing_root
    assert not plan_data_removal(default / "profiles" / "gone", project).missing_root
    default.mkdir()
    assert not plan_data_removal(default, project).missing_root


@pytest.fixture
def retired(layout, monkeypatch):
    """The home an interrupted ``hermes profile delete`` leaves: its record is written, its files remain."""
    from hermes_constants import mark_named_profile_deleted

    home, _, _ = layout
    gone = home / "profiles" / "retired"
    gone.mkdir()
    (gone / "config.yaml").write_text("model: selected", encoding="utf-8")
    mark_named_profile_deleted(gone, incomplete=True)
    monkeypatch.setenv("HERMES_HOME", str(gone))
    monkeypatch.setattr(uninstall, "get_hermes_home", lambda: gone)
    return gone


@pytest.mark.parametrize("registry_left", [True, False])
def test_data_only_finishes_an_interrupted_delete(retired, layout, registry_left):
    """Explicit cleanup of a retired home, also when the delete already took its ``runtime`` folder. Its
    ordinary writers stay refused."""
    from hermes_cli.active_sessions import _FileLock

    lock = retired / "runtime" / "active_sessions.lock"
    if registry_left:
        lock.parent.mkdir()
    with pytest.raises(FileNotFoundError), _FileLock(lock):
        pass
    uninstall.run_data_uninstall(SimpleNamespace(yes=True))
    assert not (retired / "config.yaml").exists()
    assert (retired.parent / ".deleted" / "retired").exists()
    assert all(path.exists() for path in layout[1])
    with pytest.raises(FileNotFoundError), _FileLock(lock):
        pass


# A chat opened before the delete: holds the registry lock, then records itself as live and lets go.
_OLD_CHAT = """
import os, sys
from pathlib import Path
from hermes_cli import active_sessions as a
state = Path(sys.argv[1])
with open(state.with_suffix(".lock"), "a+b") as fh:
    a._flock(fh, lock=True)
    print("held", flush=True)
    sys.stdin.readline()
    entry = a._lease_entry(lease_id="old", session_id="chat", surface="cli", metadata=None, track_liveness=True)
    state.write_text(a.json.dumps({"entries": [entry]}), encoding="utf-8")
print("released", flush=True)
sys.stdin.readline()
"""


def test_data_only_waits_for_the_registry_lock_of_a_retired_home(retired, monkeypatch, capsys):
    import subprocess
    import sys
    import threading

    from hermes_cli import active_sessions

    state = retired / "runtime" / "active_sessions.json"
    state.parent.mkdir()
    waiting, real_flock, ended = threading.Event(), active_sessions._flock, []

    def flock(fh, **kwargs):
        waiting.set()
        real_flock(fh, **kwargs)

    def recover():
        try:
            uninstall.run_data_uninstall(SimpleNamespace(yes=True))
        except SystemExit as exc:
            ended.append(exc.code)
    monkeypatch.setattr(active_sessions, "_flock", flock)
    chat = subprocess.Popen([sys.executable, "-c", _OLD_CHAT, str(state)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, cwd=Path(uninstall.__file__).parents[1])
    recovery = threading.Thread(target=recover, daemon=True)
    try:
        assert chat.stdout.readline() == "held\n"
        recovery.start()
        assert waiting.wait(60)
        assert recovery.is_alive() and (retired / "config.yaml").exists()
        chat.stdin.write("\n")
        chat.stdin.flush()
        assert chat.stdout.readline() == "released\n"
        recovery.join(60)
        assert ended == [1]  # it read the registry only after the chat had written it
        assert f"live chat sessions still own {retired}" in capsys.readouterr().out
        assert (retired / "config.yaml").exists()
    finally:
        chat.kill()
        chat.communicate()
        if recovery.ident:
            recovery.join(60)


@pytest.mark.parametrize("marked", [True, False])
@pytest.mark.parametrize("step", ["_drain_manual_gateway", "gateway.status._try_acquire_file_lock",
                                  "hermes_cli.active_sessions._read_entries"])
def test_data_only_never_recreates_a_home_that_disappears(retired, monkeypatch, step, marked):
    """Gone while the gateway drains, before the registry lock, or before the last writer locks."""
    from pkgutil import resolve_name

    from hermes_constants import clear_named_profile_deleted
    from hermes_cli import data_cleanup_holders

    if not marked:
        clear_named_profile_deleted(retired)
    module, _, name = (step if "." in step else f"{data_cleanup_holders.__name__}.{step}").rpartition(".")
    real = getattr(resolve_name(module), name)

    def disappears_after(*args, **kwargs):
        result = real(*args, **kwargs)
        if retired.exists():
            retired.rename(retired.with_name("elsewhere"))
        return result
    monkeypatch.setattr(f"{module}.{name}", disappears_after)
    with pytest.raises(FileNotFoundError), data_cleanup_holders.quiescent_home(retired):
        pytest.fail("the home is gone")
    assert not retired.exists()


@pytest.mark.parametrize("kind", ["marked", "unmarked", "root"])
def test_data_only_never_recreates_a_home_gone_right_before_its_first_lock(retired, layout, monkeypatch, kind):
    """The rename lands after every check of the home, as the checkpoint lock is taken."""
    from agent.checkpoints import pruning
    from hermes_cli.data_cleanup_holders import quiescent_home
    from hermes_constants import clear_named_profile_deleted

    if kind != "marked":
        clear_named_profile_deleted(retired)
    home = layout[0] if kind == "root" else retired
    moved, take = home.with_name("elsewhere"), pruning.store_lock

    def renamed_first(*args, **kwargs):
        home.rename(moved)
        return take(*args, **kwargs)
    monkeypatch.setattr(pruning, "store_lock", renamed_first)
    with pytest.raises(FileNotFoundError), quiescent_home(home):
        pytest.fail("the home is gone")
    assert moved.is_dir() and not home.exists()
    monkeypatch.setattr(pruning, "store_lock", take)  # nor is one already gone at the start
    with pytest.raises(FileNotFoundError), quiescent_home(home):
        pytest.fail("the home is gone")
    assert not home.exists()


def test_directory_replaced_with_a_link_does_not_expand_removal(layout, tmp_path):
    from hermes_cli.data_cleanup import plan_data_removal, remove_data

    home, _, _ = layout
    original = home / "workspace"
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    witness = foreign / "notes.txt"
    witness.write_text("not Hermes data", encoding="utf-8")
    probe = tmp_path / "symlink-probe"
    try:
        probe.symlink_to(foreign, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"native symlink creation unavailable: {exc}")
    probe.unlink()
    plan = plan_data_removal(home, uninstall.get_project_root())
    original.rename(home / "workspace-moved")
    original.symlink_to(foreign, target_is_directory=True)
    _, failures = remove_data(plan)
    assert failures
    assert witness.read_text(encoding="utf-8") == "not Hermes data"


def test_data_only_preserves_the_containing_bundled_application(layout, monkeypatch):
    import json
    from hermes_cli.bundled_app import PAYLOAD_DIR_NAME

    home, _, data = layout
    app = home / "installed-app"
    payload = app / "resources" / PAYLOAD_DIR_NAME
    project = payload / "repo"
    project.mkdir(parents=True)
    (project / "install-stamp.json").write_text(json.dumps({"payload": "bundled"}), encoding="utf-8")
    shell = app / "Hermes.exe"
    shell.write_bytes(b"retained app bytes")
    (payload / "venv").mkdir()
    manifest = payload / "manifest.json"
    manifest.write_text(json.dumps({"repo": "repo", "venv": "venv"}), encoding="utf-8")
    monkeypatch.setattr(uninstall, "get_project_root", lambda: project)
    uninstall.run_data_uninstall(SimpleNamespace(yes=True))
    assert shell.read_bytes() == b"retained app bytes"
    assert manifest.is_file()
    assert all(not path.exists() for path in data)


@pytest.mark.platforms("posix")  # AppImage payload copies exist only on Linux
def test_data_only_keeps_sibling_appimage_bundle_copies(layout, monkeypatch):
    """Run from one AppImage payload copy under <home>/bundles/<key>, a
    data-only removal must keep every sibling copy: each belongs to some
    installed AppImage, not to the user's data."""
    import json
    from hermes_cli.bundled_app import PAYLOAD_DIR_NAME

    home, _, data = layout
    store = home / "bundles"
    image = home.parent / "Applications" / "Hermes.AppImage"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"\x7fELF\x02\x01\x01\x00AI\x02" + bytes(64))
    image.chmod(0o755)
    copies = {}
    for key in ("1.0.3-own", "1.0.4-sibling"):
        project = store / key / PAYLOAD_DIR_NAME / "hermes-agent"
        project.mkdir(parents=True)
        (project / "install-stamp.json").write_text(json.dumps({"payload": "bundled"}), encoding="utf-8")
        (store / key / "complete.json").write_text(
            json.dumps({"key": key, "appImagePath": str(image), "channel": "stable"}), encoding="utf-8")
        copies[key] = project
    monkeypatch.setattr(uninstall, "get_project_root", lambda: copies["1.0.3-own"])
    uninstall.run_data_uninstall(SimpleNamespace(yes=True))
    assert all((project / "install-stamp.json").is_file() for project in copies.values())
    assert all((store / key / "complete.json").is_file() for key in copies)
    assert all(not path.exists() for path in data)


def test_data_only_works_from_a_self_contained_runtime_without_an_app(layout, monkeypatch):
    """A Termux-shaped runtime (sealed, APT-owned, no Electron app around it)
    must plan a data-only removal instead of hunting for a desktop app."""
    import json

    home, _, data = layout
    package = home.parent / "usr" / "lib" / "hermes-agent"
    project = package / "app"
    (project / "hermes_cli").mkdir(parents=True)
    (project / "hermes_cli" / "__init__.py").write_text("", encoding="utf-8")
    (project / "install-stamp.json").write_text(json.dumps(
        {"payload": "runtime", "distribution": "apt-termux", "updateMechanism": "external"}), encoding="utf-8")
    (package / "venv").mkdir()
    monkeypatch.setattr(uninstall, "get_project_root", lambda: project)
    uninstall.run_data_uninstall(SimpleNamespace(yes=True))
    assert all(not path.exists() for path in data)
    assert (project / "install-stamp.json").is_file() and (package / "venv").is_dir()
