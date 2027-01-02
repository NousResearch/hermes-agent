"""An update leaves a running Desktop alone and installs the rebuilt app once it has quit."""
import argparse
import errno
import json
import os
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import desktop_parked_update, gui_uninstall, main_desktop, source_build
from hermes_cli.desktop_build_lock import DesktopBuildLock
from tests.hermes_cli.test_source_build import copy_freshness_scripts, stamp_product, use_host_node_as_pm_node
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux")


@pytest.fixture
def desktop_dir(tmp_path, monkeypatch):
    use_host_node_as_pm_node(monkeypatch)
    monkeypatch.setattr("hermes_cli._subprocess_compat.popen_detached", lambda *a, **k: None)
    root = tmp_path / "repo"
    desktop = root / "apps" / "desktop"
    (desktop / "src").mkdir(parents=True)
    (desktop / "src" / "main.ts").write_text("export {}\n", encoding="utf-8")
    copy_freshness_scripts(root)
    _pack(root, desktop / "release", "OLD")
    return desktop


def _pack(root, base, tag):
    resources = base / "linux-unpacked" / "resources"
    dist = resources / "app.asar.unpacked" / "dist"
    dist.mkdir(parents=True)
    (dist / "index.html").write_text(tag, encoding="utf-8")
    shutil.copy2("/bin/sleep", base / "linux-unpacked" / "hermes")  # a real program living in the build tree
    (resources / "install-stamp.json").write_text(json.dumps({"commit": tag}), encoding="utf-8")
    stamp_product(root, "desktop", dist)


def _installed(desktop_dir):
    stamp = desktop_dir / "release" / "linux-unpacked" / "resources" / "install-stamp.json"
    return json.loads(stamp.read_text(encoding="utf-8-sig"))["commit"]


def _open_app(desktop_dir, program="hermes"):
    app = subprocess.Popen([str(desktop_dir / "release" / "linux-unpacked" / program), "120"])
    wait_until(lambda: os.readlink(f"/proc/{app.pid}/exe").endswith(f"/{program}"), timeout=10)
    return app


def _quit(app):
    app.terminate()
    app.wait()


@pytest.fixture
def crash_reporter(desktop_dir):
    """Electron's crash reporter, which can outlive the app that started it."""
    shutil.copy2("/bin/sleep", desktop_dir / "release" / "linux-unpacked" / "chrome_crashpad_handler")
    reporter = _open_app(desktop_dir, "chrome_crashpad_handler")
    try:
        yield reporter
    finally:
        _quit(reporter)


@pytest.fixture
def parked_under_running_desktop(desktop_dir):
    app = _open_app(desktop_dir)
    try:
        staging = main_desktop._desktop_staging_dir(desktop_dir)
        _pack(desktop_dir.parents[1], staging, "NEW")
        main_desktop._promote_staged_desktop_app(desktop_dir, staging)
        yield app
    finally:
        app.kill()
        app.wait()


def test_running_desktop_is_left_alone_and_updated_after_it_quits(desktop_dir, parked_under_running_desktop):
    app = parked_under_running_desktop
    assert desktop_parked_update._install_after_quit(desktop_dir) == desktop_parked_update._RETRY
    assert app.poll() is None, "the update stopped the running Desktop"
    assert _installed(desktop_dir) == "OLD"

    app.terminate()
    app.wait()
    assert desktop_parked_update._install_after_quit(desktop_dir) == 0
    assert _installed(desktop_dir) == "NEW"
    assert not desktop_parked_update.parked_dir(desktop_dir).exists()


def test_crash_reporter_of_a_quit_desktop_does_not_hold_the_update(desktop_dir, crash_reporter):
    """The app quits before an in-app update, then reopens: it must be the new one."""
    staging = main_desktop._desktop_staging_dir(desktop_dir)
    _pack(desktop_dir.parents[1], staging, "NEW")
    assert main_desktop._promote_staged_desktop_app(desktop_dir, staging) is not None
    assert _installed(desktop_dir) == "NEW"


def test_waiting_build_installs_while_the_crash_reporter_still_runs(
        desktop_dir, crash_reporter, parked_under_running_desktop):
    assert desktop_parked_update._install_after_quit(desktop_dir) == desktop_parked_update._RETRY
    _quit(parked_under_running_desktop)
    assert crash_reporter.poll() is None
    assert desktop_parked_update._install_after_quit(desktop_dir) == 0
    assert _installed(desktop_dir) == "NEW"


def _running_seen_from_inside_the_app(desktop_dir):
    """What an update sees when the Desktop itself started it."""
    app = desktop_dir / "release" / "linux-unpacked" / "hermes"
    shutil.copy2("/bin/sh", app)
    code = ("import sys; from pathlib import Path; from hermes_cli.desktop_parked_update import _running; "
            "print(len(_running(Path(sys.argv[1]))))")
    seen = subprocess.run([str(app), "-c", '"$@"; exit $?', "sh", sys.executable, "-c", code, str(desktop_dir)],
                          cwd=Path(__file__).parents[2], capture_output=True, text=True, timeout=60, check=False)
    assert seen.returncode == 0, seen.stderr
    return int(seen.stdout)


def test_update_from_the_desktops_own_terminal_leaves_it_open(desktop_dir, crash_reporter):
    assert _running_seen_from_inside_the_app(desktop_dir) == 1


def test_old_release_that_updates_as_its_own_child_still_gets_the_swap(desktop_dir):
    """It starts no crash reporter, and reopens whatever is in ``release/`` when the update ends."""
    assert _running_seen_from_inside_the_app(desktop_dir) == 0


def test_parked_build_is_not_installed_when_the_checkout_moved_on(desktop_dir, parked_under_running_desktop):
    (desktop_dir / "src" / "main.ts").write_text("export const other = 1\n", encoding="utf-8")
    parked_under_running_desktop.terminate()
    parked_under_running_desktop.wait()
    assert desktop_parked_update._install_after_quit(desktop_dir) == 1
    assert _installed(desktop_dir) == "OLD"


@pytest.fixture
def builder(desktop_dir, monkeypatch):
    """The real build and command paths over a stand-in for the pnpm steps; ``fail`` breaks packaging."""
    root = desktop_dir.parents[1]
    (desktop_dir / "package.json").write_text("{}", encoding="utf-8")
    state = argparse.Namespace(tag="NEWER", fail=False)

    def run(_root, cmd, *_args, **_kwargs):
        if "builder" not in cmd:
            return
        if state.fail:
            raise subprocess.CalledProcessError(1, cmd)
        _pack(root, Path(cmd[-1].partition("=")[2]), state.tag)

    monkeypatch.setattr("hermes_cli.main.PROJECT_ROOT", root)
    monkeypatch.setattr(source_build, "run_in_custody", run)
    monkeypatch.setattr(source_build, "prepare_source_dependencies", lambda *a, **k: None)
    monkeypatch.setattr(source_build, "source_build_env", lambda *a, **k: dict(os.environ))
    monkeypatch.setattr(main_desktop, "_desktop_launch_env", lambda _args: (dict(os.environ), []))
    monkeypatch.setattr(main_desktop, "_register_linux_desktop_entry", lambda **_k: None)
    return state


def _force_build():
    main_desktop.cmd_gui(argparse.Namespace(force_build=True, build_only=True))


def test_failed_forced_rebuild_keeps_the_waiting_build(desktop_dir, builder, parked_under_running_desktop):
    builder.fail = True
    with pytest.raises(SystemExit) as failed:
        _force_build()
    assert failed.value.code == 1
    assert parked_under_running_desktop.poll() is None

    _quit(parked_under_running_desktop)
    assert desktop_parked_update._install_after_quit(desktop_dir) == 0
    assert _installed(desktop_dir) == "NEW"


def test_failed_repark_keeps_the_waiting_build(desktop_dir, builder, parked_under_running_desktop, monkeypatch):
    parked = desktop_parked_update.parked_dir(desktop_dir)
    rename = os.rename
    failed = False

    def fail_once(src, dst):
        nonlocal failed
        if Path(dst) == parked and not failed:
            failed = True
            raise OSError(errno.EIO, "simulated parking failure")
        rename(src, dst)

    monkeypatch.setattr(os, "rename", fail_once)
    with pytest.raises(SystemExit) as error:
        _force_build()
    assert failed and error.value.code == 1
    assert parked_under_running_desktop.poll() is None
    _quit(parked_under_running_desktop)
    assert desktop_parked_update._install_after_quit(desktop_dir) == 0
    assert _installed(desktop_dir) == "NEW"


@pytest.fixture
def stopped_while_replacing(desktop_dir, parked_under_running_desktop, monkeypatch):
    """A second build was killed after it moved the waiting one aside."""
    parked, rename = desktop_parked_update.parked_dir(desktop_dir), os.rename

    class Killed(BaseException):
        pass

    staging = main_desktop._desktop_staging_dir(desktop_dir)
    _pack(desktop_dir.parents[1], staging, "NEWER")

    def killed(src, dst):
        if Path(dst) == parked:
            raise Killed
        rename(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", killed)
        with pytest.raises(Killed):
            desktop_parked_update.park_while_desktop_runs(desktop_dir, staging)
    assert not desktop_parked_update.is_parked(desktop_dir)
    _quit(parked_under_running_desktop)


def test_a_build_stopped_while_replacing_the_waiting_one_does_not_lose_it(desktop_dir, builder, stopped_while_replacing):
    builder.fail = True
    with pytest.raises(SystemExit):
        _force_build()
    assert desktop_parked_update._install_after_quit(desktop_dir) == 0
    assert _installed(desktop_dir) == "NEW"


def test_an_uninstall_also_cancels_a_build_that_was_being_replaced(desktop_dir, stopped_while_replacing):
    with desktop_parked_update.cancelled_for_uninstall(desktop_dir):
        pass
    assert not desktop_parked_update.settle_parked_update(desktop_dir)
    assert _installed(desktop_dir) == "OLD"


def test_rebuild_supersedes_the_waiting_build_and_says_when_it_installs(
        desktop_dir, builder, parked_under_running_desktop, capsys):
    capsys.readouterr()
    _force_build()
    out = capsys.readouterr().out
    assert "installs after the app quits" in out
    assert "packaged app ready" not in out
    assert parked_under_running_desktop.poll() is None

    _quit(parked_under_running_desktop)
    builder.tag = "NEWEST"
    _force_build()  # nothing is open: installed at once, and the older waiting build goes
    assert "packaged app ready" in capsys.readouterr().out
    assert _installed(desktop_dir) == "NEWEST"
    assert not desktop_parked_update.parked_dir(desktop_dir).exists()


def test_failed_install_is_reported_and_the_build_kept_for_the_next_try(
        desktop_dir, parked_under_running_desktop, monkeypatch, capsys):
    _quit(parked_under_running_desktop)
    parked = desktop_parked_update.parked_dir(desktop_dir)
    rename = os.rename

    def refuse_parked(src, dst):
        if Path(src).parent == parked:
            raise OSError(errno.EIO, "simulated")
        rename(src, dst)

    with monkeypatch.context() as broken:
        broken.setattr(os, "rename", refuse_parked)
        assert desktop_parked_update._install_after_quit(desktop_dir) == 1
    assert _installed(desktop_dir) == "OLD"
    assert "It is kept" in capsys.readouterr().out

    desktop_parked_update.install_before_launch(desktop_dir, builds_nothing=True)
    assert _installed(desktop_dir) == "NEW"


def test_installer_survives_deleted_profile(desktop_dir, parked_under_running_desktop, tmp_path, monkeypatch):
    _quit(parked_under_running_desktop)
    home = tmp_path / "profiles" / "gone"
    home.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(sys, "argv", ["installer", "--install", str(desktop_dir)])
    monkeypatch.delitem(sys.modules, desktop_parked_update.__name__)
    with pytest.raises(SystemExit) as done:
        runpy.run_module(desktop_parked_update.__name__, run_name="__main__")
    assert done.value.code == 0
    assert _installed(desktop_dir) == "NEW"
    assert not home.exists()


@pytest.mark.parametrize("error", [AttributeError("'int' object has no attribute 'upper'"), SystemExit("config backend unavailable")],
                         ids=["numeric-log-level", "config-backend-down"])
def test_a_logging_setting_that_fails_does_not_cancel_the_install(desktop_dir, parked_under_running_desktop, monkeypatch, error):
    """The installer's output goes nowhere, so the update just never arrived."""
    def fail(**_kwargs):
        raise error

    monkeypatch.setattr("hermes_logging.setup_logging", fail)
    monkeypatch.setattr(sys, "argv", ["installer", "--install", str(desktop_dir)])
    _quit(parked_under_running_desktop)
    with pytest.raises(SystemExit) as done:
        runpy.run_module("hermes_cli.desktop_parked_update", run_name="__main__")
    assert done.value.code == 0 and _installed(desktop_dir) == "NEW"


def test_waiter_stops_after_one_failed_install(desktop_dir, parked_under_running_desktop, tmp_path, monkeypatch):
    _quit(parked_under_running_desktop)
    tries = tmp_path / "tries"
    code = f"import sys; open({str(tries)!r}, 'a').write('x'); sys.exit(1)"
    monkeypatch.setattr("hermes_cli._launchers.runtime_command", lambda *a, **k: [sys.executable, "-c", code])
    assert desktop_parked_update._wait(desktop_dir) == 1
    assert tries.read_text(encoding="utf-8") == "x"
    assert desktop_parked_update.is_parked(desktop_dir)


# Opened after the installer's own check, and after the check inside the swap.
@pytest.mark.parametrize("step", ["_swap_staged_desktop_app", "_move_live_app_aside"])
def test_app_reopened_just_before_the_swap_survives(desktop_dir, parked_under_running_desktop, monkeypatch, step):
    _quit(parked_under_running_desktop)
    reopened = []
    real = getattr(main_desktop, step)

    def reopen_first(*args, **kwargs):
        reopened.append(_open_app(desktop_dir))
        return real(*args, **kwargs)

    try:
        with monkeypatch.context() as racing:
            racing.setattr(main_desktop, step, reopen_first)
            assert desktop_parked_update._install_after_quit(desktop_dir) == desktop_parked_update._RETRY
        assert reopened[0].poll() is None, "the installer stopped the reopened Desktop"
        assert _installed(desktop_dir) == "OLD"
    finally:
        for app in reopened:
            _quit(app)
    assert desktop_parked_update._install_after_quit(desktop_dir) == 0
    assert _installed(desktop_dir) == "NEW"


def test_uninstall_is_not_undone_by_the_waiting_installer(
        desktop_dir, parked_under_running_desktop, tmp_path, monkeypatch):
    _quit(parked_under_running_desktop)
    home = tmp_path / "home"
    home.mkdir()
    (home / "hermes-agent").symlink_to(desktop_dir.parents[1])
    monkeypatch.setattr(gui_uninstall, "packaged_gui_app_paths", list)
    monkeypatch.setattr(gui_uninstall, "desktop_install_record", lambda: tmp_path / "record.json")
    remove, installs = gui_uninstall._remove_path, []

    def installer_runs_next(path):
        removed = remove(path)
        if path.name == "release":
            installs.append(desktop_parked_update._install_after_quit(desktop_dir))
        return removed

    monkeypatch.setattr(gui_uninstall, "_remove_path", installer_runs_next)
    gui_uninstall.uninstall_gui(home, remove_userdata=False)
    assert installs == [desktop_parked_update._RETRY]  # the uninstall holds the installer's lock
    assert desktop_parked_update._install_after_quit(desktop_dir) == 1
    assert not (desktop_dir / "release").exists()
    assert not desktop_parked_update.parked_dir(desktop_dir).exists()


def test_uninstall_goes_on_when_a_build_keeps_the_lock(desktop_dir, parked_under_running_desktop, capsys):
    with DesktopBuildLock(desktop_dir.parents[1]):
        with desktop_parked_update.cancelled_for_uninstall(desktop_dir, wait_s=0):
            assert not desktop_parked_update.is_parked(desktop_dir)
    assert "run this uninstall again" in capsys.readouterr().out


def test_update_refreshes_installed_copies_only_once_the_new_build_is_in(desktop_dir, builder, monkeypatch):
    refreshed = []
    monkeypatch.setattr(main_desktop, "_refresh_installed_desktop_apps",
                        lambda directory: refreshed.append(_installed(directory)))
    app = _open_app(desktop_dir)
    try:
        source_build._build_desktop_product(desktop_dir.parents[1], dict(os.environ), lambda _stage: None)
        assert app.poll() is None
        assert refreshed == [], "an installed copy was refreshed from the old build"
    finally:
        _quit(app)
    assert desktop_parked_update._install_after_quit(desktop_dir) == 0
    assert refreshed == ["NEWER"]
