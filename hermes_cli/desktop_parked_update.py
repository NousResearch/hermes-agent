"""A rebuilt Desktop app that waits for the running one to quit.

``hermes update`` from a terminal, cron or the gateway rebuilds the packaged Desktop while it may be
open from ``apps/desktop/release``. Swapping that tree means stopping the app or crashing it, so the
verified pack is parked beside it and installed by the usual swap once nothing runs from
``release/``: by a detached waiter, the next ``hermes desktop`` or the next update. Windows never
gets here: its exe lock makes the build stop the app before packing.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

# A ``.staging-*`` name: git and the build receipts already ignore it. A build sweeps it only when
# it is unfinished; a ready one goes once a newer pack is verified.
_PARKED = ".staging-parked"
_REPLACED = ".staging-parked.previous"  # the waiting pack while a newer one takes its place
_READY = "ready"  # written last: a pack without it is a leftover, never installed
_POLL_S = 2.0
_FAILED = 1
_RETRY = 75
_MODULE = "hermes_cli.desktop_parked_update"  # not __name__: the waiter runs as __main__


def parked_dir(desktop_dir: Path) -> Path:
    return desktop_dir / _PARKED


def is_parked(desktop_dir: Path) -> bool:
    return (parked_dir(desktop_dir) / _READY).is_file()


def recover_parked(desktop_dir: Path) -> None:
    """Put the waiting pack back when a build was stopped while replacing it. The caller holds the build lock."""
    replaced = desktop_dir / _REPLACED
    if (replaced / _READY).is_file() and not is_parked(desktop_dir):
        shutil.rmtree(parked_dir(desktop_dir), ignore_errors=True)
        os.rename(replaced, parked_dir(desktop_dir))


def sweep_leftovers(desktop_dir: Path, prefix: str) -> None:
    """Delete what earlier builds left in their staging folders, but keep a finished pack that waits."""
    recover_parked(desktop_dir)
    for stale in desktop_dir.glob(f"{prefix}*"):
        if stale.name != _PARKED or not is_parked(desktop_dir):
            shutil.rmtree(stale, ignore_errors=True)


def discard_parked(desktop_dir: Path) -> None:
    (parked_dir(desktop_dir) / _READY).unlink(missing_ok=True)
    shutil.rmtree(parked_dir(desktop_dir), ignore_errors=True)


def _running(desktop_dir: Path) -> list[int]:
    """PIDs of an open Desktop. Electron's crash reporter also runs from the build tree and outlives an app
    that quits for an in-app update, so it does not count by itself."""
    from hermes_cli.main_desktop import _desktop_ancestor_in, _desktop_processes_from_build

    procs = _desktop_processes_from_build(desktop_dir)
    if app := [proc.pid for proc in procs if Path(proc.info["exe"]).name != "chrome_crashpad_handler"]:
        return app
    # The scan leaves out a Desktop this process runs inside: its terminal, or an old release's in-app
    # update, which needs the swap to reopen. Those old releases start no crash reporter.
    ancestor = _desktop_ancestor_in(desktop_dir) if procs else None
    return [ancestor] if ancestor else []


def refuse_running_desktop(desktop_dir: Path) -> None:
    """For the swap of a pack that waited: ``OSError`` when the Desktop was opened again."""
    if running := _running(desktop_dir):
        raise OSError(f"Hermes Desktop was opened again (pid {running[0]})")


def park_while_desktop_runs(desktop_dir: Path, staging_dir: Path) -> bool:
    """Park the verified ``staging_dir`` when a Desktop runs from ``release/``; False = swap it now."""
    if sys.platform == "win32" or not _running(desktop_dir):
        return False
    parked = parked_dir(desktop_dir)
    previous = desktop_dir / _REPLACED
    # Publish the marker with the pack so even a full disk leaves the waiting build usable.
    (staging_dir / _READY).touch()
    replacing = is_parked(desktop_dir)
    if replacing:
        os.rename(parked, previous)
    else:
        discard_parked(desktop_dir)
    try:
        os.rename(staging_dir, parked)
    except OSError:
        if replacing:
            os.rename(previous, parked)
        raise
    if replacing:
        shutil.rmtree(previous, ignore_errors=True)
    _wait_for_quit(desktop_dir)
    return True


def _wait_for_quit(desktop_dir: Path) -> None:
    from hermes_cli._launchers import runtime_command
    from hermes_cli._subprocess_compat import popen_detached

    argv, env = _outside_our_service(
        runtime_command(desktop_dir.parents[1], ["--wait", str(desktop_dir)], module=_MODULE))
    print("  ✓ Hermes Desktop is open, so it was left running. The new version installs when you quit it.")
    try:
        # detached-spawn: ok — it outlives the update that built the app; one per checkout (file lock)
        popen_detached(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, close_fds=True)
    except OSError as exc:
        print(f"  ⚠ Could not wait for that in the background ({exc}); `hermes desktop` installs it instead.")


def _outside_our_service(argv: list[str]) -> tuple[list[str], Optional[dict]]:
    """An update sent from chat runs inside the gateway's systemd service and then restarts it, which
    ends everything in that service: give the waiter a scope of its own where systemd can make one."""
    if not sys.platform.startswith("linux"):
        return argv, None
    from gateway.systemd_scope import (
        _build_systemd_scope_argv, _systemd_run_user_scope_available, systemd_user_bus_env)

    if not _systemd_run_user_scope_available():
        return argv, None
    return (_build_systemd_scope_argv(argv, f"{os.getpid()}-{int(time.time())}", prefix="hermes-desktop-install",
                                      memory_max=False), systemd_user_bus_env())


def _parked_is_current(desktop_dir: Path, update_env: Optional[dict] = None) -> bool:
    """The checkout still holds the sources the parked pack was built from. An update (``update_env``)
    also asks, as for an installed app, whether a build at HEAD would bake another install stamp."""
    from hermes_cli.desktop_build_reuse import _stamp_drift
    from hermes_cli.main_desktop import _desktop_packaged_executable_in
    from hermes_cli.source_build import source_product_current

    exe = _desktop_packaged_executable_in(parked_dir(desktop_dir)) if is_parked(desktop_dir) else None
    if exe is None:
        return False
    resources = exe.parent.parent / "Resources" if sys.platform == "darwin" else exe.parent / "resources"
    root = desktop_dir.parents[1]
    return source_product_current(root, "desktop", resources / "app.asar.unpacked" / "dist") and (
        update_env is None or _stamp_drift(root, resources / "install-stamp.json", update_env) == [])


def update_waits(desktop_dir: Path) -> bool:
    """A finished build of these sources waits to be installed, so ``release/`` holds an older one."""
    return _parked_is_current(desktop_dir)


def ready_line(desktop_dir: Path, ready: str, source_mode: bool = False) -> str:
    """*ready*, the line saying the app in ``release/`` is good to go, unless a newer one waits."""
    if source_mode or not update_waits(desktop_dir):
        return ready
    return "✓ The new Hermes Desktop is built and installs after the app quits"


def settle_parked_update(desktop_dir: Path, update_env: Optional[dict] = None) -> bool:
    """True when a parked pack makes a build unnecessary: installed now, or kept while the Desktop
    still runs. The caller holds the desktop build lock."""
    recover_parked(desktop_dir)
    if not _parked_is_current(desktop_dir, update_env):
        return False
    if _running(desktop_dir):
        _wait_for_quit(desktop_dir)
        return True
    if _install(desktop_dir) is not None:
        return True
    if _running(desktop_dir):  # opened again just before the swap
        _wait_for_quit(desktop_dir)
        return True
    return False


def _install(desktop_dir: Path) -> Optional[Path]:
    """Install the parked pack; None = not installed, and the pack is kept for a later try."""
    from hermes_cli.main_desktop import _refresh_installed_desktop_apps, _swap_staged_desktop_app

    exe = _swap_staged_desktop_app(desktop_dir, parked_dir(desktop_dir), deferred=True)
    if exe is not None:
        print("  ✓ Installed the Hermes Desktop update that was waiting for the app to quit")
        _refresh_installed_desktop_apps(desktop_dir)
    elif not _running(desktop_dir):
        print("  ⚠ Could not install the waiting Hermes Desktop update. It is kept, and the next "
              "`hermes desktop` or `hermes update` tries again.")
    return exe


def acquire_build_lock(lock, desktop_dir: Path, wait_s: float = 30) -> bool:
    """``lock.acquire()`` for a launch, riding out the few seconds a waiter needs to install."""
    return _acquire_within(lock, wait_s if is_parked(desktop_dir) else 0)


def _acquire_within(lock, wait_s: float) -> bool:
    deadline = time.monotonic() + wait_s
    while not lock.acquire():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)
    return True


@contextmanager
def cancelled_for_uninstall(desktop_dir: Path, wait_s: float = 60) -> Iterator[None]:
    """Remove the app inside this block: a waiting pack is cancelled first, and the installer's own
    lock is held, so it can neither be halfway through nor put the app back. A build that keeps the
    lock longer than ``wait_s`` does not stop the uninstall."""
    from hermes_cli.desktop_build_lock import DesktopBuildLock

    if sys.platform == "win32" or not desktop_dir.is_dir():  # Windows never parks a pack
        yield
        return
    lock = DesktopBuildLock(desktop_dir.parents[1])
    try:
        try:
            if not lock.acquire():
                print("  → Waiting for a running Hermes update or Desktop build to finish...")
            if not _acquire_within(lock, wait_s):
                print("  ⚠ A Hermes update or Desktop build is still running and may put the app back. "
                      "If it does, run this uninstall again.")
        except OSError as exc:
            print(f"  ⚠ Could not lock the Desktop build folder ({exc}); removing the app anyway.")
        try:
            for pack in (parked_dir(desktop_dir), desktop_dir / _REPLACED):
                (pack / _READY).unlink(missing_ok=True)
        except OSError as exc:
            print(f"  ⚠ Could not cancel the waiting Hermes Desktop update: {exc}")
        yield
    finally:
        lock.release()


def install_before_launch(desktop_dir: Path, *, builds_nothing: bool) -> None:
    """For a launch that skips the build (the Linux menu entry): install a waiting pack if it can be
    done now. Never blocks the launch."""
    from hermes_cli.desktop_build_lock import DesktopBuildLock

    lock = DesktopBuildLock(desktop_dir.parents[1])
    try:
        if builds_nothing and is_parked(desktop_dir) and acquire_build_lock(lock, desktop_dir, wait_s=5):
            settle_parked_update(desktop_dir)
    except OSError as exc:
        print(f"  ⚠ Could not install the waiting Hermes Desktop update ({exc}); opening the current app.")
    finally:
        lock.release()


def _install_after_quit(desktop_dir: Path) -> int:
    from hermes_cli.desktop_build_lock import DesktopBuildLock

    lock = DesktopBuildLock(desktop_dir.parents[1])
    if not lock.acquire():
        return _RETRY
    try:
        if not _parked_is_current(desktop_dir):
            return _FAILED  # other sources now, or no answer: the next launch or update decides or rebuilds
        if _running(desktop_dir):
            return _RETRY  # reopened meanwhile
        if _install(desktop_dir) is not None:
            return 0
        return _RETRY if _running(desktop_dir) else _FAILED
    finally:
        lock.release()


def _wait(desktop_dir: Path) -> int:
    """Install once the app has quit. A failed install ends the wait instead of repeating it: the
    pack stays for the next launch or update."""
    from gateway.status import _try_acquire_file_lock
    from hermes_cli._launchers import runtime_command
    from hermes_cli.desktop_build_lock import DesktopBuildLock
    from hermes_cli.update_lock import update_in_progress

    root = desktop_dir.parents[1]
    slot = DesktopBuildLock(root).path.with_suffix(".waiter")
    slot.parent.mkdir(parents=True, exist_ok=True)
    with slot.open("a+", encoding="utf-8") as handle:
        if not _try_acquire_file_lock(handle):
            return 0
        while is_parked(desktop_dir):
            # An update that is running settles the parked pack itself; taking its lock would fail it.
            if not _running(desktop_dir) and not update_in_progress(root):
                # A new process: this one may be days old, with the checkout updated under it.
                done = subprocess.run(runtime_command(root, ["--install", str(desktop_dir)], module=_MODULE),
                                      stdin=subprocess.DEVNULL, check=False, timeout=900)
                if done.returncode not in (0, _RETRY):
                    return done.returncode
            time.sleep(_POLL_S)
    return 0


if __name__ == "__main__":
    action, target = sys.argv[1], Path(sys.argv[2])
    if action == "--wait":
        sys.exit(_wait(target))
    else:
        if is_parked(target):  # nobody sees this process's output: a failed install goes to the log
            from hermes_logging import setup_logging

            try:
                setup_logging(mode="gui")
            except (Exception, SystemExit) as exc:  # health: allow BLE001 -- a bad logging setting must not cancel the install
                print(f"Could not initialize Desktop update logging: {exc}", file=sys.stderr)
        sys.exit(_install_after_quit(target))
