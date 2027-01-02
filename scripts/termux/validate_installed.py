"""Exercise a freshly installed Termux bundle with networking disabled."""
from __future__ import annotations

from collections.abc import Iterable
import contextlib
import errno
import json
import os
from pathlib import Path
import re
import select
import shutil
import struct
import subprocess
import tempfile
import time

_HOME_ENV_KEYS = ("HERMES_HOME", "HOME", "PYTHONPYCACHEPREFIX")
_TRANSIENT_CLEANUP_ERRNOS = frozenset({
    errno.ENOTEMPTY,
    errno.EEXIST,
    errno.EBUSY,
    errno.ENOENT,
})


def run(argv: list[str], env: dict[str, str], cwd: Path) -> subprocess.CompletedProcess:
    result = subprocess.run(argv, env=env, cwd=cwd, capture_output=True, text=True, encoding="utf-8", timeout=90, check=False)
    print("+", " ".join(argv), flush=True)
    print(result.stdout, result.stderr, flush=True)
    result.check_returncode()
    return result


def _process_alive(proc) -> bool:
    import psutil

    try:
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def _wait_processes_gone(processes: list, *, label: str, timeout: float = 10.0) -> None:
    remaining = list(processes)
    deadline = time.monotonic() + timeout
    while remaining and time.monotonic() < deadline:
        remaining = [p for p in remaining if _process_alive(p)]
        if remaining:
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
    remaining = [p for p in remaining if _process_alive(p)]
    if remaining:
        raise RuntimeError(f"{label} still alive: {[p.pid for p in remaining]}")


def stop_child_tree(child: subprocess.Popen) -> None:
    import psutil
    from agent.deadline import kill_process_tree

    if child.poll() is not None:
        return
    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError, OSError):
        descendants = []
    kill_process_tree(child.pid)
    child.wait(timeout=10)
    _wait_processes_gone(descendants, label="TUI children", timeout=10.0)


def _normalize_roots(homes: Path | str | Iterable[Path | str]) -> tuple[Path, ...]:
    items = (homes,) if isinstance(homes, (Path, str)) else tuple(homes)
    resolved: list[Path] = []
    for item in items:
        try:
            current = Path(item).resolve()
        except OSError:
            continue
        if any(current == root or current.is_relative_to(root) for root in resolved):
            continue
        resolved = [root for root in resolved if not root.is_relative_to(current)]
        resolved.append(current)
    return tuple(resolved)


def _root_prefixes(homes: Path | str | Iterable[Path | str]) -> tuple[str, ...]:
    items = (homes,) if isinstance(homes, (Path, str)) else tuple(homes)
    prefixes: list[str] = []
    for item in items:
        raw = os.path.normpath(os.path.abspath(os.fspath(item)))
        variants = [raw]
        with contextlib.suppress(OSError):
            resolved = os.path.normpath(os.fspath(Path(raw).resolve()))
            if resolved != raw:
                variants.append(resolved)
        for prefix in variants:
            if prefix != os.sep and prefix not in prefixes:
                prefixes.append(prefix)
    return tuple(prefixes)


def _path_under_prefixes(raw: str, prefixes: tuple[str, ...]) -> bool:
    if not raw:
        return False
    cleaned = raw.removesuffix(" (deleted)")
    if not os.path.isabs(cleaned):
        return False
    norm = os.path.normpath(cleaned)
    return any(norm == prefix or norm.startswith(prefix + os.sep) for prefix in prefixes)


def _read_proc_ppid(pid: int, *, proc_root: Path = Path("/proc")) -> int | None:
    """Parent PID from /proc/<pid>/status, or None when unreadable."""
    try:
        status_text = (proc_root / str(pid) / "status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for line in status_text.splitlines():
        if line.startswith("PPid:"):
            try:
                return int(line.split()[1])
            except (IndexError, ValueError):
                return None
    return None


def _ancestor_pids(pid: int) -> set[int]:
    """Ancestors of *pid* by walking PPid from /proc, without psutil.parents()."""
    ancestors: set[int] = set()
    seen = {pid}
    current = pid
    for _ in range(2048):  # cycle / corrupt-PPid guard
        parent = _read_proc_ppid(current)
        if parent is None or parent <= 0 or parent in seen:
            break
        ancestors.add(parent)
        seen.add(parent)
        current = parent
    return ancestors


def _excluded_pids() -> set[int]:
    excluded = {os.getpid()}
    if hasattr(os, "getpgrp"):
        with contextlib.suppress(OSError):
            excluded.add(os.getpgrp())
    excluded.update(_ancestor_pids(os.getpid()))
    return excluded


def _proc_open_file_paths(proc) -> list[str]:
    # Reading /proc/<pid>/fd avoids psutil's os.stat() on foreign files and keeps unlinked log targets visible.
    fd_dir = f"/proc/{proc.pid}/fd"
    if os.path.isdir(fd_dir):
        try:
            entries = os.listdir(fd_dir)
        except OSError:
            return []
        paths: list[str] = []
        for name in entries:
            with contextlib.suppress(OSError):
                target = os.readlink(os.path.join(fd_dir, name))
                if target.startswith(os.sep):
                    paths.append(target)
        return paths
    import psutil

    try:
        return [entry.path for entry in proc.open_files() if entry.path]
    except (psutil.Error, OSError, SystemError):
        return []


def _process_uses_home(proc, prefixes: tuple[str, ...]) -> bool:
    import psutil

    # macOS psutil can raise SystemError from sysctl(KERN_PROCARGS2) on foreign processes.
    try:
        environ = proc.environ()
    except (psutil.Error, OSError, SystemError):
        environ = {}
    if any(_path_under_prefixes(value, prefixes) for key in _HOME_ENV_KEYS if (value := environ.get(key))):
        return True
    try:
        cwd = proc.cwd()
    except (psutil.Error, OSError, SystemError):
        cwd = None
    if cwd and _path_under_prefixes(cwd, prefixes):
        return True
    return any(_path_under_prefixes(path, prefixes) for path in _proc_open_file_paths(proc))


def _gateway_pids_for_roots(roots: tuple[Path, ...]) -> list[int]:
    candidates = [
        candidate
        for root in roots
        for candidate in (root, root / "state")
        if (candidate / "gateway.pid").exists() or (candidate / "gateway_state.json").exists()
    ]
    if not candidates:
        return []
    try:
        from gateway.status import live_gateway_pid_for_home
    except ImportError:
        return []

    pids: list[int] = []
    for candidate in candidates:
        with contextlib.suppress(OSError):
            pid = live_gateway_pid_for_home(candidate)
            if pid is not None:
                pids.append(pid)
    return pids


def _find_home_processes(roots: tuple[Path, ...], prefixes: tuple[str, ...]) -> list:
    import psutil

    if not roots or not prefixes:
        return []
    excluded = _excluded_pids()
    found: dict[int, object] = {}
    for pid in _gateway_pids_for_roots(roots):
        if pid in excluded:
            continue
        with contextlib.suppress(psutil.NoSuchProcess, psutil.AccessDenied):
            proc = psutil.Process(pid)
            if _process_alive(proc):
                found[proc.pid] = proc
    for proc in psutil.process_iter():
        if proc.pid in excluded or proc.pid in found:
            continue
        if _process_alive(proc) and _process_uses_home(proc, prefixes):
            found[proc.pid] = proc
    return list(found.values())


def stop_home_processes(homes: Path | str | Iterable[Path | str], *, timeout: float = 10.0) -> None:
    from agent.deadline import kill_process_tree

    items = (homes,) if isinstance(homes, (Path, str)) else tuple(homes)
    roots = _normalize_roots(items)
    prefixes = _root_prefixes(items)
    if not roots or not prefixes:
        return
    deadline = time.monotonic() + timeout
    while True:
        targets = _find_home_processes(roots, prefixes)
        if not targets:
            return
        for proc in targets:
            if _process_alive(proc):
                kill_process_tree(proc.pid)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.05, remaining))
    survivors = _find_home_processes(roots, prefixes)
    if survivors:
        raise RuntimeError(f"Processes still using {roots[0]}: {[p.pid for p in survivors]}")


def remove_proof_home(home: Path, *, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while True:
        stop_home_processes(home, timeout=max(0.1, deadline - time.monotonic()))
        if not home.exists():
            return
        try:
            shutil.rmtree(home)
            return
        except OSError as exc:
            if not home.exists():
                return
            remaining = deadline - time.monotonic()
            if exc.errno not in _TRANSIENT_CLEANUP_ERRNOS or remaining <= 0:
                raise
            time.sleep(min(0.05, remaining))


@contextlib.contextmanager
def proof_home_dir(base_dir: Path, *, cleanup_timeout: float = 10.0):
    home = Path(tempfile.mkdtemp(prefix="hermes-install-proof-", dir=base_dir))
    failed = False
    try:
        yield home
    except BaseException:
        failed = True
        raise
    finally:
        try:
            remove_proof_home(home, timeout=cleanup_timeout)
        except BaseException:
            if not failed:
                raise


def _tui_home_roots(cwd: Path, env: dict[str, str]) -> tuple[Path | str, ...]:
    homes: list[Path | str] = [cwd]
    if hermes_home := env.get("HERMES_HOME"):
        homes.append(hermes_home)
    return tuple(homes)


def _teardown_tui(child: subprocess.Popen, cwd: Path, env: dict[str, str]) -> None:
    roots = _tui_home_roots(cwd, env)
    try:
        stop_child_tree(child)
    finally:
        stop_home_processes(roots)


def tui_smoke(launcher: Path, env: dict[str, str], cwd: Path) -> None:
    import fcntl
    import pty
    import termios

    master, slave = pty.openpty()
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
    child = subprocess.Popen(
        [str(launcher), "--tui"], stdin=slave, stdout=slave, stderr=slave,
        cwd=cwd, env={**env, "TERM": "xterm-256color"}, start_new_session=True,
    )
    os.close(slave)
    captured = bytearray()
    ready = False
    failed = False
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if select.select([master], [], [], 0.5)[0]:
                try:
                    chunk = os.read(master, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                captured.extend(chunk)
                plain = re.sub(rb"\x1b\[[0-?]*[ -/]*[@-~]", b"", bytes(captured))
                if b"Setup Required" in plain and b"/model" in plain:
                    ready = True
                    break
            if child.poll() is not None:
                break
        if not ready:
            raise RuntimeError("TUI never reached its real setup screen:\n" + captured.decode(errors="replace"))
        print("TUI_SETUP_SCREEN_OK", flush=True)
    except BaseException:
        failed = True
        raise
    finally:
        try:
            _teardown_tui(child, cwd, env)
        except BaseException:
            if not failed:
                raise
        finally:
            os.close(master)


def validate_update_refusal(project_root: Path, result: subprocess.CompletedProcess) -> None:
    from hermes_cli.update_contract import COMMIT_BUILD_UPDATE_MESSAGE, is_commit_build

    # Commit artifacts have no update channel, even when installed through dpkg.
    commit_build = is_commit_build(project_root)
    expected = COMMIT_BUILD_UPDATE_MESSAGE if commit_build else "pkg upgrade hermes-agent"
    if result.returncode != 2 or expected not in result.stdout + result.stderr:
        raise RuntimeError(f"wrong updater refusal ({result.returncode}): {result.stdout}\n{result.stderr}")
    print("COMMIT_BUILD_UPDATE_REFUSAL_OK" if commit_build else "APT_UPDATE_REFUSAL_OK", flush=True)


def build_validation_env(prefix: Path, root: Path, home: Path) -> dict[str, str]:
    return {
        "PREFIX": str(prefix),
        "HOME": str(home),
        "HERMES_HOME": str(home / "state"),
        "PATH": str(prefix / "bin"),
        "TERM": "xterm-256color",
        "LANG": "C.UTF-8",
        "LD_LIBRARY_PATH": ":".join((
            str(root / "tools/node" / prefix.relative_to("/") / "lib"),
            str(root / "tools/ffmpeg" / prefix.relative_to("/") / "lib"),
            str(root / "runtime-libs/lib"),
        )),
        "HERMES_RUNTIME_DIR": str(root / "tools"),
        "HERMES_DISABLE_LAZY_INSTALLS": "1",
        "PYTHONPATH": str(root / "app"),
        "PYTHONPYCACHEPREFIX": str(home / "pycache"),
    }


def main() -> None:
    prefix = Path(os.environ["PREFIX"])
    root = prefix / "lib/hermes-agent"
    with proof_home_dir(prefix / "tmp") as home:
        env = build_validation_env(prefix, root, home)
        launcher = prefix / "bin/hermes"
        run([str(launcher), "--version"], env, home)
        run([str(launcher), "chat", "--help"], env, home)
        run([str(prefix / "bin/hermes-acp"), "--check"], env, home)
        python = root / "venv/bin/python"
        run([
            str(python), "-c",
            "import ctypes, ssl, sqlite3, bz2, lzma, zlib, hashlib, readline; "
            "import cli, run_agent, tui_gateway.server; "
            "from hermes_cli.config import detect_install_method; "
            "assert detect_install_method() == 'apt'; "
            "print('CLI_AND_STDLIB_IMPORTS_OK')",
        ], env, home)
        natives = json.loads((root / "native-wheels.json").read_text(encoding="utf-8-sig"))
        run([
            str(python), str(root / "app/scripts/termux/build_wheels.py"),
            "--import-modules", *natives,
        ], env, home)
        node = root / "tools/node" / prefix.relative_to("/") / "bin/node"
        run([str(node), "--version"], env, home)
        run([str(node), str(root / "tools/npm/lib/node_modules/npm/bin/npm-cli.js"), "--version"], env, home)
        run([str(root / "tools/ripgrep/rg"), "--version"], env, home)
        ffmpeg = root / "tools/ffmpeg" / prefix.relative_to("/") / "bin/ffmpeg"
        output = home / "silence.wav"
        run([str(ffmpeg), "-hide_banner", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "0.1", str(output)], env, home)
        import wave
        with wave.open(str(output), "rb") as audio:
            assert audio.getnframes() > 0 and audio.getframerate() == 16000
        print("FFMPEG_MEDIA_CONVERSION_OK", flush=True)
        run([
            str(python), "-c",
            "import pm; issues = pm.check(); "
            "assert not issues, issues; print('PM_RUNTIME_TOOLS_OK')",
        ], env, home)
        result = subprocess.run([str(launcher), "update"], env=env, cwd=home, capture_output=True, text=True, encoding="utf-8", timeout=60, check=False)
        validate_update_refusal(root / "app", result)
        tui_smoke(launcher, env, home)
        print("INSTALLED_BUNDLE_VALIDATION_OK", flush=True)


if __name__ == "__main__":
    main()
