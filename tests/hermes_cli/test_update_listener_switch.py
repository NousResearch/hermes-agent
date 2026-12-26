"""HACORE-893 (D7a) Slice 3: compatible listener switch, blocked-switch status, and local activation contracts."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import control_socket, status as gateway_status
from hermes_cli import (
    gateway_profile_lifecycle,
    update_cmd,
    update_cmd_commit,
    update_cmd_fleet,
    update_cmd_posix_pause as pause,
    update_cmd_stale_survivors,
    update_cmd_windows as win,
    update_cmd_zip,
    update_pause_record as pause_record,
    update_state_compat as compat,
)
from hermes_cli._early_recovery_zip import ZIP_SWAP_JOURNAL, zip_swap_owner_lock
from persistence.sqlite.authority.state_compat import running_release
from persistence_assembly import open_persistence, profile_scope
from pm import environments as pm_env
from session_rules.state_compat import (
    FEATURE_MARKER_PREFIX,
    STATE_FEATURES,
    WRITER_KEY,
    release_for,
)
from tests.fixtures.child_env import hermes_child_env
from tests.waiting import pid_gone, wait_until

REPO_ROOT = Path(__file__).resolve().parents[2]
_COMPAT_REL = Path("session_rules/state_compat.py")
_DDL_REL = Path("persistence/sqlite/_schema_ddl.py")
_ACCEPT_REL = Path("gateway/listener/accept.py")

_LISTENER_PEER_SCRIPT = r"""
import asyncio
import json
import os
import shutil
import signal
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

repo_root, home_str, checkout_str, instance_id, mode, ready_file = sys.argv[1:7]
sys.path.insert(0, repo_root)

from gateway.control_socket import CONTROL_PROTOCOL_VERSION, GatewayControlServer
from gateway.listener import owner as owner_mod
from gateway.listener.control import listener_identity, replace_listener_verb
from gateway.status import get_process_start_time
from gateway.webapp_listener import clear_isolated_owner, mark_isolated_owner

owner_mod.__file__ = str(Path(checkout_str) / "gateway" / "listener" / "owner.py")
if mode == "skew":
    import hermes_cli.main
    from gateway import code_skew
    code_skew._PROJECT_ROOT = Path(checkout_str)
    code_skew.record_boot_fingerprint()


class _EchoProtocol(asyncio.Protocol):
    def __init__(self, **_kwargs):
        self._transport = None

    def connection_made(self, transport):
        self._transport = transport

    def data_received(self, data):
        if self._transport is not None:
            self._transport.write(data)


async def _main():
    home = Path(home_str)
    home.mkdir(parents=True, exist_ok=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    sock.setblocking(False)
    port = sock.getsockname()[1]

    fake_server = SimpleNamespace(
        should_exit=False,
        config=SimpleNamespace(http_protocol_class=_EchoProtocol, backlog=16),
        server_state=None,
        lifespan=SimpleNamespace(state={}),
    )
    acceptor = owner_mod.ListenerOwner(sock, fake_server)
    marker = mark_isolated_owner(home)
    loop = asyncio.get_running_loop()
    runner = SimpleNamespace(
        session_api=SimpleNamespace(acceptor=acceptor),
        session_runtime_descriptor={"instance_id": instance_id, "state": "ready", "runtime_protocol": 1},
        _draining=(mode == "draining"),
        _restart_requested=(mode == "restart_requested"),
    )
    if mode == "draining":
        runner.session_runtime_descriptor["state"] = "draining"

    def _identify():
        payload = {
            "protocol": CONTROL_PROTOCOL_VERSION,
            "pid": os.getpid(),
            "start_time": get_process_start_time(os.getpid()),
            "hermes_home": str(home.resolve()),
            "instance_id": runner.session_runtime_descriptor["instance_id"],
            "state": "draining" if runner._draining else runner.session_runtime_descriptor["state"],
        }
        if mode != "no_listener_pid":
            payload.update(listener_identity(runner))
        if runner._restart_requested:
            payload["restart_requested"] = True
        if mode == "skew":
            payload["code_skew"] = code_skew.detect_code_skew()
        return payload

    def _pause_for_update(_params=None):
        Path(home / "pause-called").write_text("1", encoding="utf-8")
        return {"pid": os.getpid(), "pausing": True}

    def _cancel_pause(_params=None):
        return {"cancelled": True}

    ctrl = GatewayControlServer(
        home,
        verb_handlers={
            "identify": _identify,
            "pause-for-update": _pause_for_update,
            "cancel-update-pause": _cancel_pause,
        },
    )
    if mode != "unknown_verb":
        ctrl.private_handlers["replace-listener"] = replace_listener_verb(runner, loop)

    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)

    try:
        first_pid = await acceptor.replace(None)
        started = await ctrl.start()
        assert started, "control socket failed to start"
        Path(ready_file).write_text(
            json.dumps({
                "pid": os.getpid(),
                "ct": get_process_start_time(os.getpid()),
                "listener_pid": first_pid,
                "port": port,
                "instance_id": instance_id,
            }),
            encoding="utf-8",
        )
        await stop.wait()
    finally:
        await ctrl.stop()
        await acceptor.close()
        sock.close()
        clear_isolated_owner(marker)


asyncio.run(_main())
"""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _init_checkout(root: Path, *, schema_version: int | None = None, features: frozenset[str] = STATE_FEATURES) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "config", "user.email", "t@example.invalid")
    _git(root, "config", "user.name", "T")
    _git(root, "config", "commit.gpgsign", "false")
    accept_dst = root / _ACCEPT_REL
    accept_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REPO_ROOT / _ACCEPT_REL, accept_dst)
    (accept_dst.parent / "__init__.py").write_text("", encoding="utf-8")
    if schema_version is None:
        schema_version = running_release().schema_version
    _write_compat_files(root, schema_version=schema_version, features=features)
    (root / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "0.1.0"\n', encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "initial")
    return root


def _write_compat_files(root: Path, *, schema_version: int, features: frozenset[str]) -> None:
    compat_path = root / _COMPAT_REL
    ddl_path = root / _DDL_REL
    compat_path.parent.mkdir(parents=True, exist_ok=True)
    ddl_path.parent.mkdir(parents=True, exist_ok=True)
    items = ", ".join(repr(item) for item in sorted(features))
    compat_path.write_text(f"STATE_FEATURES = frozenset({{{items}}})\n", encoding="utf-8")
    ddl_path.write_text(f"SCHEMA_VERSION = {schema_version}\n", encoding="utf-8")


def _seed_store(
    home: Path,
    *,
    markers: tuple[str, ...] = (),
    writer_raw: str | None = None,
    epochs: int = 1,
    journal_mode: str | None = None,
) -> Path:
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home), eager=True) as store:
        for idx in range(epochs):
            store.runtime.begin_epoch(instance_id=f"owner-{idx}")
    db = home / "state.db"
    with closing(sqlite3.connect(db)) as conn:
        for name in markers:
            conn.execute(
                "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '{}')",
                (FEATURE_MARKER_PREFIX + name,),
            )
        if writer_raw is not None:
            conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, ?)", (WRITER_KEY, writer_raw))
        conn.commit()
        if journal_mode is not None:
            conn.execute(f"PRAGMA journal_mode={journal_mode}")
    return db


def _fingerprint(path: Path) -> tuple[bytes, int]:
    st = path.stat()
    return hashlib.sha256(path.read_bytes()).digest(), st.st_mtime_ns


def _make_fake_venv(gen_dir: Path, *, python_target: str | None = None, version: str | None = None) -> Path:
    import sysconfig

    venv = gen_dir / "venv"
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    ver = version or f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    (venv / "pyvenv.cfg").write_text(f"version = {ver}\n", encoding="utf-8")
    py_link = bin_dir / "python"
    py_link.symlink_to(python_target or os.path.realpath(sys.executable))
    purelib = Path(sysconfig.get_path("purelib"))
    if purelib.is_dir():
        lib_dir = venv / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
        lib_dir.mkdir(parents=True, exist_ok=True)
        (lib_dir / "site-packages").symlink_to(purelib)
    return venv


def _write_pm_facts(hermes_home: Path, checkout: Path, venv: Path) -> Path:
    state_dir = hermes_home / "installs" / pm_env.install_key(checkout)
    state_dir.mkdir(parents=True, exist_ok=True)
    facts_path = state_dir / "facts.json"
    facts_path.write_text(
        json.dumps({"packages": {"venv": {"environment": str(venv.resolve())}}}),
        encoding="utf-8",
    )
    return facts_path


def _tcp_echo(sock: socket.socket, payload: bytes) -> bytes:
    sock.settimeout(5.0)
    sock.sendall(payload)
    received = bytearray()
    while len(received) < len(payload):
        chunk = sock.recv(len(payload) - len(received))
        assert chunk, "connection closed mid-echo"
        received.extend(chunk)
    return bytes(received)


def _ready_record(path: Path) -> dict | None:
    """The record a child writes once it is ready; ``None`` until then, also while the new file is still empty."""
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    return json.loads(text) if text else None


@contextlib.contextmanager
def _spawn_listener_peer(
    tmp_path: Path,
    home: Path,
    checkout: Path,
    *,
    mode: str = "ready",
    instance_id: str | None = None,
    extra_env: dict[str, str] | None = None,
    python_exe: str | None = None,
):
    script = tmp_path / f"peer-{uuid.uuid4().hex[:8]}.py"
    script.write_text(_LISTENER_PEER_SCRIPT, encoding="utf-8")
    ready_file = tmp_path / f"peer-ready-{uuid.uuid4().hex[:8]}.json"
    inst = instance_id or f"inst-{uuid.uuid4().hex[:8]}"
    user_home = tmp_path / f"u-{uuid.uuid4().hex[:6]}"
    user_home.mkdir(parents=True, exist_ok=True)
    env = hermes_child_env(
        ("PATH", "LANG", "LC_ALL", "TZ", "TMPDIR"),
        HOME=str(user_home),
        HERMES_HOME=str(home),
        PYTHONUNBUFFERED="1",
        **(extra_env or {}),
    )
    real_kill = os.kill
    proc = subprocess.Popen(
        [python_exe or sys.executable, str(script), str(REPO_ROOT), str(home), str(checkout), inst, mode, str(ready_file)],
        env=env,
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        def _ready():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(f"peer exited early rc={proc.returncode}\n{out}\n{err}")
            return _ready_record(ready_file)

        info = wait_until(_ready, timeout=15.0, what=f"listener peer ({mode}) to start")
        yield proc, info
    finally:
        import signal as _sig

        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                real_kill(proc.pid, _sig.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    real_kill(proc.pid, _sig.SIGKILL)
                proc.wait(timeout=5)
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()


def _runtime_fp(venv: Path | None = None, *, python_real: str | None = None, version: list[int] | None = None) -> dict:
    return {
        "python_real": python_real or os.path.realpath(sys.executable),
        "python_version": version or [sys.version_info.major, sys.version_info.minor],
        "venv": str(venv.resolve()) if venv is not None else None,
    }


def _short_home(base: Path, name: str) -> Path:
    path = base / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _reset_pause_globals(monkeypatch: pytest.MonkeyPatch, home: Path, checkout: Path) -> None:
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_INSTALL_STATE_DIR", raising=False)
    monkeypatch.setattr(pause_record, "install_root", lambda: checkout)
    monkeypatch.setattr(pause_record, "tree_is_whole", lambda *a, **kw: (True, ""))
    monkeypatch.setattr(pause_record, "runs_on_previous_dependencies", lambda *a, **kw: False)
    monkeypatch.setattr(pause, "_RESTARTED", {"units": set(), "labels": set(), "pids": set()})
    monkeypatch.setattr(pause, "_LEFT_PENDING", {})
    if hasattr(pause, "_KEPT_LIVE_ISOLATED"):
        monkeypatch.setattr(
            pause, "_KEPT_LIVE_ISOLATED",
            {"units": set(), "unit_pids": {}, "labels": set(), "pids": {}, "profiles": {}},
        )


def _assert_no_stray_artifacts(directory: Path) -> None:
    stray = [
        p.name
        for p in directory.iterdir()
        if p.name.endswith((".hermes-update-staging", ".hermes-update-old", ".tmp", ".claim"))
        or p.name in (ZIP_SWAP_JOURNAL, ".rollback-requested")
    ]
    assert stray == [], f"unexpected stray artifacts in {directory}: {stray}"


@pytest.mark.platforms("linux")
def test_post_swap_resume_switches_live_isolated_listener_and_keeps_connection_and_debt(tmp_path, monkeypatch, capsys):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)

    with _spawn_listener_peer(tmp_path, home, checkout) as (proc, info):
        old_listener = info["listener_pid"]
        entry = {
            "pid": info["pid"],
            "home": str(home),
            "argv": [sys.executable, "-m", "gateway"],
            "ct": info["ct"],
            "_isolated_owner": True,
            "_listener_instance_id": info["instance_id"],
        }
        token = {
            **pause._empty_token(),
            "pause_id": f"p-{uuid.uuid4().hex[:8]}",
            "resume_needed": True,
            "unmapped": [dict(entry)],
            "unmapped_pids": [info["pid"]],
            "identities": {str(info["pid"]): pause_record.identity(info["pid"])["ct"]},
            "stop_requested": [str(info["pid"])],
            "stop_sent": [str(info["pid"])],
            "swap_committed": True,
            "target_root": str(checkout),
            "pre_update_runtime": _runtime_fp(),
        }
        pause_record.write(dict(token))
        with socket.create_connection(("127.0.0.1", info["port"]), timeout=5.0) as active:
            assert _tcp_echo(active, b"before-swap") == b"before-swap"
            win._resume_windows_gateways_after_update(token)
            out = capsys.readouterr().out
            current = control_socket.identify_gateway(home)
            assert current is not None
            new_listener = current["listener_pid"]
            assert current["pid"] == info["pid"]
            assert current["instance_id"] == info["instance_id"]
            assert isinstance(new_listener, int) and new_listener != old_listener
            assert _tcp_echo(active, b"after-swap") == b"after-swap"
            with socket.create_connection(("127.0.0.1", info["port"]), timeout=5.0) as fresh:
                assert _tcp_echo(fresh, b"fresh-conn") == b"fresh-conn"
        assert proc.poll() is None
        assert str(old_listener) in out and str(new_listener) in out and str(info["pid"]) in out
        assert info["pid"] not in pause.already_restarted()["pids"]
        assert token["resume_needed"] is False
        assert wait_until(lambda: pid_gone(old_listener), timeout=5.0, what="old acceptor to retire")
        stored = pause_record.read(pause_record.record_path())
        assert stored is not None
        assert [u["pid"] for u in stored["token"]["unmapped"]] == [info["pid"]]
        assert stored["token"]["resume_needed"] is True
        for transient in ("swap_committed", "pre_update_runtime", "listener_switch_results", "kept_isolated_owners", "kept_live_isolated"):
            assert transient not in stored["token"]
        assert not (home / "pause-called").exists()


@pytest.mark.platforms("linux")
def test_listener_only_commit_point_and_fleet_restart_skip_live_isolated_owner(tmp_path, monkeypatch, capsys):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    pre_sha = _git(checkout, "rev-parse", "HEAD")
    accept_path = checkout / _ACCEPT_REL
    accept_path.write_text(accept_path.read_text(encoding="utf-8") + "\n# listener-only bump\n", encoding="utf-8")
    _git(checkout, "add", str(_ACCEPT_REL))
    _git(checkout, "commit", "-q", "-m", "listener only")
    target_sha = _git(checkout, "rev-parse", "HEAD")
    _git(checkout, "checkout", "-q", pre_sha)

    _reset_pause_globals(monkeypatch, home, checkout)
    monkeypatch.setattr(update_cmd_commit, "_owns_live_checkout", lambda _r: True)
    monkeypatch.setattr("hermes_cli.update_cancel_gate.claim_commit", lambda: True)

    with _spawn_listener_peer(tmp_path, home, checkout) as (proc, info):
        entry = {"pid": info["pid"], "home": str(home), "argv": [sys.executable, "-m", "gateway"]}
        monkeypatch.setattr(pause, "_discover_systemd", list)
        monkeypatch.setattr(pause, "_discover_launchd", list)
        monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(entry)], []))
        token = pause._empty_token()
        token["target_root"] = str(checkout)
        monkeypatch.setattr(pause, "_RUN", token)

        from hermes_cli.update_listener_switch import is_listener_only_commit_move

        assert is_listener_only_commit_move(["git"], checkout, pre_sha, target_sha) is True
        refused = update_cmd_commit.claim_commit_gate_or_refuse(listener_only=True)
        assert refused is None
        assert not (home / "pause-called").exists()
        assert token["resume_needed"] is True
        assert not token.get("posix_stopped")
        assert token.get("kept_isolated_owners")
        assert token["unmapped"] == []

        _git(checkout, "checkout", "-q", target_sha)
        token["swap_committed"] = True
        pause.resume_paused_set(token)
        assert token["resume_needed"] is False
        current = control_socket.identify_gateway(home)
        assert current is not None and current["listener_pid"] != info["listener_pid"]
        assert pause.is_isolated_kept_live(info["pid"]) is True

        killed: list[tuple[int, int]] = []
        from hermes_cli import gateway as gw_mod

        monkeypatch.setattr(gw_mod, "_get_service_pids", lambda **_kw: set())
        monkeypatch.setattr(
            gw_mod,
            "find_gateway_pids",
            lambda exclude_pids=(), **_kw: [p for p in [info["pid"]] if p not in set(exclude_pids or ())],
        )
        monkeypatch.setattr(gw_mod, "find_profile_gateway_processes", lambda **_kw: [])
        monkeypatch.setattr(update_cmd_fleet, "_scoped_manual_gateway_pids", lambda pids, **_kw: list(pids))
        real_kill = os.kill
        monkeypatch.setattr(os, "kill", lambda pid, sig: real_kill(pid, 0) if sig == 0 else killed.append((pid, sig)))
        outcome = update_cmd_fleet._GatewayRestartOutcome(
            incomplete=False, phase_errors=[], pre_restart_gateway_pids=[info["pid"]],
            restarted_services=[], failed_or_stale_units=[], relaunched_profiles=[],
            externally_supervised_profiles=[], killed_pids=set(),
        )
        update_cmd_fleet._restart_manual_gateways(outcome, 1.0)
        assert killed == []
        assert outcome.killed_pids == set()
        assert outcome.incomplete is True

        signalled = update_cmd_stale_survivors.signal_stale_fleet_survivors(
            [{"pid": info["pid"], "state": "stale", "profile": "default"}], outcome, 1.0,
        )
        assert signalled == []
        assert proc.poll() is None
        _ = capsys.readouterr()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("mutation", ["extra_file", "symlink", "syntax_error", "dirty_tree", "pyproject"])
def test_listener_only_commit_move_rejects_non_listener_changes(tmp_path, mutation):
    from hermes_cli.update_listener_switch import is_listener_only_commit_move

    checkout = _init_checkout(tmp_path / "repo")
    pre_sha = _git(checkout, "rev-parse", "HEAD")
    accept_path = checkout / _ACCEPT_REL
    def _bump_accept() -> None:
        accept_path.write_text(accept_path.read_text(encoding="utf-8") + "\n# ok\n", encoding="utf-8")

    def _symlink_accept() -> None:
        accept_path.unlink()
        accept_path.symlink_to("/etc/hosts")

    mutations = {
        "extra_file": lambda: (_bump_accept(), (checkout / "other.py").write_text("X = 1\n", encoding="utf-8")),
        "symlink": _symlink_accept,
        "syntax_error": lambda: accept_path.write_text("def broken(:\n", encoding="utf-8"),
        "pyproject": lambda: (checkout / "pyproject.toml").write_text(
            '[project]\nname = "hermes-agent"\nversion = "0.2.0"\n', encoding="utf-8",
        ),
        "dirty_tree": _bump_accept,
    }
    mutations[mutation]()
    _git(checkout, "add", "-A")
    _git(checkout, "commit", "-q", "-m", mutation)
    target_sha = _git(checkout, "rev-parse", "HEAD")
    _git(checkout, "checkout", "-q", pre_sha)
    if mutation == "dirty_tree":
        (checkout / "pyproject.toml").write_text("# dirty\n", encoding="utf-8")
    assert is_listener_only_commit_move(["git"], checkout, pre_sha, target_sha) is False


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(
    ("peer_mode", "expected_status", "expected_hint", "expected_phrase"),
    [
        ("draining", "deferred", "--listener-only", "draining"),
        ("restart_requested", "deferred", "--listener-only", "restart"),
        ("unknown_verb", "unsupported", "gateway restart`", "replace-listener"),
        ("no_listener_pid", "unsupported", "gateway restart`", "listener_pid"),
    ],
)
def test_post_swap_blocked_switch_preserves_owner_and_prints_clear_status(
    tmp_path, monkeypatch, capsys, peer_mode, expected_status, expected_hint, expected_phrase,
):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)

    with _spawn_listener_peer(tmp_path, home, checkout, mode=peer_mode) as (proc, info):
        token = {
            **pause._empty_token(),
            "resume_needed": True,
            "swap_committed": True,
            "target_root": str(checkout),
            "pre_update_runtime": _runtime_fp(),
            "kept_isolated_owners": [{
                "pid": info["pid"],
                "home": str(home),
                "argv": [sys.executable, "-m", "gateway"],
                "ct": info["ct"],
                "_isolated_owner": True,
                "_listener_instance_id": info["instance_id"],
            }],
        }
        pause.resume_paused_set(token)
        out = capsys.readouterr().out
        assert proc.poll() is None
        assert not pid_gone(info["listener_pid"])
        results = token.get("listener_switch_results") or []
        assert len(results) == 1 and results[0]["status"] == expected_status
        assert "paused" in out.lower()
        assert str(info["pid"]) in out
        assert expected_phrase in out.lower()
        assert expected_hint in out
        if expected_status == "unsupported":
            assert "--listener-only" not in out
        assert not (home / "pause-called").exists()


@pytest.mark.platforms("linux")
def test_post_swap_blocked_on_incompatible_accept_protocol_keeps_old_listener(tmp_path, monkeypatch, capsys):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)

    with _spawn_listener_peer(tmp_path, home, checkout) as (proc, info):
        (checkout / _ACCEPT_REL).write_text(
            "import socket, sys\n"
            "with socket.socket(fileno=int(sys.argv[1])) as lease:\n"
            "    lease.sendall(b'ready:3')\n",
            encoding="utf-8",
        )
        token = {
            **pause._empty_token(),
            "resume_needed": True,
            "swap_committed": True,
            "target_root": str(checkout),
            "pre_update_runtime": _runtime_fp(),
            "kept_isolated_owners": [{
                "pid": info["pid"],
                "home": str(home),
                "argv": [sys.executable, "-m", "gateway"],
                "ct": info["ct"],
                "_isolated_owner": True,
                "_listener_instance_id": info["instance_id"],
            }],
        }
        pause.resume_paused_set(token)
        out = capsys.readouterr().out
        current = control_socket.identify_gateway(home)
        assert current is not None and current["listener_pid"] == info["listener_pid"]
        assert proc.poll() is None
        with socket.create_connection(("127.0.0.1", info["port"]), timeout=5.0) as sock:
            assert _tcp_echo(sock, b"still-serving") == b"still-serving"
        assert token["listener_switch_results"][0]["status"] == "failed"
        assert "paused" in out.lower() and str(info["pid"]) in out


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(
    "reason_case",
    [
        "swap_not_committed",
        "recovery_mode",
        "rollback_cancel",
        "instance_id_changed",
        "missing_pre_runtime",
        "python_changed",
        "pm_generation_changed",
        "deps_sync_failed",
        "socket_unreachable",
        "corrupt_state_db_writer",
    ],
)
def test_post_swap_negative_guards_never_swap_or_signal(tmp_path, monkeypatch, capsys, reason_case):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)

    state_root = home / "installs" / pm_env.install_key(checkout) / "environments"
    gen_old = _make_fake_venv(state_root / "gen-old")
    gen_new = _make_fake_venv(state_root / "gen-new")
    def _set_pm_changed() -> dict:
        _write_pm_facts(home, checkout, gen_new)
        return _runtime_fp(gen_old)

    def _set_deps_failed() -> dict:
        monkeypatch.setattr(pause_record, "runs_on_previous_dependencies", lambda *a, **kw: True)
        return _runtime_fp()

    def _set_corrupt_db() -> dict:
        _seed_store(home, writer_raw="{not-json", journal_mode="DELETE")
        return _runtime_fp()

    pre_setup = {
        "pm_generation_changed": _set_pm_changed,
        "python_changed": lambda: _runtime_fp(version=[sys.version_info.major, sys.version_info.minor + 1]),
        "deps_sync_failed": _set_deps_failed,
        "corrupt_state_db_writer": _set_corrupt_db,
    }
    pre_fp = pre_setup.get(reason_case, _runtime_fp)()

    with _spawn_listener_peer(tmp_path, home, checkout) as (proc, info):
        old_listener = info["listener_pid"]
        expected_inst = "wrong-instance" if reason_case == "instance_id_changed" else info["instance_id"]
        if reason_case == "socket_unreachable":
            for sock_file in ("gateway.sock", "gateway.sock.path"):
                (home / sock_file).unlink(missing_ok=True)
            monkeypatch.setattr(control_socket, "resolve_client_socket_path", lambda _h: None)

        token = {
            **pause._empty_token(),
            "resume_needed": True,
            "target_root": str(checkout),
            "kept_isolated_owners": [{
                "pid": info["pid"],
                "home": str(home),
                "argv": [str(gen_old / "bin" / "python") if reason_case == "pm_generation_changed" else sys.executable],
                "ct": info["ct"],
                "_isolated_owner": True,
                "_listener_instance_id": expected_inst,
            }],
        }
        if reason_case != "missing_pre_runtime":
            token["pre_update_runtime"] = pre_fp
        if reason_case not in ("swap_not_committed", "rollback_cancel"):
            token["swap_committed"] = True
        if reason_case == "recovery_mode":
            token["recovery"] = True

        if reason_case == "rollback_cancel":
            pause.rollback_cancelled_pause(token)
            assert token["resume_needed"] is False
            assert "kept_isolated_owners" not in token
        else:
            pause.resume_paused_set(token)

        captured = capsys.readouterr()
        out, err = captured.out, captured.err
        assert proc.poll() is None
        assert not pid_gone(old_listener)
        if reason_case == "rollback_cancel":
            results = token.get("listener_switch_results") or []
            assert len(results) == 1 and results[0]["status"] == "deferred"
            assert "cancelled" in out.lower() and str(info["pid"]) in out
        elif reason_case == "recovery_mode":
            results = token.get("listener_switch_results") or []
            assert len(results) == 1 and results[0]["status"] == "deferred"
            assert out == ""
            assert "startup recovery" in err.lower() and str(info["pid"]) in err
        else:
            results = token.get("listener_switch_results") or []
            assert len(results) == 1
            assert results[0]["status"] in ("deferred", "failed")
            assert "paused" in out.lower() and str(info["pid"]) in out
            if reason_case == "swap_not_committed":
                assert "did not commit" in out.lower()
            if reason_case in ("python_changed", "pm_generation_changed", "deps_sync_failed", "corrupt_state_db_writer"):
                assert "gateway restart`" in out and "--listener-only" not in out
            if reason_case == "corrupt_state_db_writer":
                assert "json" in out.lower() or "writer" in out.lower() or "malformed" in out.lower()


@pytest.mark.platforms("linux")
def test_cli_replace_listener_reuses_shared_helper_and_fails_closed(tmp_path, monkeypatch, capsys):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    monkeypatch.setenv("HERMES_HOME", str(home))

    with pytest.raises(SystemExit, match="cannot be combined"):
        gateway_profile_lifecycle._replace_listener(SimpleNamespace(force=True))

    with _spawn_listener_peer(tmp_path, home, checkout, mode="ready") as (_proc, info):
        monkeypatch.setattr(gateway_profile_lifecycle, "owned_gateway_pid", lambda: info["pid"])
        gateway_profile_lifecycle._replace_listener(SimpleNamespace())
        out = capsys.readouterr().out
        assert f"Webapp listener {info['listener_pid']} →" in out
        assert f"gateway {info['pid']} kept running" in out

    drain_home = _short_home(tmp_path, "hd")
    monkeypatch.setenv("HERMES_HOME", str(drain_home))
    with _spawn_listener_peer(tmp_path, drain_home, checkout, mode="draining") as (_proc, info):
        monkeypatch.setattr(gateway_profile_lifecycle, "owned_gateway_pid", lambda: info["pid"])
        calls: list[str] = []
        real_resp = control_socket.query_gateway_control_response

        def _spy(h, verb, **kw):
            calls.append(verb)
            return real_resp(h, verb, **kw)

        monkeypatch.setattr(control_socket, "query_gateway_control_response", _spy)
        with pytest.raises(SystemExit, match="draining"):
            gateway_profile_lifecycle._replace_listener(SimpleNamespace())
        assert "replace-listener" not in calls


@pytest.mark.platforms("linux")
def test_post_swap_unconfirmed_listener_pid_fails_closed(tmp_path, monkeypatch):
    from hermes_cli.update_listener_switch import replace_isolated_listener

    home = _short_home(tmp_path, "h")
    identities = iter([
        {"pid": 123, "instance_id": "inst-1", "listener_pid": 10, "state": "ready", "protocol": 1},
        {"pid": 123, "instance_id": "inst-1", "listener_pid": 10, "state": "ready", "protocol": 1},
    ])
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h, **_kw: next(identities))
    monkeypatch.setattr(
        control_socket,
        "query_gateway_control_response",
        lambda _h, _v, **_kw: ({"pid": 123, "instance_id": "inst-1", "listener_pid": 20}, True, None),
    )
    outcome = replace_isolated_listener(home, expected_pid=123, profile="default")
    assert outcome.status == "failed"
    assert "not confirmed" in outcome.reason.lower()


@pytest.mark.platforms("linux")
def test_changed_pm_generation_detected_from_gateway_argv_even_when_pre_matches_post(tmp_path, monkeypatch, capsys):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)
    envs = home / "installs" / pm_env.install_key(checkout) / "environments"
    gen_old = _make_fake_venv(envs / "gen-old")
    gen_new = _make_fake_venv(envs / "gen-new")
    _write_pm_facts(home, checkout, gen_new)

    with _spawn_listener_peer(tmp_path, home, checkout, python_exe=str(gen_old / "bin" / "python")) as (proc, info):
        assert pm_env.selected_venv(checkout).resolve() == gen_new.resolve()
        assert pm_env.project_python(checkout) == gen_new / "bin" / "python"
        token = {
            **pause._empty_token(),
            "resume_needed": True,
            "swap_committed": True,
            "target_root": str(checkout),
            "pre_update_runtime": _runtime_fp(gen_new),
            "kept_isolated_owners": [{
                "pid": info["pid"],
                "home": str(home),
                "argv": [str(gen_old / "bin" / "python")],
                "ct": info["ct"],
                "_isolated_owner": True,
            }],
        }
        pause.resume_paused_set(token)
        out = capsys.readouterr().out
        assert proc.poll() is None and not pid_gone(info["listener_pid"])
        assert token["listener_switch_results"][0]["status"] == "deferred"
        assert "generation" in out.lower() and "gateway restart`" in out


@pytest.mark.platforms("linux")
def test_real_state_db_upgrade_downgrade_unverified_and_cleanup(tmp_path, monkeypatch, capsys):
    home = _short_home(tmp_path, "h")
    user_home = _short_home(tmp_path, "u")
    monkeypatch.setattr(Path, "home", lambda: user_home)
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    monkeypatch.setattr(update_cmd_commit, "_owns_live_checkout", lambda _r: True)
    monkeypatch.setattr(update_cmd_commit, "tree_syntax_error", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_cmd_commit, "claim_commit_gate_or_refuse", lambda **_kw: None)

    cur_schema = running_release().schema_version
    install_root = tmp_path / "install"
    install_root.mkdir()
    (install_root / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
    _write_compat_files(install_root, schema_version=cur_schema, features=STATE_FEATURES)
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", install_root)
    monkeypatch.setattr(update_cmd, "_record_stop", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_cmd_zip, "_record_stop", lambda *_a, **_kw: None)

    db = _seed_store(home, writer_raw=json.dumps(release_for(cur_schema, STATE_FEATURES).to_record()), journal_mode="DELETE")
    with closing(sqlite3.connect(db)) as conn:
        before_writer = conn.execute("SELECT value FROM state_meta WHERE key = ?", (WRITER_KEY,)).fetchone()[0]

    staged_v2 = tmp_path / "v2"
    staged_v2.mkdir()
    (staged_v2 / "app.py").write_text("VERSION = 2\n", encoding="utf-8")
    _write_compat_files(staged_v2, schema_version=cur_schema, features=STATE_FEATURES | {"future_slice3_test"})
    update_cmd_zip._journaled_stage_and_swap(str(staged_v2), sorted(os.listdir(staged_v2)), install_root, "a" * 40)
    assert (install_root / "app.py").read_text(encoding="utf-8") == "VERSION = 2\n"
    with closing(sqlite3.connect(db)) as conn:
        after_writer = conn.execute("SELECT value FROM state_meta WHERE key = ?", (WRITER_KEY,)).fetchone()[0]
    assert after_writer == before_writer
    _assert_no_stray_artifacts(install_root)
    _assert_no_stray_artifacts(home)

    with closing(sqlite3.connect(db)) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '{}')",
            (FEATURE_MARKER_PREFIX + "future_slice3_test",),
        )
        conn.execute(
            "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, ?)",
            (WRITER_KEY, json.dumps(release_for(cur_schema, STATE_FEATURES | {"future_slice3_test"}).to_record())),
        )
        conn.commit()
    fp_before_downgrade = _fingerprint(db)

    staged_v1 = tmp_path / "v1"
    staged_v1.mkdir()
    (staged_v1 / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
    _write_compat_files(staged_v1, schema_version=cur_schema, features=STATE_FEATURES)
    with pytest.raises(SystemExit) as exc:
        update_cmd_zip._journaled_stage_and_swap(str(staged_v1), sorted(os.listdir(staged_v1)), install_root, "b" * 40)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "future_slice3_test" in out
    assert (install_root / "app.py").read_text(encoding="utf-8") == "VERSION = 2\n"
    assert _fingerprint(db) == fp_before_downgrade
    _assert_no_stray_artifacts(install_root)

    with closing(sqlite3.connect(db)) as conn:
        conn.execute("INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, ?)", (WRITER_KEY, "not-valid-json"))
        conn.commit()
    fp_before_corrupt = _fingerprint(db)
    with pytest.raises(SystemExit) as exc:
        update_cmd_zip._journaled_stage_and_swap(str(staged_v2), sorted(os.listdir(staged_v2)), install_root, "c" * 40)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "unverified" in out.lower() or "could not be read" in out.lower()
    assert (install_root / "app.py").read_text(encoding="utf-8") == "VERSION = 2\n"
    assert _fingerprint(db) == fp_before_corrupt
    _assert_no_stray_artifacts(install_root)


@pytest.mark.platforms("linux")
def test_locked_swap_lock_and_exclusive_sqlite_lock_preserve_state_and_cleanup(tmp_path, monkeypatch):
    home = _short_home(tmp_path, "h")
    user_home = _short_home(tmp_path, "u")
    monkeypatch.setattr(Path, "home", lambda: user_home)
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    cur_schema = running_release().schema_version
    db = _seed_store(home, writer_raw=json.dumps(release_for(cur_schema, STATE_FEATURES).to_record()), journal_mode="DELETE")
    install_root = tmp_path / "install"
    install_root.mkdir()
    (install_root / "app.py").write_text("VERSION = 1\n", encoding="utf-8")
    _write_compat_files(install_root, schema_version=cur_schema, features=STATE_FEATURES)

    lock_ready = tmp_path / "lock-ready"
    locker = subprocess.Popen(
        [
            sys.executable, "-c",
            "import pathlib, signal, sqlite3, sys\n"
            "c = sqlite3.connect(sys.argv[1], isolation_level=None)\n"
            "c.execute('BEGIN EXCLUSIVE')\n"
            "pathlib.Path(sys.argv[2]).write_text('locked')\n"
            "signal.pause()\n",
            str(db), str(lock_ready),
        ],
        stdin=subprocess.DEVNULL,
    )
    try:
        wait_until(lock_ready.is_file, timeout=10.0, what="exclusive sqlite lock")
        report = compat.check_state_compat_for_tree(install_root, home=home, timeout_s=0.1)
        assert report.compatible is False
        assert report.stop_class == compat.STATE_COMPAT_UNVERIFIED_STOP
        assert "locked" in report.profiles[0].reason.lower() or "could not read" in report.profiles[0].reason.lower()
    finally:
        locker.terminate()
        locker.wait(timeout=10)

    lock_path = install_root / (ZIP_SWAP_JOURNAL + ".lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with zip_swap_owner_lock(install_root, wait=0.05) as owned:
            assert not owned and owned.reason == "busy"
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
        lock_path.unlink(missing_ok=True)
    assert (install_root / "app.py").read_text(encoding="utf-8") == "VERSION = 1\n"
    _assert_no_stray_artifacts(install_root)

    if os.geteuid() != 0:
        staged = tmp_path / "staged-ro"
        staged.mkdir()
        (staged / "app.py").write_text("VERSION = 9\n", encoding="utf-8")
        _write_compat_files(staged, schema_version=cur_schema, features=STATE_FEATURES)
        monkeypatch.setattr(update_cmd_commit, "_owns_live_checkout", lambda _r: True)
        monkeypatch.setattr(update_cmd_commit, "tree_syntax_error", lambda *_a, **_kw: None)
        monkeypatch.setattr(update_cmd_commit, "claim_commit_gate_or_refuse", lambda **_kw: None)
        monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", install_root)
        monkeypatch.setattr(update_cmd, "_record_stop", lambda *_a, **_kw: None)
        monkeypatch.setattr(update_cmd_zip, "_record_stop", lambda *_a, **_kw: None)
        fp_before = _fingerprint(db)
        install_root.chmod(0o555)
        try:
            with pytest.raises(RuntimeError, match="Permission denied"):
                update_cmd_zip._journaled_stage_and_swap(str(staged), sorted(os.listdir(staged)), install_root, "d" * 40)
        finally:
            install_root.chmod(0o755)
        assert (install_root / "app.py").read_text(encoding="utf-8") == "VERSION = 1\n"
        assert _fingerprint(db) == fp_before
        _assert_no_stray_artifacts(install_root)


@pytest.mark.platforms("linux")
def test_systemd_unit_kept_live_and_adopt_rejects_recycled_pid(tmp_path, monkeypatch):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)
    my_pid = os.getpid()
    my_ct = gateway_status.get_process_start_time(my_pid)
    assert my_ct is not None

    pause.adopt_kept_live_isolated({
        "kept_live_isolated": {
            "units": ["user/hermes-gateway.service"],
            "labels": [],
            "pids": [[my_pid, my_ct], [my_pid + 100000, 12345]],
        },
        "kept_isolated_owners": [
            {"pid": my_pid, "ct": my_ct + 999999, "kind": "systemd", "scope": "user", "unit": "stale.service"},
        ],
    })
    assert pause.is_isolated_kept_live(my_pid) is True
    assert pause.is_isolated_kept_live(my_pid + 100000) is False
    assert "user/stale.service" not in pause.kept_live_isolated()["units"]

    restarted: list[str] = []
    failed: list[str] = []
    scoped: set[str] = set()
    left_running: set[str] = set()
    from hermes_cli import gateway as gw_mod

    monkeypatch.setattr(gw_mod, "supports_systemd_services", lambda: True)
    monkeypatch.setattr(gw_mod, "_ensure_user_systemd_env", lambda: None)
    monkeypatch.setattr(
        update_cmd_fleet,
        "_systemd_gateway_unit_listings",
        lambda _on_to: [("user", ["systemctl", "--user"], SimpleNamespace(stdout="hermes-gateway.service\n"))],
    )
    monkeypatch.setattr(
        update_cmd_fleet,
        "_for_each_systemd_gateway_unit",
        lambda _out, process_unit, **_kw: process_unit("hermes-gateway.service"),
    )
    monkeypatch.setattr(
        update_cmd_fleet,
        "_restart_one_systemd_gateway_unit",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("kept-live unit must not be restarted")),
    )
    update_cmd_fleet._restart_systemd_gateway_units(restarted, failed, scoped, 1.0, left_running=left_running)
    assert restarted == []
    assert failed == ["hermes-gateway.service"]
    assert left_running == {"hermes-gateway.service"}


@pytest.mark.platforms("linux")
def test_systemd_unit_kept_live_matched_by_main_pid_and_abort_recovery_skips_it(tmp_path, monkeypatch):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)
    my_pid = os.getpid()
    my_ct = gateway_status.get_process_start_time(my_pid)
    assert my_ct is not None

    pause._record_kept_live_isolated({}, {"pid": my_pid, "ct": my_ct, "home": str(home), "profile": "work"})
    restarted: list[str] = []
    failed: list[str] = []
    left_running: set[str] = set()
    from hermes_cli import gateway as gw_mod

    monkeypatch.setattr(gw_mod, "supports_systemd_services", lambda: True)
    monkeypatch.setattr(gw_mod, "_ensure_user_systemd_env", lambda: None)
    monkeypatch.setattr(
        update_cmd_fleet,
        "_systemd_gateway_unit_listings",
        lambda _on_to: [("user", ["systemctl", "--user"], SimpleNamespace(stdout="hermes-gateway-alias.service\n"))],
    )
    monkeypatch.setattr(
        update_cmd_fleet,
        "_for_each_systemd_gateway_unit",
        lambda _out, process_unit, **_kw: process_unit("hermes-gateway-alias.service"),
    )
    monkeypatch.setattr(update_cmd_fleet, "_unit_main_pid", lambda *_a: my_pid)
    monkeypatch.setattr(
        update_cmd_fleet,
        "_restart_one_systemd_gateway_unit",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("unit sharing kept-live MainPID must not restart")),
    )
    update_cmd_fleet._restart_systemd_gateway_units(restarted, failed, set(), 1.0, left_running=left_running)
    assert failed == ["hermes-gateway-alias.service"]
    assert left_running == {"hermes-gateway-alias.service"}

    seen_skip: dict[str, set[str]] = {}
    seen_covered: set[str] = set()
    monkeypatch.setattr(update_cmd_fleet, "_surviving_gateway_pids_after_failed_restart", lambda: [my_pid])
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda _p: [])
    monkeypatch.setattr(update_cmd, "_warn_stale_serve_runtimes", lambda _r: None)
    monkeypatch.setattr(update_cmd_fleet, "_warn_gateway_restart_phase_aborted", lambda *_a: None)
    monkeypatch.setattr(
        update_cmd,
        "_recover_gateway_restart_after_abort",
        lambda _plan, *, skip_profiles=None, skip_units=None, **_kw: (
            seen_skip.update({"profiles": set(skip_profiles or ()), "units": set(skip_units or ())})
            or {"verified": [], "relaunch_attempted": [], "failed": [], "skipped": [], "serve_units": {"failed": []}}
        ),
    )
    monkeypatch.setattr(
        update_cmd,
        "_abort_recovery_is_complete",
        lambda *, covered_gateway_profiles=(), **_kw: (seen_covered.update(covered_gateway_profiles) or True),
    )
    plan = SimpleNamespace(runtimes=[SimpleNamespace(kind="gateway", profile="work", pid=my_pid)])
    out = update_cmd_fleet._GatewayRestartOutcome(
        incomplete=False, phase_errors=[], pre_restart_gateway_pids=[my_pid],
        restarted_services=[], failed_or_stale_units=[], relaunched_profiles=[],
        externally_supervised_profiles=[], killed_pids=set(),
    )
    update_cmd_fleet._recover_after_restart_phase_abort(
        RuntimeError("boom"), plan, out, gateway_mode=False, restarted_scoped_units=set(),
    )
    assert "work" in seen_skip["profiles"]
    assert "work" not in seen_covered
    assert out.incomplete is True


@pytest.mark.platforms("linux")
def test_multi_owner_listener_only_retains_each_owner_individually(tmp_path, monkeypatch, capsys):
    home_a = _short_home(tmp_path, "ha")
    home_b = _short_home(tmp_path, "hb")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home_a, checkout)

    with (
        _spawn_listener_peer(tmp_path, home_a, checkout, mode="ready") as (proc_a, info_a),
        _spawn_listener_peer(tmp_path, home_b, checkout, mode="draining") as (proc_b, info_b),
    ):
        entries = [
            {"pid": info_a["pid"], "home": str(home_a), "argv": [sys.executable, "-m", "gateway"]},
            {"pid": info_b["pid"], "home": str(home_b), "argv": [sys.executable, "-m", "gateway"]},
        ]
        monkeypatch.setattr(pause, "_discover_systemd", list)
        monkeypatch.setattr(pause, "_discover_launchd", list)
        monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(e) for e in entries], []))
        token = {**pause._empty_token(), "target_root": str(checkout)}
        monkeypatch.setattr(pause, "_RUN", token)

        assert pause.pause_at_commit_point(listener_only=True) is None
        assert not (home_a / "pause-called").exists()
        assert not (home_b / "pause-called").exists()
        assert {e["pid"]: e["_listener_pid"] for e in token["kept_isolated_owners"]} == {
            info["pid"]: info["listener_pid"] for info in (info_a, info_b)}

        token["swap_committed"] = True
        pause.resume_paused_set(token)
        out = capsys.readouterr().out
        statuses = {r["gateway_pid"]: r["status"] for r in token.get("listener_switch_results") or []}
        assert statuses == {info_a["pid"]: "replaced", info_b["pid"]: "deferred"}
        assert "draining" in out.lower()
        assert proc_a.poll() is None and proc_b.poll() is None
        cur_a = control_socket.identify_gateway(home_a)
        cur_b = control_socket.identify_gateway(home_b)
        assert cur_a is not None and cur_a["listener_pid"] != info_a["listener_pid"]
        assert cur_b is not None and cur_b["listener_pid"] == info_b["listener_pid"]


@pytest.mark.platforms("linux")
def test_missing_reply_rechecks_identity_and_marks_indeterminate_honestly(tmp_path, monkeypatch):
    from hermes_cli.update_listener_switch import format_listener_switch_status, replace_isolated_listener

    home = _short_home(tmp_path, "h")
    monkeypatch.setattr(
        control_socket,
        "query_gateway_control_response",
        lambda _h, _v, **_kw: (None, True, None),
    )

    recheck_moved = iter([
        {"pid": 50, "instance_id": "i1", "listener_pid": 100, "state": "ready", "protocol": 1},
        {"pid": 50, "instance_id": "i1", "listener_pid": 200, "state": "ready", "protocol": 1},
    ])
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h, **_kw: next(recheck_moved))
    moved = replace_isolated_listener(home, expected_pid=50, profile="default")
    assert moved.status == "failed" and moved.indeterminate is True, "the gateway may have respawned it itself"
    assert "from PID 100 to PID 200" in format_listener_switch_status(moved)

    recheck_old = iter([
        {"pid": 50, "instance_id": "i1", "listener_pid": 100, "state": "ready", "protocol": 1},
        {"pid": 50, "instance_id": "i1", "listener_pid": 100, "state": "ready", "protocol": 1},
    ])
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h, **_kw: next(recheck_old))
    stayed = replace_isolated_listener(home, expected_pid=50, profile="default")
    assert stayed.status == "failed" and stayed.indeterminate is True
    assert "outcome could not be confirmed" in format_listener_switch_status(stayed).lower()
    assert "remain running untouched" not in format_listener_switch_status(stayed).lower()

    recheck_lost = iter([
        {"pid": 50, "instance_id": "i1", "listener_pid": 100, "state": "ready", "protocol": 1},
        None,
    ])
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h, **_kw: next(recheck_lost))
    lost = replace_isolated_listener(home, expected_pid=50, profile="default")
    assert lost.status == "failed" and lost.indeterminate is True
    msg = format_listener_switch_status(lost).lower()
    assert "outcome could not be confirmed" in msg
    assert "remain running untouched" not in msg

    monkeypatch.setattr(
        control_socket,
        "query_gateway_control_response",
        lambda _h, _v, **_kw: (None, True, "TimeoutError: "),
    )
    recheck_timeout = iter([
        {"pid": 50, "instance_id": "i1", "listener_pid": 100, "state": "ready", "protocol": 1},
        {"pid": 50, "instance_id": "i1", "listener_pid": 100, "state": "ready", "protocol": 1},
    ])
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h, **_kw: next(recheck_timeout))
    timed_out = replace_isolated_listener(home, expected_pid=50, profile="default")
    assert timed_out.status == "failed" and timed_out.indeterminate is True

    recheck_timeout_done = iter([
        {"pid": 50, "instance_id": "i1", "listener_pid": 100, "state": "ready", "protocol": 1},
        {"pid": 50, "instance_id": "i1", "listener_pid": 201, "state": "ready", "protocol": 1},
    ])
    monkeypatch.setattr(control_socket, "identify_gateway", lambda _h, **_kw: next(recheck_timeout_done))
    timed_out_moved = replace_isolated_listener(home, expected_pid=50, profile="default")
    assert timed_out_moved.status == "failed" and timed_out_moved.indeterminate is True

    monkeypatch.setattr(
        control_socket,
        "query_gateway_control_response",
        lambda _h, _v, **_kw: (None, True, "RuntimeError: handshake failed"),
    )
    monkeypatch.setattr(
        control_socket,
        "identify_gateway",
        lambda _h, **_kw: {"pid": 50, "instance_id": "i1", "listener_pid": 100, "state": "ready", "protocol": 1},
    )
    refused = replace_isolated_listener(home, expected_pid=50, profile="default")
    assert refused.status == "failed" and refused.indeterminate is False
    assert "remain running untouched" in format_listener_switch_status(refused).lower()


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
def test_a_listener_respawned_while_the_reply_was_lost_is_not_reported_as_switched(tmp_path, monkeypatch):
    from hermes_cli.update_listener_switch import replace_isolated_listener

    home = _short_home(tmp_path, "h")
    with _spawn_listener_peer(tmp_path, home, _init_checkout(tmp_path / "repo")) as (_proc, info):
        query = control_socket.query_gateway_control_response

        def _crash(asked_home, verb, **kw):
            if verb != "replace-listener":
                return query(asked_home, verb, **kw)
            os.kill(info["listener_pid"], signal.SIGKILL)
            wait_until(lambda: (control_socket.identify_gateway(home) or {}).get("listener_pid")
                       not in (None, info["listener_pid"]), timeout=15.0, what="the gateway to respawn its listener")
            return None, True, None

        monkeypatch.setattr(control_socket, "query_gateway_control_response", _crash)
        outcome = replace_isolated_listener(home, expected_pid=info["pid"], profile="default")
    assert (outcome.status, outcome.indeterminate) == ("failed", True)


@pytest.mark.platforms("linux")
def test_resume_fenced_emits_deferred_status_to_stderr_for_draining_isolated_owner(tmp_path, monkeypatch, capsys):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)
    my_pid = os.getpid()
    my_ct = gateway_status.get_process_start_time(my_pid)
    claim_path = tmp_path / "claim.json"
    body = {
        "schema": 1,
        "owner": pause_record.UNOWNED,
        "install_root": str(checkout),
        "token": {
            **pause._empty_token(),
            "pause_id": "p-rec",
            "resume_needed": True,
            "unmapped": [{
                "pid": my_pid, "ct": my_ct, "home": str(home), "profile": "ops",
                "argv": [sys.executable], "_isolated_owner": True,
            }],
            "identities": {str(my_pid): pause_record.identity(my_pid)["ct"]},
            "stop_requested": [str(my_pid)],
            "stop_sent": [str(my_pid)],
        },
    }
    claim_path.write_text(json.dumps(body), encoding="utf-8")
    pause_record._resume_fenced(claim_path, body)
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "startup recovery" in cap.err.lower() and "ops" in cap.err and str(my_pid) in cap.err


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("completion_lost", [False, True])
def test_real_pull_and_completion_pipeline_switches_accept_only_listener_without_drain(
    tmp_path, monkeypatch, capsys, completion_lost,
):
    home = _short_home(tmp_path, "h")
    origin = tmp_path / "origin.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(origin)], check=True)
    seed = _init_checkout(tmp_path / "seed")
    _git(seed, "remote", "add", "origin", str(origin))
    _git(seed, "push", "-q", "-u", "origin", "main")
    checkout = tmp_path / "repo"
    subprocess.run(["git", "clone", "-q", str(origin), str(checkout)], check=True)

    accept_path = seed / _ACCEPT_REL
    accept_path.write_text(accept_path.read_text(encoding="utf-8") + "\n# pipeline-bump\n", encoding="utf-8")
    _git(seed, "add", str(_ACCEPT_REL))
    _git(seed, "commit", "-q", "-m", "accept-only bump")
    target_sha = _git(seed, "rev-parse", "HEAD")
    _git(seed, "push", "-q", "origin", "main")
    _git(checkout, "fetch", "-q", "origin", "main")

    _reset_pause_globals(monkeypatch, home, checkout)
    monkeypatch.setattr(update_cmd._m(), "PROJECT_ROOT", checkout)
    monkeypatch.setattr(update_cmd_commit, "_owns_live_checkout", lambda _r: True)
    monkeypatch.setattr(update_cmd_commit, "arm_commit_obligations", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_cmd_commit, "tree_syntax_error", lambda *_a, **_kw: None)
    monkeypatch.setattr(update_cmd, "_write_fleet_restart_pending_marker", lambda **_kw: None)
    monkeypatch.setattr("hermes_cli.update_cancel_gate.claim_commit", lambda: True)

    switched: list[int] = []

    def _fake_run_completion(req: dict):
        wire = json.loads(json.dumps(req))
        from hermes_cli import default_plugins, update_cmd_maint, update_completion

        monkeypatch.setattr(update_cmd_maint, "_invalidate_live_plugin_catalog_caches", lambda: None)
        monkeypatch.setattr(default_plugins, "install_and_record", lambda: None)
        update_completion._resume_paused_before_build(wire)
        switched.append(control_socket.identify_gateway(home)["listener_pid"])
        if completion_lost:  # killed after the switch, before it could hand its token back
            return {"exit_code": 137, "receipt": None, "windows_resume": None}
        return {"exit_code": 0, "receipt": None, "windows_resume": json.loads(json.dumps(wire["windows_resume"]))}

    monkeypatch.setattr(update_cmd, "run_completion", _fake_run_completion)
    monkeypatch.setattr(update_cmd, "_settle_windows_resume", lambda _r: None)

    with _spawn_listener_peer(tmp_path, home, checkout, mode="skew") as (proc, info):
        entry = {"pid": info["pid"], "home": str(home), "argv": [sys.executable, "-m", "gateway"]}
        monkeypatch.setattr(pause, "_discover_systemd", list)
        monkeypatch.setattr(pause, "_discover_launchd", list)
        monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(entry)], []))
        token = pause.arm_pause(no_gateway_restart=False, force=False)
        assert token is not None
        update_cmd._snapshot_posix_runtime(token, checkout)

        with socket.create_connection(("127.0.0.1", info["port"]), timeout=5.0) as active:
            assert _tcp_echo(active, b"pre-pull") == b"pre-pull"
            baseline = update_cmd._pull_updates(
                ["git"], "main", None,
                prompt_for_restore=False, gw_input_fn=None, discard_local_changes=False,
                keep_stash=False, _windows_gateway_resume=token, expected_sha=target_sha,
            )
            plan = SimpleNamespace(in_place_update=False, to_dict=dict)
            req = {"windows_resume": token, "expected_sha": target_sha, "receipt": {"update_id": "test-upd-1"},
                   "source": str(checkout)}
            update_cmd._apply_pulled_update(
                ["git"], "main", baseline, plan, _windows_gateway_resume=token, completion_request=req,
            )
            assert _tcp_echo(active, b"post-pull") == b"post-pull"

        assert _git(checkout, "rev-parse", "HEAD") == target_sha
        assert not (home / "pause-called").exists()
        assert proc.poll() is None
        current = control_socket.identify_gateway(home)
        assert current is not None
        assert current["pid"] == info["pid"] and current["instance_id"] == info["instance_id"]
        assert switched == [current["listener_pid"]] and switched != [info["listener_pid"]]
        assert current["code_skew"] is None, "a skew here refuses model selection until a manual restart"
        assert pause.is_isolated_kept_live(info["pid"]) is True
        out = capsys.readouterr().out
        assert out.count("Webapp listener switched") == 1
        if completion_lost:
            assert f"from PID {info['listener_pid']} to PID {switched[0]}" in out
            assert "gateway status`" in out and "remain running untouched" not in out


@pytest.mark.platforms("linux")
def test_listener_only_unreadable_birth_stamp_refuses_without_draining(tmp_path, monkeypatch, capsys):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)

    with _spawn_listener_peer(tmp_path, home, checkout, mode="ready") as (proc, info):
        entry = {"pid": info["pid"], "home": str(home), "profile": "ops", "argv": [sys.executable, "-m", "gateway"]}
        monkeypatch.setattr(pause, "_discover_systemd", list)
        monkeypatch.setattr(pause, "_discover_launchd", list)
        monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(entry)], []))
        monkeypatch.setattr(gateway_status, "get_process_start_time", lambda _pid: None)
        token = {**pause._empty_token(), "target_root": str(checkout)}
        monkeypatch.setattr(pause, "_RUN", token)

        refusal = pause.pause_at_commit_point(listener_only=True)
        out = capsys.readouterr().out
        assert refusal is not None and "birth identity" in refusal.lower()
        assert "ops" in out and str(info["pid"]) in out and "gateway restart" in out
        assert (token.get("listener_switch_results") or [])[0]["status"] == "deferred"
        assert not (home / "pause-called").exists()
        assert not token.get("posix_stopped")
        assert proc.poll() is None


@pytest.mark.platforms("linux")
def test_resume_fenced_skips_exited_backoff_and_unsettled_isolated_entries(tmp_path, monkeypatch, capsys):
    import time as _time

    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)
    dead_pid = 99999999
    backoff_entry = {
        "pid": dead_pid, "ct": 1, "home": str(home), "profile": "dead-backoff",
        "argv": [sys.executable], "_isolated_owner": True,
    }
    unsettled_unit = {
        "kind": "systemd", "scope": "user", "unit": "hermes-gateway.service",
        "pid": dead_pid - 1, "ct": 2, "home": str(home), "profile": "dead-unit",
        "stop_unsettled": True, "_isolated_owner": True,
    }
    monkeypatch.setattr(pause_record, "_unit_stop_pending", lambda _u: True)
    claim_path = tmp_path / "claim-dead.json"
    body = {
        "schema": 1,
        "owner": pause_record.UNOWNED,
        "install_root": str(checkout),
        "token": {
            **pause._empty_token(),
            "pause_id": "p-dead",
            "resume_needed": True,
            "unmapped": [backoff_entry],
            "posix_units": [unsettled_unit],
            "identities": {str(dead_pid): "ct:1.000", str(dead_pid - 1): "ct:2.000"},
            "stop_requested": [str(dead_pid), str(dead_pid - 1)],
            "stop_sent": [str(dead_pid), str(dead_pid - 1)],
            "relaunch_retry": {
                pause_record._unmapped_key(backoff_entry): {"attempts": 1, "next_at": _time.time() + 3600},
            },
        },
    }
    claim_path.write_text(json.dumps(body), encoding="utf-8")
    pause_record._resume_fenced(claim_path, body)
    cap = capsys.readouterr()
    assert cap.out == ""
    assert "dead-backoff" not in cap.err
    assert "dead-unit" not in cap.err


_PM_HOLDER_SCRIPT = r"""
import json, os, signal, sys
from pathlib import Path

repo_root, ready_file = sys.argv[1], sys.argv[2]
spec = json.loads(sys.argv[3])
sys.path.insert(0, repo_root)
if spec.get("site_packages"):
    sys.path.insert(1, spec["site_packages"])

for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
    os.environ.pop(key, None)

releases = []
open_files = []
if spec.get("lease_venvs"):
    from hermes_cli.runtime_state import lease_generation
    for venv_str in spec["lease_venvs"]:
        releases.append(lease_generation(Path(venv_str)))

for raw_path in spec.get("open_paths", ()):
    p = Path(raw_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(p, os.O_CREAT | os.O_RDWR, 0o600)
    open_files.append(fd)

for raw_path in spec.get("unlink_paths", ()):
    Path(raw_path).unlink(missing_ok=True)

if spec.get("listener"):
    import asyncio
    from types import SimpleNamespace
    from gateway.control_socket import CONTROL_PROTOCOL_VERSION, GatewayControlServer
    from gateway.listener import owner as owner_mod
    from gateway.listener.control import listener_identity, replace_listener_verb
    from gateway.status import get_process_start_time
    from gateway.webapp_listener import clear_isolated_owner, mark_isolated_owner

    home = Path(spec["home"])
    checkout = Path(spec["checkout"])
    owner_mod.__file__ = str(checkout / "gateway" / "listener" / "owner.py")

    async def _serve():
        import socket as _sock
        s = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
        s.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        s.listen(8)
        s.setblocking(False)
        server = SimpleNamespace(should_exit=False, config=SimpleNamespace(http_protocol_class=asyncio.Protocol, backlog=8),
                                 server_state=None, lifespan=SimpleNamespace(state={}))
        acceptor = owner_mod.ListenerOwner(s, server)
        marker = mark_isolated_owner(home)
        loop = asyncio.get_running_loop()
        inst = spec["instance_id"]
        runner = SimpleNamespace(session_api=SimpleNamespace(acceptor=acceptor),
                                 session_runtime_descriptor={"instance_id": inst, "state": "ready", "runtime_protocol": 1},
                                 _draining=False, _restart_requested=False)
        def _identify():
            return {"protocol": CONTROL_PROTOCOL_VERSION, "pid": os.getpid(),
                    "start_time": get_process_start_time(os.getpid()), "hermes_home": str(home.resolve()),
                    "instance_id": inst, "state": "ready", **listener_identity(runner)}
        ctrl = GatewayControlServer(home, verb_handlers={"identify": _identify})
        ctrl.private_handlers["replace-listener"] = replace_listener_verb(runner, loop)
        stop = asyncio.Event()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop.set)
        try:
            first_pid = await acceptor.replace(None)
            assert await ctrl.start()
            Path(ready_file).write_text(json.dumps({
                "pid": os.getpid(), "ct": get_process_start_time(os.getpid()),
                "listener_pid": first_pid, "instance_id": inst,
            }), encoding="utf-8")
            await stop.wait()
        finally:
            await ctrl.stop()
            await acceptor.close()
            s.close()
            clear_isolated_owner(marker)

    asyncio.run(_serve())
else:
    stop = False
    def _stop(_sig, _frame):
        global stop
        stop = True
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    Path(ready_file).write_text(json.dumps({"pid": os.getpid()}), encoding="utf-8")
    while not stop:
        signal.pause()

for rel in releases:
    rel()
for fd in open_files:
    os.close(fd)
"""


def _store_python() -> str:
    real_py = os.path.realpath(sys.executable)
    assert not (Path(real_py).parent.parent / "pyvenv.cfg").exists(), f"expected non-venv store python, got {real_py}"
    return real_py


@contextlib.contextmanager
def _spawn_pm_holder(
    tmp_path: Path,
    home: Path,
    spec: dict,
    *,
    python_exe: str | None = None,
    isolated: bool = True,
    extra_env: dict[str, str] | None = None,
):
    ready_file = tmp_path / f"pm-holder-{uuid.uuid4().hex[:8]}.json"
    user_home = tmp_path / f"pm-u-{uuid.uuid4().hex[:6]}"
    user_home.mkdir(parents=True, exist_ok=True)
    env = hermes_child_env(
        ("PATH", "LANG", "LC_ALL", "TZ", "TMPDIR"),
        HOME=str(user_home),
        HERMES_HOME=str(home),
        PYTHONUNBUFFERED="1",
        **(extra_env or {}),
    )
    if not extra_env or "VIRTUAL_ENV" not in extra_env:
        env.pop("VIRTUAL_ENV", None)
    if not extra_env or "PYTHONPATH" not in extra_env:
        env.pop("PYTHONPATH", None)
    if not extra_env or "PYTHONHOME" not in extra_env:
        env.pop("PYTHONHOME", None)
    exe = python_exe or _store_python()
    flags = ["-I", "-c"] if isolated else ["-c"]
    proc = subprocess.Popen(
        [exe, *flags, _PM_HOLDER_SCRIPT, str(REPO_ROOT), str(ready_file), json.dumps(spec)],
        env=env,
        cwd=str(REPO_ROOT),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        def _ready():
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=5)
                raise AssertionError(f"pm holder exited early rc={proc.returncode}\n{out}\n{err}")
            return _ready_record(ready_file)

        info = wait_until(_ready, timeout=15.0, what="pm lease holder to start")
        yield proc, info
    finally:
        import signal as _sig

        if proc.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                proc.send_signal(_sig.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                proc.wait(timeout=5)
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()


def _make_managed_pm_venv(envs: Path, name: str) -> Path:
    gen_dir = envs / name
    venv = _make_fake_venv(gen_dir)
    (gen_dir / ".lease-managed").write_text("", encoding="utf-8")
    return venv


def _setup_pm_compat_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from hermes_cli import update_listener_switch as uls

    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)
    state = home / "installs" / pm_env.install_key(checkout)
    envs = state / "environments"
    gen_old = _make_managed_pm_venv(envs, "gen-old")
    gen_new = _make_managed_pm_venv(envs, "gen-new")
    _write_pm_facts(home, checkout, gen_new)
    return uls, home, checkout, state, gen_old, gen_new


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("pollute_env", [False, True])
def test_pm_lease_fd_store_python_matches_and_switches_listener(tmp_path, monkeypatch, capsys, pollute_env):
    import sysconfig

    uls, home, checkout, state, _gen_old, gen_new = _setup_pm_compat_env(tmp_path, monkeypatch)
    pm_runtime_lease = state / "leases" / "pm-runtime" / "rt-gen" / "rt-lease-1"
    other_venv = _make_fake_venv(tmp_path / "shell-venv")
    spec = {
        "lease_venvs": [str(gen_new), str(gen_new)],
        "open_paths": [str(pm_runtime_lease)],
        "listener": True,
        "site_packages": sysconfig.get_path("purelib"),
        "home": str(home),
        "checkout": str(checkout),
        "instance_id": "inst-pm-ok",
    }
    extra = {"VIRTUAL_ENV": str(other_venv)} if pollute_env else None
    with _spawn_pm_holder(tmp_path, home, spec, extra_env=extra) as (proc, info):
        entry = {
            "pid": info["pid"],
            "home": str(home),
            "argv": [_store_python(), "-I", "-c", "gateway"],
            "ct": info["ct"],
            "_isolated_owner": True,
        }
        token = {
            **pause._empty_token(),
            "resume_needed": True,
            "swap_committed": True,
            "target_root": str(checkout),
            "pre_update_runtime": uls.capture_runtime_fingerprint(checkout),
            "kept_isolated_owners": [entry],
        }
        pause.resume_paused_set(token)
        _ = capsys.readouterr()
        assert proc.poll() is None
        res = token["listener_switch_results"][0]
        assert res["status"] == "replaced", res
        assert res["new_listener_pid"] != info["listener_pid"]


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("pollute_env", [False, True])
def test_pm_lease_fd_different_generation_blocks_with_mismatch(tmp_path, monkeypatch, pollute_env):
    uls, home, checkout, _state, gen_old, gen_new = _setup_pm_compat_env(tmp_path, monkeypatch)
    extra = {"VIRTUAL_ENV": str(gen_new)} if pollute_env else None
    with _spawn_pm_holder(tmp_path, home, {"lease_venvs": [str(gen_old)]}, extra_env=extra) as (_proc, info):
        blocked = uls._check_runtime_compat(
            {"pid": info["pid"], "home": str(home), "argv": [_store_python(), "-I", "-c", "gateway"]},
            pid=info["pid"], home=home, root=checkout,
            pre_runtime=uls.capture_runtime_fingerprint(checkout),
            profile="default", check_accept_on_disk=False, check_state_compat=False,
        )
        assert blocked is not None
        assert blocked.status == "deferred" and blocked.needs_full_restart is True
        assert "different pm dependency generation" in blocked.reason.lower()


@pytest.mark.platforms("linux")
@pytest.mark.parametrize(
    "case",
    [
        "zero_leases",
        "zero_leases_polluted_env",
        "zero_leases_polluted_pythonpath",
        "matching_venv_cmdline_zero_leases_isolated",
        "matching_venv_cmdline_zero_leases_non_isolated",
        "dual_distinct_leases",
        "foreign_install_only",
        "foreign_install_alongside_valid",
        "deleted_lease",
        "malformed_lease_only",
        "malformed_lease_uppercase",
        "malformed_lease_short",
        "malformed_lease_long",
        "legacy_dot_leases",
        "missing_pyvenv_cfg",
        "symlink_pyvenv_cfg",
        "symlink_venv_dir",
        "cmdline_lease_conflict",
    ],
)
def test_pm_lease_fd_ambiguous_or_invalid_fails_closed(tmp_path, monkeypatch, case):
    uls, home, checkout, state, gen_old, gen_new = _setup_pm_compat_env(tmp_path, monkeypatch)
    foreign_state = tmp_path / "other-home" / "installs" / "otherkey"
    foreign_venv = _make_managed_pm_venv(foreign_state / "environments", "gen-new")
    lease_dir = state / "leases" / "environments" / "gen-new"
    deleted_lease = lease_dir / ("deadbeef" * 4)
    legacy_lease = state / "environments" / "gen-new" / ".leases" / ("old0" * 8)
    gen_new_site = gen_new / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    gen_new_py = str(gen_new / "bin" / "python")

    cases: dict[str, tuple[dict, dict[str, str] | None, str | None, bool]] = {
        "zero_leases": ({}, None, None, True),
        "zero_leases_polluted_env": ({}, {"VIRTUAL_ENV": str(gen_new)}, None, True),
        "zero_leases_polluted_pythonpath": ({}, {"PYTHONPATH": str(gen_new_site)}, None, True),
        "matching_venv_cmdline_zero_leases_isolated": ({}, None, gen_new_py, True),
        "matching_venv_cmdline_zero_leases_non_isolated": ({}, {"VIRTUAL_ENV": str(gen_new)}, gen_new_py, False),
        "dual_distinct_leases": ({"lease_venvs": [str(gen_old), str(gen_new)]}, {"VIRTUAL_ENV": str(gen_new)}, None, True),
        "foreign_install_only": ({"lease_venvs": [str(foreign_venv)]}, {"VIRTUAL_ENV": str(gen_new)}, None, True),
        "foreign_install_alongside_valid": ({"lease_venvs": [str(gen_new), str(foreign_venv)]}, None, None, True),
        "deleted_lease": ({"open_paths": [str(deleted_lease)], "unlink_paths": [str(deleted_lease)]}, None, None, True),
        "malformed_lease_only": ({"open_paths": [str(lease_dir / "not-a-lease")]}, None, None, True),
        "malformed_lease_uppercase": ({"open_paths": [str(lease_dir / ("A1B2" * 8))]}, None, None, True),
        "malformed_lease_short": ({"open_paths": [str(lease_dir / ("a" * 31))]}, None, None, True),
        "malformed_lease_long": ({"open_paths": [str(lease_dir / ("a" * 33))]}, None, None, True),
        "legacy_dot_leases": ({"lease_venvs": [str(gen_new)], "open_paths": [str(legacy_lease)]}, None, None, True),
        "missing_pyvenv_cfg": ({"lease_venvs": [str(gen_new)]}, None, None, True),
        "symlink_pyvenv_cfg": ({"lease_venvs": [str(gen_new)]}, None, None, True),
        "symlink_venv_dir": ({"lease_venvs": [str(gen_new)]}, None, None, True),
        "cmdline_lease_conflict": ({"lease_venvs": [str(gen_new)]}, None, str(gen_old / "bin" / "python"), True),
    }
    spec, extra_env, python_exe, isolated = cases[case]

    pre_fp = uls.capture_runtime_fingerprint(checkout)
    with _spawn_pm_holder(tmp_path, home, spec, python_exe=python_exe, isolated=isolated, extra_env=extra_env) as (_proc, info):
        if case == "missing_pyvenv_cfg":
            monkeypatch.setattr(uls, "capture_runtime_fingerprint", lambda _r: dict(pre_fp))
            (gen_new / "pyvenv.cfg").unlink()
        elif case == "symlink_pyvenv_cfg":
            monkeypatch.setattr(uls, "capture_runtime_fingerprint", lambda _r: dict(pre_fp))
            real_cfg = tmp_path / "real-pyvenv.cfg"
            real_cfg.write_text((gen_new / "pyvenv.cfg").read_text(encoding="utf-8"), encoding="utf-8")
            (gen_new / "pyvenv.cfg").unlink()
            (gen_new / "pyvenv.cfg").symlink_to(real_cfg)
        elif case == "symlink_venv_dir":
            monkeypatch.setattr(uls, "capture_runtime_fingerprint", lambda _r: dict(pre_fp))
            moved = tmp_path / "moved-venv"
            shutil.move(str(gen_new), str(moved))
            gen_new.symlink_to(moved)

        argv_flags = ["-I", "-c"] if isolated else ["-c"]
        blocked = uls._check_runtime_compat(
            {"pid": info["pid"], "home": str(home), "argv": [python_exe or _store_python(), *argv_flags, "gateway"]},
            pid=info["pid"], home=home, root=checkout,
            pre_runtime=pre_fp,
            profile="default", check_accept_on_disk=False, check_state_compat=False,
        )
        assert blocked is not None
        assert blocked.status == "deferred" and blocked.needs_full_restart is True
        assert "could not verify" in blocked.reason.lower()


@pytest.mark.platforms("linux")
def test_pm_lease_fd_traversal_symlinks_and_readlink_errors(tmp_path, monkeypatch):
    uls, home, checkout, state, _gen_old, _gen_new = _setup_pm_compat_env(tmp_path, monkeypatch)
    valid_id = "a1b2" * 8
    sym_id = "c3d4" * 8
    lease_dir = state / "leases" / "environments" / "gen-new"
    real_lease = lease_dir / valid_id
    lease_dir.mkdir(parents=True, exist_ok=True)
    real_lease.write_text("", encoding="utf-8")
    (lease_dir / "not-a-lease").write_text("", encoding="utf-8")
    (lease_dir / ("A1B2" * 8)).write_text("", encoding="utf-8")
    (lease_dir / ("a" * 31)).write_text("", encoding="utf-8")
    (lease_dir / ("a" * 33)).write_text("", encoding="utf-8")
    sym_lease = lease_dir / sym_id
    sym_lease.symlink_to(real_lease)
    sym_gen = state / "leases" / "environments" / "sym-gen"
    sym_gen.symlink_to(lease_dir)
    resolved_state = state.resolve()

    pre_fp = uls.capture_runtime_fingerprint(checkout)
    real_scandir = os.scandir
    real_readlink = os.readlink

    def _run_with_fds(fake_map: dict[str, str | Exception]):
        with _spawn_pm_holder(tmp_path, home, {}) as (_proc, info):
            fd_dir = f"/proc/{info['pid']}/fd"
            entries = [SimpleNamespace(name=k, path=f"{fd_dir}/{k}") for k in fake_map]

            def _scandir(path="."):
                if str(path) == fd_dir:
                    return contextlib.nullcontext(entries)
                return real_scandir(path)

            def _readlink(path):
                s = str(path)
                if s.startswith(fd_dir + "/"):
                    val = fake_map[s.rsplit("/", 1)[1]]
                    if isinstance(val, Exception):
                        raise val
                    return val
                return real_readlink(path)

            monkeypatch.setattr(os, "scandir", _scandir)
            monkeypatch.setattr(os, "readlink", _readlink)
            return uls._check_runtime_compat(
                {"pid": info["pid"], "home": str(home), "argv": [_store_python(), "-I", "-c", "gateway"]},
                pid=info["pid"], home=home, root=checkout,
                pre_runtime=pre_fp,
                profile="default", check_accept_on_disk=False, check_state_compat=False,
            )

    bad_targets = [
        f"{resolved_state}/leases/environments/../environments/gen-new/{valid_id}",
        f"{resolved_state}/leases/environments/gen-new/../gen-new/{valid_id}",
        f"{resolved_state}/leases/../leases/environments/gen-new/{valid_id}",
        f"{resolved_state}/leases/environments/gen-new/extra/{valid_id}",
        f"{resolved_state}/leases/environments/gen-new",
        f"{resolved_state}/leases/environments",
        f"{resolved_state}/leases/environments//gen-new/{valid_id}",
        f"{resolved_state}/leases/environments/gen-new/{sym_id}",
        f"{resolved_state}/leases/environments/sym-gen/{valid_id}",
        f"{resolved_state}/leases/environments/gen-new/{valid_id} (deleted)",
        f"{resolved_state}/leases/environments/gen-new/not-a-lease",
        f"{resolved_state}/leases/environments/gen-new/{'A1B2' * 8}",
        f"{resolved_state}/leases/environments/gen-new/{'a' * 31}",
        f"{resolved_state}/leases/environments/gen-new/{'a' * 33}",
    ]
    for bad in bad_targets:
        res = _run_with_fds({"3": str(real_lease.resolve()), "4": bad})
        assert res is not None and "could not verify" in res.reason.lower(), (bad, res)

    res_eperm = _run_with_fds({"4": str(real_lease.resolve()), "5": PermissionError("denied")})
    assert res_eperm is not None and "could not verify" in res_eperm.reason.lower(), res_eperm

    res_enoent = _run_with_fds({"4": str(real_lease.resolve()), "5": FileNotFoundError("closed")})
    assert res_enoent is None, res_enoent


@pytest.mark.platforms("linux")
def test_pm_lease_fd_symlinked_install_state_and_leases_ancestor(tmp_path, monkeypatch):
    from hermes_cli import update_listener_switch as uls

    base = tmp_path / "leases" / "environments" / "ws"
    home = _short_home(base, "h")
    checkout = _init_checkout(base / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)
    real_state = tmp_path / "real-install-state"
    gen_new = _make_managed_pm_venv(real_state / "environments", "gen-new")
    link_state = home / "installs" / pm_env.install_key(checkout)
    link_state.parent.mkdir(parents=True, exist_ok=True)
    link_state.symlink_to(real_state)
    (real_state / "facts.json").write_text(
        json.dumps({"packages": {"venv": {"environment": str(gen_new.resolve())}}}),
        encoding="utf-8",
    )
    sibling_file = home / "state.db"
    spec = {"lease_venvs": [str(gen_new)], "open_paths": [str(sibling_file)]}
    with _spawn_pm_holder(tmp_path, home, spec) as (_proc, info):
        assert uls._process_venv(info["pid"]) is None
        assert uls._process_venv(info["pid"], [str(gen_new / "bin" / "python")]) == str(gen_new.resolve())
        blocked = uls._check_runtime_compat(
            {"pid": info["pid"], "home": str(home), "argv": [_store_python(), "-I", "-c", "gateway"]},
            pid=info["pid"], home=home, root=checkout,
            pre_runtime=uls.capture_runtime_fingerprint(checkout),
            profile="default", check_accept_on_disk=False, check_state_compat=False,
        )
        assert blocked is None, blocked


@pytest.mark.platforms("linux")
def test_kept_live_isolated_preserves_exclusion_on_unknown_birth_stamp(tmp_path, monkeypatch):
    home = _short_home(tmp_path, "h")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home, checkout)
    my_pid = os.getpid()
    my_ct = gateway_status.get_process_start_time(my_pid)
    assert my_ct is not None
    dead_pid = my_pid + 100000
    monkeypatch.setattr(gateway_status, "get_process_start_time", lambda _pid: None)

    pause.adopt_kept_live_isolated({
        "kept_live_isolated": {
            "units": ["user/hermes-gateway.service", "user/dead.service"],
            "unit_pids": [["user/hermes-gateway.service", my_pid, my_ct], ["user/dead.service", dead_pid, 123]],
            "labels": [],
            "pids": [[my_pid, my_ct], [dead_pid, 123]],
            "profiles": [["work", my_pid, my_ct], ["gone", dead_pid, 123]],
        },
        "kept_isolated_owners": [
            {"pid": my_pid, "ct": my_ct, "kind": "systemd", "scope": "user", "unit": "owner.service"},
        ],
    })
    assert pause.is_isolated_kept_live(my_pid) is True
    assert pause.is_isolated_kept_live(dead_pid) is False
    assert {"user/hermes-gateway.service", "user/owner.service"}.issubset(pause.kept_live_isolated_units())
    assert "user/dead.service" not in pause.kept_live_isolated_units()
    assert pause.kept_live_isolated_profiles() == {"work"}

    monkeypatch.setattr(gateway_status, "get_process_start_time", lambda _pid: my_ct + 1)
    assert pause.is_isolated_kept_live(my_pid) is False
    assert "user/hermes-gateway.service" not in pause.kept_live_isolated_units()
    assert "user/owner.service" not in pause.kept_live_isolated_units()
    assert pause.unit_kept_live_isolated("user/hermes-gateway.service", lambda: my_pid) is False
    assert pause.kept_live_isolated_profiles() == set()


@pytest.mark.platforms("linux")
def test_mixed_fleet_record_pause_failure_preserves_resume_needed(tmp_path, monkeypatch, capsys):
    from hermes_cli import update_pause_record as pause_record

    home_iso = _short_home(tmp_path, "hi")
    home_bare = _short_home(tmp_path, "hb")
    checkout = _init_checkout(tmp_path / "repo")
    _reset_pause_globals(monkeypatch, home_iso, checkout)
    with _spawn_listener_peer(tmp_path, home_iso, checkout, mode="ready") as (_proc, info):
        entries = [
            {"pid": info["pid"], "home": str(home_iso), "argv": [sys.executable, "-m", "gateway"]},
            {"pid": info["pid"] + 100000, "home": str(home_bare), "argv": [sys.executable, "-m", "gateway"]},
        ]
        monkeypatch.setattr(pause, "_discover_systemd", list)
        monkeypatch.setattr(pause, "_discover_launchd", list)
        monkeypatch.setattr(pause, "_discover_bare", lambda _seen: ([dict(e) for e in entries], []))
        monkeypatch.setattr(pause_record, "record_pause", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
        token = {**pause._empty_token(), "target_root": str(checkout)}
        monkeypatch.setattr(pause, "_RUN", token)

        assert pause.pause_at_commit_point(listener_only=True) is None
        assert token["resume_needed"] is True
        assert [e["pid"] for e in token.get("kept_isolated_owners") or []] == [info["pid"]]

        token["swap_committed"] = True
        pause.resume_paused_set(token)
        assert "listener switched" in capsys.readouterr().out.lower()
        statuses = {r["gateway_pid"]: r["status"] for r in token.get("listener_switch_results") or []}
        assert statuses == {info["pid"]: "replaced"}


def test_format_listener_switch_status_qualifies_default_profile():
    from hermes_cli import update_listener_switch as uls

    for prof in ("default", ""):
        indet = uls.format_listener_switch_status(
            uls.ListenerSwitchResult(profile=prof, gateway_pid=42, status="failed", reason="timed out", indeterminate=True)
        )
        assert "`hermes -p default gateway status`" in indet
        assert "`hermes -p default gateway restart --listener-only`" in indet
        full = uls.format_listener_switch_status(
            uls.ListenerSwitchResult(profile=prof, gateway_pid=42, status="deferred", reason="mismatch", needs_full_restart=True)
        )
        assert "`hermes -p default gateway restart`" in full
    named = uls.format_listener_switch_status(
        uls.ListenerSwitchResult(profile="work", gateway_pid=42, status="deferred", reason="mismatch", needs_full_restart=True)
    )
    assert "`hermes -p work gateway restart`" in named
