"""Control-socket trust boundary: server identity, home writability, pointer mode, fallback root."""
import os
import socket
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("linux")  # SO_PEERCRED / POSIX ACL / AF_UNIX semantics


def test_symlinked_home_still_authenticates_same_uid_peers(tmp_path):
    from gateway.control_socket import GatewayControlServer
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(real)
    ours, _theirs = socket.socketpair(socket.AF_UNIX)

    class Writer:
        def get_extra_info(self, _key):
            return ours
    assert GatewayControlServer(tmp_path / "link")._posix_peer_subject(Writer()) == f"uid:{os.getuid()}"


def test_restart_heals_a_world_readable_pointer_left_by_an_older_gateway(tmp_path):
    import asyncio
    from gateway.control_socket import GatewayControlServer
    from hermes_cli.gateway_runtime_discovery import resolve_private_socket_path
    home = tmp_path / ("p" * 90) / ".hermes"
    home.mkdir(parents=True, mode=0o700)
    pointer = home / "gateway.sock.path"
    pointer.write_text("/old/control.sock")
    pointer.chmod(0o644)  # main wrote it with write_text under umask 022; a crash leaves it

    async def run():
        server = GatewayControlServer(home)
        assert await server.start()
        try:
            assert resolve_private_socket_path(home).name == "control.sock"
        finally:
            await server.stop()
    asyncio.run(run())


def test_a_client_polling_during_pointer_publication_never_sees_an_invalid_pointer(tmp_path):
    # A starting client polls discovery while the gateway publishes; the listener already
    # accepts, so the pointer must go from absent to complete with no readable empty state
    # (an empty one is ``invalid_control_pointer``, which a client reports as fatal).
    import asyncio
    import sys
    from gateway.control_socket import GatewayControlServer
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, resolve_private_socket_path
    home = tmp_path / ("p" * 90) / ".hermes"
    home.mkdir(parents=True, mode=0o700)
    seen, state = [], {"armed": False}

    def poll_at_every_syscall(event, _args):
        if not state["armed"] or not event.startswith(("open", "os.")):
            return
        state["armed"] = False  # discovery's own syscalls must not recurse
        try:
            seen.append(resolve_private_socket_path(home).name)
        except FileNotFoundError:
            seen.append("absent")
        except DiscoveryError as exc:
            seen.append(exc.reason)
        finally:
            state["armed"] = True
    sys.addaudithook(poll_at_every_syscall)  # cannot be removed; disarmed outside start()

    async def run():
        server = GatewayControlServer(home)
        state["armed"] = True
        try:
            assert await server.start()
        finally:
            state["armed"] = False
        await server.stop()
    asyncio.run(run())
    assert "absent" in seen and set(seen) <= {"absent", "control.sock"}, seen


def test_group_bits_that_are_an_acl_mask_never_count_as_a_private_group(tmp_path, monkeypatch):
    # With a POSIX ACL (setfacl u:nobody:rwx) the stat group bits are the mask: a 0770 home whose
    # group is the owner's private one may still grant another named user write.
    import grp
    import pwd
    from gateway.control_socket import GatewayControlServer
    from hermes_cli.gateway_runtime_discovery import DiscoveryError, resolve_private_socket_path
    home = tmp_path / "home"
    home.mkdir()
    home.chmod(0o770)
    user = pwd.getpwuid(os.getuid())
    monkeypatch.setattr(pwd, "getpwall", lambda: [user])
    monkeypatch.setattr(grp, "getgrgid", lambda _gid: grp.struct_group((user.pw_name, "x", user.pw_gid, [])))
    monkeypatch.setattr(os, "listxattr", lambda *_a, **_k: ["system.posix_acl_access"])
    with pytest.raises(DiscoveryError, match="unsafe_control_permissions"):
        resolve_private_socket_path(home)
    ours, _theirs = socket.socketpair(socket.AF_UNIX)

    class Writer:
        def get_extra_info(self, _key):
            return ours
    assert GatewayControlServer(home)._posix_peer_subject(Writer()) is None


def test_clients_refuse_a_control_listener_run_by_another_uid(tmp_path, monkeypatch):
    # lstat validates the path, but connect() follows a symlink swapped in afterwards: the
    # client must authenticate the listening process itself (SO_PEERCRED / getpeereid).
    import asyncio
    from types import SimpleNamespace
    from gateway import control_socket, session_hosted_transport
    from hermes_cli import gateway_client, webapp_launcher
    from hermes_cli import gateway_runtime_discovery as discovery
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    real_uid = os.getuid()
    answered = []
    endpoint = SimpleNamespace(profile_id="default", instance_id="owner", control_home=None)

    async def run():
        server = control_socket.GatewayControlServer(
            home, verb_handlers={"identify": lambda: answered.append("identify") or {"pid": 1}})
        assert await server.start()
        try:
            path = discovery.resolve_private_socket_path(home)
            monkeypatch.setattr(discovery.os, "getuid", lambda: real_uid + 1)
            monkeypatch.setattr(discovery, "resolve_private_socket_path", lambda _home: path)
            with pytest.raises(discovery.DiscoveryError, match="unsafe_control_peer"):
                await asyncio.to_thread(discovery.query_identify, home, timeout=2)
            with pytest.raises(discovery.DiscoveryError, match="unsafe_control_peer"):
                await asyncio.to_thread(gateway_client._session_ticket, home, endpoint)
            with pytest.raises(webapp_launcher.GatewayUnreachable, match="unsafe_control_peer"):
                await asyncio.to_thread(webapp_launcher._control, home, "identify")
            with pytest.raises(discovery.DiscoveryError, match="unsafe_control_peer"):
                await asyncio.to_thread(gateway_client.private_control_query, home, b'{"verb":"identify"}\n', 2)
            owner_endpoint = SimpleNamespace(profile_id=str(home.resolve()), instance_id="owner", control_home=None)
            monkeypatch.setattr(
                "hermes_cli.gateway_runtime.discover_gateway_endpoint",
                lambda _home, timeout=None: SimpleNamespace(state="ready", endpoint=owner_endpoint),
            )
            with pytest.raises(discovery.DiscoveryError, match="unsafe_control_peer"):
                await asyncio.to_thread(session_hosted_transport.owner_request, home, "identify", {}, timeout=2)
            assert answered == []  # refused before a request reached the listener
        finally:
            monkeypatch.undo()
            await server.stop()
    asyncio.run(run())


def _answer_as(tmp_path, monkeypatch, listener_uid, client_uid=None):
    """``(result, reached, answered)`` of a control query to a real listener the kernel reports as
    running under *listener_uid* (None: its real one), asked by *client_uid* (None: the real one)."""
    import asyncio
    import tempfile
    from gateway import control_socket
    from hermes_cli import gateway_runtime_discovery as discovery
    home = Path(tempfile.mkdtemp(dir=tmp_path))  # 0700, one per call
    answered = []

    async def run():
        server = control_socket.GatewayControlServer(
            home, verb_handlers={"identify": lambda: answered.append("identify") or {"pid": 1}})
        assert await server.start()
        try:
            if listener_uid is not None:
                monkeypatch.setattr(discovery, "socket_peer_uid", lambda _sock: listener_uid)
            if client_uid is not None:
                monkeypatch.setattr(control_socket.os, "getuid", lambda: client_uid)
            return await asyncio.to_thread(control_socket.query_gateway_control_checked, home, "identify")
        finally:
            monkeypatch.undo()
            await server.stop()
    result, reached = asyncio.run(run())
    return result, reached, answered


def test_control_queries_ignore_a_listener_run_by_another_account(tmp_path, monkeypatch):
    # The pointer in the home can outlive the temp directory it names; whoever binds that path
    # afterwards must not answer update, status or lifecycle queries for this home.
    result, reached, answered = _answer_as(tmp_path, monkeypatch, os.getuid() + 1)
    assert (result, reached, answered) == (None, False, [])  # as if nothing listened; no request sent


def test_control_queries_reach_a_listener_run_by_the_home_owner_or_root(tmp_path, monkeypatch):
    # A root CLI inspecting a service account's gateway: the listener is the home's owner.
    result, reached, _ = _answer_as(tmp_path, monkeypatch, None, client_uid=os.getuid() + 1)
    assert reached and result == {"pid": 1}
    result, reached, _ = _answer_as(tmp_path, monkeypatch, 0)  # a gateway root started in this home
    assert reached and result == {"pid": 1}


def test_long_home_survives_a_squatted_shared_fallback_directory(tmp_path, monkeypatch):
    # Any local user can pre-create the predictable shared-temp name; that must not stop the
    # gateway from publishing its control socket (the bootstrap treats that as fatal).
    import asyncio
    from gateway.control_socket import GatewayControlServer, resolve_server_socket_path
    from hermes_cli.gateway_runtime_discovery import resolve_private_socket_path
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    home = tmp_path / ("p" * 90) / ".hermes"
    home.mkdir(parents=True, mode=0o700)
    squatted = resolve_server_socket_path(home)[0].parent
    squatted.write_text("not yours")

    async def run():
        server = GatewayControlServer(home, verb_handlers={"identify": lambda: {"pid": 1}})
        assert await server.start()
        try:
            assert resolve_private_socket_path(home).parent.parent != squatted.parent
        finally:
            await server.stop()
    try:
        asyncio.run(run())
    finally:
        squatted.unlink()


def test_long_home_prefers_the_private_runtime_dir(tmp_path, monkeypatch):
    import tempfile
    from gateway.control_socket import resolve_server_socket_path
    runtime = Path(tempfile.mkdtemp(prefix="xr-"))
    try:
        monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
        home = tmp_path / ("p" * 90) / ".hermes"
        home.mkdir(parents=True, mode=0o700)
        assert resolve_server_socket_path(home)[0].parent.parent == runtime
        runtime.chmod(0o755)  # not a private runtime dir: never trusted
        assert resolve_server_socket_path(home)[0].parent.parent != runtime
    finally:
        runtime.rmdir()
