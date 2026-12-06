"""Control-socket trust boundary: server identity, home writability, pointer mode, fallback root."""
import os
import socket
import struct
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


# A uid at or above 2**31 is normal under Google Cloud OS Login, SSSD/AD ID mapping and some
# user-namespace mappings (#146782). struct ucred is {pid_t pid; uid_t uid; gid_t gid;} and uid_t
# is unsigned, so such a uid must read back as os.getuid() returns it, never as a negative number.
HIGH_UID = 3093752771


class _PeerCred:
    """A connected AF_UNIX socket as SO_PEERCRED reports it, for a peer running as *uid*."""

    def __init__(self, uid):
        self.uid = uid

    def getsockopt(self, level, option, size):
        assert (level, option, size) == (socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
        return struct.pack("iII", 4242, self.uid, self.uid)


def test_a_peer_uid_at_or_above_2_31_reads_back_unsigned():
    from hermes_cli.gateway_runtime_discovery import socket_peer_uid
    assert socket_peer_uid(_PeerCred(HIGH_UID)) == HIGH_UID
    assert socket_peer_uid(_PeerCred(2**31)) == 2**31
    assert socket_peer_uid(_PeerCred(1000)) == 1000
    ours, theirs = socket.socketpair(socket.AF_UNIX)
    try:
        assert socket_peer_uid(ours) == os.getuid()  # the real kernel answer is unchanged
    finally:
        ours.close()
        theirs.close()


def test_the_client_connects_to_its_own_listener_when_its_uid_is_at_or_above_2_31(tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime_discovery as discovery

    class Listener(_PeerCred):  # the control socket the client connects to, run by the same user
        def __init__(self, *_args):
            super().__init__(HIGH_UID)

        def settimeout(self, _timeout):
            pass

        def connect(self, _path):
            pass

        def close(self):
            pass

    monkeypatch.setattr(discovery.os, "getuid", lambda: HIGH_UID)
    monkeypatch.setattr(discovery, "_socket_path", lambda _home: tmp_path / "control.sock")
    monkeypatch.setattr(discovery.socket, "socket", Listener)
    assert isinstance(discovery.connect_private(tmp_path, timeout=1), Listener)


def test_the_server_authenticates_a_same_user_peer_whose_uid_is_at_or_above_2_31(tmp_path, monkeypatch):
    import stat
    from types import SimpleNamespace
    from gateway.control_socket import GatewayControlServer
    from hermes_cli import gateway_runtime_discovery as discovery
    server = GatewayControlServer(tmp_path)

    class Home:  # the gateway home as lstat reports it for that user
        def lstat(self):
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o700, st_uid=HIGH_UID)

        def absolute(self):
            return self

        def resolve(self):
            return self

    class Writer:
        def get_extra_info(self, _key):
            return _PeerCred(HIGH_UID)

    server._home = Home()
    monkeypatch.setattr(os, "getuid", lambda: HIGH_UID)
    monkeypatch.setattr(discovery, "home_mode_unsafe", lambda _info, _home: False)
    assert server._posix_peer_subject(Writer()) == f"uid:{HIGH_UID}"
