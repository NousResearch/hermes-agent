"""Control-socket trust boundary: server identity, home writability, pointer mode, fallback root."""
import os
import re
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


def _answer_as(tmp_path, monkeypatch, listener_uid, client_uid=None, units=None, prepare=None, timeout=2.0, home=None):
    """``(result, reached, answered)`` of a control query to a real listener the kernel reports as
    running under *listener_uid* (None: its real one), asked by *client_uid* (None: the real one).
    *units*: the system unit files, as ``name -> text`` with ``{home}`` for the queried home,
    escaped as systemd needs. *prepare*: called with the patcher before the client asks.
    *home*: an existing one to use."""
    import asyncio
    import tempfile
    from gateway import control_socket
    from hermes_cli import gateway
    from hermes_cli import gateway_runtime_discovery as discovery
    home = home or Path(tempfile.mkdtemp(dir=tmp_path, prefix="50%"))  # 0700, one per call
    unit_dir = Path(tempfile.mkdtemp(dir=tmp_path))
    for name, text in (units or {}).items():
        (unit_dir / name).parent.mkdir(exist_ok=True)
        (unit_dir / name).write_text(text.format(home=str(home).replace("%", "%%")))
    answered = []

    async def run():
        server = control_socket.GatewayControlServer(
            home, verb_handlers={"identify": lambda: answered.append("identify") or {"pid": 1}})
        assert await server.start()
        try:
            with monkeypatch.context() as patch:
                patch.setattr(gateway, "_SYSTEM_UNIT_DIR", unit_dir)
                if listener_uid is not None:
                    patch.setattr(discovery, "socket_peer_uid", lambda _sock: listener_uid)
                if client_uid is not None:
                    patch.setattr(control_socket.os, "getuid", lambda: client_uid)
                if prepare is not None:
                    prepare(patch)
                return await asyncio.to_thread(control_socket.query_gateway_control_checked, home, "identify",
                                               timeout=timeout)
        finally:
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


def _unit(user, environment='"HERMES_HOME={home}"'):
    return f"[Service]\nUser={user}\nEnvironment={environment}\n"


def test_root_reaches_the_service_account_a_system_unit_runs_on_this_home(tmp_path, monkeypatch):
    # The installer keeps a custom home as it is, so the unit's User= need not own it. The updater
    # asks about several homes, so the unit is found by the home it pins, not by its name.
    import pwd
    from types import SimpleNamespace
    service, other = os.getuid() + 1000, os.getuid() + 2000
    accounts = {"svc": SimpleNamespace(pw_name="svc", pw_uid=service, pw_gid=service),
                "root": SimpleNamespace(pw_name="root", pw_uid=0, pw_gid=0)}
    monkeypatch.setattr(pwd, "getpwnam", lambda name: accounts[name])
    installed = {"hermes-gateway.service": _unit("root", "HERMES_HOME=/srv/other"), "team-bot.service": _unit("svc")}
    refused = (None, False, [])

    def ask(listener, client, units):
        return _answer_as(tmp_path, monkeypatch, listener, client_uid=client, units=units)
    # As installed; sharing its line with another variable; set twice, where systemd takes the last;
    # with the spacing and line continuation systemd allows; and beside values only systemd can expand.
    for units in (installed, {"bot.service": _unit("svc", "LANG=C.UTF-8 HERMES_HOME={home}")},
                  {"bot.service": _unit("svc", "HERMES_HOME=/srv/other\nEnvironment=HERMES_HOME={home}")},
                  {"bot.service": _unit("svc", "LANG=C.UTF-8\n  Environment = \\\n  HERMES_HOME={home}")},
                  {"bot.service": _unit("svc", "PATH=%h/bin\nEnvironment=HERMES_HOME={home}\nEnvironment=TMPDIR=%T")}):
        assert ask(service, 0, units) == ({"pid": 1}, True, ["identify"]), units
    assert ask(other, 0, installed) == refused
    # Only root's view of the units counts, and only a unit for exactly this home whose account is known.
    assert ask(service, other, installed) == refused
    for text in (_unit("svc", "HERMES_HOME=/srv/other"), _unit("svc", "HERMES_HOME={home}/profiles/x"),
                 _unit("svc", "HERMES_HOME={home}\nEnvironment=HERMES_HOME=/srv/other"),
                 _unit("svc", "HERMES_HOME={home}\nEnvironment=HERMES_HOME=%h/other"),
                 _unit("svc", "HERMES_HOME={home}\nEnvironment="), _unit("\u00b2"),
                 _unit("svc", "LANG=C.UTF-8\n[X-Note]\nEnvironment=HERMES_HOME={home}"),
                 _unit("no-such-account"), _unit("svc") + "DynamicUser=yes\n"):
        assert ask(service, 0, {"hermes-gateway.service": text}) == refused, text


_SHOW_UID = "show --property=UID --value -- "


def _systemd(tmp_path, cgroup, uids, entry_owner, script=None):
    """A ``prepare`` for :func:`_answer_as`: this process (the real listener) is in *cgroup* (a path in the
    unified hierarchy, or the whole ``/proc/<pid>/cgroup``; ``None``: the process is gone), *entry_owner*
    owns the socket entry in the home, and ``systemctl`` is a program that knows the started uid of the
    units in *uids*, or runs *script* (``None`` as *uids*: it is not installed)."""
    import tempfile
    bin_dir = Path(tempfile.mkdtemp(dir=tmp_path))
    if uids is not None:
        cases = "".join(f"'{_SHOW_UID}{unit}') echo {uid};;\n" for unit, uid in uids.items())
        (bin_dir / "systemctl").write_text(script or f"#!/bin/sh\ncase \"$*\" in\n{cases}*) echo '[not set]';;\nesac\n")
        (bin_dir / "systemctl").chmod(0o755)
    real_lstat, real_read = Path.lstat, Path.read_bytes

    def lstat(path):
        node = real_lstat(path)
        if not path.name.startswith("gateway.sock"):
            return node
        return os.stat_result([*node[:4], entry_owner, *node[5:]])

    def read_bytes(path):
        if path != Path(f"/proc/{os.getpid()}/cgroup"):
            return real_read(path)
        if cgroup is None:
            raise ProcessLookupError
        return (f"0::{cgroup}\n" if cgroup.startswith("/") else cgroup).encode()

    def prepare(patch):
        patch.setenv("PATH", str(bin_dir))
        patch.setattr(Path, "lstat", lstat)
        patch.setattr(Path, "read_bytes", read_bytes)
    return prepare


def test_root_reaches_a_service_whose_account_or_home_the_unit_file_does_not_show(tmp_path, monkeypatch):
    # systemd reports what it started, so it does not matter where root wrote the account or the home.
    import tempfile
    service = os.getuid() + 1000
    bot = "/system.slice/bot.service"
    execstart = "ExecStart=/usr/bin/hermes --profile work gateway run\n"
    for units, cgroup in (
            ({"bot.service": _unit("root"), "bot.service.d/account.conf": f"[Service]\nUser={service}\n"}, bot),
            ({"bot.service": _unit(service, "LANG=C"),
              "bot.service.d/home.conf": "[Service]\nEnvironment=HERMES_HOME={home}\n"}, bot),
            ({"bot.service": f"[Service]\nUser={service}\nEnvironmentFile=/etc/bot.env\n"}, bot),
            ({"bot@.service": _unit(service, "HERMES_HOME=/srv/%i")}, "/system.slice/system-bot.slice/bot@team.service"),
            ({"bot.service": _unit(service, "HERMES_HOME=/srv/bot") + execstart}, bot),
            ({}, bot + "/worker"),  # a unit in /usr/lib, and a gateway in a group the service made itself
            ({}, "/bot.service"),  # ``Slice=-.slice``
            ({}, "/system.slice/_memory.service"),  # systemd's escape of a name the kernel reserves
            ({}, "4:memory:/x\n1:name=systemd:/system.slice/bot.service\n0::/\n")):  # cgroup v1
        unit = re.search(r"_?([^/]+\.service)", cgroup)[1]
        prepare = _systemd(tmp_path, cgroup, {unit: service}, service)
        assert _answer_as(tmp_path, monkeypatch, service, client_uid=0, units=units, prepare=prepare) == (
            {"pid": 1}, True, ["identify"]), (units, cgroup)
    # The entry is the socket itself in a short home and the pointer to it in a long one.
    with tempfile.TemporaryDirectory(dir="/tmp") as short:
        long = tmp_path / ("p" * 90)
        long.mkdir(mode=0o700)
        for home in (Path(short), long):
            for owner, reached in ((service, True), (service + 1, False)):
                prepare = _systemd(tmp_path, bot, {"bot.service": service}, owner)
                assert _answer_as(tmp_path, monkeypatch, service, client_uid=0, prepare=prepare, home=home)[1] is reached


def test_root_refuses_an_account_that_no_system_service_runs_on_this_home(tmp_path, monkeypatch):
    service, other = os.getuid() + 1000, os.getuid() + 2000
    bot, uids = "/system.slice/bot.service", {"bot.service": service}
    own = f"/user.slice/user-{service}.slice/user@{service}.service"

    def ask(listener, cgroup, uids, entry_owner, client=0, script=None):
        prepare = _systemd(tmp_path, cgroup, uids, entry_owner, script)
        return _answer_as(tmp_path, monkeypatch, listener, client_uid=client, prepare=prepare)
    assert ask(service, bot, uids, service)[1]  # each row below changes one thing in this
    for why, row in {
            "another account, whose pid now belongs to the service": (other, bot, uids, other),
            "the listener is gone": (service, None, uids, service),
            "the account runs a service, but not on this home": (service, bot, uids, other),
            "a service that runs as root": (service, bot, {}, service),
            "the account's own unit": (service, own + "/app.slice/bot.service",
                                       {**uids, f"user@{service}.service": service}, service),
            "a login session": (service, f"/user.slice/user-{service}.slice/session-1.scope/bot.service", uids, service),
            "a group named by another service": (service, "/system.slice/web.service/bot.service", uids, service),
            "a group named by a container": (service, "/system.slice/box.scope/system.slice/bot.service", uids, service),
            "a scope with the service's name in its own": (service, "/system.slice/bot.service.scope", uids, service),
            "a group whose name imitates a line": (
                service, f"1:name=systemd:{own}/x\r0::/system.slice/bot.service\n0::{own}\n", uids, service),
            "a group whose name imitates a line, other separator": (
                service, f"1:name=systemd:{own}/x\v0::/system.slice/bot.service\n0::{own}\n", uids, service),
            "a caller that is not root": (service, bot, uids, service, other),
            "no systemctl": (service, bot, None, service),
            "systemctl fails": (service, bot, uids, service, 0, f"#!/bin/sh\necho {service}\nexit 1\n"),
            "systemctl hangs": (service, bot, uids, service, 0, f"#!/bin/sh\necho {service}\nexec /bin/sleep 30\n"),
    }.items():
        assert ask(*row) == (None, False, []), why


def test_the_service_lookup_copes_with_older_modules_and_keeps_the_callers_timeout(tmp_path, monkeypatch):
    # ``hermes update`` can run this file beside ``hermes_cli`` modules loaded before the checkout moved.
    from hermes_cli import gateway, gateway_systemd_unit_text
    service, bot = os.getuid() + 1000, "/system.slice/bot.service"
    known = _systemd(tmp_path, bot, {"bot.service": service}, service)

    for module, name in ((gateway_systemd_unit_text, "account_ids"), (gateway, "_SYSTEM_UNIT_DIR")):
        assert _answer_as(tmp_path, monkeypatch, service, client_uid=0,
                          prepare=lambda patch: (known(patch), patch.delattr(module, name))) == (
            {"pid": 1}, True, ["identify"]), name
    # Right, but later than this caller waits.
    late = _systemd(tmp_path, bot, {"bot.service": service}, service, f"#!/bin/sh\n/bin/sleep 0.4\necho {service}\n")
    assert _answer_as(tmp_path, monkeypatch, service, client_uid=0, prepare=late, timeout=0.05) == (None, False, [])


def test_slow_lookups_do_not_lose_the_request(tmp_path, monkeypatch):
    # The server hangs up on a client that stays silent for 2 s, so a longer check loses the request.
    import pwd
    import time
    from types import SimpleNamespace
    service, bot = os.getuid() + 1000, "/system.slice/bot.service"
    answers, unsent = ({"pid": 1}, True, ["identify"]), (None, False, [])  # unsent: the caller may retry

    def stall(seconds):
        time.sleep(seconds)  # health: allow HX013 -- the slow step is the behaviour under test

    def getpwnam(name):
        stall(2.3 if name == "slow" else 0)
        return SimpleNamespace(pw_name=name, pw_uid=service, pw_gid=service)
    monkeypatch.setattr(pwd, "getpwnam", getpwnam)

    def ask(units=None, listener=service, client=0, prepare=None):
        return _answer_as(tmp_path, monkeypatch, listener, client_uid=client, units=units, prepare=prepare, timeout=4.0)
    # The account of a unit for another home does not matter, so it is not looked up.
    known = _systemd(tmp_path, bot, {"bot.service": service}, service)
    assert ask({"other.service": _unit("slow", "HERMES_HOME=/srv/other")}, prepare=known) == answers
    # Nothing is sent once the server may have hung up, and the caller learns that.
    assert ask({"bot.service": _unit("slow")}) == unsent

    # Who owns the home does not matter when the listener is the caller.
    def slow_home(patch):
        from hermes_cli import gateway_runtime_discovery as discovery
        real_uid, real_stat, connected = discovery.socket_peer_uid, Path.stat, []

        def stat(path, **kwargs):
            stall(2.3 if connected and path.name.startswith("50%") else 0)
            return real_stat(path, **kwargs)
        patch.setattr(discovery, "socket_peer_uid", lambda sock: connected.append(1) or real_uid(sock))
        patch.setattr(Path, "stat", stat)
    assert ask(listener=None, client=None, prepare=slow_home) == answers

    # systemctl gets the time that is left, not its own allowance on top of a slow step before it.
    finished = tmp_path / "finished"
    known = _systemd(tmp_path, bot, {"bot.service": service}, service,
                     f"#!/bin/sh\n/bin/sleep 1\n: > '{finished}'\necho {service}\n")

    def slow_entry(patch):
        known(patch)
        entry_lstat = Path.lstat

        def lstat(path):
            stall(1.7 if path.name.startswith("gateway.sock") and "50%" in str(path) and armed else 0)
            return entry_lstat(path)
        from hermes_cli import gateway_runtime_discovery as discovery
        armed = []
        patch.setattr(discovery, "socket_peer_uid", lambda _sock: armed.append(1) or service)
        patch.setattr(Path, "lstat", lstat)
    assert ask(prepare=slow_entry) == unsent
    assert not finished.exists()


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
