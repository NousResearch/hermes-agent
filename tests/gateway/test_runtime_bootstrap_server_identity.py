"""#140706: a non-elevated client identifies an elevated gateway from the control pipe itself.

``_peer_subject(handle, server=True)`` is the client half of the control-pipe identity check
(``query_runtime_control`` calls it before sending anything). A filtered (non-elevated) token
cannot ``OpenProcess`` an elevated gateway, so every Desktop/CLI attach failed with
``cannot verify bootstrap peer process`` and discovery reported ``authorization``.

These tests drive that entry on any host by injecting the Win32 calls, never ``sys.platform``:
``ctypes.WinDLL`` answers the ULONG-out queries (server PID and session, own session),
``_process_sid`` stands in for OpenProcess + token (raising for an elevated server),
``_pipe_security`` for ``GetSecurityInfo`` on the pipe handle, ``process_elevation`` for a
readable server's ``TokenElevation``, and ``process_is_elevated`` for this client's token.
``test_runtime_bootstrap.py`` reads a real pipe's facts on Windows, and
``tests/e2e/core/windows_update/test_elevated_gateway_attach.py`` runs the real
elevated-server / standard-user-client attach.
"""
import ctypes
from pathlib import Path

import pytest

from gateway import runtime_bootstrap_windows as native

OWN = "S-1-5-21-1-2-3-1001"
OTHER = "S-1-5-21-1-2-3-1002"
ADMINS = "S-1-5-32-544"
EVERYONE = "S-1-1-0"
SERVER_PID = 5_000_000  # above any Linux pid_max, so never this process
HANDLE = object()


class _Kernel32:
    """``WinDLL('kernel32')`` answering only the ULONG-out queries the identity check makes."""

    def __init__(self, values):
        self.values = values

    def __getattr__(self, name):
        if name not in self.values:
            raise AttributeError(name)

        def call(_first, out):
            value = self.values[name]
            if value is None:
                return 0
            out._obj.value = value
            return 1
        return call


@pytest.fixture()
def pipe(monkeypatch):
    """Install one pipe server's facts as the Win32 layer reports them to this client."""
    import hermes_dir_acl

    def install(*, process_sid, owner=OWN, aces=((0, OWN),), readable=True, own_elevated=False,
                own_session=1, server_session=1, client_pid=None, server_elevated=None):
        kernel = _Kernel32({"GetNamedPipeServerProcessId": SERVER_PID, "GetNamedPipeClientProcessId": client_pid,
                            "GetNamedPipeServerSessionId": server_session, "ProcessIdToSessionId": own_session})
        monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error=False: kernel, raising=False)

        def process_sid_(pid):
            if pid not in (SERVER_PID, client_pid):
                return OWN  # this process
            if process_sid is None:
                raise PermissionError("cannot verify bootstrap peer process")  # OpenProcess err=5
            return process_sid
        monkeypatch.setattr(native, "_process_sid", process_sid_)

        def security(handle):
            assert handle is HANDLE
            if not readable:
                raise PermissionError("cannot read named-pipe owner")
            return owner, tuple(aces)
        monkeypatch.setattr(native, "_pipe_security", security, raising=False)
        monkeypatch.setattr(hermes_dir_acl, "process_is_elevated", lambda: own_elevated)

        def elevation(pid=None):
            # TokenElevation of the server's token; None (the probe failed) unless a test says otherwise.
            assert pid == SERVER_PID and process_sid is not None, "elevation probed for an unreadable server"
            return server_elevated
        monkeypatch.setattr(hermes_dir_acl, "process_elevation", elevation)
    return install


@pytest.mark.parametrize("target", ["same", "replacement", "reused-pid", "oversized", "lost-after-write"])
def test_forced_update_only_writes_to_the_prepared_pipe_server(pipe, tmp_path, monkeypatch, target):
    from types import SimpleNamespace

    from gateway import control_socket
    from hermes_cli import update_cmd_windows as windows, update_pause_record as record

    writes = []
    win = SimpleNamespace(CreateFile=lambda *_: HANDLE, NULL=0, OPEN_EXISTING=3, FILE_FLAG_OVERLAPPED=1,
                          CloseHandle=lambda handle: None)
    monkeypatch.setattr(native, "_native", lambda: win)
    monkeypatch.setattr(native, "_write", lambda handle, data, deadline: writes.append(data))

    def reply(*_):
        if target == "oversized":
            raise PermissionError("runtime control message too large")
        if target == "lost-after-write":
            raise FileNotFoundError("disconnected")
        return b'{}'

    monkeypatch.setattr(native, "_read_line", reply)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_ACTION_ID", raising=False)
    pid = SERVER_PID - 1 if target == "replacement" else SERVER_PID
    birth = 10.0 if target == "reused-pid" else 20.0
    token = {"profiles": {"default": pid}, "identities": {str(pid): f"ct:{birth:.3f}"}}
    record.mark_stop_requested(token, [pid])

    def exchange(home, verb, *, params=None, **kwargs):
        if verb == "identify":
            return {"pid": pid}, True
        assert verb == "pause-for-update" and params == {"force": True}
        pipe(process_sid=OWN)
        monkeypatch.setattr("hermes_cli.update_lock.process_create_time", lambda p: 20.0 if p == SERVER_PID else birth)
        _, reached = control_socket._query_windows_pipe_with_status(home, b'pause', 2, **kwargs)
        return None, reached

    monkeypatch.setattr(control_socket, "query_gateway_control_checked", exchange)
    fleet = {pid: SimpleNamespace(profile="default", path=tmp_path)}
    if target not in ("replacement", "reused-pid"):
        dispatched = set()
        windows._request_socket_pauses([pid], fleet, set(), force=True, intended=token, dispatched=dispatched)
        assert writes == [b'pause\n'] and dispatched == {pid}
        assert token["stop_prepared"] == [str(pid)] and not token["stop_sent"]
    else:
        with pytest.raises(RuntimeError, match="Could not deliver"):
            windows._request_socket_pauses([pid], fleet, set(), force=True, intended=token)
        body = record.read()
        assert not writes and body and not body["token"]["stop_prepared"]


def _refusal() -> PermissionError:
    with pytest.raises(PermissionError) as info:
        native._peer_subject(HANDLE, server=True)
    return info.value


# -- the bug: an elevated gateway seen from a filtered token ------------------------------------


@pytest.mark.parametrize("process_sid", [None, OWN], ids=["process-unopenable", "process-readable"])
def test_a_filtered_client_names_an_elevated_gateway_from_its_pipe(pipe, process_sid):
    """The pipe is this user's (DACL) and was made by an elevated process (owner Administrators):
    the refusal is the named ``gateway_elevated`` one, with #140490's remedy for the pipe server's PID."""
    pipe(process_sid=process_sid, owner=ADMINS)
    refused = _refusal()
    assert getattr(refused, "reason_code", None) == "gateway_elevated", refused
    assert str(refused) == native.refused_owner_remedy("gateway_elevated", SERVER_PID, 1)
    assert refused.pid == SERVER_PID


def test_an_unopenable_same_user_pipe_is_the_elevation_boundary(pipe):
    """Owner this user (the 'object creator' default-owner policy) but the process is unopenable
    from this filtered token in the same session: the same boundary, as ``classify_refused_owner``
    reads an unopenable owner token."""
    pipe(process_sid=None, owner=OWN)
    assert getattr(_refusal(), "reason_code", None) == "gateway_elevated"


def test_a_readable_elevated_server_is_named_whatever_owns_its_pipe(pipe):
    """Under the 'Object creator' owner policy an elevated gateway's pipe is owned by the user, so
    the owner says nothing. The server's own token (``TokenElevation``, readable whenever the
    process is) says it is elevated and this client is not: the named refusal, not an attach."""
    pipe(process_sid=OWN, owner=OWN, server_elevated=True)
    refused = _refusal()
    assert getattr(refused, "reason_code", None) == "gateway_elevated", refused
    assert str(refused) == native.refused_owner_remedy("gateway_elevated", SERVER_PID, 1)


@pytest.mark.parametrize(("owner", "attached"), [(ADMINS, False), (OWN, True)])
def test_a_failing_elevation_probe_falls_back_to_the_pipe_owner(pipe, owner, attached):
    """The server is readable but its token's elevation is not: the owner inference decides, as before."""
    pipe(process_sid=OWN, owner=owner, server_elevated=None)
    if attached:
        assert native._peer_subject(HANDLE, server=True) == "sid:" + OWN
    else:
        assert getattr(_refusal(), "reason_code", None) == "gateway_elevated"


def test_an_unopenable_gateway_in_another_session_is_named_as_such(pipe):
    pipe(process_sid=None, owner=ADMINS, own_session=1, server_session=0)
    refused = _refusal()
    assert getattr(refused, "reason_code", None) == "gateway_other_session"
    assert str(refused) == native.refused_owner_remedy("gateway_other_session", SERVER_PID, 0)


def test_discovery_reports_the_named_refusal_without_any_owner_record(pipe, monkeypatch, tmp_path):
    """The real discovery path: the pipe check raising inside ``query_identify`` reaches
    ``discover_gateway_endpoint``, which reports the pipe-proven reason; no ``gateway.pid`` or
    ``gateway.lock`` record is needed to name it."""
    from hermes_cli import gateway_runtime as runtime
    from hermes_cli import gateway_runtime_discovery as discovery
    from hermes_cli.gateway_runtime_cli import ensure_exit_code
    pipe(process_sid=None, owner=ADMINS)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(discovery, "query_identify",
                        lambda *_a, **_k: native._peer_subject(HANDLE, server=True))
    result = runtime.discover_gateway_endpoint(home, timeout=1)
    assert (result.state, result.reason_code) == ("inaccessible", "gateway_elevated")
    assert result.detail == native.refused_owner_remedy("gateway_elevated", SERVER_PID, 1)
    assert ensure_exit_code(result) == 4


@pytest.fixture()
def served_secondary(pipe, monkeypatch, tmp_path):
    """A named profile the default multiplexer serves: no pipe of its own, so discovery asks the
    multiplexer's pipe. *root_refusal* is what that query raises. Every way ensure could start a
    gateway is recorded instead of run."""
    from hermes_cli import gateway_runtime_discovery as discovery
    from hermes_cli import gateway_runtime_multiplex as multiplex
    from hermes_cli import gateway_runtime_service as service
    from hermes_cli import gateway_runtime_start as start
    root = tmp_path / "root"
    home = root / "profiles" / "work"
    home.mkdir(parents=True)
    starts = []

    def install(root_refusal):
        def query_identify(target, **_k):
            if Path(target) != root:
                raise FileNotFoundError(target)  # the secondary's own pipe is absent
            root_refusal()
        monkeypatch.setattr(discovery, "query_identify", query_identify)
        monkeypatch.setattr(multiplex, "multiplexer_root_for", lambda _home: root)
        monkeypatch.setattr(multiplex, "implied_host_root", lambda _home: None)
        monkeypatch.setattr(multiplex, "multiplexer_serves_home", lambda _home: None)
        monkeypatch.setattr(service, "discover_existing_gateway_service", lambda *_a, **_k: None)

        def record(*args, **_k):
            starts.append(args)
            raise TimeoutError  # ends ensure as a deadline instead of a real start
        monkeypatch.setattr(service, "start_existing_gateway_service", record)
        monkeypatch.setattr(start, "spawn_unmanaged_gateway", record)
        return home, starts
    pipe(process_sid=None, owner=ADMINS)
    return install


def test_a_served_secondary_discovers_its_elevated_multiplexer_by_name(served_secondary):
    """The refusal from the multiplexer's pipe is the secondary's discovery verdict, with the
    same reason and remedy direct discovery reports."""
    from hermes_cli import gateway_runtime as runtime
    home, _starts = served_secondary(lambda: native._peer_subject(HANDLE, server=True))
    found = runtime.discover_gateway_endpoint(home, timeout=1)
    assert (found.state, found.reason_code, found.detail) == (
        "inaccessible", "gateway_elevated", native.refused_owner_remedy("gateway_elevated", SERVER_PID, 1))


def test_ensuring_a_served_secondary_returns_the_named_refusal_and_starts_nothing(served_secondary):
    """Ensure answers at once instead of waiting out the deadline, and never starts a gateway."""
    import time
    from hermes_cli import gateway_runtime as runtime
    home, starts = served_secondary(lambda: native._peer_subject(HANDLE, server=True))
    began = time.monotonic()
    ensured = runtime.ensure_gateway_runtime(home, timeout=5)
    assert (ensured.state, ensured.reason_code, ensured.detail) == (
        "inaccessible", "gateway_elevated", native.refused_owner_remedy("gateway_elevated", SERVER_PID, 1))
    assert starts == []
    assert time.monotonic() - began < 2


def test_a_served_secondary_keeps_ignoring_any_other_multiplexer_refusal(served_secondary):
    """Unchanged: a generic refusal from the multiplexer is not service, so the secondary's own
    (absent) state answers."""
    from hermes_cli import gateway_runtime as runtime
    home, _starts = served_secondary(lambda: (_ for _ in ()).throw(PermissionError("no token")))
    assert runtime.discover_gateway_endpoint(home, timeout=1).state == "absent"


def test_a_generic_multiplexer_refusal_never_reads_the_profile_configs(served_secondary):
    """A plain PermissionError (POSIX too, where no pipe proves anything) is "not served" before any
    config is read, so an unparseable default ``config.yaml`` still leaves the secondary ``absent``."""
    from hermes_cli import gateway_runtime as runtime
    home, _starts = served_secondary(lambda: (_ for _ in ()).throw(PermissionError("no token")))
    (home.parent.parent / "config.yaml").write_text("gateway: [unclosed\n  multiplex_profiles: {\n",
                                                     encoding="utf-8")
    assert runtime.discover_gateway_endpoint(home, timeout=1).state == "absent"


def test_a_standalone_secondary_is_not_refused_for_its_elevated_default_gateway(served_secondary):
    """``gateway.standalone: true`` opts the profile out of the multiplexer, so the default gateway's
    refusal is not its verdict: discovery stays its own ``absent`` and ensure starts its own gateway."""
    from hermes_cli import gateway_runtime as runtime
    home, starts = served_secondary(lambda: native._peer_subject(HANDLE, server=True))
    (home / "config.yaml").write_text("gateway:\n  standalone: true\n", encoding="utf-8")
    assert runtime.discover_gateway_endpoint(home, timeout=1).state == "absent"
    ensured = runtime.ensure_gateway_runtime(home, timeout=5)
    assert (ensured.state, ensured.reason_code) == ("starting", "deadline")
    assert starts == [(home,)]


# -- what must stay refused, never attached and never named -------------------------------------


@pytest.mark.parametrize(("owner", "aces", "readable"), [
    (OTHER, ((0, OTHER),), True),                 # another user's pipe squatting the name
    (OTHER, ((0, OWN),), True),                   # ... even one that grants this user
    (ADMINS, ((0, EVERYONE),), True),             # an elevated pipe not made for this user
    (ADMINS, ((0, OWN), (0, EVERYONE)), True),    # ... or opened to everyone besides
    (ADMINS, ((1, OWN), (0, OWN)), True),         # not the gateway's single-ACE shape
    (ADMINS, (), True),                           # NULL DACL: everyone
    (OWN, ((0, OTHER),), True),
    (None, (), False),                            # the pipe's security is unreadable
], ids=["other-owner", "other-owner-own-dacl", "admins-everyone", "admins-extra-ace", "deny-ace",
        "null-dacl", "own-owner-other-dacl", "unreadable"])
def test_an_unprovable_pipe_server_stays_the_generic_refusal(pipe, owner, aces, readable):
    pipe(process_sid=None, owner=owner, aces=aces, readable=readable)
    refused = _refusal()
    assert getattr(refused, "reason_code", None) is None
    assert "cannot verify" in str(refused) or "another user" in str(refused)


def test_an_elevated_client_never_attaches_to_a_server_it_cannot_open(pipe):
    """Not this lane's boundary to name, and no identity read: stays the generic refusal."""
    pipe(process_sid=None, owner=ADMINS, own_elevated=True)
    refused = _refusal()
    assert getattr(refused, "reason_code", None) is None
    assert str(refused) == "cannot verify bootstrap peer process"


def test_another_users_readable_server_is_refused(pipe):
    pipe(process_sid=OTHER, owner=OTHER, aces=((0, OTHER),))
    assert str(_refusal()) == "named-pipe peer belongs to another user"


# -- what keeps working --------------------------------------------------------------------------


@pytest.mark.parametrize(("owner", "own_elevated", "readable"), [
    (OWN, False, True),       # same user, neither elevated
    (ADMINS, True, True),     # both elevated
    (None, False, False),     # pipe security unreadable: the process identity alone, as before
])
def test_a_same_user_server_at_the_clients_level_is_attached(pipe, owner, own_elevated, readable):
    pipe(process_sid=OWN, owner=owner, own_elevated=own_elevated, readable=readable)
    assert native._peer_subject(HANDLE, server=True) == "sid:" + OWN


@pytest.mark.parametrize(("owner", "own_elevated", "server_elevated"), [
    (OWN, True, True),        # both elevated, user-owned pipe
    (ADMINS, True, True),     # both elevated
    (OWN, False, False),      # neither elevated
    (ADMINS, False, False),   # the server's token says not elevated: it decides over the owner
])
def test_a_readable_server_at_the_clients_elevation_is_attached(pipe, owner, own_elevated, server_elevated):
    pipe(process_sid=OWN, owner=owner, own_elevated=own_elevated, server_elevated=server_elevated)
    assert native._peer_subject(HANDLE, server=True) == "sid:" + OWN


def test_the_serving_side_never_judges_a_client_by_the_pipe_owner(pipe, monkeypatch):
    """Identifying a CLIENT is unchanged: no token and no readable process stays refused."""
    pipe(process_sid=None, client_pid=SERVER_PID + 1)
    monkeypatch.setattr(native, "_pipe_client_sid",
                        lambda handle: (_ for _ in ()).throw(PermissionError("no token")))
    monkeypatch.setattr(native, "_pipe_security", lambda handle: pytest.fail("pipe owner read for a client"),
                        raising=False)
    with pytest.raises(PermissionError, match="cannot verify bootstrap peer process"):
        native._peer_subject(HANDLE, server=False)
