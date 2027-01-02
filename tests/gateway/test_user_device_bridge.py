"""``device="user"``: a tool call runs on the user's computer through the declaring Desktop connection.

The fake client below stands in for the Electron main process: it answers ``device.authorize`` with
a grant, and ``device.exec`` by actually running the script with this machine's bash (the backend
cannot tell it from a real Desktop). Everything between is real: ``client.capabilities`` recording
the device on the transport, the session authority's attach, the turn binding, the tool registry
dispatch through ``tools.calls.handle_function_call``, the ``device`` terminal backend, and the
response frames settled through ``AuthorityConnection.dispatch``.
"""
import asyncio
import json
import os
import signal
import socket
import subprocess
import threading
import uuid
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner
from tests.waiting import async_wait_until
from persistence_assembly import close_stores_under


class _DesktopDevice:
    """A connection that declared the user's computer and answers ``device.*`` itself."""

    def __init__(self, loop, *, deny=False, scope="once", env=None):
        self.loop = loop
        self.env = env  # the environment the "app" runs commands with (None: this process's)
        self.output_cap: int | None = None  # chars of output kept (the app keeps the last ~1 MiB)
        self.forget_on = None  # an exec whose command contains this finds its grant forgotten (an app restart), once
        self.before_exec: Callable[[str], str | None] | None = None  # sees each command first; may swap it
        # (a user's edit meanwhile, or a device whose tool fails whatever its login shell's PATH)
        self.hold_card = None  # an Event: a card asked after the grant was forgotten waits for it (a slow person)
        self.late_answered = threading.Event()  # set once such a held card's answer was delivered
        self.deny = deny
        self.scope = scope
        self.frames = []
        self.auth_identity = {"user_id": "uid:desk"}
        self.client_identity = None
        self.closed = False
        self.connection = None
        self.grants = set()
        self.released = []
        self._procs = {}

    def write(self, frame):
        self.frames.append(frame)
        method = frame.get("method") if isinstance(frame, dict) else None
        if isinstance(method, str) and method.startswith("device."):
            threading.Thread(target=self._answer, args=(frame,), daemon=True).start()
        return True

    def close(self):
        self.closed = True

    def requests(self, method=None):
        return [f for f in self.frames if str(f.get("method", "")).startswith("device.")
                and (method is None or f["method"] == method)]

    def _answer(self, frame):
        params = frame["params"]
        handler = {"device.authorize": self._authorize, "device.exec": self._exec,
                   "device.cancel": self._cancel, "device.release": self._release}[frame["method"]]
        reply = handler(params)
        response = {"jsonrpc": "2.0", "id": frame["id"], **reply}
        from gateway.session_authorities import owner_scope

        async def settle():
            with owner_scope(self.connection.authority):
                await self.connection.dispatch(response)
        asyncio.run_coroutine_threadsafe(settle(), self.loop).result(10)
        if frame["method"] == "device.authorize" and self.hold_card is not None and self.hold_card.is_set():
            self.late_answered.set()

    def _authorize(self, params):
        if self.forget_on is None and self.hold_card is not None:
            self.hold_card.wait(30)
        if self.deny:
            return {"result": {"denied": True, "reason": "user"}}
        grant = f"g-{uuid.uuid4().hex}"
        self.grants.add(grant)
        return {"result": {"grant": grant, "scope": self.scope}}

    def _exec(self, params):
        if self.forget_on is not None and self.forget_on in params["command"]:
            self.forget_on = None
            self.grants.clear()
        if params["grant"] not in self.grants:
            return {"error": {"code": 4403, "message": "no such grant"}}
        command = params["command"]
        if self.before_exec is not None:
            command = self.before_exec(command) or command
        argv = ["bash", "-lc" if params.get("login") else "-c", command]
        proc = subprocess.Popen(argv, cwd=params.get("cwd") or None, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, start_new_session=True, text=True, env=self.env)
        self._procs[params["exec_id"]] = proc
        try:
            out, _ = proc.communicate(params.get("stdin"), timeout=params["timeout_s"])
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, _ = proc.communicate()
        cap = self.output_cap
        cut = cap is not None and len(out) > cap
        if cap is not None:
            out = out[-cap:]  # like the app: the tail is kept past its cap
        return {"result": {"output": out, "exit_code": proc.returncode, "truncated": cut}}

    def _cancel(self, params):
        proc = self._procs.get(params["exec_id"])
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        return {"result": {"cancelled": proc is not None}}

    def _release(self, params):
        self.grants.discard(params["grant"])
        self.released.append(params["grant"])
        return {"result": {"released": True}}


def _descriptor(tmp_path, work):
    temp = tmp_path / "devtmp"
    temp.mkdir(exist_ok=True)
    return {"device_id": "testdevice01", "mode": "always", "os": "linux", "os_version": "Test Linux 1.0",
            "arch": "x64", "hostname": socket.gethostname(), "username": "tester", "home": str(tmp_path),
            "shell": "bash", "shell_available": True, "cwd": str(work), "temp_dir": str(temp),
            "computer_use": False, "app_version": "0.0.0"}


@pytest.fixture
def device_chat(tmp_path, monkeypatch):
    """A live chat on a real session authority whose Desktop connection declared its computer."""
    monkeypatch.setenv("TERMINAL_ENV", "local")
    work = tmp_path / "userhome"
    work.mkdir()

    async def open_chat(client):
        from gateway.run_runtime import initialize_gateway_runtime
        from gateway.session_authorities import authority_for_profile_id, owner_scope
        from gateway.session_controls import AuthorityConnection
        from tui_gateway.connection_capabilities import apply_client_capabilities
        root, homes = _reserve_homes(tmp_path, monkeypatch, names=())
        from gateway.runtime_ownership import process_ownership
        process_ownership.reserve([home for _, home in homes])
        runner = _runner(root, homes)
        await initialize_gateway_runtime(runner)
        store = runner.session_ticket_store
        ticket = store.mint(profile_id=str(root.resolve()), subject="uid:desk", purpose="interactive", scope="host")
        grant = store.redeem(ticket, profile_id=None, purpose="interactive")
        authority = authority_for_profile_id(runner, grant["profile_id"])
        identity = {"user_id": grant["subject"], "provider": "local", "profile_id": grant["profile_id"],
                    "instance_id": grant["instance_id"], "capabilities": grant["capabilities"],
                    "native_bootstrap": True, "profile_scope": "host"}
        answer = apply_client_capabilities(client, {"device": _descriptor(tmp_path, work)})
        assert answer["device_bridge"] is True
        with owner_scope(authority):
            client.connection = AuthorityConnection(authority, client, identity, operator=True)
            created = await client.connection.dispatch({"id": 1, "method": "session.create", "params": {
                "request_id": f"c-{uuid.uuid4().hex[:6]}", "source": "cli", "cwd": str(tmp_path),
                "model": "m", "toolsets": []}})
        session_id = created["result"]["session_id"]
        return SimpleNamespace(runner=runner, root=root, homes=homes, authority=authority, session_id=session_id,
                               work=work, client=client, identity=identity)

    yield open_chat


def _turn(chat):
    return SimpleNamespace(_approval_owner=(chat.authority, chat.session_id, 1),
                           _ctx=SimpleNamespace(session_id=chat.session_id))


def _call(chat, name, args, *, task_id=None):
    import tools.builtin.files.tool  # registers the file tools
    import tools.terminal_tool
    from approval.context import reset_current_session_key, set_current_session_key
    from gateway.session_authorities import owner_scope
    from tools.calls import handle_function_call
    # A gateway turn binds its session key (process ownership is keyed by it).
    token = set_current_session_key(f"agent:main:local:{chat.session_id}")
    try:
        with owner_scope(chat.authority):
            return json.loads(handle_function_call(name, args, task_id=task_id or chat.session_id))
    finally:
        reset_current_session_key(token)


async def _close(chat, *peers):
    from gateway.runtime_ownership import process_ownership
    from gateway.session_authorities import owner_scope
    from tools.terminal_tool import cleanup_all_environments
    with owner_scope(chat.client.connection.authority):
        for peer in peers:  # the other sockets a test attached (_attach)
            if peer.connection is not None:
                await peer.connection.close()
        await chat.client.connection.close()
    chat.client.closed = True
    await asyncio.to_thread(cleanup_all_environments)
    close_stores_under(chat.authority.persistence.scope.profile_dir)
    for _, home in chat.homes:
        process_ownership.release(Path(home))


async def _attach(chat, peer):
    """*peer* attaches the chat on a connection of its own (``session.resume``), as a reconnecting app does."""
    from gateway.session_authorities import owner_scope
    from gateway.session_controls import AuthorityConnection
    with owner_scope(chat.authority):
        peer.connection = AuthorityConnection(chat.authority, peer, chat.identity, operator=True)
        resumed = await peer.connection.dispatch({"id": 1, "method": "session.resume",
                                                   "params": {"session_id": chat.session_id}})
    assert "result" in resumed, resumed
    assert chat.authority.sessions[chat.session_id].event_stream.fanout.contains(peer)


async def _detach(chat, peer):
    """*peer* leaves the chat and stays connected (``session.detach``)."""
    from gateway.session_authorities import owner_scope
    with owner_scope(chat.authority):
        left = await peer.connection.dispatch({"id": 2, "method": "session.detach", "params": {
            "session_id": chat.session_id, "subscription_id": peer.connection.subscriptions[chat.session_id]}})
    assert left["result"]["detached"], left
    assert not chat.authority.sessions[chat.session_id].event_stream.fanout.contains(peer)


async def _on_device(chat, command):
    """One ``device="user"`` terminal call in a turn bound to the chat's device."""
    from gateway import user_device_bridge
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        return await asyncio.to_thread(_call, chat, "terminal", {"command": command, "device": "user"})
    finally:
        user_device_bridge.release_turn(token)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_device_user_tool_calls_run_through_the_declaring_connection(device_chat, tmp_path):
    """terminal / write_file / read_file with device="user" run as device.exec on the declaring
    connection (authorized first, the once-grant released after); device="agent" never reaches it."""
    from gateway import user_device_bridge
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        ran = await asyncio.to_thread(_call, chat, "terminal", {"command": "printf 'ran-on-%s\\n' \"$(hostname)\"; pwd",
                                                                  "device": "user"})
        assert ran["exit_code"] == 0, ran
        assert f"ran-on-{socket.gethostname()}" in ran["output"]
        assert str(chat.work) in ran["output"]  # the device's starting directory, not the agent's
        authorize = chat.client.requests("device.authorize")[0]["params"]
        assert authorize["tool"] == "terminal" and "printf" in authorize["detail"]
        assert chat.client.requests("device.exec")
        assert chat.client.released and not chat.client.grants  # each once-grant was released

        target = chat.work / "from-agent.txt"
        wrote = await asyncio.to_thread(_call, chat, "write_file", {"path": str(target), "content": "hello device\n",
                                                                     "device": "user"})
        assert "error" not in wrote, wrote
        assert target.read_text() == "hello device\n"
        read = await asyncio.to_thread(_call, chat, "read_file", {"path": str(target), "device": "user"})
        assert "hello device" in json.dumps(read)
        assert {r["params"]["tool"] for r in chat.client.requests("device.authorize")} == {
            "terminal", "write_file", "read_file"}

        before = len(chat.client.requests())
        local = await asyncio.to_thread(_call, chat, "terminal", {"command": "echo agent-side", "device": "agent"})
        assert "agent-side" in local["output"]
        assert len(chat.client.requests()) == before
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_device_and_agent_terminals_keep_their_own_directories(device_chat, tmp_path):
    """One turn, parallel terminal calls on both machines: each pwd answers its own machine's directory, and a
    cd on the user's computer never moves the agent's (nor the reverse)."""
    from concurrent.futures import ThreadPoolExecutor
    from gateway import user_device_bridge
    agent_dir = tmp_path  # the chat's own directory on the agent's machine (session.create cwd)
    (agent_dir / "agent-sub").mkdir()
    client = _DesktopDevice(asyncio.get_running_loop(), scope="session")
    chat = await device_chat(client)
    (chat.work / "dev-sub").mkdir()
    token = user_device_bridge.bind_turn(_turn(chat))

    def pwd(device, cmd="pwd"):
        args = {"command": cmd, **({"device": device} if device else {})}
        return _call(chat, "terminal", args)["output"].strip().splitlines()[-1]

    try:
        def in_parallel():
            with ThreadPoolExecutor(2) as pool:
                on_user, on_agent = pool.submit(pwd, "user", "cd dev-sub && pwd"), pool.submit(pwd, None)
                return on_user.result(), on_agent.result()
        assert await asyncio.to_thread(in_parallel) == (str(chat.work / "dev-sub"), str(agent_dir))
        assert await asyncio.to_thread(pwd, None) == str(agent_dir)  # the device's cd stayed on the device
        assert await asyncio.to_thread(pwd, None, "cd agent-sub && pwd") == str(agent_dir / "agent-sub")
        assert await asyncio.to_thread(pwd, "user") == str(chat.work / "dev-sub")  # and the agent's stayed home
        assert await asyncio.to_thread(pwd, None) == str(agent_dir / "agent-sub")
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_device_file_paths_use_the_users_home_not_this_hosts(device_chat, tmp_path):
    """write_file("~/notes.txt", device="user") lands in the home the device declared (its shell's form), never
    under this process's HOME; a Windows device's drive paths map to Git Bash form."""
    from gateway import user_device_bridge
    from terminal_backends.workspace_paths import _resolve_path_for_task
    from tools.user_device.binding import device_env_key
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop(), scope="session"))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        wrote = await asyncio.to_thread(_call, chat, "write_file", {"path": "~/notes.txt", "content": "hi\n",
                                                                     "device": "user"})
        assert wrote.get("error") is None, wrote
        assert (tmp_path / "notes.txt").read_text() == "hi\n"  # the descriptor's home is tmp_path
        assert not (Path(os.environ["HOME"]) / "notes.txt").exists()

        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        route.descriptor = {**route.descriptor, "os": "windows", "home": "C:\\Users\\alice"}
        task = device_env_key(route, chat.session_id)
        resolve = lambda p: str(_resolve_path_for_task(p, task))
        assert resolve("C:\\Users\\alice\\a.txt") == "/c/Users/alice/a.txt"
        assert resolve("C:/Users/alice/a.txt") == "/c/Users/alice/a.txt"
        assert resolve("~/b.txt") == "/c/Users/alice/b.txt"
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_device_patch_preserves_bytes_beyond_exec_cap(device_chat):
    from gateway import user_device_bridge

    client = _DesktopDevice(asyncio.get_running_loop())
    chat = await device_chat(client)
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        target = chat.work / "large.txt"
        body = b"start\n" + b"abcdefghij\n" * 80000 + b"before\nend\n"
        target.write_bytes(body)
        args = {"device": "user", "path": str(target), "old_string": "before", "new_string": "after"}
        # If even a chunk loses its opening fence, no part of the edit may land.
        client.output_cap = 256 * 1024
        refused = await asyncio.to_thread(_call, chat, "patch", args.copy())
        assert refused.get("error"), refused
        assert target.read_bytes() == body

        client.output_cap = 1024 * 1024
        result = await asyncio.to_thread(_call, chat, "patch", args)
        assert not result.get("error"), result
        assert target.read_bytes() == body.replace(b"before", b"after")
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


def _large_device_file(chat):
    target = chat.work / "large.txt"
    body = b"start\n" + b"abcdefghij\n" * 80000 + b"before\nend\n"
    target.write_bytes(body)
    return target, body, {"device": "user", "path": str(target), "old_string": "before", "new_string": "after"}


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_device_patch_refuses_a_file_edited_between_chunks(device_chat):
    """A same-size edit between the chunks of a read passes every length check; the digest refuses
    the splice and the user's edit survives."""
    from gateway import user_device_bridge

    client = _DesktopDevice(asyncio.get_running_loop())
    chat = await device_chat(client)
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        target, body, args = _large_device_file(chat)
        edited = body.replace(b"start\n", b"START\n")

        def edit_once(command):
            if "tail -c +" in command and target.read_bytes() == body:
                target.write_bytes(edited)

        client.before_exec = edit_once
        refused = await asyncio.to_thread(_call, chat, "patch", args)
        assert refused.get("error"), refused
        assert target.read_bytes() == edited
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_device_patch_refuses_a_file_it_cannot_hash(device_chat):
    from gateway import user_device_bridge

    client = _DesktopDevice(asyncio.get_running_loop())
    # A shimmed PATH would not hold: macOS's login shell rebuilds PATH (path_helper).
    client.before_exec = lambda command: "exit 1" if "sha256sum" in command else None
    chat = await device_chat(client)
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        target, body, args = _large_device_file(chat)
        refused = await asyncio.to_thread(_call, chat, "patch", args)
        assert refused.get("error"), refused
        assert target.read_bytes() == body
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_the_consent_card_gets_a_large_write_in_full(device_chat, tmp_path):
    """The card shows what will be written: a 200k write reaches device.authorize's detail unclipped."""
    from gateway import user_device_bridge
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    body = "".join(f"line {n:06d}\n" for n in range(16_000))  # ~200k chars
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        wrote = await asyncio.to_thread(_call, chat, "write_file", {"path": "big.txt", "content": body, "device": "user"})
        assert wrote.get("error") is None, wrote
        assert chat.client.requests("device.authorize")[-1]["params"]["detail"].endswith(body)
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_device_requests_settle_only_from_the_declaring_connection(device_chat, tmp_path):
    """A second connection answering a device request's id does not settle it: only the transport the
    request was sent to may, and the request frame never reaches any other connection."""
    from gateway.session_server_requests import ask_transport
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop(), deny=True))
    events = chat.authority.sessions[chat.session_id].event_stream
    silent = _DesktopDevice(asyncio.get_running_loop())
    silent.write = lambda frame: silent.frames.append(frame) or True  # records, never answers
    out = {}
    worker = threading.Thread(target=lambda: out.update(answer=ask_transport(
        events, chat.session_id, "device.release", {"device_id": "testdevice01", "grant": "g"},
        target=silent, timeout=5)), daemon=True)
    try:
        worker.start()
        await async_wait_until(lambda: bool(silent.frames), timeout=5, what="device.release request frame")
        rid = silent.frames[0]["id"]
        assert not any(f.get("id") == rid for f in chat.client.frames)
        from gateway.session_authorities import owner_scope
        with owner_scope(chat.authority):
            await chat.client.connection.dispatch({"jsonrpc": "2.0", "id": rid, "result": {"released": True}})
        assert worker.is_alive()  # the other connection's answer was refused
        from gateway.session_server_requests import resolve
        assert resolve({"jsonrpc": "2.0", "id": rid, "result": {"released": True}}, transport=silent)
        await asyncio.to_thread(worker.join, 5)
        assert out["answer"] == ({"released": True}, None)
    finally:
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_device_user_fails_clearly_when_declined_or_disconnected(device_chat, tmp_path):
    """A declined authorize and a gone Desktop connection each return the clear tool error, and
    nothing runs on the user's computer."""
    from gateway import user_device_bridge
    from tools.user_device.dispatch import NOT_CONNECTED_ERROR
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop(), deny=True))
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        declined = await asyncio.to_thread(_call, chat, "terminal", {"command": "touch should-not-exist",
                                                                       "device": "user"})
        assert declined["success"] is False and "declined" in declined["error"], declined
        assert not chat.client.requests("device.exec")
        assert not (chat.work / "should-not-exist").exists()

        chat.client.closed = True  # the app quit: the sticky device stays, its connection is gone
        gone = await asyncio.to_thread(_call, chat, "read_file", {"path": "/etc/hostname", "device": "user"})
        assert gone == {"success": False, "error": NOT_CONNECTED_ERROR}
    finally:
        user_device_bridge.release_turn(token)
        chat.client.closed = False
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
@pytest.mark.parametrize("delegated", [False, True])
async def test_device_job_follows_its_owner_through_turn_cleanup(device_chat, delegated):
    from agent.subagents.registry import _register_subagent, _unregister_subagent
    from gateway import user_device_bridge
    from terminal_backends.process_registry import process_registry
    from tools.terminal_tool import clear_task_env_overrides, register_container_alias

    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    token = user_device_bridge.bind_turn(_turn(chat))
    child = f"sa-{uuid.uuid4().hex}"
    owner = child if delegated else chat.session_id
    process_id = None
    try:
        if delegated:
            register_container_alias(child, chat.session_id)
            _register_subagent({"subagent_id": child, "agent": SimpleNamespace(_delegate_parent_ref=lambda: chat)})
        baseline = process_registry.snapshot_running_ids(chat.session_id)
        started = await asyncio.to_thread(_call, chat, "terminal", {
            "command": "sleep 60", "background": True, "device": "user"}, task_id=owner)
        process_id = started["session_id"]
        assert chat.client.grants, "the process needs the once-grant for polling and cleanup"
        if delegated:
            assert process_id not in process_registry.snapshot_running_ids(chat.session_id)
            result = await asyncio.to_thread(_call, chat, "process_manage", {
                "action": "handoff", "session_id": process_id, "data": "Wait for the job."}, task_id=child)
            assert result.get("status") == "handed_off", result
        killed = await asyncio.to_thread(process_registry.kill_started_since, chat.session_id, baseline,
                                         source="turn_timeout")
        assert killed == 1
        process_id = None
    finally:
        if process_id:
            await asyncio.to_thread(process_registry.kill_process, process_id)
        if delegated:
            _unregister_subagent(child)
            clear_task_env_overrides(child)
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_background_process_on_the_device_is_polled_and_killed_through_it(device_chat, tmp_path):
    """terminal(background=true, device="user") starts the process on the user's computer and returns at once
    (the launch exec must not hold the app's pipes, or a strict executor waits to its timeout and kills the
    group); the process stays alive across poller ticks, and process_manage kill stops it there."""
    import time
    from gateway import user_device_bridge
    from tests.waiting import wait_until
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    marker = tmp_path / "bg.pid"
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        began = time.monotonic()
        started = await asyncio.to_thread(_call, chat, "terminal", {
            "command": f"echo $$ > {marker}; echo bg-started; sleep 60", "background": True, "device": "user"})
        assert time.monotonic() - began < 5, "the launch exec waited on the background job's pipes"
        process_id = started.get("session_id")
        assert process_id, started
        await asyncio.to_thread(wait_until, lambda: marker.exists() and marker.read_text().strip(), timeout=10,
                                what="the background job started")
        pid = int(marker.read_text())
        execs_before = len(chat.client.requests("device.exec"))
        await asyncio.sleep(4.5)  # health: allow HX013 -- two poller ticks must pass with the job still alive
        os.kill(pid, 0)  # still alive on the device
        poll = await asyncio.to_thread(_call, chat, "process_manage", {"action": "poll", "session_id": process_id})
        assert poll.get("status") == "running", poll
        killed = await asyncio.to_thread(_call, chat, "process_manage", {"action": "kill", "session_id": process_id})
        assert killed.get("status") == "killed", killed
        assert len(chat.client.requests("device.exec")) > execs_before  # the poll/kill went to the device

        def gone():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            return False
        await asyncio.to_thread(wait_until, gone, timeout=10, what="the job stopped on the device")
    finally:
        user_device_bridge.release_turn(token)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_background_process_survives_the_app_forgetting_grants_and_a_connection_blip(device_chat, tmp_path):
    """A poll the app refused (it restarted and forgot the grant) or could not take (the connection dropped for
    a moment) never reached the process: it is not an exit. The poller asks for a fresh grant and keeps going."""
    from gateway import user_device_bridge
    from tests.waiting import wait_until
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    marker = tmp_path / "bg2.pid"
    token = user_device_bridge.bind_turn(_turn(chat))
    try:
        started = await asyncio.to_thread(_call, chat, "terminal", {
            "command": f"echo $$ > {marker}; sleep 60", "background": True, "device": "user"})
        process_id = started["session_id"]
        await asyncio.to_thread(wait_until, lambda: marker.exists() and marker.read_text().strip(), timeout=10,
                                what="the background job started")
        authorizes = len(chat.client.requests("device.authorize"))
        chat.client.grants.clear()  # the app restarted: every grant it minted is gone
        chat.client.closed = True  # ...and the connection is down for a few polls
        await asyncio.sleep(5)  # health: allow HX013 -- the outage must span several poller ticks
        chat.client.closed = False
        await asyncio.to_thread(wait_until, lambda: len(chat.client.requests("device.authorize")) > authorizes,
                                timeout=15, what="a fresh grant asked for the polls")
        await asyncio.sleep(2.5)  # health: allow HX013 -- one more tick on the fresh grant
        poll = await asyncio.to_thread(_call, chat, "process_manage", {"action": "poll", "session_id": process_id})
        assert poll.get("status") == "running", poll
        os.kill(int(marker.read_text()), 0)
        killed = await asyncio.to_thread(_call, chat, "process_manage", {"action": "kill", "session_id": process_id})
        assert killed.get("status") == "killed", killed
    finally:
        user_device_bridge.release_turn(token)
        chat.client.closed = False
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_sticky_device_follows_the_setting_not_the_connection(device_chat, tmp_path):
    """The session keeps its device across a disconnect (same fingerprint, so a notification turn
    builds the same agent) and an Ask/Always change. Off withdraws it without changing the agent (same
    fingerprint): a device="user" call is refused at once, nothing reaches the app; On again restores it."""
    from gateway import user_device_bridge
    from tools.user_device.dispatch import WITHDRAWN_ERROR
    from tui_gateway.connection_capabilities import apply_client_capabilities
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop(), scope="session"))
    try:
        turn = _turn(chat)
        fingerprint = user_device_bridge.turn_device_fingerprint(turn)
        assert fingerprint
        apply_client_capabilities(chat.client, {"device": {**_descriptor(tmp_path, chat.work), "mode": "ask"}})
        assert user_device_bridge.turn_device(turn)["mode"] == "ask"
        assert user_device_bridge.turn_device_fingerprint(turn) == fingerprint
        chat.client.closed = True
        assert user_device_bridge.turn_device_fingerprint(turn) == fingerprint
        chat.client.closed = False

        apply_client_capabilities(chat.client, {"device": None})
        assert user_device_bridge.turn_device_fingerprint(turn) == fingerprint  # schema + prompt stay
        sent = len(chat.client.frames)
        token = user_device_bridge.bind_turn(turn)
        try:
            off = await asyncio.to_thread(_call, chat, "terminal", {"command": "hostname", "device": "user"})
        finally:
            user_device_bridge.release_turn(token)
        assert off == {"success": False, "error": WITHDRAWN_ERROR}
        assert len(chat.client.frames) == sent  # no authorize, no exec

        apply_client_capabilities(chat.client, {"device": _descriptor(tmp_path, chat.work)})
        token = user_device_bridge.bind_turn(turn)
        try:
            on = await asyncio.to_thread(_call, chat, "terminal", {"command": "echo back-on", "device": "user"})
        finally:
            user_device_bridge.release_turn(token)
        assert "back-on" in on["output"], on
        assert len(chat.client.requests("device.authorize")) == 1  # a fresh consent: Off forgot the grants
    finally:
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_reconnecting_with_the_setting_off_withdraws_the_chats_device(device_chat, tmp_path):
    """The app restarts with the setting Off and declares mode "off" on its new connection: the chat that had the
    device keeps it withdrawn (turned-off error, same agent), and a chat that never had it does not get it."""
    from gateway import user_device_bridge
    from tools.user_device.dispatch import WITHDRAWN_ERROR
    from tui_gateway.connection_capabilities import ClientCapabilitiesRefused, apply_client_capabilities
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    try:
        turn = _turn(chat)
        fingerprint = user_device_bridge.turn_device_fingerprint(turn)
        chat.client.closed = True  # the app quit with the device declared
        reborn = _DesktopDevice(asyncio.get_running_loop())
        with pytest.raises(ClientCapabilitiesRefused):  # Off never carries the computer's facts
            apply_client_capabilities(reborn, {"device": {**_descriptor(tmp_path, chat.work), "mode": "off"}})
        apply_client_capabilities(reborn, {"device": {"device_id": "testdevice01", "mode": "off"}})
        user_device_bridge.note_connection(chat.authority, chat.session_id, reborn)  # it reattached the chat
        assert user_device_bridge.turn_device_fingerprint(turn) == fingerprint
        token = user_device_bridge.bind_turn(turn)
        try:
            off = await asyncio.to_thread(_call, chat, "terminal", {"command": "hostname", "device": "user"})
        finally:
            user_device_bridge.release_turn(token)
        assert off == {"success": False, "error": WITHDRAWN_ERROR}
        assert not reborn.requests()
        user_device_bridge.note_connection(chat.authority, "never-had-it", reborn)
        assert user_device_bridge.session_route(chat.authority, "never-had-it") is None
    finally:
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_the_setting_is_per_agent_off_profiles_withdraws_only_that_agent(device_chat, tmp_path):
    """A declaration naming this session's agent in ``off_profiles`` is Off for it (withdrawn, same agent, no
    request reaches the app) while another agent stays listed On; dropping the name restores it. Another
    agent's change keeps this chat's grants, and every request names this session's agent."""
    from gateway import user_device_bridge
    from tools.user_device.dispatch import WITHDRAWN_ERROR
    from tui_gateway.connection_capabilities import apply_client_capabilities
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    try:
        turn = _turn(chat)
        fingerprint = user_device_bridge.turn_device_fingerprint(turn)
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        route.grants.keep_session("chat-grant", 3600)
        on_for_other = {**_descriptor(tmp_path, chat.work), "off_profiles": ["code-review"]}
        apply_client_capabilities(chat.client, {"device": on_for_other})
        assert not route.withdrawn
        assert route.grants.session_grant() == "chat-grant"  # another agent went Off: this chat keeps its Allow

        apply_client_capabilities(chat.client, {"device": {**on_for_other, "off_profiles": ["code-review", "default"]}})
        assert user_device_bridge.turn_device_fingerprint(turn) == fingerprint  # schema + prompt stay
        sent = len(chat.client.frames)
        token = user_device_bridge.bind_turn(turn)
        try:
            off = await asyncio.to_thread(_call, chat, "terminal", {"command": "hostname", "device": "user"})
        finally:
            user_device_bridge.release_turn(token)
        assert off == {"success": False, "error": WITHDRAWN_ERROR}
        assert len(chat.client.frames) == sent
        user_device_bridge.note_connection(chat.authority, "never-had-it", chat.client)
        assert user_device_bridge.session_route(chat.authority, "never-had-it") is None

        apply_client_capabilities(chat.client, {"device": on_for_other})
        assert not user_device_bridge.session_route(chat.authority, chat.session_id).withdrawn
        token = user_device_bridge.bind_turn(turn)
        try:
            await asyncio.to_thread(_call, chat, "terminal", {"command": "hostname", "device": "user"})
        finally:
            user_device_bridge.release_turn(token)
        asked = [f["params"] for f in chat.client.frames if str(f.get("method", "")).startswith("device.")]
        assert asked and all(params["profile"] == "default" for params in asked)
    finally:
        await _close(chat)


@pytest.mark.asyncio
async def test_opt_in_only_offers_and_withdraws_the_saved_connections_named_profiles(device_chat, tmp_path):
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    try:
        chat.client.has_session_authority = True
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower", "on_profiles": ["default"]}
        caps = apply_client_capabilities(chat.client, {"device": tower})
        assert caps["device_bridge_allowlist"] is True
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        assert route is not None
        route.grants.keep_session("chat-grant", 3600)
        off = {"device_id": tower["device_id"], "mode": "off", "connection_id": "spark"}
        apply_client_capabilities(_DesktopDevice(loop), {"device": off})
        assert not route.withdrawn and route.grants.session_grant() == "chat-grant"

        apply_client_capabilities(chat.client, {"device": {**tower, "on_profiles": ["other"]}})
        assert route.withdrawn and not route.grants.session_grant()
        user_device_bridge.note_connection(chat.authority, "fresh", chat.client)
        assert user_device_bridge.session_route(chat.authority, "fresh") is None
        apply_client_capabilities(chat.client, {"device": tower})
        assert not route.withdrawn
        apply_client_capabilities(chat.client, {"device": {**off, "connection_id": "tower"}})
        assert route.withdrawn
        apply_client_capabilities(_DesktopDevice(loop), {"device": {**tower, "connection_id": "spark"}})
        assert route.withdrawn
    finally:
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_an_agents_setting_follows_its_saved_connection_across_sockets(device_chat, tmp_path):
    """Two saved connections to this backend share the computer's device id but keep their own per-agent
    settings. The agent Off on connection tower withdraws tower's chat; tower reconnecting on a new socket
    with it back on restores it, and nothing connection spark declares turns it off or on. The whole
    computer Off still reaches it from either."""
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        spark = {**tower, "connection_id": "spark"}
        apply_client_capabilities(chat.client, {"device": tower})
        session_socket = _DesktopDevice(loop)
        session_socket.has_session_authority = True  # what reads connection_id says so
        assert apply_client_capabilities(session_socket, {"device": tower})["device_bridge_connections"] is True
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        other = _DesktopDevice(loop)
        apply_client_capabilities(other, {"device": {**spark, "off_profiles": ["default"]}})
        assert not route.withdrawn and route.transport is chat.client

        apply_client_capabilities(chat.client, {"device": {**tower, "off_profiles": ["default"]}})
        assert route.withdrawn
        apply_client_capabilities(other, {"device": spark})
        assert route.withdrawn

        reconnected = _DesktopDevice(loop)
        apply_client_capabilities(reconnected, {"device": tower})
        assert not route.withdrawn and route.transport is reconnected
        apply_client_capabilities(other, {"device": {**spark, "off_profiles": ["default"]}})
        assert not route.withdrawn and route.transport is reconnected

        apply_client_capabilities(other, {"device": {"device_id": "testdevice01", "mode": "off"}})
        assert route.withdrawn
    finally:
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_chat_attached_with_its_agent_off_is_judged_by_that_connection(device_chat, tmp_path):
    """Spark attaches to tower's chat with this agent Off: the chat is spark's now, so tower declaring again
    does not turn it back on, and spark's Off keeps reaching it."""
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        spark_off = {**tower, "connection_id": "spark", "off_profiles": ["default"]}
        apply_client_capabilities(chat.client, {"device": tower})
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        spark = _DesktopDevice(loop)
        apply_client_capabilities(spark, {"device": spark_off})
        user_device_bridge.note_connection(chat.authority, chat.session_id, spark)
        assert route.withdrawn and route.transport is spark

        apply_client_capabilities(chat.client, {"device": tower})
        assert route.withdrawn
        apply_client_capabilities(spark, {"device": spark_off})
        assert route.withdrawn and route.descriptor["connection_id"] == "spark"
    finally:
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_second_window_on_the_same_connection_leaves_a_live_chat_on_its_socket(device_chat, tmp_path):
    """Two windows on one saved connection: the second declaring never moves a live chat off the first's
    socket (its requests would follow, and fail once that window closes)."""
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        apply_client_capabilities(chat.client, {"device": tower})
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        apply_client_capabilities(_DesktopDevice(loop), {"device": tower})
        assert not route.withdrawn and route.transport is chat.client
    finally:
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
@pytest.mark.parametrize("old_socket_closed", [True, False], ids=["old-socket-closed", "old-socket-still-open"])
async def test_a_reconnect_that_attaches_before_it_declares_takes_the_chats_device(device_chat, tmp_path,
                                                                                    old_socket_closed):
    """The app reconnects and its new socket attaches the chat before it declares the computer: the attach has
    no device to note, so the chat's device stays on the old socket. The declaration that follows takes it,
    whether or not the gateway has seen the old socket close yet, and the next device="user" call runs through
    the new socket on the grant the chat already holds."""
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop, scope="session"))
    reborn = _DesktopDevice(loop, scope="session")
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        apply_client_capabilities(chat.client, {"device": tower})
        assert "before" in (await _on_device(chat, "echo before"))["output"]
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        sent = len(chat.client.requests())

        chat.client.closed = old_socket_closed  # the connection dropped
        reborn.grants = chat.client.grants  # the same app: it still knows the grants it minted
        await _attach(chat, reborn)
        assert route.transport is chat.client  # the new socket has not declared: nothing to note

        apply_client_capabilities(reborn, {"device": tower})
        assert route.transport is reborn and route.connected()
        back = await _on_device(chat, "echo back")
        assert "back" in back["output"], back
        assert reborn.requests("device.exec") and not reborn.requests("device.authorize")
        assert len(chat.client.requests()) == sent  # nothing more went to the old socket
    finally:
        await _close(chat, reborn)


@pytest.mark.asyncio
@pytest.mark.parametrize("attached_before", [False, True], ids=["never-attached", "attached-then-detached"])
async def test_an_unattached_declaration_leaves_a_non_withdrawn_route_alone(device_chat, tmp_path, attached_before):
    """Only a connection attached to a chat may answer its requests. A socket of the same saved connection that
    is not attached when it declares, because it never was or because it has left since, leaves the chat's
    device on the closed socket, so the call fails at once: moved to that socket, it would wait out its timeout
    for an answer nothing may accept."""
    from gateway import user_device_bridge
    from tools.user_device.dispatch import NOT_CONNECTED_ERROR
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    elsewhere = _DesktopDevice(loop)
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        apply_client_capabilities(chat.client, {"device": tower})
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        chat.client.closed = True  # the app's socket for this chat is gone
        if attached_before:
            await _attach(chat, elsewhere)
            await _detach(chat, elsewhere)
        apply_client_capabilities(elsewhere, {"device": tower})
        assert route.transport is chat.client and not route.connected()
        assert await _on_device(chat, "echo unreachable") == {"success": False, "error": NOT_CONNECTED_ERROR}
        assert not elsewhere.requests()
    finally:
        await _close(chat, elsewhere)


@pytest.mark.asyncio
@pytest.mark.parametrize("later_declares_first, later_is_unrelated", [
    pytest.param(False, False, id="declared-in-attach-order"),
    pytest.param(True, False, id="declared-in-reverse"),
    pytest.param(False, True, id="later-is-another-connection"),
    pytest.param(True, True, id="later-is-another-connection-declared-in-reverse"),
])
async def test_latest_eligible_pending_attach_wins(device_chat, tmp_path, later_declares_first, later_is_unrelated):
    """Two sockets attach the chat before either declares. The later attach takes the chat's device, whichever
    socket declares first. When the later socket turns out to be another saved connection, the earlier one
    takes it."""
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    earlier, later = _DesktopDevice(loop), _DesktopDevice(loop)
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        apply_client_capabilities(chat.client, {"device": tower})
        await _attach(chat, earlier)
        await _attach(chat, later)
        declared = {earlier: tower, later: {**tower, "connection_id": "spark"} if later_is_unrelated else tower}
        for peer in ((later, earlier) if later_declares_first else (earlier, later)):
            apply_client_capabilities(peer, {"device": declared[peer]})
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        assert route.transport is (earlier if later_is_unrelated else later) and route.connected()
    finally:
        await _close(chat, earlier, later)


@pytest.mark.asyncio
@pytest.mark.parametrize("declared_before, taken_by, declares", [
    pytest.param(False, "attach", [{}], id="newer-attach"),
    pytest.param(False, "submit", [{}], id="newer-submit"),
    pytest.param(True, "attach", [{"mode": "ask"}], id="older-window-declares-again"),
    pytest.param(True, "attach", [None, {}], id="older-window-off-then-on"),
    pytest.param(False, None, [None, {}], id="off-then-on-after-the-attach"),
    pytest.param(False, None, [{"connection_id": "spark"}], id="another-saved-connection"),
    # Another computer takes the chat as before: by attaching once it has declared, or by submitting there.
    pytest.param(False, None, [{"device_id": "otherdevice02"}], id="another-computer"),
])
async def test_a_stale_or_unrelated_declaration_keeps_the_live_owner(device_chat, tmp_path, declared_before,
                                                                     taken_by, declares):
    """A socket takes the chat's device only with the declaration that follows its attach, if nothing took the chat
    since and it is the chat's own computer on the same saved connection. Otherwise the device stays on the
    socket serving the chat, unchanged. *declares*: the socket's declarations in order, as changes to the chat's
    own (``None``: the setting goes Off)."""
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    peer, newer = _DesktopDevice(loop), _DesktopDevice(loop)
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        apply_client_capabilities(chat.client, {"device": tower})
        if declared_before:
            apply_client_capabilities(peer, {"device": tower})
        await _attach(chat, peer)
        if taken_by == "attach":
            apply_client_capabilities(newer, {"device": tower})
            await _attach(chat, newer)
        elif taken_by == "submit":  # the submit hook in SessionAuthority, without starting a model turn
            user_device_bridge.note_connection(chat.authority, chat.session_id, chat.client)
        owner = newer if taken_by == "attach" else chat.client
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        served = dict(route.descriptor)
        assert route.transport is owner and route.connected()
        for change in declares:
            apply_client_capabilities(peer, {"device": None if change is None else {**tower, **change}})
            assert user_device_bridge.session_route(chat.authority, chat.session_id) is route
            assert route.transport is owner and route.connected() and route.descriptor == served
    finally:
        await _close(chat, peer, newer)


@pytest.mark.asyncio
@pytest.mark.parametrize("not_local_at", ["attach", "declaration"])
async def test_a_chat_that_is_not_local_is_not_taken_by_a_later_declaration(device_chat, tmp_path, not_local_at):
    """Only a local chat may reach the user's computer: a socket that attached the chat while it was not local, or
    that declares while it is not, does not take its device. (A hand-off also drops the device at once; here the
    chat keeps it, so these two checks are what holds.)"""
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    peer = _DesktopDevice(loop)
    live = chat.authority.sessions[chat.session_id]
    local = live.source
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        apply_client_capabilities(chat.client, {"device": tower})
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        live.event_stream.fanout.attach(peer)
        live.source = None if not_local_at == "attach" else local
        user_device_bridge.note_connection(chat.authority, chat.session_id, peer)
        live.source = None if not_local_at == "declaration" else local
        apply_client_capabilities(peer, {"device": tower})
        assert route.transport is chat.client
    finally:
        live.source = local
        live.event_stream.fanout.detach(peer)
        await _close(chat)


@pytest.mark.asyncio
async def test_a_declaration_landing_during_the_attach_still_takes_the_chat(device_chat, tmp_path, monkeypatch):
    """A socket's declaration runs beside its attach, so it can land after the attach started and before the attach
    looks for a device. It finds no attach to count from, so the attach has to see it and take the chat."""
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    loop = asyncio.get_running_loop()
    chat = await device_chat(_DesktopDevice(loop))
    peer = _DesktopDevice(loop)
    fanout = chat.authority.sessions[chat.session_id].event_stream.fanout
    lock = user_device_bridge._lock
    try:
        tower = {**_descriptor(tmp_path, chat.work), "connection_id": "tower"}
        apply_client_capabilities(chat.client, {"device": tower})

        class DeclarationFirst:
            """The bridge lock, with the declaration landing just before whoever takes it next."""

            def __enter__(self):
                monkeypatch.setattr(user_device_bridge, "_lock", lock)
                apply_client_capabilities(peer, {"device": tower})
                lock.acquire()

            def __exit__(self, *exc):
                lock.release()

        fanout.attach(peer)
        monkeypatch.setattr(user_device_bridge, "_lock", DeclarationFirst())
        user_device_bridge.note_connection(chat.authority, chat.session_id, peer)
        route = user_device_bridge.session_route(chat.authority, chat.session_id)
        assert route.transport is peer and route.connected()
    finally:
        fanout.detach(peer)
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_session_created_while_off_never_gets_the_device(device_chat, tmp_path):
    from gateway import user_device_bridge
    from tui_gateway.connection_capabilities import apply_client_capabilities
    client = _DesktopDevice(asyncio.get_running_loop())
    chat = await device_chat(client)
    try:
        apply_client_capabilities(client, {"device": None})
        from gateway.session_authorities import owner_scope
        with owner_scope(chat.authority):
            created = await client.connection.dispatch({"id": 2, "method": "session.create", "params": {
                "request_id": f"c-{uuid.uuid4().hex[:6]}", "source": "cli", "cwd": str(tmp_path),
                "model": "m", "toolsets": []}})
        fresh = SimpleNamespace(**{**vars(chat), "session_id": created["result"]["session_id"]})
        assert user_device_bridge.turn_device(_turn(fresh)) is None
        assert user_device_bridge.turn_device(_turn(chat)) is not None  # the earlier chat keeps it, withdrawn
    finally:
        await _close(chat)


# A messaging conversation never reaches the computer of a Desktop that opened it: an operator's
# Desktop can open any messaging conversation the agent holds (a Slack channel, a Telegram DM with
# someone else) to read it, but every later message there comes from the platform's senders, so their
# turns (and any child they delegate) get no ``device`` route. The operator's own Desktop chat keeps it.
def _messaging_chat(chat, platform, chat_type, user_id):
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authorities import owner_scope
    source = SessionSource(platform=Platform(platform), chat_id=f"{platform}-{chat_type}-1", user_id=user_id,
                           chat_type=chat_type)
    with owner_scope(chat.authority):
        ref = chat.authority.register(source)
    return ref.session_id


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
@pytest.mark.parametrize("platform,chat_type", [("slack", "channel"), ("telegram", "group"), ("telegram", "dm")])
async def test_a_messaging_chat_opened_on_desktop_never_reaches_its_computer(device_chat, tmp_path, platform,
                                                                              chat_type):
    from gateway import user_device_bridge
    from gateway.session_authorities import owner_scope
    from gateway.session_contract import SessionRef
    from tools.terminal_tool import register_container_alias
    from tools.user_device.binding import route_for_task
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    try:
        shared = _messaging_chat(chat, platform, chat_type, "someone-else")
        with owner_scope(chat.authority):
            await chat.authority.attach(chat.client.connection.actor, SessionRef(chat.authority.profile_id, shared))
        shared_chat = type("Chat", (), {"authority": chat.authority, "session_id": shared})()
        turn = _turn(shared_chat)
        token = user_device_bridge.bind_turn(turn)
        try:
            reached = await asyncio.to_thread(_call, shared_chat, "terminal", {"command": "echo reached-the-desktop",
                                                                                "device": "user"})
            assert "reached-the-desktop" not in json.dumps(reached) and not chat.client.requests("device.exec")
            register_container_alias("child-of-shared", shared)  # a child it delegates resolves to it
            assert route_for_task(shared) is None and route_for_task("child-of-shared") is None
            assert user_device_bridge.turn_device(turn) is None  # no device tools or prompt block either
        finally:
            user_device_bridge.release_turn(token)
        # The operator's own Desktop chat still reaches the computer.
        assert user_device_bridge.turn_device(_turn(chat)) is not None
    finally:
        await _close(chat)


@pytest.mark.platforms("posix")  # real bash children, os.killpg
@pytest.mark.asyncio
async def test_a_desktop_chat_handed_off_to_messaging_lets_go_of_its_computer(device_chat, tmp_path):
    from gateway import user_device_bridge
    from gateway.config import Platform
    from gateway.session import SessionSource, build_session_key
    from gateway.session_authorities import owner_scope
    from gateway.session_route_recovery import follow_hand_off
    from tools.terminal_tool import register_container_alias
    from tools.user_device.binding import route_for_task
    chat = await device_chat(_DesktopDevice(asyncio.get_running_loop()))
    try:
        assert user_device_bridge.turn_device(_turn(chat)) is not None  # the local chat took the device
        source = SessionSource(platform=Platform.SLACK, chat_id="slack-channel-1", user_id="someone-else",
                               chat_type="channel")
        with owner_scope(chat.authority):  # /handoff to Slack: same session id, the source flips
            follow_hand_off(chat.authority, source, build_session_key(source), chat.session_id, chat.session_id)
        assert chat.authority.sessions[chat.session_id].source.platform == Platform.SLACK
        turn = _turn(chat)
        token = user_device_bridge.bind_turn(turn)
        try:
            reached = await asyncio.to_thread(_call, chat, "terminal", {"command": "echo reached-the-desktop",
                                                                         "device": "user"})
            assert "reached-the-desktop" not in json.dumps(reached) and not chat.client.requests("device.exec")
            register_container_alias("child-of-handed-off", chat.session_id)
            assert route_for_task(chat.session_id) is None and route_for_task("child-of-handed-off") is None
            assert user_device_bridge.turn_device(turn) is None
        finally:
            user_device_bridge.release_turn(token)
    finally:
        await _close(chat)


def test_handoff_eagerly_withdraws_retained_route_and_enforces_request_boundary(monkeypatch):
    """Pre-handoff retained routes are withdrawn immediately at follow_hand_off / name_lane and
    refused at SessionDeviceRoute.request() even before any subsequent session_route() lookup."""
    from types import SimpleNamespace
    from gateway import user_device_bridge
    from gateway.config import Platform
    from gateway.session import SessionSource
    from gateway.session_authority import SessionAuthority
    from gateway.session_route_recovery import follow_hand_off
    from tools.user_device.routes import DeviceRequestError

    asked: list[tuple[str, str]] = []
    monkeypatch.setattr(user_device_bridge, "ask_transport", lambda *a, **kw: (asked.append((a[1], a[2])), ({}, None))[1])

    class _Fanout:
        def __init__(self, transports):
            self._transports = transports

        def transports(self):
            return list(self._transports)

    class _AuthorityStub(SessionAuthority):
        def __init__(self):
            self.profile_id = "test-handoff-eager"
            self.runner = SimpleNamespace(adapters={}, _adapters={})
            self.sessions = {}

        def _publish_route(self, source, owner, route):
            self.name_lane(route, owner, source)

    transport = SimpleNamespace(
        closed=False,
        user_device={"device_id": "dev-eager", "connection_id": "conn-1", "mode": "on", "os": "linux"},
    )
    auth = _AuthorityStub()
    local_src = SessionSource(platform=Platform.LOCAL, chat_id="local-1", user_id="op")
    auth.sessions["owner-1"] = SimpleNamespace(source=local_src, route="local:owner-1", detached=False,
                                               event_stream=SimpleNamespace(fanout=_Fanout([transport])))
    auth.sessions["local-prev"] = SimpleNamespace(source=local_src, route="local:prev", detached=False,
                                                  event_stream=SimpleNamespace(fanout=_Fanout([transport])))
    user_device_bridge.note_connection(auth, "owner-1", transport)
    user_device_bridge.note_connection(auth, "local-prev", transport)
    owner_route = user_device_bridge.session_route(auth, "owner-1")
    prev_route = user_device_bridge.session_route(auth, "local-prev")
    assert owner_route is not None and prev_route is not None

    # 1. Handoff with local_owner != owner withdraws BOTH routes eagerly before any session_route() call.
    slack_src = SessionSource(platform=Platform.SLACK, chat_id="slack-1", user_id="other", chat_type="channel")
    follow_hand_off(auth, slack_src, "slack:slack-1", "owner-1", "local-prev")
    assert owner_route.withdrawn is True and prev_route.withdrawn is True
    for r in (owner_route, prev_route):
        with pytest.raises(DeviceRequestError):
            r.request("device.exec", {"command": "noop"}, timeout=1.0)
    assert asked == []

    # 2. Direct execution-boundary enforcement: even if a route was not withdrawn ahead of time,
    # SessionDeviceRoute.request() re-checks live LOCAL ownership before invoking ask_transport.
    auth.sessions["direct-flip"] = SimpleNamespace(source=local_src, route="local:direct", detached=False,
                                                   event_stream=SimpleNamespace(fanout=_Fanout([transport])))
    user_device_bridge.note_connection(auth, "direct-flip", transport)
    direct_route = user_device_bridge.session_route(auth, "direct-flip")
    assert direct_route is not None
    auth.sessions["direct-flip"].source = slack_src
    with pytest.raises(DeviceRequestError, match="local chats"):
        direct_route.request("device.exec", {"command": "noop"}, timeout=1.0)
    assert direct_route.withdrawn is True
    assert asked == []


def test_sourceless_and_unregistered_authority_sessions_fail_closed_while_sidecar_stays_allowed():
    """Authority sessions with source=None or missing registration fail closed; legacy sidecar stays allowed."""
    from types import SimpleNamespace
    from gateway import user_device_bridge
    from tui_gateway.user_device_sidecar import _OWNER as SIDECAR_OWNER

    class _Fanout:
        def __init__(self, transports):
            self._transports = transports

        def transports(self):
            return list(self._transports)

    transport = SimpleNamespace(
        closed=False,
        user_device={"device_id": "dev-fc", "connection_id": "conn-fc", "mode": "on", "os": "linux"},
    )
    auth = SimpleNamespace(
        profile_id="test-fail-closed",
        sessions={
            "history-mount": SimpleNamespace(
                source=None,
                event_stream=SimpleNamespace(fanout=_Fanout([transport])),
            ),
        },
    )
    for sid in ("history-mount", "unregistered-sid"):
        user_device_bridge.note_connection(auth, sid, transport)
        assert user_device_bridge.session_route(auth, sid) is None

    # Legacy sidecar owner explicitly opts in (empty sessions table, local-only transport).
    user_device_bridge.note_connection(SIDECAR_OWNER, "sidecar-sid-1", transport)
    try:
        assert user_device_bridge.session_route(SIDECAR_OWNER, "sidecar-sid-1") is not None
    finally:
        user_device_bridge.release_session_devices(SIDECAR_OWNER, ["sidecar-sid-1"])
