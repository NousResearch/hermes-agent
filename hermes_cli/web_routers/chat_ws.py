"""Chat-tab WebSocket routes: /api/console, /api/pty, the /api/ws gateway
sidecar and /api/pub + /api/events broadcast.

Helpers/state that tests monkeypatch on ``web_server`` stay there and are
reached through the late-binding seam (cycle-safe).
"""

import asyncio
import contextlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, FastAPI, HTTPException, WebSocket, WebSocketDisconnect

from agent.interrupt_scope import InterruptScope, bind_interrupt_scope
from hermes_cli.active_sessions import ActiveSessionRegistryError, active_session_registry_snapshot
from hermes_cli.backend_retirement import retirement
from hermes_cli.pty_session import RegistryFull, terminal_admission
from hermes_cli.web_deps import LateState, late
from hermes_cli.web_server_chat import (
    _build_sidecar_url, _close_stalled_pty_input, _get_console_executor, _legacy_pump, _pty_fail, _ws_auth_ok,
    _ws_close_reason, _ws_gate, _ws_request_is_allowed,
)
from hermes_cli.web_session_sockets import GATEWAY_SOCKET

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_active_session_file_for_channel = late("_active_session_file_for_channel", "hermes_cli.web_server_chat")
_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")
_resolve_chat_argv_async = late("_resolve_chat_argv_async", "hermes_cli.web_server_chat")
_resolve_profile_dir = late("_resolve_profile_dir", "hermes_cli.web_server_profiles")
_DASHBOARD_EMBEDDED_CHAT_ENABLED = LateState("_DASHBOARD_EMBEDDED_CHAT_ENABLED")


def _get_event_state(app: FastAPI):
    """(event_channels, event_lock) from app.state, lazily initialised when the
    lifespan hasn't run (TestClient without a ``with`` block). The lifespan path
    is preferred because it creates the Lock on the correct event loop."""
    try:
        return app.state.event_channels, app.state.event_lock
    except AttributeError:
        app.state.event_channels = {}
        app.state.event_lock = asyncio.Lock()
        return app.state.event_channels, app.state.event_lock


_VALID_CHANNEL_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

def _unlink_active_session_file(path: Optional[Path]) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def _discard_active_session_file(app: FastAPI, channel: Optional[str], path: Optional[Path]) -> None:
    _unlink_active_session_file(path)
    if not channel or path is None:
        return
    try:
        from hermes_cli.web_server import _get_pty_active_session_files
        files = _get_pty_active_session_files(app)
        if files.get(channel) == path:
            files.pop(channel, None)
    except Exception:  # health: allow BLE001 S110 -- marker cleanup must never mask the PTY teardown path it runs inside
        pass


async def _broadcast_event(app: Any, channel: str, payload: str) -> None:
    """Fan out one publisher frame to every subscriber on `channel`."""
    event_channels, event_lock = _get_event_state(app)
    async with event_lock:
        subs = list(event_channels.get(channel, ()))
    for sub in subs:
        try:
            await sub.send_text(payload)
        except Exception:
            # Subscriber went away mid-send; /api/events' finally removes it.
            _log.warning("broadcast send failed for subscriber on %s", channel, exc_info=True)


def _channel_or_close_code(ws: WebSocket) -> Optional[str]:
    """Channel id from the query string, or None if invalid."""
    channel = ws.query_params.get("channel", "")
    return channel if _VALID_CHANNEL_RE.match(channel) else None


def _read_active_session_file(path: Path) -> Optional[str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return None
    return str(data.get("session_id") or "").strip() or None


async def _close_unless_sidecar_allowed(ws: WebSocket, *, allow_internal: bool = False,
                                        socket: Optional[str] = None) -> bool:
    """Pre-accept gates for the /api/ws, /api/pub and /api/events sidecars:
    4403 when chat is disabled or the request isn't allowed, 4401 on bad auth."""
    if not _DASHBOARD_EMBEDDED_CHAT_ENABLED:
        await ws.close(code=4403)
        return False
    if not _ws_auth_ok(ws, allow_internal=allow_internal, socket=socket):
        await ws.close(code=4401)
        return False
    if not _ws_request_is_allowed(ws):
        await ws.close(code=4403)
        return False
    return True


# --- /api/console: the curated console engine, in-process, exchanging JSON
# frames with the dashboard xterm overlay. Never spawns a PTY, shell or CLI.

_CONSOLE_PROMPT = "hermes> "
_CONSOLE_COMMAND_TIMEOUT_SECONDS = 60.0
# Cancel/timeout interrupt the worker cooperatively; this bounds how long the prompt waits for it to exit.
_CONSOLE_UNWIND_TIMEOUT_SECONDS = 10.0
_CONSOLE_OUTPUT_LIMIT = 50000


def _execute_console_line(
    engine: Any, line: str, *, confirmed: bool, profile: Optional[str], scope: Optional[InterruptScope] = None,
) -> Any:
    # _profile_scope holds a process-wide lock; keep it inside the worker
    # thread and never hold it across awaits.
    with _profile_scope(profile), bind_interrupt_scope(scope):
        return engine.execute(line, confirmed=confirmed)


async def _unwind_console_worker(worker: Any, scope: InterruptScope, reason: str) -> None:
    """Stop the command's worker after cancel/timeout: asyncio can only drop the waiter, so interrupt
    any agent the command forked (closing its provider request) and wait for the thread to exit.
    A user cancel is attributed to the user; only the timeout is a host-issued stop (#112647)."""
    if reason == "cancelled":
        scope.cancel(f"Console command {reason}", tool_reason=None)
    else:
        scope.cancel(f"Console command {reason}")
    if worker.cancel():  # still queued: never ran
        return
    exited = asyncio.wrap_future(worker)
    done, _ = await asyncio.wait({exited}, timeout=_CONSOLE_UNWIND_TIMEOUT_SECONDS)
    if not done:
        exited.cancel()
        _log.warning("console worker still running %ss after %s", _CONSOLE_UNWIND_TIMEOUT_SECONDS, reason)


async def _wait_for_console_worker(worker: Any) -> Any:
    return await asyncio.wait_for(
        asyncio.wrap_future(worker), timeout=_CONSOLE_COMMAND_TIMEOUT_SECONDS,
    )


class _ConsoleSender:
    """Serialises frames onto one console socket and owns the prompt suffix."""

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.lock = asyncio.Lock()

    async def send(self, payload: dict[str, Any]) -> None:
        async with self.lock:
            await self.ws.send_json(payload)

    async def prompt(self, **payload: Any) -> None:
        await self.send({**payload, "prompt": _CONSOLE_PROMPT})

    async def error(self, message: str, *, id: Optional[int] = None, command: Optional[str] = None,
                    prompt: Optional[str] = None) -> None:
        # Key order matches the historical frames: type, id, message, command, prompt.
        frame: dict[str, Any] = {"type": "error"}
        if id is not None:
            frame["id"] = id
        frame["message"] = message
        if command is not None:
            frame["command"] = command
        if prompt is not None:
            frame["prompt"] = prompt
        await self.send(frame)

    async def complete(self, status: str, command: str, command_id: int, *, prompt: str = _CONSOLE_PROMPT) -> None:
        await self.send({"type": "complete", "id": command_id, "status": status, "command": command, "prompt": prompt})

    async def error_then_complete(self, message: str, command: str, command_id: int, status: str) -> None:
        await self.error(message, id=command_id, command=command)
        await self.complete(status, command, command_id)

    async def send_result(self, result: Any, *, command_id: int) -> None:
        command = result.command or ""
        status = result.status
        if status == "ok":
            if result.output:
                await self.send({
                    "type": "output", "id": command_id, "stream": "stdout",
                    "data": result.output, "command": command,
                })
            await self.complete("ok", command, command_id)
        elif status == "error":
            await self.error_then_complete(result.output or "Command failed.", command, command_id, "error")
        elif status == "confirm_required":
            await self.prompt(
                type="confirm_required", id=command_id, command=command,
                message=result.confirmation_message or f"Run `{command}`?",
            )
            await self.complete("confirm_required", command, command_id)
        elif status == "clear":
            await self.send({"type": "clear", "id": command_id})
            await self.complete("clear", command, command_id)
        elif status == "exit":
            await self.complete("exit", command, command_id, prompt="")
        else:
            await self.error(f"Unknown console result status: {status}", id=command_id, command=command)


def _console_json_payload(msg: Any) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    raw: str | bytes | None = msg.get("text")
    if raw is None:
        raw = msg.get("bytes")
    if raw is None:
        return None, None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None, "Console frames must be UTF-8 JSON."
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return None, "Console frames must be JSON objects."
    if not isinstance(payload, dict):
        return None, "Console frames must be JSON objects."
    return payload, None


@router.websocket("/api/console")
async def console_ws(ws: WebSocket) -> None:
    gate = await _ws_gate(ws, "console")
    if gate is None:
        return
    peer, mode, cred = gate
    await ws.accept()

    profile = (ws.query_params.get("profile") or "").strip() or None
    out = _ConsoleSender(ws)

    try:
        from hermes_cli.console_engine import HermesConsoleEngine

        engine = HermesConsoleEngine(output_limit=_CONSOLE_OUTPUT_LIMIT)
        if profile and profile.lower() != "current":
            _resolve_profile_dir(profile)
    except HTTPException as exc:
        await out.error(str(exc.detail), prompt="")
        await ws.close(code=4400, reason=_ws_close_reason(str(exc.detail)))
        return
    except Exception as exc:
        _log.exception("console failed to initialize")
        await out.error(f"Console unavailable: {exc}", prompt="")
        await ws.close(code=1011)
        return

    _log.info("console accepted peer=%s mode=%s cred=%s profile=%s", peer, mode, cred, profile or "current")
    await out.prompt(type="ready", profile=profile or "current")

    active_task: asyncio.Task | None = None
    pending_confirmation: Optional[str] = None
    command_generation = 0

    async def run_command(line: str, *, confirmed: bool, command_id: int) -> None:
        nonlocal active_task
        # A command is work a retiring backend must wait for (or refuse), like an agent turn.
        if retirement.acquire():
            return await run_admitted_command(line, confirmed=confirmed, command_id=command_id)
        if command_id == command_generation:
            active_task = None
        await out.error_then_complete("Hermes is restarting; run the command again in a moment.", line, command_id,
                                      "error")

    async def run_admitted_command(line: str, *, confirmed: bool, command_id: int) -> None:
        nonlocal active_task, pending_confirmation, command_generation
        scope = InterruptScope()
        try:
            worker = _get_console_executor().submit(
                _execute_console_line, engine, line, confirmed=confirmed, profile=profile, scope=scope,
            )
        except BaseException:
            retirement.release()
            raise
        # The worker thread, not this waiter, owns the admission: a timed-out or cancelled command
        # whose thread is still running keeps a retiring backend waiting until the thread ends.
        worker.add_done_callback(lambda _worker: retirement.release())
        try:
            result = await _wait_for_console_worker(worker)
        except asyncio.CancelledError:
            await _unwind_console_worker(worker, scope, "cancelled")
            raise
        except TimeoutError:
            await _unwind_console_worker(worker, scope, "timed out")
            if command_id == command_generation:
                pending_confirmation = None
                await out.error_then_complete(
                    "Command timed out. Hermes Console returned to the prompt.", line, command_id, "timeout",
                )
        except Exception as exc:  # health: allow BLE001 -- any command failure ends at its prompt; traceback logged
            if command_id == command_generation:
                pending_confirmation = None
                _log.exception("console command failed")
                await out.error_then_complete(str(exc) or exc.__class__.__name__, line, command_id, "error")
        else:
            if command_id != command_generation:
                return
            pending_confirmation = result.command if result.status == "confirm_required" else None
            await out.send_result(result, command_id=command_id)
            if result.status == "exit":
                await ws.close(code=1000)
        finally:
            if command_id == command_generation:
                active_task = None

    def start_command(line: str, *, confirmed: bool = False) -> None:
        nonlocal active_task, command_generation
        command_generation += 1
        active_task = asyncio.create_task(run_command(line, confirmed=confirmed, command_id=command_generation))

    try:
        while True:
            try:
                msg = await ws.receive()
            except RuntimeError:
                break
            if msg.get("type") == "websocket.disconnect":
                break

            payload, error = _console_json_payload(msg)
            if error:
                await out.prompt(type="error", message=error)
                continue
            if payload is None:
                continue

            frame_type = str(payload.get("type") or "").strip().lower()
            if frame_type == "ping":
                await out.prompt(type="pong")
                continue

            if frame_type == "cancel":
                if active_task and not active_task.done():
                    command_generation += 1
                    task, active_task = active_task, None
                    task.cancel()
                    # Report cancelled only once the worker (and any provider request it owns) is gone.
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                    pending_confirmation = None
                    await out.prompt(type="complete", status="cancelled")
                elif pending_confirmation:
                    pending_confirmation = None
                    await out.prompt(type="complete", status="cancelled")
                else:
                    await out.prompt(type="complete", status="idle")
                continue

            if active_task and not active_task.done():
                await out.prompt(type="error", message="A console command is already running.")
                continue

            if frame_type == "confirm":
                command = str(payload.get("command") or pending_confirmation or "").strip()
                if not pending_confirmation:
                    await out.prompt(type="error", message="No command is waiting for confirmation.")
                    continue
                if command != pending_confirmation:
                    await out.prompt(type="error", message="Confirmation does not match the pending command.")
                    continue
                pending_confirmation = None
                start_command(command, confirmed=True)
                continue

            if frame_type in {"input", "command"}:
                line = str(payload.get("line") or payload.get("command") or "").strip()
                if not line:
                    await out.prompt(type="complete", status="ok")
                    continue
                if pending_confirmation:
                    await out.prompt(
                        type="error",
                        message="Confirm or cancel the pending command before running another one.",
                    )
                    continue
                start_command(line)
                continue

            await out.prompt(type="error", message=f"Unsupported console frame: {frame_type or '?'}")
    except WebSocketDisconnect:
        pass
    finally:
        if active_task and not active_task.done():
            active_task.cancel()
            try:
                await active_task
            except (asyncio.CancelledError, Exception):
                pass


def _lease_holder_pid(session_id: Optional[str], *, registry_home: Optional[str] = None) -> Optional[int]:
    """The live process holding ``session_id``'s single-writer lease, if any.

    A keep-alive PTY whose chat was never resumed from carries no resume target
    in its registry key, so the lease holder is what identifies the terminal
    that has to give the session back. Leases live under the HOME the chat runs
    in — a profile-scoped chat's child claims its lease in the profile's home,
    not the dashboard's launch home — so ``registry_home`` is the child's. A
    registry that cannot be read is not a reason to refuse the attach: the
    caller simply finds no holder.
    """
    if not session_id:
        return None
    try:
        for entry in active_session_registry_snapshot(registry_home=registry_home):
            if entry.get("session_id") == session_id and isinstance(entry.get("pid"), int):
                return entry["pid"]
    except (ActiveSessionRegistryError, OSError, ValueError):
        return None
    return None


async def _pump_keepalive_input(ws: WebSocket, session: Any) -> None:
    """Writer loop for a keep-alive /api/pty socket: forward client input to the
    session's bridge, consuming resize escapes locally. On child EOF the drain
    task closes the attached socket with 4410, which unparks ws.receive()."""
    from hermes_cli.web_server_chat import _RESIZE_RE
    while True:
        try:
            msg = await ws.receive()
        except RuntimeError:  # receive() after the drain task already closed us
            break
        if msg.get("type") == "websocket.disconnect":
            break
        raw = msg.get("bytes")
        if raw is None:
            text = msg.get("text")
            raw = text.encode("utf-8") if isinstance(text, str) else b""
        if not raw:
            continue
        # Resize escape is consumed locally, never written to the PTY.
        match = _RESIZE_RE.match(raw)
        if match and match.end() == len(raw):
            session.resize(ws, cols=int(match.group(1)), rows=int(match.group(2)))
            continue
        if not await session.write(ws, raw):
            # Only a stalled or exited child marks the session dead; a takeover just cancelled
            # this write, and the new viewer closes this socket as superseded.
            if not session.alive:
                await _close_stalled_pty_input(ws, path="keepalive")
            break


async def _pty_channel_marker_state(
    ws: WebSocket, resume: Optional[str], force_fresh: bool,
) -> tuple[Optional[Path], bool, Optional[str]]:
    """(active_session_file, marker_preexisting, resume) for the /api/pty handler.

    A channel's marker may already belong to a live keep-alive PTY on that
    channel — only a marker this handler allocates is its own to drop on
    failure (#63553)."""
    channel = _channel_or_close_code(ws)
    if not channel:
        return None, False, resume
    from hermes_cli.web_server import _get_pty_active_session_files
    marker_files = _get_pty_active_session_files(ws.app)
    marker_preexisting = channel in marker_files

    active_session_file = _active_session_file_for_channel(ws.app, channel)
    if force_fresh:
        resume = None
        try:
            active_session_file.unlink(missing_ok=True)
        except OSError:
            pass
        marker_preexisting = False
    elif not resume:
        resume = _read_active_session_file(active_session_file)
    return active_session_file, marker_preexisting, resume


@router.websocket("/api/pty")
async def pty_ws(ws: WebSocket) -> None:
    from hermes_cli.web_server_chat import PTY_REGISTRY, PtyBridge, PtyUnavailableError, _PTY_BRIDGE_AVAILABLE, _RESIZE_RE
    from pm.package import InstallError
    gate = await _ws_gate(ws, "pty")
    if gate is None:
        return
    peer, mode, cred = gate
    await ws.accept()
    _log.info("pty accepted peer=%s mode=%s cred=%s", peer, mode, cred)

    # Native Windows can't import the POSIX PTY bridge: say so and close cleanly.
    if not _PTY_BRIDGE_AVAILABLE:
        await ws.send_text(
            "\r\n\x1b[31mChat unavailable: the embedded terminal requires a "
            "POSIX PTY, which native Windows Python doesn't provide.\x1b[0m\r\n"
            "\x1b[33mInstall Hermes inside WSL2 to use the dashboard's /chat "
            "tab — the rest of the dashboard works here.\x1b[0m\r\n"
        )
        await ws.close(code=1011)
        return

    raw_resume = ws.query_params.get("resume") or None
    resume = raw_resume
    profile = ws.query_params.get("profile") or None
    channel = _channel_or_close_code(ws)
    sidecar_url = _build_sidecar_url(channel) if channel else None
    force_fresh = (ws.query_params.get("fresh") or "").strip().lower() in {"1", "true", "yes", "on"}
    active_session_file, marker_preexisting, resume = await _pty_channel_marker_state(ws, resume, force_fresh)

    if channel and not force_fresh and resume and resume != raw_resume:
        # The client only pins the viewport to the bottom when it asked
        # for `?resume=`; announce the implicit active-session replay so
        # it gets the same follow-scroll treatment.
        # See #93518.
        await ws.send_json({"type": "resume", "id": resume})

    resolve_kwargs = {"resume": resume, "sidecar_url": sidecar_url, "profile": profile}
    if active_session_file is not None:
        resolve_kwargs["active_session_file"] = str(active_session_file)
    # A picked workspace only applies to a FRESH chat; a resumed session keeps its own cwd.
    if not resume:
        from hermes_cli.web_routers.chat_workspaces import resolve_chat_cwd
        try:
            workspace_cwd = resolve_chat_cwd(ws.query_params.get("cwd"))
        except HTTPException as exc:  # dead/relative path: fail closed, never the launch dir
            await _pty_fail(ws, exc)
            return
        if workspace_cwd:
            resolve_kwargs["workspace_cwd"] = workspace_cwd

    try:
        argv, cwd, env = await _resolve_chat_argv_async(**resolve_kwargs)
    except HTTPException as exc:  # unknown/invalid profile
        if not marker_preexisting:
            _discard_active_session_file(ws.app, channel, active_session_file)
        await _pty_fail(ws, exc)
        return
    except SystemExit as exc:  # _make_tui_argv sys.exit(1)s when node/npm is missing
        if not marker_preexisting:
            _discard_active_session_file(ws.app, channel, active_session_file)
        await _pty_fail(ws, exc)
        return
    except InstallError as exc:  # PM could not provide node; its remedy names the fix
        await _pty_fail(ws, exc)
        return

    raw_attach_token = ws.query_params.get("attach") or None
    attach_token = raw_attach_token
    registry_resume = raw_resume
    if raw_resume and env:
        registry_resume = env.get("HERMES_TUI_RESUME") or raw_resume
    if attach_token is not None and (registry_resume or profile):
        # Key explicit resumes on their canonical target, never the active-session fallback.
        attach_token = f"{attach_token}\0{profile or ''}\0{registry_resume or ''}"

    def _spawn():
        return PtyBridge.spawn(argv, cwd=cwd, env=env)

    if attach_token is None:
        # Legacy path: 1:1 socket<->PTY, killed on disconnect.
        try:
            with terminal_admission():  # this socket is already counted; only the spawn needs fencing
                bridge = _spawn()
        except (PtyUnavailableError, RegistryFull) as exc:
            await _pty_fail(ws, exc)
            return
        except (FileNotFoundError, OSError) as exc:
            if not marker_preexisting:
                _discard_active_session_file(ws.app, channel, active_session_file)
            await _pty_fail(ws, exc)
            return
        try:
            await _legacy_pump(ws, bridge)
        finally:
            # The 1:1 PTY died with this socket; nothing survives to keep the
            # breadcrumb, so drop the marker instead of leaking the entry (#63553).
            # A preexisting marker belongs to a live keep-alive PTY on this channel
            # — only the marker this handler allocated is ours to drop. In a
            # ``finally``: the server may cancel the handler while the pump is still
            # awaiting the blocking ``bridge.close`` after the disconnect, and that
            # cancellation must not skip the cleanup.
            if not marker_preexisting:
                _discard_active_session_file(ws.app, channel, active_session_file)
        return

    # Keep-alive path: the PTY outlives this socket; reattach by token.
    try:
        await PTY_REGISTRY.close_other_sessions(raw_attach_token, keep_key=attach_token)
        holder_pid = _lease_holder_pid(registry_resume, registry_home=(env or {}).get("HERMES_HOME"))
        await PTY_REGISTRY.close_orphaned_sessions(registry_resume, keep_key=attach_token, holder_pid=holder_pid)
        session, _created = await PTY_REGISTRY.attach_or_spawn(
            attach_token,
            spawn=_spawn,
            active_session_file=active_session_file,
        )
    except (PtyUnavailableError, FileNotFoundError, OSError, RegistryFull) as exc:
        if not marker_preexisting:
            _discard_active_session_file(ws.app, channel, active_session_file)
        await _pty_fail(ws, exc)
        return

    if _created:
        # This PTY now owns this marker for its entire keep-alive lifetime.
        if channel and active_session_file is not None:
            session.active_session_cleanup = (
                lambda app=ws.app, ch=channel, path=active_session_file:
                _discard_active_session_file(app, ch, path)
            )
    elif not marker_preexisting:
        # A different channel attached to an already-existing PTY. The marker
        # just allocated for this channel is not owned by that PTY.
        _discard_active_session_file(ws.app, channel, active_session_file)

    # A fresh xterm can't rebuild the TUI from an arbitrary tail of alternate-
    # screen differential output; reused PTYs emit a full frame after replay.
    if not await session.attach(ws, force_redraw=not _created):
        # attach() detaches itself when the client dropped mid-replay, and a socket
        # superseded during replay is already closed by its replacement; only a
        # stalled redraw write leaves THIS socket attached and worth closing.
        if session._ws is ws:
            await _close_stalled_pty_input(ws, path="keepalive-redraw")
        PTY_REGISTRY.detach(attach_token, ws)
        return

    # Writer loop only: the session's drain task (one per PTY, inside the
    # registry) forwards output to whichever socket is attached and ring-buffers
    # it while detached. On child EOF it closes the attached socket with 4410,
    # which unparks ws.receive() — same half-open protection as the legacy pump.
    try:
        await _pump_keepalive_input(ws, session)
    except WebSocketDisconnect:
        pass
    finally:
        # Detach only — the PTY keeps running for a reattach; the registry
        # reaper closes it after the TTL (or immediately on process exit).
        PTY_REGISTRY.detach(attach_token, ws)


# --- /api/ws: JSON-RPC sidecar for the Chat tab. Drives the same
# tui_gateway.dispatch surface Ink uses over stdio so the dashboard can render
# structured metadata next to the xterm; both transports bind to the same
# session id, so agent emits fan out to both sinks.


def _authority_for_ticket_home(authority, home: str):
    """The authority serving *home*: *authority* itself for its own home, else the served sibling,
    or None when this process does not serve it."""
    from pathlib import Path

    from gateway.session_authorities import authority_for_home
    if Path(authority.profile_id).resolve() == Path(home).resolve():
        return authority
    return authority_for_home(getattr(authority, 'runner', None), home)


async def _handle_worker_ws(ws: WebSocket, protocols: list[str]) -> None:
    """Admit, authorize, and dispatch or relay a ``hermes-worker.<plugin>.v<N>`` socket."""
    from hermes_cli.plugin_worker_ws import (
        build_worker_upgrade, invoke_worker_authorize, resolve_worker_ws_handler, wrap_worker_ws,
    )
    from hermes_cli.web_server_boundary import (
        _DEVICE_WORKER_WS_TICKET_PROTOCOL_PREFIX,
        _GATEWAY_WS_TICKET_PROTOCOL_PREFIX,
        _PLUGIN_WS_TICKET_PROTOCOL_PREFIX,
        _WORKER_WS_PROTOCOL_PREFIX,
    )
    from hermes_cli.web_session_sockets import absent_origin_is_native
    from hermes_constants import get_hermes_home

    worker_protocols = [p for p in protocols if p.startswith(_WORKER_WS_PROTOCOL_PREFIX)]
    forbidden_prefixes = (
        _GATEWAY_WS_TICKET_PROTOCOL_PREFIX,
        _PLUGIN_WS_TICKET_PROTOCOL_PREFIX,
        _DEVICE_WORKER_WS_TICKET_PROTOCOL_PREFIX,
    )
    if (
        not _ws_request_is_allowed(ws)
        or not absent_origin_is_native(ws)
        or len(worker_protocols) != 1
        or any(p.startswith(forbidden_prefixes) for p in protocols)
        or any(key in ws.query_params for key in ("token", "ticket", "internal"))
        or bool(ws.headers.getlist("x-hermes-gateway-ticket"))
    ):
        await ws.close(code=4403)
        return

    authority = getattr(ws.app.state, "session_authority", None)
    relay = getattr(ws.app.state, "session_relay", None)
    profile_home = (
        str(authority.profile_id)
        if authority is not None
        else str(relay.home if relay is not None else get_hermes_home())
    )
    async with contextlib.AsyncExitStack() as stack:
        if authority is not None:
            from gateway.session_authorities import async_owner_scope
            await stack.enter_async_context(async_owner_scope(authority))
        entry = await resolve_worker_ws_handler(worker_protocols)
        if entry is None:
            await ws.close(code=4401)
            return
        principal = await invoke_worker_authorize(entry, build_worker_upgrade(ws, entry.protocol, profile_home))
        if principal is None:
            await ws.close(code=4401)
            return

        async def run_local() -> None:
            wrapped_ws = wrap_worker_ws(ws.scope, ws.receive, ws.send, entry.protocol)
            release = ws.scope.get("hermes.release_live_ws")
            if callable(release):
                release()
            await entry.handler(wrapped_ws, principal)

        if relay is not None:
            await relay.relay_device_worker(ws, entry.protocol, auth_header=entry.auth_header, local=run_local)
            return
        await run_local()


@router.websocket("/api/ws")
async def gateway_ws(ws: WebSocket) -> None:
    from hermes_cli.web_server_boundary import _WORKER_WS_PROTOCOL_PREFIX, ws_offered_protocols

    protocols = ws_offered_protocols(ws)
    if any(proto.startswith(_WORKER_WS_PROTOCOL_PREFIX) for proto in protocols):
        await _handle_worker_ws(ws, protocols)
        return
    if not await _close_unless_sidecar_allowed(ws, allow_internal=True, socket=GATEWAY_SOCKET):
        return
    relay = getattr(ws.app.state, "session_relay", None)
    if relay is not None:
        # Standalone process with dashboard.sessions=gateway: the gateway runs every turn
        # (``web_server_session_relay``), except on a host where no gateway runs and none may be
        # started from here: there this process stays the owner, as on main. Profile-bound Webapp
        # tickets are routed by the relay to the ticket's profile gateway (refusing cross-profile
        # ``?profile=`` mismatches with 4403, and allowing local fallback only for the launch home).
        await relay.relay(ws, getattr(ws, "_hermes_auth_identity", None), getattr(ws, "_hermes_ws_subprotocol", None),
                          local=lambda: _gateway_ws_in_process(ws))
        return
    await _gateway_ws_in_process(ws)


async def _gateway_ws_in_process(ws: WebSocket) -> None:
    """Main's path: the in-process dispatcher (or this process's composed authority) answers the socket."""
    from hermes_cli.mcp_startup import start_deferred_mcp_discovery_now
    from tui_gateway.ws import handle_ws

    # First chat client of a standalone dashboard: fire the discovery armed at boot (no-op
    # otherwise). Off-loop: the first act is a config read + the ~350 ms `mcp` SDK import.
    await asyncio.to_thread(start_deferred_mcp_discovery_now)

    # The authenticated identity (ticket / internal credential) stamped by
    # _ws_auth_reason becomes the identity authority for session ownership and
    # relay authorship. None on the legacy token path.
    identity = getattr(ws, "_hermes_auth_identity", None)
    authority = getattr(ws.app.state, "session_authority", None)
    if authority is not None and identity is None:
        # The upgrade gate above has already verified the legacy token. Do not
        # infer owner permissions from an identityless connection downstream.
        identity = {'user_id': 'legacy-token-owner', 'provider': 'session-token',
                    'profile_id': authority.profile_id, 'instance_id': authority.instance_id,
                    'capabilities': ['session:create', 'session:read', 'session:submit',
                                     'session:control', 'session:approve', 'session:respond']}
    if identity is not None:
        # The dashboard gate authorizes the whole host (its REST routes take ``?profile=`` for
        # every profile), so its socket may select any served sibling too.
        identity = {**identity, 'profile_scope': 'host'}
    ticket_home = getattr(ws, "_hermes_ticket_profile_home", None)
    served = authority
    if ticket_home and authority is None:
        # Only the gateway mints a profile-bound ticket, and it unbinds its authority while the
        # listener stops: serving the launch profile now would answer the tab for the wrong one.
        await ws.close(code=1013)
        return
    if ticket_home and identity is not None:
        # A Webapp tab's ticket names its profile (``webapp.issue_gateway_ticket``): bind the socket
        # to that home's authority, as a native ticket does (``gateway/run_api.py``), so a request
        # that names no profile is answered for the tab's profile, not the launch profile.
        served = _authority_for_ticket_home(authority, ticket_home)
        if served is None:
            await ws.close(code=4403)
            return
        ws.scope['hermes.session_authority'] = served
        identity = {**identity, 'profile_id': served.profile_id, 'instance_id': served.instance_id}
    # The socket runs in the served profile's scope, as a native ticket's does (``gateway/run_api.py``):
    # legacy handlers (billing, usage, subscription) read that profile's secrets with no scope of
    # their own, and a multiplexed gateway refuses an unscoped read.
    profile_scope = contextlib.nullcontext()
    if served is not None:
        from gateway.session_authorities import owner_scope
        profile_scope = owner_scope(served)
    with profile_scope:
        await handle_ws(
            ws,
            auth_identity=identity,
            operator=True,  # The dashboard upgrade gate above has verified this operator.
            subprotocol=getattr(ws, "_hermes_ws_subprotocol", None),
        )


# --- /api/pub + /api/events: the PTY-side tui_gateway.entry opens /api/pub
# (HERMES_TUI_SIDECAR_URL from /api/pty's env) and writes every dispatcher emit
# through it; the dashboard fans frames out to /api/events subscribers on the
# same channel — the React sidebar's tool-call feed without touching the PTY
# child's stdio handshake with Ink.


async def _accept_channel_ws(ws: WebSocket, *, allow_internal: bool = False) -> Optional[str]:
    if not await _close_unless_sidecar_allowed(ws, allow_internal=allow_internal):
        return None
    channel = _channel_or_close_code(ws)
    if not channel:
        await ws.close(code=4400)
        return None
    await ws.accept()
    return channel


@router.websocket("/api/pub")
async def pub_ws(ws: WebSocket) -> None:
    channel = await _accept_channel_ws(ws, allow_internal=True)
    if channel is None:
        return
    try:
        while True:
            await _broadcast_event(ws.app, channel, await ws.receive_text())
    except WebSocketDisconnect:
        pass


@router.websocket("/api/events")
async def events_ws(ws: WebSocket) -> None:
    channel = await _accept_channel_ws(ws)
    if channel is None:
        return
    event_channels, event_lock = _get_event_state(ws.app)
    async with event_lock:
        event_channels.setdefault(channel, set()).add(ws)
    try:
        while True:
            # Subscribers don't speak — receive() just blocks until disconnect.
            await ws.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        async with event_lock:
            subs = event_channels.get(channel)
            if subs is not None:
                subs.discard(ws)
                if not subs:
                    event_channels.pop(channel, None)
