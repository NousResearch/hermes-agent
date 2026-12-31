"""Host-side RPC servers for execute_code sandboxes.

Two transports share one request pipeline (token check → allow-list → call
budget → dispatch under output silence → log): ``_rpc_server_loop`` serves the
local UDS/TCP socket, ``_rpc_poll_loop`` polls a remote filesystem for request
files via ``env.execute()``.
"""

import base64
import functools
import itertools
import json
import logging
import secrets
import shlex
import socket
import threading
import time
from collections.abc import Iterator

from agent.daemon_pool import DaemonThreadPoolExecutor
from agent.redaction.cut import CONTEXT_CHARS, hidden_head, hidden_strings
from agent.session_worktrees import note_nested_tool_call
from agent.thread_scoped_output import thread_scoped_silence
from agent.tool_dispatch_helpers import classify_admission
from tools.builtin.files.tracking import programmatic_file_read
from tools.context import CallIds, outside_script_stop, propagate_context_to_thread
from tools.registry import tool_error
from tools.user_device.dispatch import routes_device

# Logger name kept as the origin module's so existing log expectations hold.
logger = logging.getLogger("tools.code_execution_tool")

# One request line on the socket transport. The token sits inside the line, so the line is buffered
# before its sender is known: it may not grow without limit. Far above any real call; a write_file
# body is the large case.
MAX_RPC_REQUEST_BYTES = 64 * 1024 * 1024

# How much of a failed call's error the execute_code result shows.
_ERROR_CHARS = 300

# Terminal parameters that must not be used from ephemeral sandbox scripts.
_TERMINAL_BLOCKED_PARAMS = {"background", "pty", "notify", "notify_on_complete", "watch_patterns", "heartbeat", "persist_on_release"}


def inner_call_ids(owner_tool_call_id: str | None) -> Iterator[str | None]:
    """``<owner>#1``, ``<owner>#2``, ... for the calls one cell dispatches, so an observer can pair each
    with its own result; ``None`` when the owning ``execute_code`` call has no id. A refused request
    never reaches the dispatcher, so it takes no number."""
    if not owner_tool_call_id:
        return itertools.repeat(None)
    return map(lambda n: f"{owner_tool_call_id}#{n}", itertools.count(1))


def dispatch_sandbox_call(tool_name: str, tool_args: dict, task_id: str, *, tool_call_id: str | None = None,
                          **identity) -> str:
    """Run one tool call a sandbox script made, then record it like the same call made directly.

    The agent loop runs every registry tool inside ``suppress_post_tool_call_hook()`` because it emits
    ``execute_code``'s own post event, and that ContextVar is copied to the thread serving the script. A
    script's call is a call of its own, so its post event is switched back on here."""
    # health: allow PLC0415 -- tools.calls triggers discovery of code_execution_tool, which imports this module.
    from tools import calls as tool_calls

    if tool_call_id is not None:
        identity["tool_call_id"] = tool_call_id
    # ``device`` sends a call to another machine (the user's computer, a saved SSH machine). The
    # model picks that in a tool call of its own; a script's calls stay on the agent's own backend,
    # where the script runs next to whatever else can read its RPC token, and the stubs never send
    # it. Refused, not dropped: dropping would run the call on a machine its sender did not name.
    # A plugin tool's own ``device`` parameter is not a routing target and passes, as in dispatch.
    # Decided here, not in the RPC loop: the session kernel's serving thread carries no context,
    # and which tool a name resolves to depends on the cell's profile.
    if (isinstance(tool_args, dict) and tool_args.get("device") not in (None, "", "agent")
            and routes_device(tool_name)):
        result = tool_error("'device' is not available to tool calls made from execute_code: terminal and file "
                            "calls there always use the agent's own terminal backend. Call the tool directly to "
                            "use another device.")
        # Plugins that watch tool calls saw this attempt while it was still dispatched; they still do.
        tool_calls.notify_refused_call(tool_name, tool_args, result, CallIds(task_id=task_id, **identity))
        return result
    with programmatic_file_read(), tool_calls.suppress_post_tool_call_hook(False):
        result = tool_calls.handle_function_call(tool_name, tool_args, task_id=task_id, **identity)
    note_nested_tool_call(tool_name, tool_args, task_id, result)
    return result


def _default_dispatch(task_id, session_id=None, turn_id=None, conversation_id=None, owner_tool_call_id=None):
    call_ids = inner_call_ids(owner_tool_call_id)  # one dispatcher per cell, so numbering starts over with it

    def dispatch(tool_name, tool_args):
        return dispatch_sandbox_call(tool_name, tool_args, task_id, session_id=session_id, turn_id=turn_id,
                                     conversation_id=conversation_id, tool_call_id=next(call_ids))
    return dispatch


def _private_dirs_cmd(root: str, *subdirs: str) -> str:
    """Shell command creating *root* (and optional *subdirs* under it) owner-only
    on a shared host. ``umask 077`` makes intermediates and leaves private at
    creation (no mkdir-then-chmod window where a co-tenant could open a dir fd);
    ``chmod`` then repairs any named dir that already existed with permissive
    modes."""
    mkdir = " ".join(shlex.quote(d) for d in (subdirs or (root,)))
    chmod = " ".join(shlex.quote(d) for d in (root, *subdirs))
    return f"umask 077 && mkdir -p {mkdir} && chmod 700 {chmod}"


def _execute_checked(env, cmd: str, what: str, *, timeout: int, **kwargs) -> dict:
    """Run *cmd* from ``/`` and raise ``RuntimeError`` on a non-zero exit.

    Used where a silent failure would ship secrets or code into a missing,
    half-written, or still-permissive remote path. The error carries the
    command output only, never the payload."""
    result = env.execute(cmd, cwd="/", timeout=timeout, **kwargs)
    if result.get("returncode", 1) != 0:
        raise RuntimeError(f"{what} failed: {result.get('output')!r}")
    return result


def _remote_write(env, remote_path: str, content: str, *, atomic: bool = False,
                  timeout: int = 30, check: bool = False):
    """Write *content* owner-only to *remote_path*; returns the execute() result
    (``check=True`` raises on failure via _execute_checked).

    The base64 payload always travels as ``stdin_data``: pipe-mode backends
    (ssh, docker, local: the real shared-host ones) deliver it on
    real stdin, so it never enters argv where a co-tenant can read it via
    ``/proc/*/cmdline``; ``BaseEnvironment.execute`` embeds it as a heredoc
    for heredoc-mode backends (modal, daytona, vercel), and managed_modal
    forwards it as ``stdinData``, the same contract ``_write_to_sandbox``
    relies on."""
    encoded = base64.b64encode(content.encode("utf-8")).decode("ascii")
    target = shlex.quote(remote_path)
    write = (f"base64 -d > {target}.tmp && mv -f {target}.tmp {target}"
             if atomic else f"base64 -d > {target}")
    cmd = f"umask 077 && {write}"
    if check:
        return _execute_checked(env, cmd, f"remote file ship for {remote_path!r}",
                                timeout=timeout, stdin_data=encoded)
    return env.execute(cmd, cwd="/", timeout=timeout, stdin_data=encoded)


def _rpc_token_ok(request: object, rpc_token: str) -> bool:
    """Constant-time token check; an empty server token fails closed. Compared as bytes:
    compare_digest raises TypeError on a non-ASCII str, and the token is script-supplied JSON.
    Never raises: the request is whatever JSON the sender wrote, so one that is not an object, or
    whose token is not text, is refused without being printed (``str()`` of deep nesting raises),
    and a token no UTF-8 text encodes (a lone surrogate) is compared in escaped form."""
    token = request.get("token") if isinstance(request, dict) else None
    return bool(rpc_token) and isinstance(token, str) and secrets.compare_digest(
        token.encode("utf-8", "backslashreplace"), rpc_token.encode()
    )


class RpcLog(list):
    """Dispatch receipts only. Keep the first over-budget refusal separately per cell."""

    limit_error: dict[str, str] | None = None

    def __init__(self, *args):
        super().__init__(*args)
        self.dispatched: list[str] = []  # not yet answered (parallel() has several): effects may already exist

    @property
    def in_flight(self) -> str | None:
        return ", ".join(tuple(self.dispatched)) or None


def _handle_rpc_request(request: dict, *, allowed_tools: frozenset, tool_call_counter: list,
                        max_tool_calls: int, dispatch, tool_call_log: list, call_start: float,
                        where: str, stop_event: threading.Event | None = None) -> str:
    """Enforce allow-list + budget, then dispatch one authenticated request. Only a dispatched
    call consumes budget and is logged; refusals made here are free, one made by the dispatch
    counts as a failed call."""
    tool_name = request.get("tool", "")
    tool_args = request.get("args", {})
    if tool_name == PARALLEL_RPC and isinstance(tool_args, dict):
        return _handle_rpc_batch(tool_args.get("calls"), allowed_tools=allowed_tools,
                                 tool_call_counter=tool_call_counter, max_tool_calls=max_tool_calls,
                                 dispatch=dispatch, tool_call_log=tool_call_log,
                                 call_start=call_start, where=where, stop_event=stop_event)
    if tool_name not in allowed_tools:
        return tool_error(f"Tool '{tool_name}' is not available in execute_code. "
                          f"Available: {', '.join(sorted(allowed_tools))}")
    if tool_call_counter[0] >= max_tool_calls:
        message = (f"Tool call limit reached ({max_tool_calls}). "
                   "No more tool calls allowed in this execution.")
        if isinstance(tool_call_log, RpcLog) and tool_call_log.limit_error is None:
            tool_call_log.limit_error = {"tool": tool_name, "error": message}
        return tool_error(message)
    if tool_name == "terminal" and isinstance(tool_args, dict):
        for param in _TERMINAL_BLOCKED_PARAMS:
            tool_args.pop(param, None)
    # Silence handler status prints so they don't leak into the CLI spinner.
    if isinstance(tool_call_log, RpcLog):
        tool_call_log.dispatched.append(tool_name)
    try:
        with thread_scoped_silence():
            result = dispatch(tool_name, tool_args)
    except Exception as exc:
        logger.error("Tool call failed in %s: %s", where, exc, exc_info=True)
        result = tool_error(str(exc))
    tool_call_counter[0] += 1
    entry = {"tool": tool_name, "duration": round(time.monotonic() - call_start, 2)}
    error = _result_error(result)
    if error:
        entry["error"] = error
    tool_call_log.append(entry)
    if isinstance(tool_call_log, RpcLog):
        tool_call_log.dispatched.remove(tool_name)  # after counting: a racing reader may see both, never neither
    return result


# Sentinel tool name for hermes_tools.parallel(): one request carrying a list of calls.
PARALLEL_RPC = "_parallel"


def _handle_rpc_batch(calls, *, allowed_tools: frozenset, tool_call_counter: list,
                      max_tool_calls: int, dispatch, tool_call_log: list, call_start: float,
                      where: str, stop_event: threading.Event | None = None) -> str:
    """Run a ``parallel()`` batch; returns a JSON list of per-call results in call order.

    Consecutive read-only calls (the agent loop's own parallel-safe readers, admitted by
    ``classify_admission``) run concurrently; every other call is a barrier that runs alone,
    in order, so writes and terminal commands keep sequential semantics. Each call goes
    through ``_handle_rpc_request`` (allow-list, budget, silence, log), and a concurrent run
    dispatches only as many calls as the budget has room for. Once the cell has ended
    (``stop_event`` set: timeout, interrupt), queued calls are refused instead of started, so
    a write behind a slow read never lands after the caller reported the cell over. Inspired by
    Perplexity Agent API Code Mode, where one program fans tool calls out with ``Promise.all``."""
    # health: allow PLC0415 -- tool discovery imports this module; the tool executor loads with the first turn
    from agent.tool_executor import _MAX_TOOL_WORKERS

    if not isinstance(calls, list) or not calls:
        return tool_error("parallel() takes a non-empty list of (tool_name, args) pairs.")
    requests = [c if isinstance(c, dict) else {} for c in calls]
    batch: list[tuple[str, dict]] = [
        (str(r.get("tool", "")), args if isinstance(args := r.get("args"), dict) else {}) for r in requests]
    results: list = [None] * len(batch)
    run: list[int] = []

    def one(i: int, counter: list) -> str:
        tool, args = batch[i]
        if tool == PARALLEL_RPC:
            return tool_error("parallel() calls cannot be nested.")
        if stop_event is not None and stop_event.is_set():
            return tool_error("execute_code cell ended before this parallel() call started.")
        return _handle_rpc_request({"tool": tool, "args": args}, allowed_tools=allowed_tools, tool_call_counter=counter,
                                   max_tool_calls=max_tool_calls, dispatch=dispatch,
                                   tool_call_log=tool_call_log, call_start=call_start, where=where)

    def flush() -> None:
        if len(run) == 1:
            results[run[0]] = one(run[0], tool_call_counter)
        elif run:
            start = tool_call_counter[0]
            room = max(0, max_tool_calls - start)
            # Per-call counters: the first `room` calls may dispatch, the rest refuse on budget.
            counters = {i: [start if k < room else max_tool_calls] for k, i in enumerate(run)}
            with DaemonThreadPoolExecutor(max_workers=min(len(run), _MAX_TOOL_WORKERS)) as pool:
                futures = {i: pool.submit(propagate_context_to_thread(one), i, counters[i]) for i in run}
                for i, future in futures.items():
                    results[i] = future.result()
            tool_call_counter[0] += sum(counters[i][0] - start for i in run[:room])
        run.clear()

    for i, (tool, args) in enumerate(batch):
        admission = classify_admission(tool, args, None) if tool in allowed_tools else None
        if admission is not None and admission.barrier is None and not admission.is_writer:
            run.append(i)
            continue
        flush()
        results[i] = one(i, tool_call_counter)
    flush()
    return json.dumps(results)


def _result_error(result):
    """The ``error`` of a JSON-object tool result, else ``""``. Not hidden yet, see ``_shown_error``."""
    if not isinstance(result, str) or not result.startswith("{") or '"error"' not in result:
        return ""
    try:
        body = json.loads(result)
    except ValueError:
        return ""
    error = body.get("error") if isinstance(body, dict) else None
    # A text keeps what ``hidden_head`` reads past the limit, no more: the log lives as long as its kernel.
    return error[:_ERROR_CHARS + CONTEXT_CHARS] if isinstance(error, str) else error or ""


def _shown_error(error) -> str:
    """*error* hidden like the script's own output: ``tool_errors`` stands beside it in the same result."""
    from agent.redact import redact_code_output  # health: allow PLC0415 -- not loaded with this module
    text = str(hidden_strings(error, _ERROR_CHARS, redact_code_output) if isinstance(error, (dict, list)) else error)
    # Never empty: the call did fail, also when its error is one long secret.
    return hidden_head(text, _ERROR_CHARS, redact_code_output) or "(error text hidden: it is a secret)"


def tool_errors_since(tool_call_log: list, start: int = 0) -> list:
    """Failed in-script tool calls since *start*, for the execute_code result: a script that
    ignores a helper's ``{"error": ...}`` return would otherwise report plain success while
    the write/patch it relied on never happened.

    Secrets are hidden here and not when a call is logged: this runs in the cell's own context, while a
    session kernel's serving thread has none and would follow the launch profile's settings."""
    limit_error = tool_call_log.limit_error if isinstance(tool_call_log, RpcLog) else None
    failed = [e for e in tool_call_log[start:] if e.get("error")][:4 if limit_error else 5]
    errors = [{"tool": e["tool"], "error": _shown_error(e["error"])} for e in failed]
    return errors + [limit_error] if limit_error else errors


def in_flight_fields(tool_call_log: list) -> dict[str, str]:
    """Name the call a killed cell left unanswered; ``tool_calls_made`` counts answered calls only."""
    tool = getattr(tool_call_log, "in_flight", None)
    if not tool:
        return {}
    return {"tool_in_flight": tool, "tool_in_flight_note": (
        f"A {tool} call had not returned when this cell ended. It may have taken effect and may still be "
        "running; check its effects before repeating it.")}


def _rpc_server_loop(server_sock: socket.socket, task_id: str, tool_call_log: list,
                     tool_call_counter: list, max_tool_calls: int, allowed_tools: frozenset,
                     stop_event: threading.Event, rpc_token: str, dispatch=None):
    """Accept one client and serve newline-delimited JSON requests until it disconnects, idles
    300s, or the call limit is reached. ``tool_call_counter`` is a mutable ``[int]``. ``dispatch``
    overrides how an allowed, budgeted call runs: per-call sandboxes use the default (the thread
    carries the cell's context); session kernels rebind each call to the CURRENT cell's authority.
    """
    if dispatch is None:
        dispatch = _default_dispatch(task_id)
    conn = None
    try:
        server_sock.settimeout(0.05)
        while not stop_event.is_set():
            try:
                conn, _ = server_sock.accept()
                break
            except TimeoutError:
                continue
        if conn is None:
            return
        conn.settimeout(300)
        buf = b""
        while True:
            try:
                chunk = conn.recv(65536)
            except TimeoutError:
                break
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line:
                    continue
                call_start = time.monotonic()
                try:
                    request = json.loads(line.decode())
                except (ValueError, RecursionError) as exc:  # also a number too long to convert, nesting too deep
                    resp = tool_error(f"Invalid RPC request: {exc}")
                else:
                    resp = _handle_rpc_request(
                        request, allowed_tools=allowed_tools, tool_call_counter=tool_call_counter,
                        max_tool_calls=max_tool_calls, dispatch=dispatch, tool_call_log=tool_call_log,
                        call_start=call_start, where="sandbox", stop_event=stop_event,
                    ) if _rpc_token_ok(request, rpc_token) else tool_error("Unauthorized RPC request")
                # Tool results may contain surrogateescaped filesystem text.
                # JSON can represent lone surrogates as ``\\uXXXX`` escapes;
                # escaping them at the byte boundary keeps this persistent
                # RPC server alive without discarding the returned value.
                conn.sendall((resp + "\n").encode("utf-8", errors="backslashreplace"))
            if len(buf) > MAX_RPC_REQUEST_BYTES:
                # What is left has no newline yet: answer and hang up instead of buffering on.
                conn.sendall((tool_error("RPC request too large") + "\n").encode())
                break
    except TimeoutError:
        logger.debug("RPC listener socket timeout")
    except OSError as e:
        logger.debug("RPC listener socket error: %s", e, exc_info=True)
    finally:
        if conn:
            try:
                conn.close()
            except OSError as e:
                logger.debug("RPC conn close error: %s", e)


def _send_reply(env, path: str, tool_result: str) -> str:
    """Write one reply for the waiting script. A backend that cannot take a multi-megabyte result
    gets a short error instead: with no reply file the script waits out its whole RPC timeout. Returns
    that error, or an empty string."""
    try:
        failed = _remote_write(env, path, tool_result, atomic=True, timeout=60).get("returncode", 0) != 0
    except Exception:
        logger.warning("execute_code: sending a %d-character result raised", len(tool_result), exc_info=True)
        failed = True
    if not failed:
        return ""
    logger.warning("execute_code: a %d-character result could not be sent to the sandbox", len(tool_result))
    error = (f"The call ran, but its {len(tool_result):,}-character result could not be sent back to this script. "
             "Do not repeat a call that changes something. Write large output to a file in the sandbox and read it there.")
    _remote_write(env, path, tool_error(error), atomic=True, timeout=30)
    return error


def _rpc_poll_loop(env, rpc_dir: str, task_id: str, tool_call_log: list, tool_call_counter: list,
                   max_tool_calls: int, allowed_tools: frozenset, stop_event: threading.Event,
                   rpc_token: str, session_id=None, turn_id=None, conversation_id=None,
                   owner_tool_call_id=None):
    """Poll the remote filesystem for request files and answer them. Background thread; each
    ``env.execute()`` is an independent process, so this is safe alongside the script-execution
    thread. Malformed or unauthorized requests are removed without a response. A stop of the script reaches
    the dispatched calls only: an interrupted bridge command would lose a reply or leave its request to run again."""
    dispatch = _default_dispatch(task_id, session_id, turn_id, conversation_id, owner_tool_call_id)
    run = functools.partial(outside_script_stop, env.execute)
    poll_interval = 0.1
    quoted_rpc_dir = shlex.quote(rpc_dir)
    while not stop_event.is_set():
        try:
            ls_result = run(f"ls -1 {quoted_rpc_dir}/req_* 2>/dev/null || true", cwd="/", timeout=10)
            output = ls_result.get("output", "").strip()
            if not output:
                stop_event.wait(poll_interval)
                continue
            req_files = sorted(f for f in (line.strip() for line in output.split("\n"))
                               if f and not f.endswith(".tmp") and "/req_" in f)
            for req_file in req_files:
                if stop_event.is_set():
                    break
                call_start = time.monotonic()
                quoted_req_file = shlex.quote(req_file)
                read_result = run(f"cat {quoted_req_file}", cwd="/", timeout=10)
                try:
                    request = json.loads(read_result.get("output", ""))
                except (ValueError, RecursionError):
                    logger.debug("Malformed RPC request in %s", req_file)
                    run(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
                    continue
                if not _rpc_token_ok(request, rpc_token):
                    logger.debug("Unauthorized RPC request in %s", req_file)
                    run(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
                    continue
                seq = request.get("seq", 0)
                if not isinstance(seq, int):
                    # A non-int seq cannot form the res_NNNNNN name the caller
                    # polls; formatting it after dispatch would raise, leave the
                    # request in place, and replay the tool call every cycle.
                    logger.debug("RPC request with malformed seq in %s", req_file)
                    run(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
                    continue
                logged = len(tool_call_log)
                tool_result = _handle_rpc_request(
                    request, allowed_tools=allowed_tools, tool_call_counter=tool_call_counter,
                    max_tool_calls=max_tool_calls, dispatch=dispatch, tool_call_log=tool_call_log,
                    call_start=call_start, where="remote sandbox", stop_event=stop_event,
                )
                # Atomic (tmp + rename) and owner-only; results carry tool output
                # on a shared-host backend.
                # Lone surrogates (surrogateescaped text) become JSON \\uXXXX
                # escapes; a strict encode would leave the request in place and
                # replay the tool call every poll cycle.
                tool_result = tool_result.encode("utf-8", "backslashreplace").decode("utf-8")
                try:
                    undelivered = outside_script_stop(_send_reply, env, f"{rpc_dir}/res_{seq:06d}", tool_result)
                    if undelivered and len(tool_call_log) > logged:  # the script may ignore it; the agent must not
                        tool_call_log[-1].setdefault("error", undelivered)
                finally:  # the call has run: a request left behind would run it again
                    run(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
        except Exception as e:
            if not stop_event.is_set():
                logger.debug("RPC poll error: %s", e, exc_info=True)
        if not stop_event.is_set():
            stop_event.wait(poll_interval)
