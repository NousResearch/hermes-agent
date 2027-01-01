"""Host-side RPC servers for execute_code sandboxes.

Two transports share one request pipeline (token check → allow-list → call
budget → dispatch under output silence → log): ``_rpc_server_loop`` serves the
local UDS/TCP socket, ``_rpc_poll_loop`` polls a remote filesystem for request
files via ``env.execute()``.
"""

import base64
import functools
import json
import logging
import secrets
import shlex
import socket
import threading
import time

from agent.redaction.cut import CONTEXT_CHARS, hidden_head, hidden_strings
from agent.session_worktrees import note_nested_tool_call
from agent.thread_scoped_output import thread_scoped_silence
from tools.builtin.files.tracking import programmatic_file_read
from tools.context import CallIds, outside_script_stop
from tools.registry import tool_error
from tools.user_device.dispatch import routes_device

# Logger name kept as the origin module's so existing log expectations hold.
logger = logging.getLogger("tools.code_execution_tool")

# One request line on the socket transport. The token sits inside the line, so the line is buffered
# before its sender is known: it may not grow without limit. Far above any real call; a write_file
# body is the large case.
MAX_RPC_REQUEST_BYTES = 64 * 1024 * 1024

# One request file on the file transport. The poller reads at most this many bytes of a request
# file (a device-backed or huge file must not balloon host memory), and the generated stub
# refuses a larger payload up front so the caller fails fast instead of waiting out its reply
# timeout. Keep _MAX_REQUEST_BYTES in _FILE_TRANSPORT_HEADER equal to this.
MAX_FILE_RPC_REQUEST_BYTES = 1024 * 1024

# Publication identity recorded for a request that was answered as too large, so a surviving
# file is not answered again every poll cycle. Never equal to a str identity.
_TOO_LARGE_REQUEST = object()

# How much of a failed call's error the execute_code result shows.
_ERROR_CHARS = 300

# Terminal parameters that must not be used from ephemeral sandbox scripts.
_TERMINAL_BLOCKED_PARAMS = {"background", "pty", "notify", "notify_on_complete", "watch_patterns", "heartbeat", "persist_on_release"}


def dispatch_sandbox_call(tool_name: str, tool_args: dict, task_id: str, **identity) -> str:
    """Run one tool call a sandbox script made, then record it like the same call made directly."""
    # health: allow PLC0415 -- tools.calls triggers discovery of code_execution_tool, which imports this module.
    from tools import calls as tool_calls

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
    with programmatic_file_read():
        result = tool_calls.handle_function_call(tool_name, tool_args, task_id=task_id, **identity)
    note_nested_tool_call(tool_name, tool_args, task_id, result)
    return result


def _default_dispatch(task_id, session_id=None, turn_id=None, conversation_id=None):
    def dispatch(tool_name, tool_args):
        return dispatch_sandbox_call(tool_name, tool_args, task_id, session_id=session_id,
                                     turn_id=turn_id, conversation_id=conversation_id)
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
    # A directory at the target would make `mv -f tmp target` move tmp INSIDE it
    # with rc 0, so the waiter sees the name and crashes opening a directory:
    # clear only a directory obstruction (and a planted tmp) first. A regular
    # target is replaced by the final rename, so a failed decode leaves the old
    # file in place instead of deleting it before the new content is ready.
    write = (f"rm -rf {target}.tmp && if [ -d {target} ]; then rm -rf {target}; fi"
             f" && base64 -d > {target}.tmp && mv -f {target}.tmp {target}"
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
    in_flight: str | None = None  # dispatched, not yet answered: its effects may already exist


def _handle_rpc_request(request: dict, *, allowed_tools: frozenset, tool_call_counter: list,
                        max_tool_calls: int, dispatch, tool_call_log: list, call_start: float,
                        where: str) -> str:
    """Enforce allow-list + budget, then dispatch one authenticated request. Only a dispatched
    call consumes budget and is logged; refusals made here are free, one made by the dispatch
    counts as a failed call."""
    tool_name = request.get("tool", "")
    tool_args = request.get("args", {})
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
        tool_call_log.in_flight = tool_name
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
        tool_call_log.in_flight = None  # after counting: a racing reader may see both, never neither
    return result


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
                        call_start=call_start, where="sandbox",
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


def _list_request_files(run, rpc_dir: str, quoted_rpc_dir: str) -> list[str]:
    """The req_* entries of *rpc_dir*, byte-exact.

    find -print0 so names round-trip byte-exact: ls line-splitting mints a phantom
    req_<digits> spelling out of a name containing a newline (the phantom passes the
    name filter but never exists, so it spins forever), and a req_-named directory
    lists as itself. An unterminated final entry is a truncated capture and is dropped.
    A failed find raises instead of looking like an empty directory: an empty listing
    moves a dispatched request one step closer to being forgotten.
    """
    res = run(
        f"find {quoted_rpc_dir} -mindepth 1 -maxdepth 1 -name 'req_*' -print0 2>/dev/null",
        cwd="/", timeout=10)
    if int(res.get("returncode") or 0) != 0:
        raise RuntimeError(f"req listing failed (rc={res.get('returncode')})")
    entries = res.get("output", "").split("\0")
    if entries and entries[-1] != "":
        entries.pop()
    return sorted(f for f in entries
                  if f and not f.endswith(".tmp") and f.startswith(rpc_dir + "/"))


def _request_file_seq(req_file: str) -> str | None:
    """The <digits> suffix of a req_<digits> filename, else None.

    Only req_<ascii digits> names can correlate to the res_<seq> a requester polls;
    anything else is unanswerable litter (isascii because str.isdigit() also accepts
    non-ASCII digits).
    """
    req_name = req_file.rsplit("/", 1)[-1]
    file_seq = req_name[4:] if req_name.startswith("req_") else ""
    return file_seq if file_seq.isascii() and file_seq.isdigit() else None


def _read_request_body(run, req_file: str) -> tuple[str, str]:
    """Regular-file gate + size cap: a FIFO would stall the read for the full timeout,
    and a huge or device-backed file would balloon host memory (RPC reads must keep
    bounded_capture off). Reads one byte past the cap to tell a request at the cap from
    an oversized one. Returns ``(status, body)`` with status ``"ok"``, ``"missing"``
    (not a regular file or unreadable) or ``"too_large"``."""
    quoted = shlex.quote(req_file)
    res = run(f"test -f {quoted} && head -c {MAX_FILE_RPC_REQUEST_BYTES + 1} {quoted}", cwd="/", timeout=10)
    if int(res.get("returncode") or 0) != 0:
        return "missing", ""
    body = res.get("output", "")
    if len(body.encode("utf-8", "surrogatepass")) > MAX_FILE_RPC_REQUEST_BYTES:
        return "too_large", ""
    return "ok", body


def _remove_request(run, path: str, rm_failures: dict[str, int]) -> None:
    """rm -rf (a req_-named DIRECTORY also passes the name filter, and -f would leave
    it spinning the loop forever; rm never follows symlinks). A transport error raises
    to the poll loop; a silent rc!=0 is counted so an undeletable file stops costing
    remote round-trips every cycle."""
    res = run(f"rm -rf {shlex.quote(path)}", cwd="/", timeout=5)
    if not int(res.get("returncode") or 0):
        rm_failures.pop(path, None)
    else:
        rm_failures[path] = rm_failures.get(path, 0) + 1
        if rm_failures[path] == 3:
            logger.debug("Giving up removing RPC request %s after 3 tries", path)


def _prune_request_memory(dispatched: dict[str, object], missing: dict[str, int],
                           rm_failures: dict[str, int], listed: set[str]) -> None:
    """Forget a dispatched request identity only after TWO consecutive missing listings:
    a transiently truncated or empty listing must not make a surviving same-name request
    look new and dispatch twice. After that the file is really gone, so a later same-name
    request (a new stub process reuses seq numbers) dispatches again."""
    for path in list(dispatched):
        if path in listed:
            missing.pop(path, None)
            continue
        missing[path] = missing.get(path, 0) + 1
        if missing[path] >= 2:
            del dispatched[path]
            del missing[path]
    for path in list(rm_failures):
        if path not in listed:
            del rm_failures[path]


def _parse_request(req_file: str, body: str, rpc_token: str):
    """The request object when *body* is a JSON object carrying a valid token, else None."""
    try:
        request = json.loads(body)
    except (ValueError, RecursionError):
        logger.debug("Malformed RPC request in %s", req_file)
        return None
    # _rpc_token_ok also refuses a non-dict JSON body (null, 5, [...]).
    if not _rpc_token_ok(request, rpc_token):
        logger.debug("Malformed or unauthorized RPC request in %s", req_file)
        return None
    return request


def _request_identity(request: dict, body: str) -> str:
    """What identifies one publication of a request: the generated stub's per-call
    ``request_id`` when present, else the raw body. A restarted stub process restarts its
    seq at 1, so two identical calls from successive processes share a filename and body
    but not the id; an older or hand-written request without an id still gets at-most-once
    by body."""
    request_id = request.get("request_id")
    return request_id if isinstance(request_id, str) and request_id else body


def _rpc_poll_loop(env, rpc_dir: str, task_id: str, tool_call_log: list, tool_call_counter: list,
                   max_tool_calls: int, allowed_tools: frozenset, stop_event: threading.Event,
                   rpc_token: str, session_id=None, turn_id=None, conversation_id=None):
    """Poll the remote filesystem for request files and answer them. Background thread; each
    ``env.execute()`` is an independent process, so this is safe alongside the script-execution
    thread. Response names come from the req FILENAME seq (the body seq field is untrusted), and
    each request is consumed before dispatch so a call runs at most once. Malformed, unauthorized,
    or unanswerable requests are removed without a response. A stop of the script reaches the
    dispatched calls only: an interrupted bridge command would lose a reply or leave its request
    to run again."""
    dispatch = _default_dispatch(task_id, session_id, turn_id, conversation_id)
    run = functools.partial(outside_script_stop, env.execute)
    poll_interval = 0.1
    quoted_rpc_dir = shlex.quote(rpc_dir)
    dispatched = {}    # req path -> publication identity already dispatched (at-most-once)
    missing = {}       # req path -> consecutive listings a dispatched file was absent
    rm_failures = {}   # req path -> consecutive rm failures; persistent losers are skipped
    error_streak = 0

    while not stop_event.is_set():
        try:
            req_files = _list_request_files(run, rpc_dir, quoted_rpc_dir)
            _prune_request_memory(dispatched, missing, rm_failures, set(req_files))
            for req_file in req_files:
                if stop_event.is_set():
                    break
                if rm_failures.get(req_file, 0) >= 3:
                    continue
                file_seq = _request_file_seq(req_file)
                if file_seq is None:
                    _remove_request(run, req_file, rm_failures)
                    continue
                status, body = _read_request_body(run, req_file)
                if status == "missing":
                    _remove_request(run, req_file, rm_failures)
                    continue
                if status == "too_large":
                    # Never truncate-then-parse: a valid request over the cap would look malformed
                    # and its caller would wait out the whole reply timeout. Answer it once, by
                    # filename, with the size limit and consume it.
                    if dispatched.get(req_file) is not _TOO_LARGE_REQUEST:
                        dispatched[req_file] = _TOO_LARGE_REQUEST
                        missing.pop(req_file, None)
                        _remove_request(run, req_file, rm_failures)
                        outside_script_stop(
                            _send_reply, env, f"{rpc_dir}/res_{file_seq}",
                            tool_error(f"RPC request too large: the request file exceeds "
                                        f"{MAX_FILE_RPC_REQUEST_BYTES} bytes."))
                    else:
                        _remove_request(run, req_file, rm_failures)
                    continue
                request = _parse_request(req_file, body, rpc_token)
                if request is None:
                    _remove_request(run, req_file, rm_failures)
                    continue
                identity = _request_identity(request, body)
                if dispatched.get(req_file) == identity:
                    # The consume-rm failed silently or a listing missed: same publication
                    # re-sighted. Remove it again, but never dispatch it twice.
                    _remove_request(run, req_file, rm_failures)
                    continue
                # Consume BEFORE dispatch: if the response write fails, a surviving req
                # file would re-run the same side-effecting call every cycle. An rm
                # transport error raises and retries the still-undispatched request next
                # cycle (if the rm landed remotely anyway, the file is gone and the
                # request is dropped; unavoidable without an ack protocol); a silent
                # rm failure is caught by the dispatched map on the next sighting.
                _remove_request(run, req_file, rm_failures)
                dispatched[req_file] = identity
                missing.pop(req_file, None)
                call_start = time.monotonic()
                logged = len(tool_call_log)
                tool_result = _handle_rpc_request(
                    request, allowed_tools=allowed_tools, tool_call_counter=tool_call_counter,
                    max_tool_calls=max_tool_calls, dispatch=dispatch, tool_call_log=tool_call_log,
                    call_start=call_start, where="remote sandbox",
                )
                # Atomic (tmp + rename) and owner-only; results carry tool output
                # on a shared-host backend.
                # Lone surrogates (surrogateescaped text) become JSON \\uXXXX
                # escapes; a strict encode would leave the request in place and
                # replay the tool call every poll cycle.
                tool_result = tool_result.encode("utf-8", "backslashreplace").decode("utf-8")
                undelivered = outside_script_stop(_send_reply, env, f"{rpc_dir}/res_{file_seq}", tool_result)
                if undelivered and len(tool_call_log) > logged:  # the script may ignore it; the agent must not
                    tool_call_log[-1].setdefault("error", undelivered)
            error_streak = 0  # only after the whole cycle: a recurring per-item failure still backs off
        except Exception as e:
            error_streak += 1
            if not stop_event.is_set():
                if error_streak < 4 or error_streak % 50 == 0:
                    logger.debug("RPC poll error: %s", e, exc_info=True)
                stop_event.wait(min(poll_interval * 2 ** min(error_streak, 6), 5.0))
                continue
        if not stop_event.is_set():
            stop_event.wait(poll_interval)
