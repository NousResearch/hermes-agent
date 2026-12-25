"""Host-side RPC servers for execute_code sandboxes.

Two transports share one request pipeline (token check → allow-list → call
budget → dispatch under output silence → log): ``_rpc_server_loop`` serves the
local UDS/TCP socket, ``_rpc_poll_loop`` polls a remote filesystem for request
files via ``env.execute()``.
"""

import base64
import json
import logging
import secrets
import shlex
import socket
import threading
import time

from typing import Any, Optional

from agent.redact import redact_code_output
from agent.session_worktrees import note_nested_tool_call
from agent.thread_scoped_output import thread_scoped_silence
from tools.builtin.files.tracking import programmatic_file_read
from tools.registry import tool_error
from utils.text import strip_ansi

# Logger name kept as the origin module's so existing log expectations hold.
logger = logging.getLogger("tools.code_execution_tool")

# One request line on the socket transport. The token sits inside the line, so the line is buffered
# before its sender is known: it may not grow without limit. Far above any real call; a write_file
# body is the large case.
MAX_RPC_REQUEST_BYTES = 64 * 1024 * 1024

# Terminal parameters that must not be used from ephemeral sandbox scripts.
_TERMINAL_BLOCKED_PARAMS = {"background", "pty", "notify", "notify_on_complete", "watch_patterns", "heartbeat", "persist_on_release"}


def dispatch_sandbox_call(tool_name: str, tool_args: dict, task_id: str, **identity) -> str:
    """Run one tool call a sandbox script made, then record it like the same call made directly."""
    # health: allow PLC0415 -- tools.calls triggers discovery of code_execution_tool, which imports this module.
    from tools import calls as tool_calls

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


def _handle_rpc_request(request: dict, *, allowed_tools: frozenset, tool_call_counter: list,
                        max_tool_calls: int, dispatch, tool_call_log: list, call_start: float,
                        where: str) -> str:
    """Enforce allow-list + budget, then dispatch one authenticated request. Only a dispatched
    call consumes budget and is logged; refusals are free."""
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
    try:
        with thread_scoped_silence():
            result = dispatch(tool_name, tool_args)
    except Exception as exc:
        logger.error("Tool call failed in %s: %s", where, exc, exc_info=True)
        result = tool_error(str(exc))
    tool_call_counter[0] += 1
    _log_tool_call(tool_call_log, tool_name, tool_args, call_start, result)
    return result


_APPROVAL_REFUSAL_STATUSES = frozenset({"blocked", "pending_approval"})


def _result_error_and_refused(result) -> tuple[str, bool]:
    """Return ``(error_text, refused)`` for a JSON-object tool result.

    ``refused`` is True for approval/policy refusals (``status`` in
    ``{"blocked", "pending_approval"}`` or ``approval_pending`` truthy).
    """
    if not isinstance(result, str) or not result.startswith("{"):
        return "", False
    if '"error"' not in result and '"status"' not in result and '"approval_pending"' not in result:
        return "", False
    try:
        body = json.loads(result)
    except ValueError:
        return "", False
    if not isinstance(body, dict):
        return "", False
    error = body.get("error")
    error_text = str(error)[:300] if error else ""
    refused = (
        body.get("status") in _APPROVAL_REFUSAL_STATUSES
        or bool(body.get("approval_pending"))
    )
    return error_text, refused


def _result_error(result) -> str:
    """The ``error`` text of a JSON-object tool result, else ``""``."""
    return _result_error_and_refused(result)[0]


def _log_tool_call(tool_call_log: list, tool_name: str, tool_args, call_start: float, result) -> None:
    """Record one dispatched tool call's telemetry and error/refusal classification."""
    entry: dict = {
        "tool": tool_name,
        "args_preview": str(tool_args)[:80],
        "duration": round(time.monotonic() - call_start, 2),
    }
    error, refused = _result_error_and_refused(result)
    if error:
        entry["error"] = error
    if refused:
        entry["refused"] = True
    tool_call_log.append(entry)


def tool_errors_since(tool_call_log: list, start: int = 0) -> list:
    """Failed in-script tool calls since *start*, for the execute_code result: a script that
    ignores a helper's ``{"error": ...}`` return would otherwise report plain success while
    the write/patch it relied on never happened."""
    errors = [{"tool": e["tool"], "error": e["error"]} for e in tool_call_log[start:] if e.get("error")]
    if isinstance(tool_call_log, RpcLog) and tool_call_log.limit_error:
        return errors[:4] + [tool_call_log.limit_error]
    return errors[:5]


def tool_failures_since(tool_call_log: list, start: int = 0) -> tuple[int, int]:
    """``(calls, failures)`` since *start* — the untruncated counts behind ``tool_errors_since``.
    A cell whose calls ALL failed did not do the work its output implies, and the five entries
    that fit in the result cannot tell that from a cell that lost one call of fifty. Approval
    refusals (``refused``) are excluded from the failure count: a user denial or pending
    approval is an intentional policy decision, not a tool malfunction."""
    entries = tool_call_log[start:]
    return len(entries), sum(1 for entry in entries if entry.get("error") and not entry.get("refused"))


def _sanitize_output_text(text: str) -> str:
    """ANSI strip + secret redaction for tool-bound output text. Output often echoes source/config,
    so redact_code_output keeps code_file=True except on env-dump-shaped lines."""
    return redact_code_output(strip_ansi(text))


def _error_result(error: str, *, tool_calls_made: int = 0, duration: float = 0,
                  user_summary: Optional[str] = None) -> str:
    body: dict[str, Any] = {
        "status": "error", "error": error, "tool_calls_made": tool_calls_made, "duration_seconds": duration,
    }
    if user_summary:
        body["user_summary"] = user_summary  # one human sentence; surfaces show it before the model text
    return json.dumps(body, ensure_ascii=False)


def _tool_failure_notice(tool_calls: int, tool_errors: list) -> str:
    """One sentence naming the tool failure that voids a cell's output."""
    first = tool_errors[0] if tool_errors else {}
    detail = f"{first.get('tool', 'tool')}: {first.get('error', '')}" if first.get("error") else ""
    notice = (f"all {tool_calls} execute_code tool call(s) failed, so nothing they were asked "
              "to do took effect")
    return f"{notice} (first: {detail})" if detail else notice


def _apply_tool_failure_status(result: dict[str, Any], *, tool_calls: int,
                               tool_failures: int, output_key: str = "output") -> None:
    """A cell whose in-script tool calls ALL failed must not read as a plain success: the script
    can drop a helper's ``{"error": ...}`` return and still print a confident summary (or die to
    ``KeyError: 'output'`` because the error body has no ``output`` key), and the model then
    treats a failed sweep as done. Whatever the script itself produced stays in ``output``; one
    call that went through is enough to keep the plain result (the script recovered)."""
    if (tool_calls <= 0 or tool_failures < tool_calls
            or result.get("status") not in ("success", "error")):
        return  # timeout/interrupted already say why the cell is not a success
    notice = _sanitize_output_text(_tool_failure_notice(tool_calls, result.get("tool_errors") or []))
    output = result.get(output_key) or ""
    result[output_key] = f"{output}\n\n⚠️ {notice}" if output else f"⚠️ {notice}"
    if result["status"] == "success":
        result["status"] = "error"
        result["error"] = notice
    else:
        result["error"] = f"{result.get('error') or 'The cell failed.'} — {notice}"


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


def _rpc_poll_loop(env, rpc_dir: str, task_id: str, tool_call_log: list, tool_call_counter: list,
                   max_tool_calls: int, allowed_tools: frozenset, stop_event: threading.Event,
                   rpc_token: str, session_id=None, turn_id=None, conversation_id=None):
    """Poll the remote filesystem for request files and answer them. Background thread; each
    ``env.execute()`` is an independent process, so this is safe alongside the script-execution
    thread. Malformed or unauthorized requests are removed without a response."""
    dispatch = _default_dispatch(task_id, session_id, turn_id, conversation_id)
    poll_interval = 0.1
    quoted_rpc_dir = shlex.quote(rpc_dir)
    while not stop_event.is_set():
        try:
            ls_result = env.execute(f"ls -1 {quoted_rpc_dir}/req_* 2>/dev/null || true", cwd="/", timeout=10)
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
                read_result = env.execute(f"cat {quoted_req_file}", cwd="/", timeout=10)
                try:
                    request = json.loads(read_result.get("output", ""))
                except (ValueError, RecursionError):
                    logger.debug("Malformed RPC request in %s", req_file)
                    env.execute(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
                    continue
                if not _rpc_token_ok(request, rpc_token):
                    logger.debug("Unauthorized RPC request in %s", req_file)
                    env.execute(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
                    continue
                seq = request.get("seq", 0)
                if not isinstance(seq, int):
                    # A non-int seq cannot form the res_NNNNNN name the caller
                    # polls; formatting it after dispatch would raise, leave the
                    # request in place, and replay the tool call every cycle.
                    logger.debug("RPC request with malformed seq in %s", req_file)
                    env.execute(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
                    continue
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
                _remote_write(env, f"{rpc_dir}/res_{seq:06d}", tool_result,
                              atomic=True, timeout=60)
                env.execute(f"rm -f {quoted_req_file}", cwd="/", timeout=5)
        except Exception as e:
            if not stop_event.is_set():
                logger.debug("RPC poll error: %s", e, exc_info=True)
        if not stop_event.is_set():
            stop_event.wait(poll_interval)
