"""Bounded execution of operator-authored classic CLI quick commands."""

from __future__ import annotations

import codecs
import os
import subprocess
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, BinaryIO

from agent.memory_provider import spawn_context_thread
from agent.redaction.cut import clean_cut, hidden_head
from hermes_cli._subprocess_compat import IS_WINDOWS, kill_process_tree, windows_hide_flags


# The display path should never retain an unbounded stream from a command such as ``yes``.
# The extra bytes are a bounded lookahead for a credential whose redaction span crosses the
# visible boundary; they are never displayed by the per-stream renderer.
_OUTPUT_LIMIT = 64 * 1024
_REDACTION_LOOKAHEAD = 8 * 1024
_READ_CHUNK = 4096


@dataclass(frozen=True)
class QuickCommandResult:
    """The complete outcome needed by the CLI and TUI quick-command adapters."""

    output: str = ""
    returncode: int | None = None
    error: str = ""
    timed_out: bool = False


@dataclass
class _StreamState:
    data: bytearray
    truncated: bool = False
    error: Exception | None = None


def _redact_text(text: str, redact) -> str:
    """Redact *text* without allowing a formatter failure to expose command output."""
    if not text:
        return ""
    try:
        return str(redact(text) or "")
    except Exception:  # health: allow BLE001 -- redaction is a security boundary; failure withholds output
        return "[output withheld: redaction unavailable]"


def _capture_stream(stream: BinaryIO | None, result: _StreamState) -> None:
    """Drain a pipe continuously while retaining only a bounded byte prefix plus lookahead."""
    if stream is None:
        result.error = OSError("quick command output pipe was not created")
        return
    try:
        with stream:
            while chunk := stream.read(_READ_CHUNK):
                data = result.data
                remaining = _OUTPUT_LIMIT + _REDACTION_LOOKAHEAD - len(data)
                if remaining > 0:
                    data.extend(chunk[:remaining])
                result.truncated |= len(data) > _OUTPUT_LIMIT or len(chunk) > remaining
    except (OSError, ValueError) as exc:
        result.error = exc


def _render_stream(result: _StreamState, redact) -> str:
    """Decode, redact, and render one bounded stream."""
    raw = bytes(result.data)
    text = raw.decode("utf-8", errors="replace")
    if result.truncated:
        # Decode the actual raw prefix to get a character offset. The incremental decoder
        # leaves a code point split at the byte boundary pending, while the full decode below
        # supplies the complete code point when it is present in the lookahead.
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        char_limit = len(decoder.decode(raw[:_OUTPUT_LIMIT], final=False))
        cut = clean_cut(text, min(char_limit, len(text)), redact, keep="head")
        text = _redact_text(text[:cut], redact).strip()
        text += f"\n[output truncated after {_OUTPUT_LIMIT} bytes from this stream]"
    else:
        text = _redact_text(text, redact).strip()
    return text.strip()


def _render_joined(streams: list[str], display_limit: int | None, redact) -> str:
    """Join stream output and optionally apply the TUI's character display cap."""
    joined = "\n".join(filter(None, streams))
    if not joined:
        return ""
    if display_limit is None:
        return _redact_text(joined, redact).strip()

    limit = max(0, int(display_limit))
    # This order is intentional: clean_cut sees the original joined text, and the final
    # redaction pass catches spans that happen to cross the stdout/stderr join.
    return _redact_text(hidden_head(joined, limit, redact), redact).strip()


def _spawn_process(
    command: str, *, cwd: str, env: dict[str, str], in_slash_worker: bool
) -> tuple[subprocess.Popen, object | None]:
    """Spawn a quick command and return ``(Popen, optional Windows job)``."""
    kwargs: dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "shell": True,
        "cwd": cwd,
        "env": env,
    }
    if IS_WINDOWS:
        kwargs["creationflags"] = windows_hide_flags()
        if in_slash_worker:
            # The slash worker already owns the Windows job.  A second containment job is
            # unnecessary and can be rejected by nested-job policy on older Windows builds.
            return subprocess.Popen(command, **kwargs), None
        # The local runtime helper binds the shell before it can create descendants, then
        # closes the job on every return path below.
        from hermes_cli.local_runtime.processes import spawn_server

        return spawn_server(command, owned=False, **kwargs)
    if not in_slash_worker:
        # ``kill_process_tree`` can safely signal only a group led by this process.
        # detached-spawn: ok — awaited with a bounded timeout; cleanup kills the complete group.
        kwargs["process_group"] = 0
    return subprocess.Popen(command, **kwargs), None


def _close_job(job) -> None:
    if job is not None:
        with suppress(Exception):
            job.close()


def run_quick_command(
    command: str,
    timeout: float = 30,
    *,
    cwd: str | None = None,
    output_limit: int | None = None,
    in_slash_worker: bool = False,
) -> QuickCommandResult:
    """Run an operator-authored shell command with bounded output and process lifetime.

    ``cwd=None`` intentionally means this process's cwd.  Callers that have a logical terminal
    cwd must pass it only when that backend is local; a remote backend's path may not exist here.
    ``output_limit`` is a post-join character cap for display surfaces (the TUI uses 4000), while
    every individual stream is always bounded by ``_OUTPUT_LIMIT`` bytes.
    """
    if not isinstance(command, str):
        return QuickCommandResult(error="quick command must be a string")
    command = command.strip()
    if not command:
        return QuickCommandResult(error="empty command")

    try:
        from agent.redact import redact_sensitive_text
    except ImportError:
        return QuickCommandResult(error="quick command redaction is unavailable")
    try:
        from terminal_backends.local import build_subprocess_env

        env = build_subprocess_env()
        proc, job = _spawn_process(
            command, cwd=cwd or os.getcwd(), env=env, in_slash_worker=in_slash_worker)
    except Exception as exc:  # health: allow BLE001 -- spawn/setup failures become redacted user-facing errors
        return QuickCommandResult(error=_redact_text(str(exc), redact_sensitive_text))

    readers: list[threading.Thread] = []
    outputs = [
        _StreamState(bytearray()),
        _StreamState(bytearray()),
    ]
    completed = False
    returncode: int | None = None
    deadline = time.monotonic() + timeout
    try:
        for stream, output in zip((proc.stdout, proc.stderr), outputs):
            reader = spawn_context_thread(
                _capture_stream, args=(stream, output), name="quick-command-output")
            reader.start()
            readers.append(reader)
        for reader in readers:
            reader.join(timeout=max(0.0, deadline - time.monotonic()))
        if any(reader.is_alive() for reader in readers):
            raise subprocess.TimeoutExpired(command, timeout)
        returncode = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        completed = True
        for output in outputs:
            if error := output.error:
                raise error
        rendered = _render_joined(
            [_render_stream(output, redact_sensitive_text) for output in outputs],
            output_limit,
            redact_sensitive_text,
        )
        if returncode:
            return QuickCommandResult(
                returncode=returncode,
                error=rendered or f"command failed with exit code {returncode}",
            )
        return QuickCommandResult(output=rendered, returncode=returncode)
    except subprocess.TimeoutExpired:
        return QuickCommandResult(timed_out=True)
    except Exception as exc:  # health: allow BLE001 -- cleanup must turn all command failures into safe results
        return QuickCommandResult(error=_redact_text(str(exc), redact_sensitive_text))
    finally:
        if proc is not None and not completed:
            # Also runs on KeyboardInterrupt; cancellation must not orphan the command.
            kill_process_tree(proc)
            _close_job(job)
            with suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=1)
            drain_deadline = time.monotonic() + 1
            for reader in readers:
                reader.join(timeout=max(0.0, drain_deadline - time.monotonic()))
            # A reader owns its pipe; closing a pipe under a blocked read can hang.
            for stream in (proc.stdout, proc.stderr)[len(readers):]:
                if stream is not None:
                    with suppress(OSError, ValueError):
                        stream.close()
        else:
            _close_job(job)
