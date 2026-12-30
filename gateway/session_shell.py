"""Ink ``!cmd`` / ``{!cmd}`` on the shared owner: one captured shell command for a local session.

The legacy sidecar ran ``subprocess.run(cwd=os.getcwd())`` in its own process: on the owner that is
the daemon's directory (the install root for an auto-started one), not the session's launch cwd or
``-w`` worktree, and the sidecar's contract refused the ``session_id`` Ink sends (dokterdok N22).
Here the command runs for exactly one local session, in its frozen launch cwd, behind the same
hardline/dangerous-command refusal, with Hermes-managed secrets scrubbed from the child and the
output redacted before it crosses the wire. Nothing enters the transcript or the admission FIFO.
A Desktop plugin's generic ``host.request('shell.exec')`` names no session (#143503): that call
keeps the TUI gateway's session-less shape, running in the owner's cwd for a connection holding the
full interactive grant, never on a sandboxed terminal backend. Only an omitted or null ``session_id``
is session-less; an explicit empty string is a malformed session-bound call and is refused.
"""
import asyncio
from functools import partial
import json
import os
import subprocess

from persistence.core.errors import AuthorityRefusal

TIMEOUT_SECONDS = 30
_LOCAL_BACKENDS = frozenset({'', 'local'})


def handlers(connection):
    return {'shell.exec': partial(shell_exec, connection)}


def _refused(command):
    from approval.detection.patterns import detect_dangerous_command, detect_hardline_command
    # No prompt here, so anything the agent's gate would ask about is refused, including a command
    # the scanners could not read to the end (detect_dangerous_command reports that too).
    return detect_hardline_command(command)[0] or detect_dangerous_command(command)[0]


async def shell_exec(connection, ref, params):
    command = params.get('command')
    session_id = params.get('session_id')
    # Only omission or the declared null is the plugin's session-less call. ``''`` (or any other
    # value that is not a non-empty string) is a malformed session-bound one and stays refused: it
    # must not select the owner's directory.
    if (set(params) - {'session_id', 'profile', 'command'}
            or (session_id is not None and (not isinstance(session_id, str) or not session_id))
            or not isinstance(command, str) or not command.strip()):
        raise AuthorityRefusal('invalid_params')
    from gateway.session_busy_controls import authorize, authorize_unscoped
    authority = connection.authority
    if session_id:
        authorize(connection, ref, params, 'session:control')
    else:
        # A Desktop plugin has no session to name (#143503): the full interactive grant and the
        # profile scope gate the call, without a session to look up.
        authorize_unscoped(connection, ref, params)
    authority._require_admission_open()
    cwd = _session_cwd(authority, ref) if session_id else _owner_cwd(authority)
    # The scan is pure Python and takes seconds on some inputs (#140091), so it runs off the loop:
    # inline it stalled every session this owner serves. Admission can close while it runs.
    refused = await asyncio.to_thread(_refused, command)
    authority._require_admission_open()
    if refused:
        raise AuthorityRefusal('dangerous_command')
    return await asyncio.to_thread(_run, command, cwd)


def _session_cwd(authority, ref):
    """The local session's frozen launch cwd. A sandboxed terminal policy (docker, ssh, ...) is not
    the owner's host shell, so it is refused rather than run on the host behind the session's back,
    and the refusal names the backend so the client can say where the command would have run."""
    from gateway.session_local import authorize_local_source
    from gateway.session_policy import policy_for_source
    live = authority.sessions[ref.session_id]
    # Local terminal sessions only: an API, messaging or A2A session has no composer, and running
    # commands for it would be a remote-execution surface with no human at the keyboard.
    if authorize_local_source(authority.runner, live.source) is not True:
        raise AuthorityRefusal('permission_denied')
    policy = policy_for_source(authority.runner, live.source)
    if policy is None:
        raise AuthorityRefusal('permission_denied')
    _require_host_backend(json.loads(policy.terminal_json).get('TERMINAL_ENV'))
    return policy.cwd


def _owner_cwd(authority):
    """A plugin's call names no session, so it runs in the owner's cwd, as it did in the TUI
    gateway's own ``shell.exec`` before #106742 routed plugin RPCs here. Host shell only, and the
    backend is the target profile's own: a routed profile's policy is built from its files as a
    session freezes it (``build_profile_terminal_scope``), never this process's ambient one, while
    the launch profile keeps the bridged ambient read. An unreadable policy is a refusal, not an
    exception out of the dispatch boundary. ``process_cwd`` reads a cwd the process has outlived (a
    deleted worktree or temp dir) as ``""``, which ``_run`` already answers as ``cwd_unavailable``."""
    from pathlib import Path

    from agent.runtime_cwd import process_cwd
    from hermes_constants import get_hermes_home
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable, build_profile_terminal_scope
    try:
        if Path(authority.profile_id).resolve() == Path(get_hermes_home()).resolve():
            from terminal_backends.config import _tenv
            from tools.terminal_tool import _ensure_terminal_env_bridged
            _ensure_terminal_env_bridged()
            backend = _tenv('TERMINAL_ENV', 'local')
        else:
            backend = build_profile_terminal_scope(authority.profile_id).get('TERMINAL_ENV')
    except TerminalPolicyUnavailable as exc:
        raise AuthorityRefusal('storage_unavailable', field='terminal',
                               detail='the profile terminal policy cannot be read') from exc
    _require_host_backend(backend)
    return process_cwd()


def _require_host_backend(name):
    backend = str(name or '').strip().lower()
    if backend not in _LOCAL_BACKENDS:
        raise AuthorityRefusal('unsupported_terminal_backend', field='terminal.backend', detail=backend)


def _run(command, cwd):
    from agent.redact import redact_sensitive_text
    from hermes_cli._subprocess_compat import windows_hide_flags
    from terminal_backends.local import build_subprocess_env
    # shell=True keeps the user-facing !cmd grammar (pipes, redirects); the child never inherits
    # credentials the long-lived owner holds, nor a launch profile's .env residue in a routed one.
    if not os.path.isdir(cwd):  # a deleted checkout / worktree: never fall back to the owner's cwd
        raise AuthorityRefusal('cwd_unavailable')
    env = build_subprocess_env(strip_launch_profile=True)
    try:
        result = subprocess.run(command, cwd=cwd, shell=True, env=env, capture_output=True,  # noqa: S602 -- !cmd typed by the session's human, behind the hardline/dangerous-command refusal
                                text=True, encoding='utf-8', errors='replace', timeout=TIMEOUT_SECONDS,
                                stdin=subprocess.DEVNULL, creationflags=windows_hide_flags(), check=False)
    except subprocess.TimeoutExpired:
        raise AuthorityRefusal('command_timeout') from None
    except OSError:
        raise AuthorityRefusal('command_failed') from None
    # Redact before tailing so a credential crossing the slice boundary cannot survive as fragments.
    stdout = redact_sensitive_text(result.stdout or '', force=True, redact_url_credentials=True)[-4000:]
    stderr = redact_sensitive_text(result.stderr or '', force=True, redact_url_credentials=True)[-2000:]
    return {'stdout': stdout, 'stderr': stderr, 'code': result.returncode}
