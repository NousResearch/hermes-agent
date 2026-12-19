"""In-app sign-in for external-process (agent CLI) providers: Hermes runs the CLI's own login for the user.

A provider profile declaring ``login_args`` (its CLI's sign-in argv tail) gets a Sign in button on its
Accounts card instead of only a command to paste into a terminal. ``start`` spawns ``<cli> <login_args>`` on
the gateway host, the machine whose CLI later serves requests, so the login lands where they read it. The
session relays what the user needs to finish it:

- the sign-in URL the CLI prints, and the one it hands its browser opener: ``BROWSER`` points at a
  recorder, so the CLI opens no browser on the gateway host and the app opens one page where the user is
  (the loopback-callback URL when the app runs on that host, else the printed one);
- a code the user pastes back (``submit`` writes it to the CLI's stdin) when the CLI asks for one;
- completion is the CLI's exit status. Hermes never reads or stores the CLI's tokens; the CLI keeps them.

The CLI runs with the profile's scrubbed env plus the profile's ``login_env()`` assignments (the env its own
sign-in needs, the same the sign-in hints print).

``login_dir_env_var`` adds accounts: the same login against a fresh directory under the profile's home,
then the profile's ``auth_handler("add")`` with that directory, the row ``hermes auth add`` makes. Every
step runs in the owning profile's scope: the directory, the plugin's login env and the pool row are its.
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from agent.memory_provider import spawn_context_thread
from hermes_cli.process_identity import release_process_group_once_empty, spawn_owned
from hermes_cli.web_deps import late
from hermes_cli.web_server_oauth import _new_oauth_session, _oauth_sessions_lock, _start_poller

_log = logging.getLogger("hermes_cli.web_server")

_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")

FLOW = "cli_login"
PRIMARY = "primary"   # the profile's own login, not a pool row
NEW = "new"           # a fresh login directory joining the pool
_EXPIRES_IN = 15 * 60
_OUTPUT_CAP = 16_384
# The managed login directories live here, per provider, under the owning profile's home.
LOGIN_DIRS = "cli-logins"
_ANSI = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[A-Za-z]")
_URL = re.compile(r"https?://[^\s'\"<>]+")
# One account joins a pool at a time: the plugin numbers rows from the pool it reads, and the row an add made is
# told apart from the pool before it.
_ADD_LOCK = threading.Lock()


def cli_login_profile(provider_id: str):
    """The registered external-process profile whose CLI declares a sign-in (``login_args``), or None."""
    from providers import get_provider_profile
    prof = get_provider_profile(provider_id)
    if prof is None or prof.auth_type != "external_process" or not tuple(getattr(prof, "login_args", ()) or ()):
        return None
    return prof


def card_extras(provider_id: str) -> dict[str, Any]:
    """An external-process card's extras: ``cli_missing`` (the install sentence) when its CLI resolves nowhere, so
    the app stops at the pick and saves nothing; ``cli_login`` (``{"accounts": bool}``) when the app can sign in."""
    from hermes_cli.auth import get_external_process_provider_status
    from hermes_cli.auth_external_process import missing_command_message
    from providers import get_provider_profile
    extras: dict[str, Any] = {}
    prof = get_provider_profile(provider_id)
    if prof is None or prof.auth_type != "external_process":
        return extras
    # Core's own availability verdict: a resolving binary or an acp+tcp:// endpoint (incl. one from base_url_env_var).
    if not get_external_process_provider_status(provider_id).get("configured"):
        extras["cli_missing"] = missing_command_message(prof, provider_id)
    if cli_login_profile(provider_id) is not None:
        extras["cli_login"] = {"accounts": bool(getattr(prof, "login_dir_env_var", ""))}
    return extras


def _login_root(provider_id: str) -> Path:
    from hermes_constants import get_hermes_home
    return get_hermes_home() / LOGIN_DIRS / provider_id


def _login_env(prof, login_dir: Optional[str]) -> dict[str, str]:
    """The scrubbed env of this profile, plus what the profile's own sign-in needs (``login_env()``: e.g. its
    configured login directory), plus ``login_dir`` for another account, which wins."""
    from terminal_backends.local import build_subprocess_env
    env = build_subprocess_env(strip_launch_profile=True)
    hook = getattr(prof, "login_env", None)
    env.update(hook() if callable(hook) else {})
    if login_dir:
        env[prof.login_dir_env_var] = login_dir
    return env


def _browser_recorder(workdir: Path) -> tuple[str, Path]:
    """A ``BROWSER`` program that writes the URL it is asked to open into a file instead of opening it."""
    record = workdir / "browser-url"
    script = workdir / "record-browser-url"
    script.write_text(f'#!/bin/sh\nprintf "%s\\n" "$1" >> {shlex.quote(str(record))}\n', encoding="utf-8")
    script.chmod(0o700)
    return str(script), record


def _pool_entry(provider_id: str, entry_id: str):
    from agent.credential_pool import load_pool
    return next((e for e in load_pool(provider_id).entries() if e.id == entry_id), None)


def _target(prof, provider_id: str, account: str) -> tuple[Optional[str], bool]:
    """``(login_dir, created)`` for the account being signed in, under the caller's profile scope."""
    if account == PRIMARY:
        return None, False
    if not prof.login_dir_env_var:
        raise HTTPException(400, f"{provider_id} keeps one login per profile; it cannot add accounts")
    if account == NEW:
        root = _login_root(provider_id)
        root.mkdir(parents=True, exist_ok=True)
        # Atomic: two adds started together each get their own folder.
        return tempfile.mkdtemp(prefix="account-", dir=root), True
    entry = _pool_entry(provider_id, account)
    login_dir = str((entry.extra or {}).get("login_dir") or "") if entry is not None else ""
    if not login_dir or not os.path.isdir(login_dir):
        raise HTTPException(404, "That account has no sign-in folder Hermes can use")
    return login_dir, False


def _spawn(prof, provider_id: str, account: str) -> dict[str, Any]:
    """Resolve the CLI and spawn its login in the caller's profile scope; the session's private fields."""
    from hermes_cli._subprocess_compat import IS_WINDOWS, windows_hide_flags
    from hermes_cli.auth_external_process import external_process_command_and_path, missing_command_message

    # Core's launch resolution: a pinned override that points nowhere falls back to the profile's command.
    command, binary = external_process_command_and_path(prof)
    if not binary:
        raise HTTPException(400, missing_command_message(prof, provider_id))
    login_dir, created = _target(prof, provider_id, account)
    try:
        env = _login_env(prof, login_dir)
    except Exception as exc:  # the plugin refuses this profile's sign-in (e.g. its logins are isolated)
        if created and login_dir:
            shutil.rmtree(login_dir, ignore_errors=True)
        raise HTTPException(400, str(exc) or "This profile cannot sign in here") from exc
    workdir = Path(tempfile.mkdtemp(prefix="hermes-cli-login-"))
    record = None
    if not IS_WINDOWS:
        env["BROWSER"], record = _browser_recorder(workdir)
    argv = [binary, *(str(part) for part in prof.login_args)]
    try:
        # Owned: a gateway that dies mid sign-in takes the waiting CLI (and its loopback listener) with it,
        # instead of leaving it orphaned until its own timeout. Its own group, so a cancel stops what it started.
        proc = spawn_owned(argv, purpose="cli-sign-in", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, env=env, cwd=str(workdir),
                           **({"creationflags": windows_hide_flags()} if IS_WINDOWS else {}))
    except OSError as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        if created and login_dir:
            shutil.rmtree(login_dir, ignore_errors=True)
        raise HTTPException(400, f"Could not start `{command}`: {exc.strerror or exc}") from exc
    return {"_proc": proc, "_workdir": workdir, "_record": record, "_login_dir": login_dir, "_created": created,
            "_output": "", "_reply": None, "account": account, "auth_url": None, "callback_url": None}


async def start(provider_id: str, profile: Optional[str], account: Optional[str]) -> dict[str, Any]:
    """Spawn the CLI's sign-in for ``account`` (PRIMARY, NEW or a pool row id) and return the /start body."""
    import asyncio

    account = (account or "").strip() or PRIMARY

    def _begin():
        with _profile_scope(profile):
            prof = cli_login_profile(provider_id)
            if prof is None:
                raise HTTPException(400, f"{provider_id} has no sign-in Hermes can run")
            return _spawn(prof, provider_id, account)

    fields = await asyncio.to_thread(_begin)
    sid, sess = _new_oauth_session(provider_id, FLOW, profile=profile)
    with _oauth_sessions_lock:
        sess.update(fields, expires_at=time.time() + _EXPIRES_IN)
    spawn_context_thread(_read_output, args=(sess,), name=f"cli-login-out-{sid[:6]}").start()
    _start_poller(_wait_for_exit, sid, prefix="cli-login")
    return {"session_id": sid, "flow": FLOW, "account": account, "expires_in": _EXPIRES_IN, "poll_interval": 1}


def _read_output(sess: dict[str, Any]) -> None:
    """Collect the CLI's output (a prompt has no newline, so raw reads) and pick out its sign-in URL."""
    stream = sess["_proc"].stdout
    while chunk := os.read(stream.fileno(), 4096):
        text = _ANSI.sub("", chunk.decode("utf-8", errors="replace"))
        with _oauth_sessions_lock:
            sess["_output"] = (sess["_output"] + text)[-_OUTPUT_CAP:]
            if sess["_reply"] is not None:
                sess["_reply"] = (sess["_reply"] + text)[-_OUTPUT_CAP:]
            _take_url(sess, ended=False)
    with _oauth_sessions_lock:
        _take_url(sess, ended=True)


def _take_url(sess: dict[str, Any], *, ended: bool) -> None:
    """Publish the first URL once something follows it (a read may end mid-URL) or the output ended."""
    match = _URL.search(sess["_output"]) if sess["auth_url"] is None else None
    if match is not None and (ended or match.end() < len(sess["_output"])):
        sess["auth_url"] = match.group(0)


def refresh(sess: dict[str, Any]) -> None:
    """Pick up the URL the CLI handed ``BROWSER``. Caller holds ``_oauth_sessions_lock``."""
    record = sess.get("_record")
    if sess.get("callback_url") or record is None:
        return
    with contextlib.suppress(OSError):
        line = record.read_text(encoding="utf-8-sig").strip().splitlines()
        if line and _URL.fullmatch(line[0].strip()):
            sess["callback_url"] = line[0].strip()


def poll_fields(sess: dict[str, Any]) -> dict[str, Any]:
    """The cli_login keys of a /poll body. Caller holds ``_oauth_sessions_lock``."""
    refresh(sess)
    return {"account": sess.get("account"), "auth_url": sess.get("auth_url"), "callback_url": sess.get("callback_url"),
            "cli_message": _last_line(sess.get("_reply") or "") or None}


def submit(sess: dict[str, Any], code: str) -> dict[str, Any]:
    """Type a pasted code into the CLI's prompt."""
    proc = sess["_proc"]
    code = code.strip()
    if not code or proc.poll() is not None or proc.stdin is None:
        raise HTTPException(409, "The sign-in is no longer waiting for a code")
    try:
        with _oauth_sessions_lock:
            sess["_reply"] = ""  # what the CLI answers to this code (a rejection keeps it waiting)
        proc.stdin.write(code.encode("utf-8") + b"\n")
        proc.stdin.flush()
    except OSError as exc:
        raise HTTPException(409, "The sign-in is no longer waiting for a code") from exc
    return {"ok": True, "status": "pending"}


def close(sess: dict[str, Any]) -> None:
    """Stop a cancelled sign-in's CLI (best effort); the waiter cleans up after it."""
    from hermes_cli._subprocess_compat import kill_process_tree
    proc = sess.get("_proc")
    if proc is not None and proc.poll() is None:
        kill_process_tree(proc)


def _last_line(text: str) -> str:
    """The CLI's last line that says something, minus URLs (they carry the sign-in state) and its prompt."""
    for line in reversed(_URL.sub("", text).splitlines()):
        said = re.sub(r"^[^\n>]*>\s*", "", line).strip() if ">" in line else line.strip()
        if said and not said.endswith((":", "…")):
            return said[:300]
    return ""


def _failure(sess: dict[str, Any], returncode: Optional[int]) -> str:
    if returncode is None:
        return "The sign-in timed out. Start it again."
    return _last_line(sess.get("_output") or "") or f"The sign-in did not finish (exit code {returncode})."


def _wait_for_exit(session_id: str) -> None:
    with _oauth_sessions_lock:
        from hermes_cli.web_server_oauth import _oauth_sessions
        sess = _oauth_sessions.get(session_id)
    if not sess:
        return
    proc: subprocess.Popen = sess["_proc"]
    returncode = None
    try:
        while time.time() < sess["expires_at"] and not sess.get("cancelled"):
            with contextlib.suppress(subprocess.TimeoutExpired):
                returncode = proc.wait(timeout=0.5)
                break
        close(sess)
        release_process_group_once_empty(proc.pid, proc=proc)
        if sess.get("cancelled"):
            outcome = {"status": "cancelled"}
        elif returncode == 0:
            outcome = _finish(sess)
        else:
            outcome = {"status": "error", "error_message": _failure(sess, returncode)}
    except Exception as exc:  # health: allow BLE001 -- the waiter thread has no caller; the app reads the error
        _log.exception("cli sign-in for %s failed (session=%s)", sess["provider"], session_id)
        outcome = {"status": "error", "error_message": str(exc)}
    if outcome["status"] != "approved" and sess.get("_created"):
        shutil.rmtree(sess["_login_dir"], ignore_errors=True)
    shutil.rmtree(sess["_workdir"], ignore_errors=True)
    with _oauth_sessions_lock:
        sess.update(outcome)
    _log.info("oauth/cli: %s sign-in ended %s (session=%s)", sess["provider"], outcome["status"], session_id)


def _finish(sess: dict[str, Any]) -> dict[str, Any]:
    """The CLI exited 0: a new directory joins the pool, a signed-out row rejoins rotation."""
    from agent.credential_pool import STATUS_DEAD, load_pool

    provider, account = sess["provider"], sess["account"]
    with _profile_scope(sess.get("profile")):
        # Cancel can run while the waiter is blocked on the profile lock.
        if sess.get("cancelled"):
            return {"status": "cancelled"}
        if account == NEW:
            return _add_account(provider, sess["_login_dir"])
        if account != PRIMARY:
            pool = load_pool(provider)
            entry = next((e for e in pool.entries() if e.id == account), None)
            if entry is not None and entry.last_status == STATUS_DEAD:
                pool.reset_status(entry.id)
    return {"status": "approved"}


def _add_account(provider: str, login_dir: str) -> dict[str, Any]:
    """Hand the signed-in directory to the profile's ``hermes auth add`` and remember where it lives."""
    with _ADD_LOCK:
        return _add_account_locked(provider, login_dir)


def _add_account_locked(provider: str, login_dir: str) -> dict[str, Any]:
    from agent.credential_pool import load_pool
    from hermes_cli.auth_plugin_providers import dispatch_plugin_auth

    before = {e.id for e in load_pool(provider).entries()}
    # ``keep_profile_login``: this adds ANOTHER account, so a handler whose first row would replace the profile's
    # own login keeps that login in the pool too.
    args = argparse.Namespace(provider=provider, api_key=login_dir, label=None, priority=None, auth_type=None,
                              keep_profile_login=True)
    try:
        if not dispatch_plugin_auth("add", args, provider):
            return {"status": "error", "error_message": f"{provider} cannot add accounts (no auth_handler)"}
    except SystemExit as exc:
        return {"status": "error", "error_message": str(exc.code or "The account was not added.")}
    pool = load_pool(provider)
    new = [e for e in pool.entries() if e.id not in before]
    # The handler may pool the profile's own login first (``keep_profile_login``): the added account is the row
    # that records this folder, else the only new row.
    added = next((e for e in new if (e.extra or {}).get("login_dir") == login_dir), None)
    if added is None and len(new) == 1:
        added = new[0]
        pool.set_extra(added.id, login_dir=login_dir)
    if added is None:
        return {"status": "error", "error_message": "The account was not added."}
    return {"status": "approved", "entry_id": added.id}


def account_rows(provider_id: str) -> list[dict[str, Any]]:
    """The profile's pooled accounts for ``provider_id`` with their state, under the caller's scope."""
    from agent.credential_pool import STATUS_DEAD, STATUS_EXHAUSTED, load_pool

    pool = load_pool(provider_id)
    current = pool.peek()
    now = time.time()
    rows = []
    for entry in pool.entries():
        reset = float(entry.last_error_reset_at or 0)
        if entry.last_status == STATUS_DEAD:
            state = "signed_out"
        elif entry.last_status == STATUS_EXHAUSTED and reset > now:
            state = "rate_limited"
        else:
            state = "active" if current is not None and current.id == entry.id else "ready"
        login_dir = str((entry.extra or {}).get("login_dir") or "")
        rows.append({"id": entry.id, "label": entry.label, "state": state,
                     "reset_at": reset if state == "rate_limited" else None,
                     "can_sign_in": bool(login_dir) and os.path.isdir(login_dir)})
    return rows


def remove_account(provider_id: str, entry_id: str) -> bool:
    """Take one row out of the pool; a sign-in folder Hermes made for it goes with it. Caller's scope."""
    from agent.credential_pool import load_pool

    pool = load_pool(provider_id)
    index = next((i for i, e in enumerate(pool.entries(), start=1) if e.id == entry_id), None)
    removed = pool.remove_index(index) if index is not None else None
    if removed is None:
        return False
    from hermes_cli.auth_commands import release_removed_source
    # A seeded or env-backed row comes back on the next load unless its source is cleaned up and suppressed.
    for line in release_removed_source(provider_id, removed):
        _log.info("oauth/cli: %s", line)
    login_dir = str((removed.extra or {}).get("login_dir") or "")
    root = _login_root(provider_id).resolve()
    if login_dir and Path(login_dir).resolve().parent == root:
        shutil.rmtree(login_dir, ignore_errors=True)
    return True


__all__ = ["FLOW", "NEW", "PRIMARY", "account_rows", "card_extras", "cli_login_profile", "close", "poll_fields",
           "remove_account", "start", "submit"]
