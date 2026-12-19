"""CLI handlers for the ``hermes proxy`` subcommand."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import secrets
import stat
import sys
import tempfile
from pathlib import Path
from typing import Any

from hermes_cli.config import get_env_value
from hermes_cli.proxy.adapters import ADAPTERS, get_adapter
from hermes_cli.proxy.server import (
    AIOHTTP_AVAILABLE, ALLOWED_ORIGINS_ENV, DEFAULT_HOST, DEFAULT_PORT, PROXY_TOKEN_ENV,
    PublicationError, parse_allowed_origins, proxy_token_is_sendable, run_server,
)
from hermes_cli.home_data_layout import PROXY_TOKEN_FILE  # under HERMES_HOME, owner-only
from hermes_constants import display_hermes_home, get_hermes_home

logger = logging.getLogger(__name__)
_TOKEN_FILE_MAX = 4096  # bytes; a published token is far shorter


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _stderr_is_terminal() -> bool:
    try:
        return sys.stderr.isatty()
    except (AttributeError, ValueError):  # no stderr (pythonw), a wrapper without isatty, or a closed one
        return False


def _write_token_file(path: Path, token: str) -> None:
    """Publish ``token`` at ``path`` owner-only without following whatever is already there.

    ``mkstemp`` creates the temp file 0600 with O_EXCL beside ``path``; ``os.replace`` then swaps
    the directory entry itself, so a symlink planted at ``path`` is replaced, never written through.
    The ``.tmp`` suffix is what profile export and clone already skip, so a staging file left by a
    kill never ships.
    """
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:  # LF on every OS
            handle.write(token + "\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _reusable_token(path: Path) -> str | None:
    """The token an earlier or still-running listener of this profile published at ``path``, if it
    can be trusted: a regular file (a link is not followed), owner-only and owned by this account
    on POSIX, holding a token clients can send. Anything else gets a fresh token published over it."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
                     | getattr(os, "O_NONBLOCK", 0))  # a FIFO with no writer must not block the start
    except OSError:
        return None
    st = os.fstat(fd)  # before fdopen, which raises IsADirectoryError for a directory
    if not stat.S_ISREG(st.st_mode) or (hasattr(os, "getuid") and (st.st_uid != os.getuid() or st.st_mode & 0o077)):
        os.close(fd)
        return None
    with os.fdopen(fd, "rb") as handle:
        raw = handle.read(_TOKEN_FILE_MAX + 1)
    if len(raw) > _TOKEN_FILE_MAX:  # a longer file is not a token; never reuse a prefix of it
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    # One line ending, LF or CRLF (a Windows editor's or an older Windows writer's save).
    token = text[:-2] if text.endswith("\r\n") else text.removesuffix("\n")
    return token if proxy_token_is_sendable(token) else None


def provider_env_path(provider: str) -> Path:
    """``<HERMES_HOME>/proxy-<provider>.env`` — provider-scoped env for ``hermes proxy start``.

    Path home comes from ``get_hermes_home()`` (``HERMES_HOME`` when set, else the per-OS default
    ``~/.hermes``), so the same file name works on Linux, macOS and Windows.
    """
    return get_hermes_home() / f"proxy-{provider}.env"


def load_provider_env(provider: str) -> dict[str, str]:
    """Apply ``proxy-<provider>.env`` to this process environment; existing vars win.

    Parsed with Hermes's own .env tokenizer (``export`` prefix, comments, quotes, BOM/CRLF) so
    the file behaves identically on every OS and needs no shell or systemd ``EnvironmentFile``.
    Returns the key/values actually applied to ``os.environ``.
    """
    path = provider_env_path(provider)
    if not path.is_file():
        return {}
    from hermes_cli.profile_env import load_env_file

    applied: dict[str, str] = {}
    for key, value in load_env_file(path).items():
        if key in os.environ:
            continue
        os.environ[key] = value
        applied[key] = value
    return applied


def cmd_proxy_start(args: Any) -> int:
    """Run the proxy server in the foreground."""
    if not AIOHTTP_AVAILABLE:
        _err("hermes proxy requires aiohttp. Run `hermes setup` to install it.")
        return 1
    provider = getattr(args, "provider", None) or "nous"
    try:
        adapter = get_adapter(provider)
    except ValueError as exc:
        _err(f"Error: {exc}")
        return 2
    env_path = provider_env_path(adapter.name)
    applied_env = load_provider_env(adapter.name)
    if not adapter.is_authenticated():
        auth_hint = getattr(adapter, "auth_hint", f"hermes auth add {adapter.name}")
        _err(f"Not logged into {adapter.display_name}. Run `{auth_hint}` first.")
        return 2
    from hermes_cli.url_utils import format_url_host

    host = getattr(args, "host", None) or DEFAULT_HOST
    port = getattr(args, "port", None) or DEFAULT_PORT
    # Any local account can reach a loopback port, so callers must present a token only the
    # operator's account can read: the pinned .env value (read through the profile's secret
    # scope), else the one this profile already published (so every listener of the profile
    # accepts what the file says), else a fresh one.
    pinned = get_env_value(PROXY_TOKEN_ENV) or ""
    if pinned and not proxy_token_is_sendable(pinned):
        _err(f"Error: {PROXY_TOKEN_ENV} has leading or trailing whitespace, is only whitespace, or "
             f"contains a control (such as a line break) or non-ASCII character; clients could not send "
             f"it as-is. Fix it in {display_hermes_home()}/.env or unset it.")
        return 2
    token_path = get_hermes_home() / PROXY_TOKEN_FILE
    shown_path = f"{display_hermes_home()}/{PROXY_TOKEN_FILE}"
    reused = None if pinned else _reusable_token(token_path)
    proxy_token = pinned or reused or secrets.token_urlsafe(32)
    origin = (f"pinned by {PROXY_TOKEN_ENV}; also in {shown_path}" if pinned else
              f"reused from {shown_path}; delete that file to rotate it" if reused else
              f"minted; also in {shown_path}, reused until that file is deleted")

    allowed_origins = parse_allowed_origins(get_env_value(ALLOWED_ORIGINS_ENV))

    def publish() -> None:  # only once bound: a failed start must not replace a running proxy's token
        _write_token_file(token_path, proxy_token)  # a reused token is rewritten identically
        # A journal or redirected log can be readable by other accounts; only a terminal shows the key.
        shown_key = proxy_token if _stderr_is_terminal() else f"(not printed: stderr is not a terminal; read {shown_path})"
        origins_note = (f"\n  Desktop origins allowed: {', '.join(allowed_origins)}"
                        if allowed_origins else "")
        env_note = (f"\n  Provider env:  {env_path} ({len(applied_env)} applied)"
                    if env_path.is_file() else "")
        _err(
            f"Hermes proxy for {adapter.display_name}\n"
            f"  Listening on:  http://{format_url_host(host)}:{port}/v1\n"
            f"  Forwarding to: (resolved per-request from your subscription)\n"
            f"  API key:       {shown_key}\n"
            f"                 ({origin})"
            f"{env_note}"
            f"{origins_note}\n"
            f"\n"
            f"Press Ctrl+C to stop."
        )

    try:
        asyncio.run(run_server(adapter, host=host, port=port, proxy_token=proxy_token,
                               on_listening=publish, allowed_origins=allowed_origins))
    except KeyboardInterrupt:
        _err("\nproxy: stopped")
    except PublicationError as exc:
        _err(f"proxy: stopped: could not publish the API key to "
             f"{display_hermes_home()}/{PROXY_TOKEN_FILE}: {exc}")
        return 1
    except OSError as exc:
        _err(f"proxy: failed to bind {host}:{port}: {exc}")
        return 1
    return 0


def cmd_proxy_status(args: Any) -> int:
    """Print the status of each configured upstream adapter."""
    print("Hermes proxy upstream adapters\n")
    width = max((len(name) for name in ADAPTERS), default=8)
    for name in sorted(ADAPTERS):
        tag = f"[{name:<{width}}]"
        adapter = get_adapter(name)
        if not adapter.is_authenticated():
            print(f"  {tag} {adapter.display_name} — not logged in")
            continue
        try:
            cred = adapter.get_credential()
        except Exception as exc:
            print(f"  {tag} {adapter.display_name} — credentials need attention ({exc})")
            continue
        expires = f" (bearer expires {cred.expires_at})" if cred.expires_at else ""
        print(f"  {tag} {adapter.display_name} — ready{expires}")
    print("\nStart the proxy with: hermes proxy start [--provider <name>]")
    return 0


def cmd_proxy_list_providers(args: Any) -> int:
    """List available proxy upstream providers."""
    print("Available proxy upstream providers:")
    width = max((len(name) for name in ADAPTERS), default=0)
    for name in sorted(ADAPTERS):
        adapter = get_adapter(name)
        print(f"  {name:<{width}}  — {adapter.display_name}")
    return 0


_SUBCOMMANDS = {
    "start": cmd_proxy_start,
    "status": cmd_proxy_status,
    "providers": cmd_proxy_list_providers,
    "list": cmd_proxy_list_providers,
}


def cmd_proxy(args: Any) -> int:
    """Dispatch ``hermes proxy <subcommand>``; no/unknown subcommand prints the short help."""
    handler = _SUBCOMMANDS.get(getattr(args, "proxy_command", None))
    if handler is not None:
        return handler(args)
    _err(
        "hermes proxy — local OpenAI-compatible proxy that attaches your\n"
        "OAuth-authenticated provider credentials to outbound requests.\n"
        "\n"
        "Subcommands:\n"
        "  hermes proxy start [--provider <name>] [--host 127.0.0.1] [--port 8645]\n"
        "      Run the proxy in the foreground.\n"
        "  hermes proxy status\n"
        "      Show which upstream adapters are ready.\n"
        "  hermes proxy providers\n"
        "      List available upstream providers.\n"
    )
    return 0


__all__ = ["cmd_proxy", "cmd_proxy_list_providers", "cmd_proxy_start", "cmd_proxy_status"]
