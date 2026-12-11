"""The browser-hosted Desktop (Webapp) on the gateway's own HTTP listener.

``webapp.enabled`` in the gateway home's ``config.yaml`` turns it on. The gateway then binds its one
listener to ``webapp.host``/``webapp.port`` (a stable port, so the browser's URL survives restarts) and
its dashboard mount serves the Webapp bundle. ``webapp.host`` is ``127.0.0.1``, ``::1`` or ``localhost``
(the binds the sign-in gate leaves local-only), a wildcard (``0.0.0.0``/``::``) or one literal IP address
of this machine (a LAN or Tailscale address, as ``hermes dashboard --host`` took it). A wildcard or a
specific address is gated by dashboard sign-in like any non-loopback listener. A specific address also
gets a loopback socket on the same port, behind the same sign-in, so native clients keep a loopback
origin (:func:`loopback_companion`).
``webapp.public_url`` is the address a reverse proxy or tunnel serves the Webapp at: it engages the same
sign-in on a loopback bind, and ``dashboard.public_url`` (``hermes dashboard``'s) never applies here.
Native clients (Desktop, the CLI, Ink) dial the loopback address this module derives from the bind.

The browser's credential is the dashboard session token. With the Webapp on, the gateway keeps that
token in a user-only file in its home, so open tabs keep working across a gateway restart; signing out
replaces the file.
"""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
import ipaddress
import logging
import os
import re
import secrets
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 9120
TOKEN_PATH = Path("webapp") / "session-token"
# secrets.token_urlsafe(32); the launch page refuses any other shape.
_TOKEN_FORMAT = re.compile(r"[A-Za-z0-9_-]{43}")
_DECIMAL_PORT = re.compile(r"0*[1-9][0-9]{0,4}", re.ASCII)
HOST_CHOICES = "127.0.0.1, ::1, localhost, 0.0.0.0, :: or one IP address of this machine"
_LISTEN_OVERRIDE: ContextVar[tuple[str, int] | None] = ContextVar("_listen_override", default=None)


class ListenAddressError(ValueError):
    """``--listen`` is malformed or uses an unsupported host or port."""


@dataclass(frozen=True)
class WebappSettings:
    enabled: bool = False
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    #: ``webapp.public_url``: the address a reverse proxy or tunnel serves the Webapp at, or "" for none.
    public_url: str = ""
    #: Why a ``webapp:`` block that asks for the Webapp keeps it off (it cannot be used), else None.
    reason: str | None = None

    @property
    def bind(self) -> tuple[str, int]:
        """The listener's bind address: the configured one with the Webapp on, else a private
        loopback listener on an ephemeral port (main's default)."""
        return (self.host, self.port) if self.enabled else (DEFAULT_HOST, 0)


@dataclass(frozen=True)
class WebappMount:
    """What the gateway's dashboard mount needs to serve the Webapp: the built bundle, the home
    whose browser credential it uses and the Webapp's own public URL ("" for none; None falls back
    to ``dashboard.public_url`` on runtime ``--listen`` overrides)."""
    dist: Path
    home: Path
    public_url: str | None = ""


def _config_document(home: Path) -> dict:
    """*home*'s config: the merged one (managed overlay, ``${ENV}`` expansion) for this process's own
    home, which is always the case in the gateway; otherwise that home's file as written under the
    administrator's managed overlay (machine-wide, so that home's gateway applies it too), which
    ``hermes webapp`` reads about the gateway it targets, before asking that gateway itself."""
    from hermes_cli.config import load_config_readonly, read_user_config_raw
    from hermes_cli.managed_scope import apply_managed_overlay
    from hermes_constants import get_hermes_home
    try:
        own = home.resolve() == Path(get_hermes_home()).resolve()
    except OSError:
        own = False
    return load_config_readonly() if own else apply_managed_overlay(read_user_config_raw(home / "config.yaml"))


def webapp_settings(home, *, document: dict | None = None) -> WebappSettings:
    """``webapp:`` from *home*'s config. A missing, unreadable or malformed block reads as off, so a
    typo never exposes the listener; a block that cannot be used carries the reason in ``reason``.
    A present block's valid ``host``, ``port`` and ``public_url`` are read whether or not it turns
    the Webapp on (an invalid one reads as the default), so Web Access shows and registers the
    address the gateway will bind. *document*: the config to judge instead of reading *home*'s (a
    caller that resolved it without the side effects of ``load_config``)."""
    path = Path(home) / "config.yaml"
    from ruamel.yaml.error import YAMLError

    def off(reason: str, configured: WebappSettings = WebappSettings()) -> WebappSettings:
        logger.warning("Webapp stays off: %s", reason)
        return replace(configured, reason=reason)

    try:
        document = _config_document(Path(home)) if document is None else document
    except (OSError, ValueError, YAMLError) as exc:  # the gateway's own config load reports it
        return off(f"{path} could not be read ({exc})")
    block = document.get("webapp") if isinstance(document, dict) else None
    if block is None:
        return WebappSettings()
    if not isinstance(block, dict):
        return off(f"webapp in {path} must be a mapping")
    host, port, public_url = _configured_address(block)
    configured = WebappSettings(host=host or DEFAULT_HOST, port=port or DEFAULT_PORT, public_url=public_url or "")
    enabled = block.get("enabled", False)
    if enabled is False:
        return configured
    if enabled is not True:
        return off(f"webapp.enabled must be true or false in {path}", configured)
    if host is None:
        return off(f"webapp.host must be {HOST_CHOICES} in {path}", configured)
    if port is None:
        return off(f"webapp.port must be a port number (1-65535) in {path}", configured)
    if public_url is None:
        return off(f"webapp.public_url must be an http:// or https:// address with no credentials, "
                   f"query or fragment in {path}", configured)
    return replace(configured, enabled=True)


def configured_port(value: object) -> int | None:
    """Read a config port, including decimal text produced by environment expansion."""
    if isinstance(value, str) and _DECIMAL_PORT.fullmatch(value):
        value = int(value.lstrip("0"))
    return value if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535 else None


def _configured_address(block: dict) -> tuple[str | None, int | None, str | None]:
    """The block's ``(host, port, public_url)``, each None when invalid (``public_url`` is "" when
    unset): the host canonical and local-only, a wildcard or one specific address
    (:func:`_specific_address`), the port 1-65535, the URL as :func:`_public_url` reads it."""
    host = block.get("host", DEFAULT_HOST)
    host = _canonical_host(_bare_host(host)) if isinstance(host, str) else None
    port = configured_port(block.get("port", DEFAULT_PORT))
    usable = host is not None and (_local_only(host) or _is_wildcard(host) or _specific_address(host))
    return host if usable else None, port, _public_url(block.get("public_url"))


def _bare_host(host: str) -> str:
    """*host* without surrounding space or the brackets a URL puts around an IPv6 address
    (``[::1]`` is ``::1``); brackets around anything else stay and fail the host check."""
    host = host.strip()
    if host.startswith("[") and host.endswith("]") and ":" in host[1:-1] and "[" not in host[1:-1]:
        return host[1:-1]
    return host


def _canonical_host(host: str) -> str:
    """*host* spelled as the listener's sign-in gate compares it: an IP address in its short form
    (``0:0:0:0:0:0:0:1`` is ``::1``), a name in lower case."""
    try:
        return ipaddress.ip_address(host).compressed
    except ValueError:
        return host.lower()


def _local_only(host: str) -> bool:
    """Whether the listener's sign-in gate leaves a bind to *host* open as local-only. It knows
    ``127.0.0.1``, ``::1`` and ``localhost``; any other address, another loopback one included,
    engages sign-in like a public bind."""
    from hermes_cli.web_server_boundary import should_require_auth

    return not should_require_auth(host)


def _public_url(value) -> str | None:
    """``webapp.public_url`` without a trailing slash, "" when unset, None when malformed (not an
    http(s) address, or one carrying credentials, a query or a fragment)."""
    if value is None or value == "":
        return ""
    if not isinstance(value, str) or any(c in value for c in "\"'<> \t\r\n?#@\\"):
        return None
    url = value.rstrip("/")
    try:
        parts = urlsplit(url)
        port = parts.port  # raises ValueError on a malformed port
    except ValueError:
        return None
    return url if parts.scheme in {"http", "https"} and parts.hostname and port != 0 else None


def _is_loopback(host: str) -> bool:
    """Whether native clients can dial *host* itself (any loopback address); which binds the
    sign-in gate leaves open is :func:`_local_only`."""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_wildcard(host: str) -> bool:
    return host in {"0.0.0.0", "::"}


_THIS_NETWORK = ipaddress.ip_network("0.0.0.0/8")


def _specific_address(host: str) -> bool:
    """Whether *host* is one literal unicast IP address an interface can hold (``100.64.1.5``,
    ``169.254.10.20``, ``fd7a::5``): a bind the sign-in gate treats as public. Not: names; loopback
    addresses other than the local-only ones (Desktop dials only ``127.0.0.1``/``::1``); the
    unspecified, multicast and reserved ranges (IPv4 ``240.0.0.0/4`` holds ``255.255.255.255``) and
    IPv4 ``0.0.0.0/8``, which no interface holds;
    IPv6 link-local, which binds only with a zone, and zoned (``%eth0``) or IPv4-mapped addresses.
    IPv4 link-local is an interface address like any other. Whether this machine holds it is checked
    before the bind (``gateway.run_api._bind_primary``)."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if address.is_loopback or address.is_unspecified or address.is_multicast or address.is_reserved:
        return False
    if isinstance(address, ipaddress.IPv4Address) and address in _THIS_NETWORK:
        return False
    return not (isinstance(address, ipaddress.IPv6Address)
                and (address.scope_id or address.ipv4_mapped or address.is_link_local))


def loopback_companion(bind_host: str) -> str | None:
    """The loopback address the listener also binds, on the same port, for a specific-address
    *bind_host*, else None. Native clients accept only a ``127.0.0.1``/``[::1]`` origin and the
    native socket path only a loopback peer, so without it Desktop and the CLI could not attach."""
    if not _specific_address(bind_host):
        return None
    return "::1" if ipaddress.ip_address(bind_host).version == 6 else "127.0.0.1"


def bind_origin(bind_host: str, port: int) -> str | None:
    """``http://<address>:<port>`` a browser opens for a specific-address bind, else None."""
    if not _specific_address(bind_host):
        return None
    return f"http://[{bind_host}]:{port}" if ":" in bind_host else f"http://{bind_host}:{port}"


def dial_host(bind_host: str) -> str:
    """The loopback address native clients dial for a listener bound to the address *bind_host*. A
    name (``localhost``) comes back as is, which suits a browser only: native clients get the
    address the socket bound (``gateway.run_api.start_gateway_api``)."""
    if _is_loopback(bind_host):
        return bind_host
    return loopback_companion(bind_host) or ("::1" if bind_host == "::" else "127.0.0.1")


def dial_origin(bind_host: str, port: int) -> str:
    """The ``api_origin`` native clients get for a listener bound to *bind_host*."""
    host = dial_host(bind_host)
    return f"http://[{host}]:{port}" if ":" in host else f"http://{host}:{port}"


def parse_listen_address(raw: str) -> tuple[str, int]:
    """Parse ``<host>:<port>`` (``[ipv6]:<port>`` for IPv6) into ``(canonical_host, port)``."""
    text = raw.strip() if isinstance(raw, str) else ""
    if not text:
        raise ListenAddressError("listen address must be HOST:PORT (e.g. 127.0.0.1:9119 or [::1]:9119)")
    if text.startswith("["):
        close = text.find("]")
        if close == -1 or close + 1 >= len(text) or text[close + 1] != ":":
            raise ListenAddressError(f"malformed IPv6 listen address {raw!r}; expected [HOST]:PORT (e.g. [::1]:9119)")
        host_raw, port_raw = text[: close + 1], text[close + 2 :]
    else:
        if text.count(":") != 1:
            raise ListenAddressError(
                f"malformed listen address {raw!r}; expected HOST:PORT (wrap IPv6 in brackets, e.g. [::1]:9119)")
        host_raw, port_raw = text.split(":", 1)
    if not host_raw or host_raw != host_raw.strip():
        raise ListenAddressError(f"malformed host in listen address {raw!r}; expected HOST:PORT")
    port = configured_port(port_raw)
    if port is None:
        raise ListenAddressError(f"invalid port in listen address {raw!r}; port must be 1-65535")
    host, _, _ = _configured_address({"host": host_raw, "port": port})
    if host is None:
        raise ListenAddressError(f"unsupported host {host_raw!r} in listen address; host must be {HOST_CHOICES}")
    return host, port


def resolve_listen_override(listen: str | tuple[str, int] | None = None) -> tuple[str, int] | None:
    """Resolve runtime ``--listen`` override, or None when unset."""
    if isinstance(listen, tuple):
        return listen
    if listen is not None:
        return parse_listen_address(listen)
    return _LISTEN_OVERRIDE.get()


@contextlib.contextmanager
def scoped_listen_override(listen: str | None):
    """Apply a CLI ``--listen`` override for the duration of a gateway run without mutating env/config."""
    if listen is None:
        yield None
        return
    addr = parse_listen_address(listen)
    token = _LISTEN_OVERRIDE.set(addr)
    try:
        yield addr
    finally:
        _LISTEN_OVERRIDE.reset(token)


def listener_plan(home, *, listen: str | tuple[str, int] | None = None) -> tuple[str, int, WebappMount | None, str | None]:
    """The gateway listener's ``(host, port, webapp, reason)`` for the gateway serving *home*;
    *reason* says why a ``webapp:`` block that asks for the Webapp cannot be used."""
    override = resolve_listen_override(listen)
    settings = webapp_settings(home)
    if override is not None:
        host, port = override
        from hermes_cli.config import get_project_root
        from hermes_cli.webapp import webapp_dist_dir
        mount = WebappMount(
            dist=webapp_dist_dir(get_project_root()),
            home=Path(home),
            public_url=settings.public_url or None,
        )
        return (host, port, mount, None)
    if not settings.enabled:
        return (*settings.bind, None, settings.reason)
    from hermes_cli.config import get_project_root
    from hermes_cli.webapp import webapp_dist_dir
    mount = WebappMount(dist=webapp_dist_dir(get_project_root()), home=Path(home), public_url=settings.public_url)
    return (*settings.bind, mount, None)


def use_own_sign_in(webapp: WebappMount):
    """Sign the Webapp's browsers in to Nous with the Portal client Web Access registered for it
    (``hermes_cli.webapp_access.sign_in_client``), never the dashboard's
    ``HERMES_DASHBOARD_OAUTH_CLIENT_ID``, until the returned undo runs. None, changing nothing, when
    Web Access registered no client of its own (Nous sign-in set up by hand keeps the configured
    client) or the Nous sign-in plugin is not enabled."""
    from hermes_cli.dashboard_auth import listener_client
    from hermes_cli.webapp_access import sign_in_client

    client = sign_in_client(webapp.home)
    return None if client is None else listener_client.use(*client)


class BrowserCredentialError(OSError):
    """The Webapp's browser credential cannot be stored in the home; ``str()`` names the file and why."""


def browser_session_token(home, *, rotate: bool = False) -> str:
    """The dashboard session token a Webapp browser holds, kept user-only in *home*.

    Created on first use; *rotate* replaces it, which signs every open tab out. A stored token that
    cannot be read, is not text or is malformed, or that other users could read, is replaced the same
    way, and its folder is closed to them again (POSIX). Raises :class:`BrowserCredentialError` when
    no token can be written there."""
    from utils import atomic_write_text

    path = Path(home) / TOKEN_PATH
    _close_to_other_users(path.parent)
    if not rotate:
        try:
            token = path.read_text(encoding="utf-8-sig").strip()
        except (OSError, ValueError):  # missing, unreadable or not UTF-8: replaced below
            token = ""
        if _TOKEN_FORMAT.fullmatch(token) and not _readable_by_other_users(path):
            return token
    token = secrets.token_urlsafe(32)
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_write_text(path, token + "\n", mode=0o600)
    except OSError as exc:
        raise BrowserCredentialError(
            f"could not store the Webapp's browser credential in {path} ({exc.strerror or exc})") from exc
    return token


def _readable_by_other_users(path: Path) -> bool:
    """POSIX: whether *path* grants group or other access, or belongs to another user. Windows homes
    keep their own ACL."""
    if os.name == "nt":
        return False
    try:
        info = path.stat()
    except OSError:
        return False
    return bool(info.st_mode & 0o077) or info.st_uid != os.geteuid()  # windows-footgun: ok — POSIX-only branch


def _close_to_other_users(folder: Path) -> None:
    """POSIX: make an existing credential folder user-only (0700) again."""
    if os.name == "nt":
        return
    try:
        if folder.stat().st_mode & 0o077:
            folder.chmod(0o700)
    except FileNotFoundError:
        return
    except OSError as exc:  # the token file itself stays 0600
        logger.warning("Could not make %s user-only: %s", folder, exc)


def _one_use_links_work(platform: str = sys.platform) -> bool:
    """Whether a browser the server opens can redeem a one-use launch link on *platform* (a
    ``sys.platform`` value, this host's by default). Redemption needs
    proof that the browser's connection belongs to the gateway's OS user
    (``web_routers.webapp._peer_is_server_user``) on Linux, or a browser launcher whose arguments other
    users cannot read (Windows: no connection is checked there). macOS and the BSDs offer neither, and
    neither does WSL: the Windows browser reaches the port through WSL's localhost relay, whose end of
    the connection belongs to root, and so can any Windows account. There the link is printed for the
    user to open by hand and spends without that proof."""
    from hermes_constants import is_wsl

    return platform == "win32" or (platform == "linux" and not is_wsl())


#: How every missing-bundle reason starts; ``hermes webapp --status`` asks for no restart after it.
NOT_BUILT = "The Webapp is not built"
#: Why a bundle ``hermes update`` could not rebuild is not served (``hermes_cli.webapp.mark_webapp_stale``).
NOT_REBUILT = (f"{NOT_BUILT} for this version of Hermes: hermes update could not rebuild it. "
               "Run hermes webapp to rebuild it.")


def bundle_stale_reason(dist) -> str | None:
    """:data:`NOT_REBUILT` while the bundle in *dist* is marked out of date, else None."""
    from hermes_cli.webapp import webapp_bundle_stale
    return NOT_REBUILT if webapp_bundle_stale(dist) else None


def bundle_missing_reason(dist) -> str | None:
    """Why the Webapp cannot be served from *dist* (no bundle, or one ``hermes update`` could not
    rebuild), or None once it is built. The listener serves a bundle the moment it appears or is
    rebuilt, so building it needs no gateway restart."""
    if (Path(dist) / "index.html").is_file():
        return bundle_stale_reason(dist)
    return f"{NOT_BUILT} ({Path(dist) / 'index.html'} is missing). Run hermes webapp to build it."


def _webapp_listener_state(runner):
    """The Webapp listener's overlay/state, or None when no Webapp listener is mounted."""
    candidates = [getattr(runner, "webapp_api", None)]
    if getattr(runner, "webapp_status", {}).get("state") == "serving":
        # Backward-compat for unit tests that mock a single listener on runner.session_api.
        candidates.append(getattr(runner, "session_api", None))
    for handle in candidates:
        mount = getattr(handle, "app", None)
        if mount is None:
            continue
        if hasattr(mount, "state"):
            return mount.state
        web = getattr(mount, "web", None)
        state = getattr(getattr(web, "app", None), "state", None)
        if state is not None:
            return state
    return None


def _bundle_missing_for_state(state) -> str | None:
    """:func:`bundle_missing_reason` for the bundle *state* serves, or None."""
    dist = getattr(state, "web_dist", None)
    return None if dist is None else bundle_missing_reason(dist)


def _bundle_missing(web) -> str | None:
    """:func:`bundle_missing_reason` for the bundle the mounted Webapp serves, or None."""
    return _bundle_missing_for_state(getattr(getattr(web, "app", None), "state", None))


#: ``webapp-status`` from the control socket's start until the listener settles on serving, off or
#: unavailable: Web Access keeps waiting on it, as on a gateway that has not restarted yet.
STARTING = {"state": "starting", "url": None, "reason": None}
_STILL_STARTING = "The Webapp is still starting; try again in a moment."
#: How long the ``webapp-reload`` control verb waits for the shielded reload task before returning
#: ``STARTING`` so the caller can poll ``webapp-status`` well within the 5 s control-socket timeout.
_RELOAD_VERB_TIMEOUT_SECONDS = 2.5


def _webapp_reload_pending(runner) -> bool:
    """True while a queued ``webapp-reload`` sequence has not yet finished applying."""
    return getattr(runner, "_webapp_reload_applied_seq", 0) < getattr(runner, "_webapp_reload_seq", 0)


def webapp_status_snapshot(runner) -> dict:
    """Compute the ``webapp-status`` response payload from *runner*'s Webapp listener state."""
    if _webapp_reload_pending(runner):
        return dict(STARTING)
    status = dict(runner.webapp_status)
    state = _webapp_listener_state(runner)
    missing = _bundle_missing_for_state(state)
    if status["state"] == "serving" and missing:
        unavailable = {"state": "unavailable", "url": None, "reason": missing}
        if status.get("url"):
            unavailable["listener_url"] = status["url"]
        if status.get("address"):
            unavailable["address"] = status["address"]
        return unavailable
    if status["state"] == "serving" and state is not None and getattr(state, "auth_required", False):
        # Web Access warns when the sign-in this gateway serves can admit more than one account.
        from hermes_cli.dashboard_auth.single_owner import multi_account_providers
        if multi_account := multi_account_providers():
            status["multi_account_sign_in"] = multi_account
    bound = getattr(state, "bound_host", None)
    if status["state"] == "serving" and isinstance(bound, str):
        # The host this listener bound, loopback and wildcard included (``address`` names only a
        # specific one), so hermes webapp can tell 127.0.0.1 from 0.0.0.0 and reload onto its config.
        status["bind_host"] = bound
    return status


def _sign_out_sync(runner, home, serving_fn) -> dict:
    from hermes_cli import browser_credential

    if _webapp_reload_pending(runner) or runner.webapp_status["state"] == "starting":
        raise RuntimeError(_STILL_STARTING)
    if runner.webapp_status["state"] != "serving":
        browser_session_token(home, rotate=True)
        return {"signed_out": True, "serving": False, "sign_in_gate": False, "connections_closed": 0}
    _, state = serving_fn()
    ended = browser_credential.rotate(browser_session_token(home, rotate=True))
    return {
        "signed_out": True,
        "serving": True,
        "sign_in_gate": bool(getattr(state, "auth_required", False)),
        "connections_closed": ended.get("sockets", 0),
    }


def _consume_background_reload_error(done) -> None:
    if done.cancelled():
        return
    exc = done.exception()
    if exc is not None:
        logger.warning("Background webapp-reload task failed: %s", exc)


def _make_webapp_reload_handler(runner, home, loop):
    import asyncio
    import concurrent.futures

    def webapp_reload(_params, _peer):
        active_loop = loop or getattr(runner, "_webapp_loop", None)
        if active_loop is None or active_loop.is_closed():
            raise RuntimeError("Gateway event loop is not running.")
        if getattr(runner, "_draining", False):
            raise RuntimeError("Cannot reload Webapp while the gateway is draining.")

        async def _enqueue_and_wait():
            from gateway.run_runtime_listener import drain_webapp_reloads

            wanted_seq = getattr(runner, "_webapp_reload_seq", 0) + 1
            runner._webapp_reload_seq = wanted_seq
            result = webapp_status_snapshot(runner)
            while getattr(runner, "_webapp_reload_applied_seq", 0) < wanted_seq:
                existing = getattr(runner, "_webapp_reload_task", None)
                if existing is None or existing.done():
                    existing = asyncio.create_task(
                        drain_webapp_reloads(runner, home=Path(home)), name="webapp-reload",
                    )
                    existing.add_done_callback(_consume_background_reload_error)
                    runner._webapp_reload_task = existing
                result = await asyncio.shield(existing)
            return result

        future = asyncio.run_coroutine_threadsafe(_enqueue_and_wait(), active_loop)
        try:
            return future.result(timeout=_RELOAD_VERB_TIMEOUT_SECONDS)
        except concurrent.futures.TimeoutError:
            # Cancel only the outer waiter (asyncio.shield protects the background reload task)
            # and return STARTING before the 5 s control-socket deadline so callers poll status.
            future.cancel()
            status = webapp_status_snapshot(runner)
            return status if status.get("state") == "starting" else dict(STARTING)

    return webapp_reload


def register_control_verbs(
    runner,
    home,
    server=None,
    *,
    links_checked: bool | None = None,
    loop=None,
) -> None:
    """The private control-socket verbs ``hermes webapp`` uses on *server* (the runner's control
    server by default); only an authenticated same-user peer reaches them. The gateway registers them
    before its control socket answers, so they answer from its first moment: :data:`STARTING` until
    the listener sets ``runner.webapp_status``. ``webapp-launch`` returns a one-use launch link, so
    the credential crosses neither the socket nor a browser's argv; where nothing can check who
    redeems such a link (macOS, the BSDs, WSL) it is marked private, for the user to open by hand.
    ``webapp-sign-out`` replaces the browser credential, which also ends every login bound to it
    behind the sign-in gate, closes the browser sockets those opened, and reports how many it closed.
    ``webapp-reload`` starts, stops, or reconfigures ``runner.webapp_api`` in place without restarting
    the gateway or disturbing ``runner.session_api``.

    *links_checked* is whether such a link can be checked here; None asks this host
    (:func:`_one_use_links_work`) at each launch. Tests pass False to take the printed-link path on
    any host, as the gateway does on macOS, the BSDs and WSL."""
    import asyncio

    server = server if server is not None else getattr(runner, "session_control_server", None)
    if server is None:
        return
    if loop is not None:
        runner._webapp_loop = loop
    if getattr(runner, "webapp_status", None) is None:
        runner.webapp_status = dict(STARTING)

    def serving():
        if _webapp_reload_pending(runner):
            raise RuntimeError(_STILL_STARTING)
        status = runner.webapp_status
        if status["state"] == "off":
            raise RuntimeError(
                "The Webapp is off. Run `hermes webapp` or set webapp.enabled: true in config.yaml to turn it on."
            )
        if status["state"] == "starting":
            raise RuntimeError(_STILL_STARTING)
        if status["state"] != "serving":
            raise RuntimeError(f"The Webapp is unavailable: {status['reason']}")
        state = _webapp_listener_state(runner)
        if state is None:
            raise RuntimeError(_STILL_STARTING)
        return status, state

    def webapp_status(_params, _peer):
        return webapp_status_snapshot(runner)

    def webapp_launch(params, _peer):
        from hermes_cli.web_routers.webapp import LAUNCH_TICKET_TTL_SECONDS, launch_url
        from hermes_constants import PROFILE_ID_RE
        profile = params.get("profile")
        if profile is not None and not (isinstance(profile, str) and PROFILE_ID_RE.match(profile)):
            raise ValueError("profile must be a profile name")
        query = f"?profile={profile}" if profile else ""  # the page opens on that profile
        status, state = serving()
        missing = _bundle_missing_for_state(state)
        if missing:
            raise RuntimeError(f"The Webapp is unavailable: {missing}")
        from hermes_cli.web_server_surface import private_launch
        if not private_launch(state):
            from hermes_cli.dashboard_auth.prefix import resolve_public_url
            from hermes_cli.webapp_access import sign_in_address
            address, note = sign_in_address(home, getattr(state, "bound_host", ""),
                                            urlsplit(status["url"]).port,
                                            resolve_public_url(state))
            link = {"url": f"{address or status['url']}/{query}", "private": False, "expires_in_seconds": None,
                    "sign_in": True}
            return link if note is None else {**link, "note": note}
        checked = _one_use_links_work() if links_checked is None else links_checked
        return {"url": launch_url(state, status["url"], query, checked=checked), "private": not checked,
                "expires_in_seconds": LAUNCH_TICKET_TTL_SECONDS}

    def webapp_sign_out(_params, _peer):
        active_loop = loop or getattr(runner, "_webapp_loop", None)
        if active_loop is not None and active_loop.is_running():
            try:
                running_here = asyncio.get_running_loop() is active_loop
            except RuntimeError:
                running_here = False
            if not running_here:
                async def _locked_sign_out():
                    from gateway.run_runtime_listener import _webapp_lifecycle_lock
                    lock = _webapp_lifecycle_lock(runner)
                    if lock.locked() and (
                        _webapp_reload_pending(runner)
                        or getattr(runner, "webapp_status", {}).get("state") == "starting"
                    ):
                        raise RuntimeError(_STILL_STARTING)
                    async with lock:
                        return await asyncio.to_thread(_sign_out_sync, runner, home, serving)

                return asyncio.run_coroutine_threadsafe(_locked_sign_out(), active_loop).result(timeout=15.0)
        return _sign_out_sync(runner, home, serving)

    server.private_handlers.update({
        "webapp-status": webapp_status,
        "webapp-launch": webapp_launch,
        "webapp-sign-out": webapp_sign_out,
        "webapp-reload": _make_webapp_reload_handler(runner, home, loop),
    })
