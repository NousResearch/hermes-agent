"""``hermes webapp``: open the browser-hosted Desktop that the gateway serves.

The gateway serves the Webapp on its own listener when its home's config sets ``webapp.enabled``
(``gateway.webapp_listener``). This command builds the bundle when it is stale, starts the gateway that
serves the current profile, asks it for a one-use launch link over the control socket (same OS user
only) and opens that link, so the credential appears in no argv, output or link. On Linux the gateway
checks that the browser's connection is the user's; on Windows nothing checks it, and the link travels
only in the browser launcher's command line, which other standard users cannot read. On macOS, the BSDs
and illumos neither holds, so it writes the link into a page only the user can read and opens that page:
the launcher's command line carries only the page's path. Where it cannot open a browser, and on WSL
(whose Windows browser reaches the gateway through a relay any Windows account can use), it prints the
link for the user to open instead.
``--status`` and ``--sign-out`` talk to a running gateway and never start one or change the config.
Opening the Webapp turns it on in the gateway home's config when it is off, and ``--host``/``--port``
save where it listens; a running gateway reads that config only when it starts, so the command
restarts it once (:data:`RESTART_COMMAND`) and asks again, and names that restart when it cannot.
"""
from __future__ import annotations

import html
import ipaddress
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

RESTART_COMMAND = "hermes gateway restart"
# Hot-reloading via `hermes webapp` applies updated settings without restarting the gateway.
RETRY_AFTER_FIX = f"After fixing these settings, run hermes webapp to apply them (or {RESTART_COMMAND})."
STARTED_BEFORE_ON = f"The gateway started before the Webapp was turned on. Run hermes webapp to turn it on, or restart it: {RESTART_COMMAND}"
# A gateway answers a verb it does not know this way; the Webapp's are registered before its control
# socket answers, so the gateway running predates them (an upgrade it has not restarted onto).
OLDER_GATEWAY = ("The running gateway is older than the Webapp and does not know its commands. Restart it "
                 f"onto this version of Hermes: {RESTART_COMMAND}")
# Browsers keep secure-context APIs (crypto.subtle, mediaDevices, navigator.clipboard, Notification) from a
# plain-HTTP origin that is not loopback.
PLAIN_HTTP_NOTE = ("This address is plain HTTP, so the browser turns off what needs a secure connection: the bot "
                   "screen, the microphone (dictation, live voice and the remote wake word), reading the clipboard "
                   "(terminal paste, pasting an image) and system notifications. Open the Webapp over HTTPS "
                   "(webapp.public_url) or through an SSH tunnel to 127.0.0.1 to use them.")
# How long --sign-out waits for a gateway that is still starting to answer (30 s).
_START_WAIT_ATTEMPTS, _START_WAIT_INTERVAL = 60, 0.5
# The longest the one restart this command runs may take before it counts as failed.
_RESTART_TIMEOUT_SECONDS = 300


class GatewayUnreachable(Exception):
    """The gateway for that home did not start or does not answer on its control socket."""


class GatewayTimeout(GatewayUnreachable):
    """The gateway control socket timed out waiting for a response after accepting the request."""


def _is_timeout_error(exc: BaseException) -> bool:
    return isinstance(exc, (GatewayTimeout, TimeoutError)) or "timed out" in str(exc).lower()


def _is_post_send_error(exc: BaseException) -> bool:
    """True when a control-socket failure may have occurred after the request reached a live gateway."""
    return (
        _is_timeout_error(exc)
        or isinstance(exc, (BrokenPipeError, ConnectionResetError))
        or "invalid gateway bootstrap response" in str(exc).lower()
    )


def _gateway_home(home: Path) -> Path:
    """The home whose gateway serves *home*: the default gateway for a named profile it serves (the
    route native Desktop takes), else the profile's own."""
    from hermes_cli.gateway_runtime_multiplex import implied_host_root
    return implied_host_root(home) or home


def _deleted_profile_refusal(home: Path) -> str | None:
    """What ``-p <name>`` says when *home* is a named profile that was deleted or never created, else
    None. ``HERMES_HOME`` set to such a home skips that check, and its gateway would be the default
    one, so the command refuses it the same way rather than act on the default profile."""
    from hermes_cli.profiles import _missing_profile_error
    from hermes_constants import named_profile_home, named_profile_is_live
    profile = named_profile_home(home)
    if profile is None or named_profile_is_live(profile):
        return None
    return str(_missing_profile_error(profile.name, profile))


def _build(args):
    from hermes_cli.config import get_project_root
    from hermes_cli.webapp import prepare_webapp_renderer
    return prepare_webapp_renderer(
        get_project_root(), force=args.force_build, skip_build=args.skip_build,
        explicit=args.force_build or args.build_only)


def _ensure(home) -> None:
    from hermes_cli.gateway_runtime import attachable, ensure_gateway_runtime
    result = ensure_gateway_runtime(home, idle_exit=False)
    if not attachable(result):
        cause = ": ".join(part for part in (result.state, result.detail or result.reason_code) if part)
        raise GatewayUnreachable(f"The gateway did not start ({cause}).")


def _control(home, verb: str, params: dict | None = None) -> dict:
    from hermes_cli.gateway_client import private_control_query
    request = json.dumps({"protocol": 1, "id": 1, "verb": verb, "params": params or {}}).encode() + b"\n"
    try:
        data = private_control_query(Path(home), request)
        return json.loads(data.split(b"\n", 1)[0])
    except Exception as exc:  # no socket, a refused peer, a timeout or a garbled answer
        if _is_timeout_error(exc):
            raise GatewayTimeout(str(exc)) from exc
        raise GatewayUnreachable(str(exc)) from exc


def _open(url: str) -> bool:
    import webbrowser
    from hermes_cli.auth_device_flow import _can_open_graphical_browser
    if not _can_open_graphical_browser():
        return False
    try:
        return bool(webbrowser.open(url))
    except (webbrowser.Error, OSError):
        return False


# The page a private launch link reaches the browser in: it moves on to the link at once and names nothing
# else, so the referrer and any script stay out of it.
_LAUNCH_PAGE = ('<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer">'
                '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'">'
                '<meta http-equiv="refresh" content="0;url={url}"><title>Opening Hermes</title>'
                '<p><a href="{url}">Open Hermes Webapp</a></p>\n')


def _open_privately(target: Path, url: str) -> bool:
    """Open *url*, a launch link nobody checks the redeemer of, in a browser without handing it to the
    browser launcher, whose command line other local users can read: write it into a page in *target*'s
    user-only ``webapp`` folder, readable by this OS user alone, and open that page. Pages of earlier
    launches go first, so at most one is left, and its link stops working within the link's lifetime.
    False, leaving no page, on WSL (the Windows browser cannot read the page as this user only), when the
    folder or page cannot be kept user-only, or when no browser opens it. On macOS ``webbrowser`` hands the
    URL to ``osascript`` on stdin, never in argv, so the page mainly protects the BSDs and illumos, where
    ``xdg-open`` or ``firefox`` gets the URL in argv."""
    from gateway.webapp_listener import TOKEN_PATH, _close_to_other_users, _readable_by_other_users
    from hermes_constants import is_wsl
    if os.name == "nt" or is_wsl():
        return False
    folder = Path(target).absolute() / TOKEN_PATH.parent  # HERMES_HOME may be relative; a file: URI is not
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        _close_to_other_users(folder)
        if _readable_by_other_users(folder):
            return False
        for earlier in folder.glob("launch-*.html"):
            earlier.unlink(missing_ok=True)
        page = folder / f"launch-{secrets.token_hex(8)}.html"
        fd = os.open(page, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(_LAUNCH_PAGE.format(url=html.escape(url, quote=True)))
    except OSError:
        return False
    if _open(page.as_uri()):
        return True
    page.unlink(missing_ok=True)
    return False


def _profile_choice(home: Path, target: Path) -> dict:
    """``{"profile": name}`` when the gateway serves *home* as one of its named profiles, so the
    Webapp opens on the profile this command ran for."""
    from hermes_constants import profile_name_for_home
    if Path(home).resolve() == Path(target).resolve():
        return {}
    name = profile_name_for_home(home)
    return {"profile": name} if name and name != "default" else {}


def _rerun_command(*flags: str) -> str:
    """``hermes webapp *flags*`` for the profile this run used: ``-p`` re-homed only this process, so a
    bare rerun gets the sticky profile, and the command keeps ``-p <name>`` when that names another one."""
    import shlex
    from hermes_cli.main import explicit_cli_profile
    from hermes_cli.profiles import get_active_profile
    name = explicit_cli_profile()
    profile = ["-p", shlex.quote(name)] if name and name != get_active_profile() else []
    return " ".join(["hermes", *profile, "webapp", *flags])


def older_gateway(response: dict) -> bool:
    """Whether *response* is a gateway's answer to a verb it does not know: it predates the Webapp."""
    return not response.get("ok") and str(response.get("error") or "").startswith("unknown verb:")


def _refusal(response: dict) -> str:
    if older_gateway(response):
        return OLDER_GATEWAY
    error = str(response.get("error") or "The gateway refused the request.")
    kind, _, message = error.partition(": ")
    return message if kind.endswith("Error") and message else error


def _off_message(target: Path, then: str) -> str:
    """Why *target*'s config keeps the Webapp off and what to do about it, then *then*: the
    ``webapp:`` block's own problem when it asks for the Webapp but cannot be used."""
    from gateway.webapp_listener import webapp_settings
    settings = webapp_settings(target)
    if settings.reason:
        return f"The Webapp is off: {settings.reason}. Fix it, then {then}."
    if settings.enabled:
        return STARTED_BEFORE_ON
    return f"The Webapp is off. Set webapp.enabled: true in {target / 'config.yaml'}, then {then}."


def _plain_http_note(url: str) -> str | None:
    """:data:`PLAIN_HTTP_NOTE` when *url* is plain HTTP on a host other than loopback, else None.
    Browsers count ``localhost``, ``*.localhost``, 127.0.0.0/8 and ``::1`` as secure contexts."""
    parts = urlsplit(url)
    if parts.scheme != "http":
        return None
    host = (parts.hostname or "").rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return None
    try:
        return None if ipaddress.ip_address(host).is_loopback else PLAIN_HTTP_NOTE
    except ValueError:
        return PLAIN_HTTP_NOTE


def _browser_address(target: Path, settings, served_url: str) -> str:
    """Where a browser opens the Webapp the gateway serves at *served_url* (its loopback dial origin), as
    ``webapp-launch`` works it out: ``webapp.public_url`` when set, else behind sign-in the LAN address
    Web Access registered Nous sign-in for, else *served_url* (a private Webapp's launch link). Read from
    *target*'s config now, not from when the gateway started."""
    from hermes_cli.web_server_boundary import public_hosts_engage_gate, public_url_hosts, should_require_auth
    from hermes_cli.webapp_access import registered_lan_origin
    # The sign-in gate gateway.run_api.start_gateway_api engages on the Webapp's listener; without it
    # webapp-launch hands out the loopback launch link and never reads the registration, which outlives
    # a move back to a loopback bind.
    gated = should_require_auth(settings.host) or public_hosts_engage_gate(public_url_hosts(settings.public_url))
    lan = registered_lan_origin(target, urlsplit(served_url).port) if gated else None
    return settings.public_url or lan or served_url


def _status(target: Path) -> int:
    try:
        response = _control(target, "webapp-status")
    except GatewayUnreachable:
        from gateway.webapp_listener import webapp_settings
        if webapp_settings(target).enabled:
            print("The gateway is not running. Run hermes webapp to start it.")
        else:
            print(_off_message(target, "run hermes webapp"))
        return 1
    if not response.get("ok"):
        print(_refusal(response))
        return 1
    status = response["result"]
    if status["state"] == "serving":
        from gateway.webapp_listener import bind_origin, webapp_settings
        settings = webapp_settings(target)
        # A gateway bound to one specific address names it (it also listens on loopback, the url, for
        # this machine's own clients); the config on disk may name another until the next restart.
        live = status.get("address")
        if live:
            print(f"Serving at {live} (this machine's own clients use {status['url']})")
        else:
            print(f"Serving at {status['url']}")
        if note := _plain_http_note(settings.public_url or live or _browser_address(target, settings, status["url"])):
            print(note)
        configured = bind_origin(settings.host, urlsplit(status["url"]).port) if settings.enabled else None
        if settings.enabled and configured != live:
            print(f"{target / 'config.yaml'} now sets webapp.host: {settings.host}: run hermes webapp to apply it "
                  f"(or {RESTART_COMMAND}).")
        if not settings.enabled:
            print(f"{target / 'config.yaml'} no longer turns the Webapp on: apply it from Web Access or "
                  f"{RESTART_COMMAND}.")
    elif status["state"] == "starting":
        print("The gateway is still starting the Webapp. Run hermes webapp --status again in a moment.")
    elif status["state"] == "off":
        print(_off_message(target, f"run hermes webapp (or {RESTART_COMMAND})"))
    else:
        print(f"Unavailable: {status['reason']}")
        if _restart_applies(status["reason"]):
            print(RETRY_AFTER_FIX)
    return 0


def _restart_applies(reason) -> bool:
    """Whether fixing *reason* (why the gateway does not serve the Webapp) takes a gateway restart. A
    missing or stale bundle does not: the gateway serves one as soon as it is built, and a restart
    keeps the stale mark."""
    from gateway.webapp_listener import NOT_BUILT
    return not str(reason).startswith(NOT_BUILT)


def _still_served(target: Path) -> str | None:
    """What to say when *target*'s config no longer turns the Webapp on but its running gateway, which
    reads the config only when it starts, still serves it; None otherwise. Never starts a gateway."""
    try:
        response = _control(target, "webapp-status")
    except GatewayUnreachable:
        return None
    status = (response.get("result") or {}) if response.get("ok") else {}
    if status.get("state") != "serving":
        return None
    return (f"{target / 'config.yaml'} no longer turns the Webapp on, but the running gateway still serves it at "
            f"{status['url']} until it restarts. Run {RESTART_COMMAND} to apply the config.")


def _signed_out_summary(result: dict) -> str:
    """What a gateway's ``webapp-sign-out`` answer says it did, for the user."""
    if not result.get("serving", True):
        return ("The gateway is not serving the Webapp, so no browser is connected to it. Replaced its stored "
                "browser credential: every browser must sign in again once it serves the Webapp.")
    if "connections_closed" not in result:
        # A gateway started before this Hermes: it replaced the credential and closed the sockets that
        # credential opened, but logins behind the sign-in gate outlive it.
        return (f"Replaced the Webapp's browser credential. Restart the gateway ({RESTART_COMMAND}) to sign "
                "out browsers that signed in with a password or an account too.")
    closed = result["connections_closed"]
    connections = f"closed {closed} browser connection{'' if closed == 1 else 's'}"
    if result.get("sign_in_gate"):
        return (f"Signed out every browser: {connections}. Every browser login behind sign-in has ended, "
                "and the account tokens it held no longer work here: browsers must sign in again. Native apps "
                "signed in to this gateway with their own sign-in stay signed in.")
    return f"Signed out of every Webapp tab: {connections}. Run hermes webapp to open it again."


def _sign_out(target: Path) -> int:
    from gateway.webapp_listener import BrowserCredentialError, browser_session_token
    for attempt in range(_START_WAIT_ATTEMPTS + 1):
        try:
            response = _control(target, "webapp-sign-out")
        except GatewayUnreachable:
            response = None
        if response is not None and response.get("ok"):
            print(_signed_out_summary(response.get("result") or {}))
            return 0
        state = _gateway_state(target)
        if response is None and state == "absent":
            # No gateway is running: replace the stored credential so no browser can use the old one
            # when one starts. Behind the sign-in gate, logins bound to it end too.
            try:
                browser_session_token(target, rotate=True)
            except BrowserCredentialError as exc:
                print(f"Nobody was signed out: {exc}")
                return 1
            print("No gateway is running for this profile. Replaced the stored Webapp credential: every browser "
                  "must sign in again when the gateway next serves the Webapp.")
            return 0
        if state != "starting":
            reason = _refusal(response) if response is not None else f"the gateway did not answer (state: {state})"
            print(f"Nobody was signed out: {reason}")
            return 1
        # A starting gateway may already hold the stored credential in memory, where rewriting the file
        # never reaches it: wait until it answers the sign-out itself.
        if attempt < _START_WAIT_ATTEMPTS:
            time.sleep(_START_WAIT_INTERVAL)
    print(f"The gateway is still starting, so nobody was signed out. Run hermes webapp --sign-out again once "
          f"it is up ({RESTART_COMMAND} if it never comes up).")
    return 1


def _gateway_state(home: Path) -> str:
    """What *home*'s gateway lock and control socket say: ``absent`` (none running), ``starting``,
    ``ready``, or why it cannot be reached."""
    from hermes_cli.gateway_runtime import discover_gateway_endpoint
    return discover_gateway_endpoint(home).state


def _explain_refused_launch(target: Path, response: dict) -> int:
    try:
        status = _control(target, "webapp-status").get("result") or {}
    except GatewayUnreachable:
        status = {}
    if status.get("state") == "off":
        print(STARTED_BEFORE_ON)
    else:
        print(_refusal(response))
        if status.get("state") == "unavailable" and _restart_applies(status.get("reason")):
            print(RETRY_AFTER_FIX)
    return 1


def _managed_refusal(changes: dict) -> str | None:
    """Why *changes* cannot take effect, else None: the administrator's managed scope pins one of their
    keys, and it wins over config.yaml at load (``hermes config set`` refuses such a key too)."""
    from hermes_cli import managed_scope
    managed = [key for key in changes if managed_scope.is_key_managed(key)]
    if not managed:
        return None
    where = managed_scope.get_managed_dir()  # set whenever a key is managed
    source = f" ({where / 'config.yaml'})" if where is not None else ""
    return (f"{', '.join(managed)} {'is' if len(managed) == 1 else 'are'} managed by your administrator"
            f"{source}, so hermes webapp cannot change it.")


def _config_changes(target: Path, host: str | None, port: int | None) -> tuple[dict, str | None]:
    """The ``webapp.*`` keys to write to *target*'s config so the gateway serves the Webapp (on *host*
    and *port* when given), and why it cannot, as ``(changes, refusal)``. Writes nothing: the config
    with the changes applied is judged by the gateway's own reader first, so a change that would still
    keep the Webapp off (an invalid host already in the file) is never saved."""
    import copy

    from gateway.webapp_listener import (
        HOST_CHOICES, _config_document, _configured_address, configured_port, webapp_settings)
    from hermes_cli.config import require_writable_config
    from hermes_cli.hosting import hosted_by_nous_cloud

    settings = webapp_settings(target)
    if settings.reason:
        return {}, _off_message(target, "run hermes webapp again")
    changes: dict = {}
    if host is not None:
        canonical = _configured_address({"host": host})[0]
        if canonical is None:
            return {}, f"--host must be {HOST_CHOICES}."
        if canonical != settings.host:
            changes["webapp.host"] = canonical
    if port is not None:
        if configured_port(port) is None:
            return {}, "--port must be a port number (1-65535)."
        if port != settings.port:
            changes["webapp.port"] = port
    if not settings.enabled:
        changes["webapp.enabled"] = True
    if not changes:
        return {}, None
    if (managed := _managed_refusal(changes)) is not None:
        return {}, managed
    if hosted_by_nous_cloud():
        # The Hermes Cloud Portal runs this agent and uses its dashboard: its config is not this command's.
        return {}, ("This agent is run by Hermes Cloud, so hermes webapp does not change its config. "
                    f"Set the webapp: block in {target / 'config.yaml'} yourself if you mean to.")
    if not settings.enabled and (served := _still_served(target)) is not None:
        # Turned off on purpose while it runs: say so rather than turn it back on.
        return {}, served
    try:
        # The file itself must parse (a reader that falls back to defaults would judge another config),
        # and this run may write it (not --ignore-user-config): refused before anything is built.
        require_writable_config(target / "config.yaml")
        document = copy.deepcopy(_config_document(target))
    except (OSError, RuntimeError, ValueError) as exc:  # a parse error comes back as RuntimeError
        return {}, f"The Webapp was not turned on: {exc}"
    document = document if isinstance(document, dict) else {}
    block = document.get("webapp")
    document["webapp"] = {**(block if isinstance(block, dict) else {}),
                          **{key.split(".", 1)[1]: value for key, value in changes.items()}}
    if (planned := webapp_settings(target, document=document)).reason:
        return {}, f"The Webapp is off: {planned.reason}. Fix it, then run hermes webapp again."
    return changes, None


def _save_config(target: Path, changes: dict) -> str | None:
    """Write *changes* to *target*'s ``config.yaml`` in ONE write through the config writer that keeps
    its comments, order and quoting, and say what changed; why it could not, else None. One write, so
    ``enabled``, ``host`` and ``port`` land together or not at all (a key-by-key write could stop
    halfway)."""
    from hermes_cli.config import atomic_config_write, read_user_config_raw
    from hermes_cli.config_backend import refusing_locked_omissions
    from hermes_yaml import YAMLError

    path = target / "config.yaml"
    try:
        document = read_user_config_raw(path)
        block = document.get("webapp")
        document["webapp"] = {**(block if isinstance(block, dict) else {}),
                              **{key.split(".", 1)[1]: value for key, value in changes.items()}}
        with refusing_locked_omissions("webapp"):
            atomic_config_write(path, document)
    except (OSError, RuntimeError, ValueError, YAMLError) as exc:  # refused or failed: the file is as it was
        return f"Could not save the Webapp settings in {path}: {exc}"
    if changes.get("webapp.enabled"):
        print(f"Turned the Webapp on in {path} (webapp.enabled: true).")
    for key in ("webapp.host", "webapp.port"):
        if key in changes:
            print(f"Set {key}: {changes[key]} in {path}.")
    return None


def _restart_gateway(target: Path) -> str | None:
    """Restart *target*'s gateway with :data:`RESTART_COMMAND`, which handles a service-managed gateway
    and one started by hand alike, and wait for it to finish; why it did not, else None. Its input is
    closed, so a question it would ask fails it instead of waiting, and its output is kept: on success
    it would only repeat what this command says next."""
    from hermes_cli._launchers import runtime_command
    from hermes_cli.config import get_project_root
    from hermes_constants import profile_name_for_home
    from terminal_backends.local import gateway_child_env

    name = profile_name_for_home(target)
    # Pinned to the gateway's home with that home's own credentials and the env a gateway it starts
    # needs (launch stamps, the launch dashboard login name): it may start the gateway again.
    env = gateway_child_env(target)
    # --detach: a gateway started by hand is replaced the way `gateway ensure` starts one, instead of
    # running in this piped child until the timeout kills it; a service manager ignores it.
    command = runtime_command(get_project_root(),
                              [*(["-p", name] if name else []), *RESTART_COMMAND.split()[1:], "--detach"])
    try:
        done = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
                              errors="replace", timeout=_RESTART_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired:
        return f"it did not finish in {_RESTART_TIMEOUT_SECONDS} seconds"
    except OSError as exc:
        return str(exc)
    if done.returncode == 0:
        return None
    lines = [line.strip() for line in f"{done.stdout or ''}\n{done.stderr or ''}".splitlines() if line.strip()]
    return lines[-1] if lines else f"exit code {done.returncode}"


def _settled_status(target: Path) -> dict:
    """*target*'s ``webapp-status`` result once its gateway is past starting the Webapp (at most 30 s);
    empty when the gateway does not answer."""
    status: dict = {}
    for attempt in range(_START_WAIT_ATTEMPTS + 1):
        try:
            response = _control(target, "webapp-status")
        except GatewayUnreachable:
            return {}
        status = (response.get("result") or {}) if response.get("ok") else {}
        if status.get("state") != "starting":
            return status
        if attempt < _START_WAIT_ATTEMPTS:
            time.sleep(_START_WAIT_INTERVAL)
    return status


def _restart_once(target: Path) -> str | None:
    """Restart *target*'s gateway and wait until it answers and is past starting the Webapp; why it
    could not, else None."""
    if (why := _restart_gateway(target)) is not None:
        return why
    _ensure(target)
    _settled_status(target)
    return None


def _bound_elsewhere(target: Path) -> bool:
    """Whether *target*'s running gateway does not serve the Webapp where its config now puts it: it
    serves another port, or another host (``bind_host``, or for a gateway too old to report it the
    specific ``address``), or the Webapp is unavailable for a reason a restart can fix. Asked when
    ``--host``/``--port`` already match the config, so a run after a failed restart still restarts."""
    from gateway.webapp_listener import bind_origin, webapp_settings
    settings = webapp_settings(target)
    status = _settled_status(target)
    if not settings.enabled:
        return False
    if status.get("state") == "unavailable":
        return _restart_applies(status.get("reason"))
    if status.get("state") != "serving" or not status.get("url"):
        return False
    try:
        port = urlsplit(status["url"]).port
    except ValueError:
        return True
    live = status.get("bind_host")
    if live is None:
        return port != settings.port or bind_origin(settings.host, settings.port) != status.get("address")
    return port != settings.port or _configured_host(live) != settings.host


def _configured_host(host: str) -> str | None:
    """*host* spelled the way the config reader spells ``webapp.host``."""
    from gateway.webapp_listener import _configured_address
    return _configured_address({"host": host})[0]


def _is_unknown_verb(response: dict | None) -> bool:
    """True when an older running gateway does not know the control verb we asked for."""
    return bool(response is not None and not response.get("ok")
                and "unknown verb" in str(response.get("error") or "").lower())


def _reload_or_restart(target: Path, *, moved: bool, allow_restart_fallback: bool = True) -> tuple[bool, str | None]:
    """Ask a running gateway to hot-reload its Webapp listener via ``webapp-reload``.

    Returns ``(ok, error)``. Falls back to :func:`_restart_once` only when talking to an older
    gateway whose control socket returns an explicit ``unknown verb`` error and
    *allow_restart_fallback* is True. A timeout or connection hiccup after send polls
    ``webapp-status`` until settled rather than restarting the gateway.
    """
    try:
        response = _control(target, "webapp-reload")
    except GatewayUnreachable as exc:
        if _is_post_send_error(exc) or _gateway_state(target) != "absent":
            if _settled_status(target):
                return True, None
        raise
    if response.get("ok"):
        result = response.get("result") or {}
        if result.get("state") == "starting":
            _settled_status(target)
        return True, None
    if not _is_unknown_verb(response):
        return False, _refusal(response)
    if not allow_restart_fallback:
        return False, None
    if moved:
        print("The running gateway predates hot Webapp reload. Restarting it to apply them...")
    else:
        print("The gateway started before the Webapp was turned on. Restarting it to serve the Webapp...")
    if (why := _restart_once(target)) is not None:
        return False, why
    return True, None


def _launch(target: Path, home: Path, *, moved: bool, asked: bool = False) -> dict | None:
    """Start *target*'s gateway if needed, hot-reload its Webapp listener when running with stale
    config, and ask it for a launch link; None once a failure is printed.

    Falls back to a gateway restart only when talking to an older gateway that does not support
    ``webapp-reload``.
    """
    from gateway.webapp_listener import webapp_settings
    try:
        was_running = _gateway_state(target) != "absent"  # read before _ensure starts one
        _ensure(target)
        reloaded = False
        if was_running and (moved or (asked and _bound_elsewhere(target))):
            ok, why = _reload_or_restart(target, moved=True)
            if not ok:
                print(f"Could not apply the Webapp address ({why}). Run {_restart_hint(target)} to serve the Webapp at the new address.")
                return None
            reloaded = True
        response = _control(target, "webapp-launch", _profile_choice(home, target))
        if response.get("ok") or reloaded or not webapp_settings(target).enabled:
            return response
        status = _settled_status(target)
        if status.get("state") not in ("off", "unavailable"):
            return response
        if status.get("state") == "unavailable" and not _restart_applies(status.get("reason")):
            return response
        ok, why = _reload_or_restart(target, moved=False, allow_restart_fallback=status.get("state") == "off")
        if not ok:
            if why is None:
                return response
            print(f"Could not reload the Webapp ({why}).")
            print(STARTED_BEFORE_ON)
            return None
        return _control(target, "webapp-launch", _profile_choice(home, target))
    except GatewayUnreachable as exc:
        print(str(exc))
        return None


def _restart_hint(target: Path) -> str:
    """The restart command for *target*'s gateway, naming its profile as the automatic restart does: a bare
    one follows the sticky profile, or an exported ``HERMES_HOME``, to another gateway."""
    from hermes_constants import profile_name_for_home
    name = profile_name_for_home(target)
    return f"hermes -p {name} gateway restart" if name else RESTART_COMMAND


def _gated_note(host: str) -> str | None:
    """What a bind beyond this machine needs: the gateway serves it only behind sign-in."""
    from hermes_cli.web_server_boundary import should_require_auth
    if not should_require_auth(host):
        return None
    return (f"webapp.host {host} reaches beyond this machine, so the gateway serves the Webapp only behind "
            "sign-in, and keeps it off without a sign-in provider. Register Nous Portal sign-in with "
            "hermes webapp register, set a password with hermes webapp password, or keep 127.0.0.1 "
            "and use an SSH tunnel.")


def _save_and_launch(target: Path, home: Path, changes: dict, *, asked: bool) -> dict | None:
    """Save *changes* (:func:`_config_changes`), then :func:`_launch`; None once a failure is printed.
    Called once the bundle is ready, so a failed build leaves the config as it was."""
    if changes and (failure := _save_config(target, changes)) is not None:
        print(failure)
        return None
    if "webapp.host" in changes and (note := _gated_note(changes["webapp.host"])):
        print(note)
    return _launch(target, home, moved="webapp.host" in changes or "webapp.port" in changes, asked=asked)


def cmd_webapp(args) -> int:
    from hermes_cli.webapp import WebappBuildError, packaged_webapp_dist
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    if (refusal := _deleted_profile_refusal(home)) is not None:
        print(f"Error: {refusal}", file=sys.stderr)
        return 1
    target = _gateway_home(home)
    host, port = getattr(args, "host", None), getattr(args, "port", None)
    if (host is not None or port is not None) and (args.status or args.sign_out or args.build_only):
        print("--host and --port apply only when opening the Webapp.", file=sys.stderr)
        return 2
    if args.status:
        return _status(target)
    if args.sign_out:
        return _sign_out(target)
    changes: dict = {}
    if not args.build_only:
        changes, refusal = _config_changes(target, host, port)
        if refusal is not None:
            print(refusal)
            return 1
    try:
        _build(args)
    except WebappBuildError as exc:
        print(f"✗ {exc}")
        # A packaged bundle (HERMES_WEBAPP_DIST) is never built here, so no build can fix it.
        if packaged_webapp_dist() is None:
            print("  Build it explicitly:")
            print("    hermes webapp --build-only")
        return 1
    if args.build_only:
        print("Webapp bundle ready.")
        return 0
    if (response := _save_and_launch(target, home, changes, asked=host is not None or port is not None)) is None:
        return 1
    if not response.get("ok"):
        return _explain_refused_launch(target, response)
    link = response["result"]
    if note := _plain_http_note(link["url"]):
        print(note)
    if link.get("note"):  # a specific-address Webapp whose Nous sign-in is registered for another address
        print(link["note"])
    if link.get("sign_in"):
        # The Webapp is behind the dashboard's sign-in: the page asks for it, so its address is no secret.
        if not args.no_open and _open(link["url"]):
            print("Opened the Webapp in your browser. Sign in with your dashboard account.")
        else:
            print(f"Open the Webapp and sign in with your dashboard account: {link['url']}")
        return 0
    if link.get("private"):
        # macOS, the BSDs, illumos, WSL: nothing checks who redeems this one-use link, so it never goes to a
        # browser launcher, whose arguments other users' processes can read. A page only this user can read
        # carries it to the browser; failing that, the user opens it by hand.
        if not args.no_open and _open_privately(target, link["url"]):
            print("Opened the Webapp in your browser.")
            print(f"If no browser opened, run `{_rerun_command('--no-open')}` for a link.")
            return 0
        print(f"Open this link in your browser within {link['expires_in_seconds']} seconds. It works "
              "once and signs the browser in as you, so keep it private:")
        print(f"  {link['url']}")
        return 0
    if not args.no_open and _open(link["url"]):
        print("Opened the Webapp in your browser.")
        return 0
    print(f"Open the Webapp with this one-use link (valid for {link['expires_in_seconds']} seconds):")
    print(f"  {link['url']}")
    return 0
