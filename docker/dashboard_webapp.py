"""HERMES_DASHBOARD=1: the gateway serves the Webapp at the dashboard's address.

The image's ``dashboard`` s6 slot used to start ``hermes dashboard``, a second copy of Hermes beside
the gateway. With ``HERMES_DASHBOARD`` set, container start now points the gateway's Webapp at the
dashboard's host and port instead, through the managed overlay (``/etc/hermes/config.yaml``, on the
container's own filesystem). The user's ``config.yaml`` on the data volume is never written, and a
container recreated without ``HERMES_DASHBOARD`` comes back with no overlay.

The move is refused for the same reasons ``hermes gateway migrate --backends`` refuses it; the slot then
starts ``hermes dashboard`` exactly as before and says why.

Three steps, run by ``docker/dashboard-webapp-setup.sh`` from ``02-reconcile-profiles``:

``remove OVERLAY``
    As root, stdlib only: delete an overlay this module wrote on an earlier start, so the plan below
    judges the user's own settings.
``plan OVERLAY``
    As ``hermes``: print one JSON line, ``{"serve": "webapp", "host", "port", "public_url"}`` or
    ``{"serve": "dashboard", "reason"}``.
``apply OVERLAY DECISION``
    As root, stdlib only: read the plan from stdin, check its values again, write the overlay for
    ``webapp``, and record the outcome (``webapp`` or ``dashboard``) in *DECISION* for the slot.

The slot itself (``docker/s6-rc.d/dashboard/run``) uses ``start-gateway`` (start the gateway's s6 slot
without recording operator intent), ``serving`` (the address answers), and ``port-free`` and ``remove``
when the Webapp never serves; setup
runs ``forget`` first, so a gateway only the slot started does not boot once ``HERMES_DASHBOARD`` is gone.
"""
from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import sys
from pathlib import Path

HEADER = "# Written by the Hermes image at container start for HERMES_DASHBOARD. Do not edit.\n"
_TRUE = {"1", "true", "TRUE", "True", "yes", "YES", "Yes"}
_HOME = "/opt/data"


def enabled(env=os.environ) -> bool:
    """``HERMES_DASHBOARD`` as the slot's run script reads it."""
    return env.get("HERMES_DASHBOARD", "") in _TRUE


def ours(path: Path) -> bool:
    """Whether *path* is an overlay this module wrote (read errors count as not ours)."""
    try:
        with open(path, encoding="utf-8") as handle:
            return handle.readline() == HEADER
    except OSError:
        return False


def remove(overlay: Path) -> None:
    if ours(overlay):
        overlay.unlink()


def _dashboard(reason: str) -> dict:
    return {"serve": "dashboard", "reason": reason}


def plan(overlay: Path, env=os.environ) -> dict:
    """Where the gateway's Webapp serves the dashboard's address, or why it cannot (as ``hermes``).
    The launch settings (the dashboard's host and port, the home, the managed directory, the public
    URL and session token variables) are read from *env* as container start gives it, before any
    ``.env`` value: the slot's run script and the old dashboard read the address from there only."""
    launch = dict(env)
    with _config_references_resolved(Path(launch.get("HERMES_HOME") or _HOME)):
        return _plan(overlay, launch)


@contextlib.contextmanager
def _config_references_resolved(home: Path):
    """For the time of the plan, the variables ``config.yaml`` references as ``${VAR}`` hold the value
    the home's ``.env`` or the managed ``.env`` gives them, in this process's environment: the gateway
    (and the old dashboard) loads those files before it reads ``config.yaml``, over the container's
    environment, so a reference set only there resolves as it will for the gateway. Nothing else of the
    ``.env`` is taken, and no launch-only key (the gateway's loader ignores those in ``.env``).
    Read-only (``env_loader.resolve_home_dotenv``): nothing is written or printed, the environment is
    put back, and external secret sources are not asked (``secret_source_blocker`` stops the plan for
    those)."""
    from hermes_cli.config import _env_ref_snapshot, read_user_config_raw
    from hermes_cli.env_loader import resolve_home_dotenv
    from hermes_constants import is_launch_only_env_key
    from ruamel.yaml.error import YAMLError
    try:
        referenced = set(_env_ref_snapshot(read_user_config_raw(home / "config.yaml") or {}))
    except (OSError, ValueError, YAMLError):
        referenced = set()  # the plan reports an unreadable config.yaml itself
    loaded = {name: value for name, value in (resolve_home_dotenv(home) if referenced else {}).items()
              if name in referenced and not is_launch_only_env_key(name)}
    before = {name: os.environ.get(name) for name in loaded}
    os.environ.update(loaded)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _plan(overlay: Path, env) -> dict:
    from gateway.webapp_listener import configured_port
    from hermes_cli.gateway_migrate_backends_host import SystemHost
    from hermes_cli.gateway_migrate_backends_plan import (
        _canonical, backend_url_env, format_address, resolve_public_url, secret_source_blocker,
    )

    host_text = env.get("HERMES_DASHBOARD_HOST") or "0.0.0.0"
    port = configured_port(env.get("HERMES_DASHBOARD_PORT") or "9119")
    if port is None:
        return _dashboard("HERMES_DASHBOARD_PORT is not a port number (1-65535).")
    managed = _managed_dir(env)
    if managed.resolve() != overlay.parent.resolve():
        return _dashboard(f"HERMES_MANAGED_DIR points the gateway's managed configuration at {managed}, which "
                          "this image does not write.")
    if overlay.exists():
        return _dashboard(f"{overlay} is a managed configuration this image did not write.")
    home = SystemHost(Path(env.get("HERMES_HOME") or _HOME))
    problem = home.config_problem()
    if problem:
        return _dashboard(f"{problem}.")
    bind = home.accepted_webapp_host(host_text)
    if bind is None:
        return _dashboard(f"HERMES_DASHBOARD_HOST={host_text} is not an address the Webapp binds: it takes "
                          "127.0.0.1, ::1, localhost, 0.0.0.0, :: or one IP address of this container.")
    standalone = _standalone_profiles(home.home)
    if standalone:
        return _dashboard("profile(s) " + ", ".join(standalone) + " run their own gateway "
                          "(gateway.standalone: true), which would ask for the same port.")
    settings = home.webapp_settings()
    if settings.enabled and (_canonical(settings.host), settings.port) != (_canonical(bind), port):
        return _dashboard(f"the Webapp is already enabled on {format_address(settings.host, settings.port)}, "
                          f"not on the dashboard's {format_address(bind, port)}.")
    written = _user_webapp_conflict(home, bind, port)
    if written:
        return _dashboard(f"config.yaml sets {written}, and the Webapp would serve the dashboard's "
                          f"{format_address(bind, port)}.")
    public_url, refused = resolve_public_url(home.effective_config(), backend_url_env(home, dict(env)))
    if refused:
        return _dashboard(f"{refused} is not one the gateway accepts as webapp.public_url "
                          "(http:// or https:// with no credentials, query or fragment).")
    if _local_only(bind) and not public_url and not settings.public_url and _session_token_set(home, env):
        # A loopback listener with no public URL is not gated, and it does not take the provisioned
        # token, so a client that presents HERMES_DASHBOARD_SESSION_TOKEN would be refused.
        return _dashboard("HERMES_DASHBOARD_SESSION_TOKEN is set and the Webapp on a loopback address does not "
                          "accept it.")
    blocker = secret_source_blocker(home, address=(bind, port))
    if blocker:
        return _dashboard(blocker)
    reason = home.proposed_webapp_reason(bind, port, public_url) or home.bundle_missing()
    if reason:
        return _dashboard(f"the gateway would keep the Webapp off: {reason}.")
    return {"serve": "webapp", "host": bind, "port": port, "public_url": public_url or ""}


def _managed_dir(env) -> Path:
    """The directory the gateway reads its managed configuration from (``hermes_cli.managed_scope``):
    ``HERMES_MANAGED_DIR`` when set, else ``/etc/hermes``."""
    override = str(env.get("HERMES_MANAGED_DIR") or "").strip()
    return Path(override) if override else Path("/etc/hermes")


def _user_webapp_conflict(home, bind: str, port: int) -> str | None:
    """The first ``webapp.enabled``/``host``/``port`` the user wrote (as the gateway expands it) that
    differs from the Webapp on the dashboard's address, as ``key: value``; None when none does."""
    from hermes_cli.gateway_migrate_backends_plan import _canonical
    raw = home.read_config().get("webapp")
    if not isinstance(raw, dict):
        return None
    block = home.effective_config().get("webapp") or {}
    for key, target in (("enabled", True), ("host", bind), ("port", port)):
        if key not in raw:
            continue
        value = block.get(key, raw[key])
        if key == "host":
            same = isinstance(value, str) and _canonical(value) == _canonical(target)
        elif key == "port":
            same = str(value) == str(target)
        else:
            same = value is True
        if not same:
            return f"webapp.{key}: {str(value).lower() if isinstance(value, bool) else value}"
    return None


def _local_only(host: str) -> bool:
    from gateway.webapp_listener import _local_only as local_only
    return local_only(host)


def _session_token_set(home, env) -> bool:
    """Whether the dashboard would run with a provisioned session token (environment, the home's
    ``.env`` or the managed ``.env``)."""
    key = "HERMES_DASHBOARD_SESSION_TOKEN"
    return any(str(source.get(key) or "").strip() for source in (env, home.dotenv(), home.managed_env()))


def _standalone_profiles(root: Path) -> list[str]:
    from hermes_cli.profiles import profile_is_standalone
    folder = root / "profiles"
    try:
        entries = sorted(p for p in folder.iterdir() if p.is_dir())
    except OSError:
        return []
    return [p.name for p in entries if profile_is_standalone(p)]


_RUNNING_STATES = {"running", "draining", "degraded"}  # what container_boot reads as a run intent


def slot_marker(home: Path) -> Path:
    """Left in the home when the slot, not the operator, started the gateway."""
    return Path(home) / "webapp" / "dashboard-slot-started-gateway"


def mark_slot_started(home: Path) -> None:
    marker = slot_marker(home)
    marker.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker.write_text("1\n", encoding="utf-8")


def forget_slot_start(home: Path) -> None:
    """At container start, before the boot reconciler: a gateway the slot started has no operator
    intent, yet a signal stop leaves its own ``gateway_state: running``, which the reconciler boots.
    Without an operator ``desired_state`` since, record it as stopped, as a clean stop would."""
    marker = slot_marker(home)
    if not marker.exists():
        return
    state = Path(home) / "gateway_state.json"
    try:
        data = json.loads(state.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        data = None
    if isinstance(data, dict) and data.get("desired_state") is None and data.get("gateway_state") in _RUNNING_STATES:
        staged = state.with_name(f".{state.name}.{os.getpid()}")
        staged.write_text(json.dumps({**data, "gateway_state": "stopped"}) + "\n", encoding="utf-8")
        os.replace(staged, state)
    marker.unlink(missing_ok=True)


SUPERVISOR_CHECKS = 20  # half a second apart: how long start_gateway waits for the slot's supervisor


def start_gateway(home: Path, service: Path) -> str:
    """Start the gateway's s6 slot for the Webapp without recording operator intent (unlike
    ``hermes gateway start``); as ``hermes``. Returns what happened, for ``docker logs``."""
    import subprocess
    import time
    # The scan that supervises the slot has no readiness notification, so this can run before the
    # slot's s6-supervise listens; s6-svstat fails until it does, and s6-svc -u would fail with it.
    for check in range(SUPERVISOR_CHECKS):
        wanted = subprocess.run(["/command/s6-svstat", "-o", "wantedup", str(service)],
                                capture_output=True, text=True, check=False, timeout=10)
        if wanted.returncode == 0:
            break
        if check + 1 < SUPERVISOR_CHECKS:
            time.sleep(0.5)
    if wanted.stdout.strip() == "true":
        return "was already started"
    mark_slot_started(home)
    started = subprocess.run(["/command/s6-svc", "-u", str(service)], capture_output=True, text=True, check=False, timeout=10)
    return "was started" if started.returncode == 0 else f"could not be started ({started.stderr.strip()})"


def port_free(host: str, port: int) -> bool:
    """Whether nothing answers on *host*:*port* (a wildcard is dialled on its loopback)."""
    import socket
    dial = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    try:
        with socket.create_connection((dial, port), timeout=2):
            return False
    except OSError:
        return True


def serving(host: str, port: int) -> bool:
    """Whether the address answers HTTP, other than the gateway's 503 while it is still starting."""
    import urllib.error
    import urllib.request
    dial = {"0.0.0.0": "127.0.0.1", "::": "::1"}.get(host, host)
    url = f"http://{f'[{dial}]' if ':' in dial else dial}:{port}/api/status"
    try:  # straight to the address: a container's http_proxy would otherwise answer for it
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=5):
            return True
    except urllib.error.HTTPError as exc:
        return exc.code != 503
    except OSError:
        return False


def _checked(decision: dict) -> dict:
    """The plan's values again, as root: a plain host, a port, an http(s) URL with no spaces or quotes."""
    host, port, url = decision.get("host"), decision.get("port"), decision.get("public_url", "")
    if not isinstance(host, str):
        raise ValueError("host")
    if host != "localhost":
        ipaddress.ip_address(host)  # ValueError for anything else
    if not (isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535):
        raise ValueError("port")
    if not isinstance(url, str) or (url and (not url.startswith(("http://", "https://"))
                                           or any(c.isspace() or c in "\"'\\" for c in url))):
        raise ValueError("public_url")
    return {"enabled": True, "host": host, "port": port, **({"public_url": url} if url else {})}


def _loopback(host: str) -> bool:
    return host == "localhost" or ipaddress.ip_address(host).is_loopback


def apply(overlay: Path, decision_file: Path, text: str) -> str:
    """Write the overlay for a ``webapp`` plan; record the outcome; return the line for ``docker logs``.
    The two agree: when the outcome cannot be recorded (``OSError``), no overlay of ours is left."""
    try:
        decision = json.loads(text)
        webapp = _checked(decision) if decision.get("serve") == "webapp" else None
        reason = None if webapp else str(decision.get("reason") or "the plan gave no reason.")
    except (ValueError, TypeError, AttributeError):
        webapp, reason = None, "the plan could not be read."
    if webapp is not None:
        try:
            overlay.parent.mkdir(parents=True, exist_ok=True)
            staged = overlay.with_name(f".{overlay.name}.{os.getpid()}")
            body = "".join(f"  {key}: {json.dumps(value)}\n" for key, value in webapp.items())
            staged.write_text(HEADER + "webapp:\n" + body, encoding="utf-8")
            staged.chmod(0o644)
            os.replace(staged, overlay)
        except OSError as exc:
            webapp, reason = None, f"{overlay} could not be written ({exc.strerror or exc})."
    try:
        decision_file.parent.mkdir(parents=True, exist_ok=True)
        decision_file.write_text("webapp\n" if webapp else "dashboard\n", encoding="utf-8")
    except OSError:
        # The slot starts `hermes dashboard` unless this file says webapp; an overlay left behind
        # would have the gateway bind the same address.
        remove(overlay)
        raise
    if webapp:
        line = (f"[dashboard] HERMES_DASHBOARD=1: the gateway serves the Webapp at {webapp['host']}:"
                f"{webapp['port']} instead of starting `hermes dashboard` (settings in {overlay}).")
        if _loopback(webapp["host"]) and not webapp.get("public_url"):
            line += ("\n[dashboard] On a loopback address the page does not carry a browser credential: run "
                     "`docker exec <container> hermes webapp --no-open` for a one-use sign-in link.")
        return line
    return f"[dashboard] HERMES_DASHBOARD=1: starting `hermes dashboard` as before, because {reason}"


def _run_remove(overlay: str) -> int:
    remove(Path(overlay))
    return 0


def _run_plan(overlay: str) -> int:
    try:
        decision = plan(Path(overlay))
    except Exception as exc:  # health: allow BLE001 -- any failure must keep today's dashboard; the type names it, the text may quote config
        decision = _dashboard(f"the check failed ({type(exc).__name__}).")
    print(json.dumps(decision))
    return 0


def _run_apply(overlay: str, decision_file: str) -> int:
    try:
        print(apply(Path(overlay), Path(decision_file), sys.stdin.read()), file=sys.stderr)
    except OSError as exc:
        print(f"[dashboard] HERMES_DASHBOARD=1: starting `hermes dashboard` as before, because {decision_file} "
              f"could not be written ({exc.strerror or exc}).", file=sys.stderr)
        return 1
    return 0


def _run_forget(home: str) -> int:
    forget_slot_start(Path(home))
    return 0


def _run_start_gateway(home: str, service: str) -> int:
    print(f"[dashboard] The gateway {start_gateway(Path(home), Path(service))}.", file=sys.stderr)
    return 0


def _run_port_free(host: str, port: str) -> int:
    return 0 if port_free(host, int(port)) else 1


def _run_serving(host: str, port: str) -> int:
    return 0 if serving(host, int(port)) else 1


#: step -> (its arguments, as the usage line names them; what runs it). Further arguments are ignored.
_STEPS = {
    "remove": ("OVERLAY", _run_remove),
    "plan": ("OVERLAY", _run_plan),
    "apply": ("OVERLAY DECISION", _run_apply),
    "forget": ("HOME", _run_forget),
    "start-gateway": ("HOME SERVICE", _run_start_gateway),
    "port-free": ("HOST PORT", _run_port_free),
    "serving": ("HOST PORT", _run_serving),
}


def main(argv: list[str]) -> int:
    names, step = _STEPS.get(argv[0] if argv else "", ("", None))
    count = len(names.split())
    if step is None or len(argv) - 1 < count:
        print("usage: dashboard_webapp.py " + " | ".join(f"{name} {args}" for name, (args, _run) in _STEPS.items()),
              file=sys.stderr)
        return 2
    return step(*argv[1:1 + count])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
