"""``hermes doctor``'s Mobile App Connection rows: the prerequisites for connecting the
Hermes Mobile app to this gateway, in either mode (SSH & Mosh over the LAN, or the
Gateway-address mode behind a tunnel). Read-only; changes no configuration.

Every check here earns its place from a real setup that went wrong:

* the sign-in gate must be engaged for the app's token sign-in to survive its WebSocket
  step (gate OFF on a loopback bind admits REST but 403s the standing credential on
  ``/api/ws``);
* the Windows OpenSSH firewall rule ships ``Profile: Private`` and silently does not apply
  on a Public-classified network — packets never reach sshd;
* the Windows "OpenSSH Server" feature install can die with ``source files could not be
  found`` — the Win32-OpenSSH MSI (winget: ``Microsoft.OpenSSH.Preview``) is the reliable
  route;
* push pairing needs the ``hermes-mobile-app-connector`` plugin enabled;
* the SSH client contract locates ``hermes`` itself, but having it on PATH removes the
  failure mode.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import urllib.request

from hermes_cli.doctor_report import (
    Finding, check_bool, check_info, check_ok, check_warn, doctor_check, warn_on_error,
)

CONNECTOR_PLUGIN = "hermes-mobile-app-connector"
_SESSION_TOKEN_ENV = "HERMES_DASHBOARD_SESSION_TOKEN"
_MIN_TOKEN_LEN = 32  # the session-token provider skips registration below this


def _webapp_bind() -> tuple[str, int, bool, str]:
    """(probe host, port, enabled, public_url) from ``webapp.*`` config. A wildcard bind is
    probed on its loopback side — ``0.0.0.0`` is not dialable."""
    from hermes_cli.config import load_config
    cfg = load_config() or {}
    webapp = cfg.get("webapp") or {}
    host = str(webapp.get("host") or "127.0.0.1").strip() or "127.0.0.1"
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    try:
        port = int(webapp.get("port") or 9120)
    except (TypeError, ValueError):
        port = 9120
    return probe_host, port, bool(webapp.get("enabled")), str(webapp.get("public_url") or "")


def _probe_status(host: str, port: int, timeout: float = 3.0) -> dict | None:
    """``GET /api/status`` from the listener; ``None`` when it does not answer."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/status", timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


_PORT_22_CACHE: bool | None = None


def _port_22_listening(timeout: float = 1.5) -> bool:
    """One probe per process: a doctor run happens once per process, and a test suite
    running the whole chain repeatedly should not pay a (possibly timing-out) connect
    on every run."""
    global _PORT_22_CACHE
    if _PORT_22_CACHE is not None:
        return _PORT_22_CACHE
    try:
        with socket.create_connection(("127.0.0.1", 22), timeout=timeout):
            _PORT_22_CACHE = True
    except OSError:
        _PORT_22_CACHE = False
    return _PORT_22_CACHE


_SSH_READINESS_CACHE: dict | None = None


def _windows_ssh_readiness() -> dict:
    """Best-effort Windows SSH facts: ``sshd`` service state, inbound-22 allow rules'
    profiles, and the active network categories. Missing/None keys = could not tell.
    Cached per process — the name-filtered firewall query is ~2s, but enumerating every
    inbound rule the obvious way measured ~90s on a workstation with a full rule set."""
    global _SSH_READINESS_CACHE
    if _SSH_READINESS_CACHE is not None:
        return _SSH_READINESS_CACHE
    facts: dict = {"service": None, "rule_profiles": [], "categories": []}
    try:
        out = subprocess.run(["sc", "query", "sshd"], capture_output=True, text=True, timeout=10,
                             check=False).stdout
        if "RUNNING" in out:
            facts["service"] = "running"
        elif "STATE" in out or "SERVICE_NAME" in out:
            facts["service"] = "stopped"
        else:
            facts["service"] = "missing"
    except Exception:
        pass
    script = (
        "$rules = Get-NetFirewallRule -DisplayName '*ssh*' -ErrorAction SilentlyContinue | "
        "Where-Object { $_.Enabled -eq 'True' -and $_.Direction -eq 'Inbound' -and $_.Action -eq 'Allow' }; "
        "$profs = foreach ($r in $rules) { $pf = $r | Get-NetFirewallPortFilter; "
        "if ((\"$($pf.LocalPort)\" -split ',') -contains '22') { \"$($r.Profile)\" } }; "
        "\"RULES=\" + (($profs | ForEach-Object { \"$_\" }) -join ';'); "
        "\"CATS=\" + ((Get-NetConnectionProfile | ForEach-Object { $_.NetworkCategory }) -join ',')"
    )
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", script],
                             capture_output=True, text=True, timeout=60, check=False).stdout
        for line in out.splitlines():
            if line.startswith("RULES="):
                facts["rule_profiles"] = [p.strip() for p in line[6:].split(";") if p.strip()]
            elif line.startswith("CATS="):
                facts["categories"] = [c.strip() for c in line[5:].split(",") if c.strip()]
    except Exception:
        pass
    _SSH_READINESS_CACHE = facts
    return facts


def _rule_covers(rule_profiles: list, category: str) -> bool:
    """An inbound allow rule covers *category* when its Profile names it (a rule may carry
    several) or is ``Any``/``All``."""
    wanted = str(category).lower()
    for p in rule_profiles:
        for part in str(p).lower().split(","):
            if part.strip() in ("any", "all", wanted):
                return True
    return False


@doctor_check(on_error="Mobile app connection", detail="(could not check: {e})")
def _check_mobile_connection(should_fix: bool, f: Finding) -> None:
    """Mobile-app prerequisites: Webapp listener, sign-in gate, session token, connector
    plugin, and (for SSH & Mosh) a reachable sshd whose firewall rule covers the network."""
    probe_host, port, enabled, public_url = _webapp_bind()
    status = _probe_status(probe_host, port)

    if status is None:
        check_warn("Gateway Webapp listener is not serving", f"(http://{probe_host}:{port}/api/status unanswered)")
        if not enabled:
            f.manual_issues.append(
                "Hermes Mobile needs the gateway Webapp listener (both modes dial it): run "
                "`hermes webapp --host 127.0.0.1 --port 9120 --no-open` — it enables the listener and "
                "restarts the gateway once — then confirm with `hermes webapp --status`."
            )
        else:
            f.manual_issues.append(
                "The Webapp is enabled but not answering: check `hermes gateway status` and "
                "`hermes webapp --status`, then `hermes gateway restart` from your own shell "
                "(the agent cannot restart the gateway it runs inside)."
            )
    else:
        auth_required = bool(status.get("auth_required"))
        providers = [str(p) for p in (status.get("auth_providers") or [])]
        check_bool(
            auth_required,
            ("Sign-in gate is engaged", f"(providers: {', '.join(providers) or 'none'})"),
            ("Sign-in gate is OFF", "(loopback bind without webapp.public_url)"),
        )
        if not auth_required:
            check_info("The app signs in over REST and then opens /api/ws; with the gate off the WS step "
                       "rejects standing credentials and the app dies after a successful sign-in.")
            f.manual_issues.append(
                "Engage the Webapp sign-in gate for mobile token sign-in while keeping the listener "
                "loopback-only: `hermes config set webapp.public_url http://<lan-ip>:9120`, then "
                "`hermes gateway restart` from your own shell."
            )
        elif providers and "session-token" not in providers and not public_url:
            check_info("No deployment session token provider is registered — the app's Token sign-in "
                       "method needs one (see the next rows).")

    token = (os.environ.get(_SESSION_TOKEN_ENV) or "").strip()
    check_bool(
        len(token) >= _MIN_TOKEN_LEN,
        ("Deployment session token provisioned", "(token-mode sign-in ready)"),
        ("Deployment session token is not provisioned", "(the app's Token sign-in needs one)"),
    )
    if len(token) < _MIN_TOKEN_LEN:
        f.manual_issues.append(
            f"Provision the deployment session token for Hermes Mobile: add "
            f"`{_SESSION_TOKEN_ENV}=<random value, at least {_MIN_TOKEN_LEN} characters, e.g. "
            "`python -c \"import secrets; print(secrets.token_urlsafe(32))\"`> to the Hermes `.env` "
            "file (`hermes config env-path` prints it), then `hermes gateway restart` from your own shell."
        )

    with warn_on_error(""):
        from hermes_cli.doctor import HERMES_HOME
        from pm.plugins_state import read_home_selection
        sel = (read_home_selection(HERMES_HOME) or {}).get("plugins") or {}
        disabled = {str(n) for n in (sel.get("disabled") or ())}
        check_bool(
            CONNECTOR_PLUGIN not in disabled,
            ("Push-notification connector is enabled", f"({CONNECTOR_PLUGIN})"),
            ("Push-notification connector is disabled", f"({CONNECTOR_PLUGIN})"),
        )
        if CONNECTOR_PLUGIN in disabled:
            f.manual_issues.append(
                f"Run `hermes plugins enable {CONNECTOR_PLUGIN}` (Hermes Mobile push notifications), "
                "then restart the gateway."
            )

    hermes_on_path = shutil.which("hermes") is not None
    check_bool(
        hermes_on_path,
        ("`hermes` is on PATH", "(the SSH contract locates it either way)"),
        ("`hermes` is not on PATH", "(non-interactive SSH sessions may not find it)"),
    )

    listening = _port_22_listening()
    if sys.platform.startswith("win"):
        facts = _windows_ssh_readiness()
        service = facts.get("service")
        if service == "running":
            check_ok("OpenSSH Server (sshd) service is running")
        elif service == "stopped":
            check_warn("OpenSSH Server (sshd) is installed but not running")
            f.manual_issues.append("Start it: `Start-Service sshd` (PowerShell, elevated), or "
                                   "`hermes`-side nothing — this is a Windows service, not a Hermes one.")
        elif service == "missing":
            check_warn("OpenSSH Server is not installed", "(nothing listening on port 22)" if not listening else "")
            f.manual_issues.append(
                "Install OpenSSH Server for Hermes Mobile's SSH mode. The Windows feature install "
                "(Add-WindowsCapability OpenSSH.Server) can fail with 'source files could not be found'; "
                "the Win32-OpenSSH MSI is the reliable route: `winget install -e --id Microsoft.OpenSSH.Preview`."
            )
        else:
            check_info("OpenSSH Server service state could not be determined")
        if listening:
            check_ok("Port 22 is listening")
        else:
            check_warn("Port 22 is not listening", "(the phone cannot reach sshd)")
        rules, cats = facts.get("rule_profiles") or [], facts.get("categories") or []
        if rules and cats:
            uncovered = [c for c in cats if not _rule_covers(rules, c)]
            check_bool(
                not uncovered,
                ("Inbound-22 firewall rules cover every active network profile", f"(profiles: {', '.join(sorted(set(rules)))})"),
                ("Inbound-22 firewall rules do NOT cover the active network", f"(categories: {', '.join(uncovered)})"),
            )
            if uncovered:
                check_info("A rule that looks healthy can still be inert: the Win32-OpenSSH installer ships "
                           "Profile=Private, and a home network classified Public gets no allow — packets "
                           "never reach sshd.")
                f.manual_issues.append(
                    "Widen the SSH firewall rule to the networks the phone actually uses (elevated): "
                    "`Set-NetFirewallRule -DisplayName '<the sshd rule>' -Profile Any`, or reclassify the "
                    "network (`Set-NetConnectionProfile -InterfaceAlias '<name>' -NetworkCategory Private`)."
                )
        elif cats:
            check_info("No enabled inbound allow rule for port 22 was found — install OpenSSH Server first, or add the rule")
    else:
        if listening:
            check_ok("Port 22 is listening", "(sshd reachable for SSH-mode clients on this host)")
        else:
            check_info("Port 22 is not listening on this host — SSH mode needs a reachable sshd (platform-specific setup)")
        if not public_url:
            check_info("Gateway-address mode needs a private HTTPS tunnel (Tailscale Serve or Cloudflare "
                       "Tunnel) in front of the loopback listener — see the Hermes Mobile docs.")
