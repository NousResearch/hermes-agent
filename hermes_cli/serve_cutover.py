"""Read-only facts behind the web-surface rows of ``hermes doctor`` and ``hermes status``: who owns this
home's chat sessions (the gateway, or a standalone ``hermes serve`` / ``hermes dashboard`` in
``dashboard.sessions: legacy`` mode) and the next step to the gateway's Webapp.

Every probe here only reads: config through ``sessions_mode`` and ``webapp_settings`` (of the home whose
gateway serves this one), the gateway snapshot, and the ``gateway migrate --backends`` report scan (``ps``,
``/proc``, ``systemctl show``, ``launchctl print``, ``schtasks /Query``), judged per home by the
``hermes update`` old-backend notice's own check (``backends_serving_home``). Nothing stops, starts or writes a
service, unit or config file; doctor's gateway snapshot, like ``hermes status``'s, may remove this home's stale
``gateway.pid`` (its process verified gone).
Each probe that fails reads as unknown, so a host without systemd, launchd or schtasks reports what it can.
An agent Hermes Cloud runs (``HERMES_HOSTING=nous_cloud``) is managed by the platform and gets no note.

``hermes doctor`` runs the full scan. ``hermes status`` (``thorough=False``) starts no process on a host
with no serve/dashboard unit file in the usual systemd/launchd folders (and no launchd plist that runs one):
it reads config and those files only, and scans only when such a file exists, so a backend started by hand shows in doctor, not in status.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_cli.config_backend import ConfigBackendUnavailable

_log = logging.getLogger(__name__)

#: The verdicts, in the order a host is judged.
CLOUD, LEGACY, STANDALONE, CLEAN = "cloud", "legacy", "standalone", "clean"
_NEXT_STEP_LEGACY = ("Remove `dashboard.sessions: legacy` from config.yaml so this backend relays sessions to "
                     "the gateway, or run `{hermes} webapp` to use the gateway's Webapp.")
_NEXT_STEP_STANDALONE = ("Run `{hermes} webapp` for the gateway's Webapp ({gateway}); see what a move would do "
                         "with `{hermes} gateway migrate --backends --apply --dry-run` (changes nothing).")
#: Where hand-written serve/dashboard units and plists live (``collect_backends`` reads the same names).
_UNIT_DIRS = ("~/.config/systemd/user", "/etc/systemd/user", "/etc/systemd/system", "/usr/lib/systemd/user",
              "/usr/lib/systemd/system", "/lib/systemd/system", "~/Library/LaunchAgents", "/Library/LaunchAgents",
              "/Library/LaunchDaemons")
_UNIT_WORDS = ("hermes-serve", "hermes-dashboard", "hermes-backend")


@dataclass
class CutoverFacts:
    verdict: str
    sessions_mode: Optional[str] = None
    webapp_enabled: Optional[bool] = None
    gateway_installed: Optional[bool] = None
    gateway_running: Optional[bool] = None
    #: How to type ``hermes`` for this home in a fresh shell (``hermes -p NAME``): every printed step uses it.
    command: str = "hermes"
    #: The same for the home whose gateway serves this one (the default home's for a named profile it serves):
    #: ``gateway install`` is run there, since a named profile is refused a gateway of its own.
    gateway_command: str = "hermes"
    #: This home's standalone serve/dashboard backends (Desktop's own are left out): one dict each.
    backends: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _read(probe: Callable[[], Any], unknown: Any) -> Any:
    """*probe*'s answer, or *unknown* when it fails: one broken probe must not hide the others."""
    try:
        return probe()
    # ConfigBackendUnavailable is a SystemExit: a home whose remote config cannot be reached reads as unknown too.
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- diagnostics boundary: any probe failure reads as unknown, logged
        _log.debug("web surface probe %s failed", getattr(probe, "__name__", probe), exc_info=True)
        return unknown


def _sessions_mode() -> Optional[str]:
    from hermes_cli.web_server_session_relay import sessions_mode
    return sessions_mode()


def _home() -> Path:
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home())


def _gateway_home() -> Path:
    """The home whose gateway serves this one: the default home's for a named profile it multiplexes (the
    way ``hermes webapp`` picks it), else this home."""
    from hermes_cli.gateway_runtime_multiplex import implied_host_root
    home = _home()
    return implied_host_root(home) or home


def _webapp_enabled() -> Optional[bool]:
    """``webapp.enabled`` of the home whose gateway serves this one."""
    from gateway.webapp_listener import webapp_settings
    return webapp_settings(_gateway_home()).enabled


def _gateway_state() -> tuple[Optional[bool], Optional[bool]]:
    """``(installed, running)`` of the gateway that serves this home. A named profile the default
    multiplexer serves has no service of its own: its gateway is that running multiplexer (installed
    unknown), else the host home's stopped service, if one is installed."""
    from agent.runtime_scope import bind_profile_scope
    from hermes_cli import gateway
    snapshot = gateway.get_gateway_runtime_snapshot()
    if not snapshot.running and gateway.named_profile_served_by_running_multiplexer():
        return None, True
    host = _gateway_home()
    if snapshot.running or snapshot.service_installed or host == _home():
        return snapshot.service_installed, snapshot.running
    # Only the host's unit, plist or task is read: a pid probe there would clean up another home's records.
    with bind_profile_scope(host, hydrate_secrets=False):
        return gateway._is_service_installed(), False


def _command() -> str:
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    return hermes_command(str(_home()), powershell=os.name == "nt")


def _gateway_command() -> str:
    from hermes_cli.gateway_migrate_backends_plan import hermes_command
    return hermes_command(str(_gateway_home()), powershell=os.name == "nt")


def _unit_files_present() -> bool:
    """A serve/dashboard unit file or plist in the usual folders: file reads, no process."""
    for folder in _UNIT_DIRS:
        try:
            names = os.listdir(os.path.expanduser(folder))
        except OSError:
            continue
        if any(word in name for name in names for word in _UNIT_WORDS):
            return True
    return _backend_plist_present()


def _backend_plist_present() -> bool:
    """A launchd plist under any name (``ai.hermes.dashboard.plist``) whose ``ProgramArguments`` run
    ``hermes dashboard`` / ``hermes serve``: the way ``collect_backends`` recognises one."""
    from hermes_cli.gateway_migrate_backends import _launchd_plists
    from hermes_cli.main_dashboard import _parse_dashboard_runtime
    return any(argv and _parse_dashboard_runtime(argv) is not None for _path, _home, argv in _launchd_plists().values())


def _standalone_backends() -> list[dict]:
    """This home's serve/dashboard backends, running or installed and enabled (the read-only report scan)."""
    from hermes_cli.gateway_migrate_backends import collect_backends
    from hermes_cli.profiles_run_elsewhere import run_elsewhere_for_home
    from hermes_cli.update_backend_notice import backends_serving_home
    home = _home()
    if run_elsewhere_for_home(home) is not None:
        return []  # a plugin runs this profile elsewhere: no backend of its home to move
    return [{"supervisor": i.supervisor, "unit": i.unit, "running": i.running, "pid": i.pid, "state": i.state}
            for i in backends_serving_home(collect_backends(), home)]


def collect(*, thorough: bool = True) -> CutoverFacts:
    """Judge this host. Read-only; never raises. ``thorough=False`` (status) skips the gateway snapshot,
    which the status row does not use, and scans for backends only when a unit file exists."""
    from hermes_cli.hosting import hosted_by_nous_cloud
    if hosted_by_nous_cloud():
        return CutoverFacts(verdict=CLOUD)
    mode = _read(_sessions_mode, None)
    scan = thorough or _read(_unit_files_present, False)
    backends = _read(_standalone_backends, []) if scan else []
    installed, running = _read(_gateway_state, (None, None)) if thorough else (None, None)
    verdict = LEGACY if mode == "legacy" else STANDALONE if backends else CLEAN
    return CutoverFacts(verdict=verdict, sessions_mode=mode, webapp_enabled=_read(_webapp_enabled, None),
                        gateway_installed=installed, gateway_running=running, backends=backends,
                        command=_read(_command, "hermes"), gateway_command=_read(_gateway_command, "hermes"))


def _gateway_words(facts: CutoverFacts) -> str:
    if facts.gateway_running:
        return "gateway running"
    if facts.gateway_installed:
        return "gateway installed, not running"
    if facts.gateway_installed is False:
        return f"gateway not installed: `{facts.gateway_command} gateway install` first"
    return "gateway state unknown"


def _backend_words(backend: dict) -> str:
    where = f" {backend['unit']}" if backend.get("unit") else ""
    return f"{backend['supervisor']}{where} ({'running' if backend.get('running') else 'enabled, not running'})"


def headline(facts: CutoverFacts) -> str:
    """One line on who owns this home's sessions."""
    if facts.verdict == CLOUD:
        return "Hermes Cloud manages the web surface"
    if facts.verdict == LEGACY:
        return "dashboard.sessions: legacy: standalone serve/dashboard keeps sessions in its own process"
    if facts.verdict == STANDALONE:
        return "standalone " + ", ".join(_backend_words(b) for b in facts.backends) + \
            "; sessions relayed to the gateway"
    return "gateway Webapp on" if facts.webapp_enabled else "gateway owns sessions"


def next_step(facts: CutoverFacts) -> Optional[str]:
    if facts.verdict == LEGACY:
        return _NEXT_STEP_LEGACY.format(hermes=facts.command)
    if facts.verdict == STANDALONE:
        return _NEXT_STEP_STANDALONE.format(hermes=facts.command, gateway=_gateway_words(facts))
    return None


def status_line(facts: CutoverFacts) -> Optional[str]:
    """``hermes status``'s Web row, or None where there is nothing to say (Cloud, a plain gateway host)."""
    if facts.verdict == CLOUD or (facts.verdict == CLEAN and not facts.webapp_enabled):
        return None
    hint = {LEGACY: f" (next: remove dashboard.sessions: legacy, or `{facts.command} webapp`)",
            STANDALONE: f" (next: `{facts.command} webapp`)"}.get(facts.verdict, "")
    return headline(facts) + hint
