"""Read-only facts behind the web-surface rows of ``hermes doctor`` and ``hermes status``: who owns this
home's chat sessions (the gateway, or a standalone ``hermes serve`` / ``hermes dashboard`` in
``dashboard.sessions: legacy`` mode) and the next step to the gateway's Webapp.

Every probe here only reads: config through ``sessions_mode`` and ``webapp_settings``, the gateway
snapshot, and the ``gateway migrate --backends`` report scan (``ps``, ``/proc``, ``systemctl show``,
``launchctl print``, ``schtasks /Query``). Nothing stops, starts or writes a service, unit or file. Each
probe that fails reads as unknown, so a host without systemd, launchd or schtasks reports what it can.
An agent Hermes Cloud runs (``HERMES_HOSTING=nous_cloud``) is managed by the platform and gets no note.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

_log = logging.getLogger(__name__)

#: The verdicts, in the order a host is judged.
CLOUD, LEGACY, STANDALONE, CLEAN = "cloud", "legacy", "standalone", "clean"
_DESKTOP_OWNED = frozenset({"desktop-ssh", "desktop-local"})
_NEXT_STEP_LEGACY = ("Remove `dashboard.sessions: legacy` from config.yaml so this backend relays sessions to "
                     "the gateway, or run `hermes webapp` to use the gateway's Webapp.")
_NEXT_STEP_STANDALONE = ("Run `hermes webapp` for the gateway's Webapp ({gateway}); see what a move would do "
                         "with `hermes gateway migrate --backends --apply --dry-run` (changes nothing).")


@dataclass
class CutoverFacts:
    verdict: str
    sessions_mode: Optional[str] = None
    webapp_enabled: Optional[bool] = None
    gateway_installed: Optional[bool] = None
    gateway_running: Optional[bool] = None
    #: This home's standalone serve/dashboard backends (Desktop's own are left out): one dict each.
    backends: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _read(probe: Callable[[], Any], unknown: Any) -> Any:
    """*probe*'s answer, or *unknown* when it fails: one broken probe must not hide the others."""
    try:
        return probe()
    except Exception:  # health: allow BLE001 -- diagnostics boundary: any probe failure reads as unknown, logged
        _log.debug("web surface probe %s failed", getattr(probe, "__name__", probe), exc_info=True)
        return unknown


def _sessions_mode() -> Optional[str]:
    from hermes_cli.web_server_session_relay import sessions_mode
    return sessions_mode()


def _webapp_enabled() -> Optional[bool]:
    from gateway.webapp_listener import webapp_settings
    from hermes_constants import get_hermes_home
    return webapp_settings(get_hermes_home()).enabled


def _gateway_state() -> tuple[Optional[bool], Optional[bool]]:
    from hermes_cli.gateway import get_gateway_runtime_snapshot
    snapshot = get_gateway_runtime_snapshot()
    return snapshot.service_installed, snapshot.running


def _standalone_backends() -> list[dict]:
    """This home's serve/dashboard backends, running or installed and enabled (the read-only report scan)."""
    from hermes_cli.gateway_migrate_backends import collect_backends
    return [{"supervisor": i.supervisor, "unit": i.unit, "running": i.running, "pid": i.pid, "state": i.state}
            for i in collect_backends() if i.this_home and i.supervisor not in _DESKTOP_OWNED]


def collect() -> CutoverFacts:
    """Judge this host. Read-only; never raises."""
    from hermes_cli.hosting import hosted_by_nous_cloud
    if hosted_by_nous_cloud():
        return CutoverFacts(verdict=CLOUD)
    mode = _read(_sessions_mode, None)
    backends = _read(_standalone_backends, [])
    installed, running = _read(_gateway_state, (None, None))
    verdict = LEGACY if mode == "legacy" else STANDALONE if backends else CLEAN
    return CutoverFacts(verdict=verdict, sessions_mode=mode, webapp_enabled=_read(_webapp_enabled, None),
                        gateway_installed=installed, gateway_running=running, backends=backends)


def _gateway_words(facts: CutoverFacts) -> str:
    if facts.gateway_running:
        return "gateway running"
    if facts.gateway_installed:
        return "gateway installed, not running"
    if facts.gateway_installed is False:
        return "gateway not installed: `hermes gateway install` first"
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
        return _NEXT_STEP_LEGACY
    if facts.verdict == STANDALONE:
        return _NEXT_STEP_STANDALONE.format(gateway=_gateway_words(facts))
    return None


def status_line(facts: CutoverFacts) -> Optional[str]:
    """``hermes status``'s Web row, or None where there is nothing to say (Cloud, a plain gateway host)."""
    if facts.verdict == CLOUD or (facts.verdict == CLEAN and not facts.webapp_enabled):
        return None
    hint = {LEGACY: " (next: remove dashboard.sessions: legacy, or `hermes webapp`)",
            STANDALONE: " (next: `hermes webapp`)"}.get(facts.verdict, "")
    return headline(facts) + hint
