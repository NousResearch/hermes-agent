"""One client attach: find (or start) the profile's owner, then mint its single-use session ticket.

Shared by ``hermes gateway attach`` (any local client) and Ink's ``ui-tui/scripts/gateway_bootstrap.py``.
The ticket is a credential for the one process that dials: never log it, never put it in a repr.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hermes_cli.gateway_runtime import GatewayDiscovery

# Launch policy travels in session.create, not into daemon-wide defaults. That includes the Kanban
# board `hermes --tui` pins at launch (_pin_kanban_board_env): a daemon started from here would
# otherwise resolve every later chat's, Desktop window's and cron job's board to this terminal's
# launch-time board instead of the profile's `kanban/current`.
CLIENT_LAUNCH_ENV = (
    "HERMES_MODEL", "HERMES_INFERENCE_MODEL", "HERMES_TUI_PROVIDER", "HERMES_INFERENCE_PROVIDER",
    "HERMES_TUI_TOOLSETS", "HERMES_TUI_SKILLS", "HERMES_CWD", "TERMINAL_CWD", "HERMES_YOLO",
    "HERMES_ACCEPT_HOOKS", "HERMES_TUI_CHECKPOINTS", "HERMES_TUI_PASS_SESSION_ID", "HERMES_KANBAN_BOARD",
    "HERMES_TUI_CLIENT_ENV",
)
# A plain attach only asks the control socket; it never waits for a start.
DISCOVER_TIMEOUT = 5.0


# One line, stderr only: ``attach --start`` still starts the gateway (see ``windows_service_session``).
# Installing the task is not offered, as in CLIENT_ELEVATED_REMEDY: registered through the UAC hand-off it
# can start the gateway elevated (#152218), which trades gateway_other_session for gateway_elevated.
SERVICE_SESSION_START_WARNING = (
    "warning: this is an elevated Windows session-0 login (e.g. an administrator OpenSSH login); unless a "
    "registered Hermes Scheduled Task starts it, a gateway started here refuses the user's normal Hermes windows "
    "(gateway_other_session). Start Hermes from a normal (non-administrator) window on this machine's desktop, "
    "then attach without --start")


def windows_service_session() -> bool:
    """True when this process runs elevated in Windows session 0 (an administrator's OpenSSH login,
    a service): a gateway it spawns itself inherits both, so the user's own desktop clients are refused
    with ``gateway_other_session``. A registered Scheduled Task (InteractiveToken, LeastPrivilege) runs in
    the signed-in user's session instead. It can still attach to a gateway the user's session started.
    False off Windows and whenever either fact cannot be read."""
    from hermes_dir_acl import process_is_elevated
    from hermes_platform.host import windows_session_id
    try:
        return windows_session_id() == 0 and process_is_elevated()
    except (AttributeError, OSError, TypeError, ValueError):
        return False


def scrub_client_launch_env() -> None:
    """Drop ``CLIENT_LAUNCH_ENV`` from this process before an attach that may start a daemon (it
    inherits ``os.environ``). Only for a process that exists to attach: the CLI command and Ink's
    bootstrap."""
    for key in CLIENT_LAUNCH_ENV:
        os.environ.pop(key, None)


class TicketUnavailable(RuntimeError):
    """The owner was attachable but no ticket was minted (it went away, or refused the grant).
    ``reason`` is bounded; ``detail`` is a local repair hint when there is one."""

    def __init__(self, reason: str, detail: str | None = None):
        super().__init__(f"ticket_unavailable: {reason}")
        self.reason, self.detail = reason, detail


@dataclass(frozen=True)
class GatewayAttach:
    """``receipt`` is the discovery/ensure verdict; ``ticket`` is set only when it was attachable."""
    receipt: GatewayDiscovery
    ticket: str | None = field(default=None, repr=False)


def failure_message(receipt: GatewayDiscovery) -> str:
    """The verdict a client shows when there is no owner to attach: ``gateway <state>: <reason>``,
    then its detail (a refusal's remedy, or a start that died's own redacted output), each line
    still a verdict so a client that echoes verdict lines shows all of them."""
    head = f"gateway {receipt.state}: {receipt.reason_code or 'not ready'}"
    detail = receipt.detail
    if not detail:
        return head
    # A dead start's report is multi-line too (its status line, the redacted tail and ``Full log:``):
    # each line is prefixed like any other detail, so a client that echoes verdict lines shows all of
    # them (and Ink, which echoes only ``gateway <state>:`` lines, shows the whole report).
    lines = [line.strip() for line in str(detail).splitlines() if line.strip()]
    return "\n".join([head, *(f"gateway {receipt.state}: {line}" for line in lines)])


def stopped_on_purpose(home: str | Path) -> bool:
    """Whether the absent gateway that serves ``home`` was stopped by its operator (``hermes gateway stop``,
    ``systemctl stop``, Ctrl+C) since this machine booted. A crash, a kill, a gateway that ended or restarts
    itself, and an update that stopped it all answer False: there a client may start it again."""
    from gateway.host_rendezvous import _boot_time
    from gateway.status import read_runtime_status
    from hermes_cli.gateway_runtime import _update_fenced, gateway_profile_home
    from hermes_cli.gateway_runtime_multiplex import implied_host_root, multiplexer_serves_home
    from hermes_constants import get_default_hermes_root

    home = gateway_profile_home(home)
    owner = multiplexer_serves_home(home) or implied_host_root(home) or home
    status = read_runtime_status(owner / "gateway_state.json") or {}
    # Only a planned stop is persisted as ``stopped`` without a reason (``gateway/run_shutdown.py``).
    if status.get("gateway_state") != "stopped" or status.get("exit_reason") or status.get("restart_requested"):
        return False
    try:
        stopped_at = datetime.fromisoformat(str(status.get("updated_at"))).timestamp()
    except ValueError:
        return False
    # A shutdown stops the service the same way, so a stop before this boot is the machine's, not a person's.
    boot = _boot_time()
    return boot is not None and stopped_at >= boot and not _update_fenced({home, owner, get_default_hermes_root()})


def attach_gateway(home: str | Path, *, start: bool, recover: bool = False, timeout: float,
                   early: bool = False) -> GatewayAttach:
    """Attach a local client to the owner serving ``home`` (the caller's profile home).

    ``start`` ensures the owner (a client's first launch); otherwise this only discovers it, except
    ``recover``, which re-ensures whenever the owner is not ready: crashed, ended by its idle exit,
    stopped with ``hermes gateway stop``, or an older Hermes's gateway (ensure replaces that one). A
    restart's after-turn wait is attachable as it is (#139041). ``timeout`` bounds an ensure; a
    discovery waits at most ``DISCOVER_TIMEOUT`` of it. A daemon this starts ends itself once idle.
    A failed mint (control socket I/O, a refused or changed grant) raises ``TicketUnavailable``.
    """
    from hermes_cli.gateway_runtime import (attachable, discover_gateway_endpoint, ensure_gateway_runtime,
                                           gateway_profile_home, run_elsewhere_verdict)
    from hermes_cli.gateway_lock_repair import lock_decision

    if (refused := run_elsewhere_verdict(home)) is not None:  # as given: resolving may lead out of the root
        return GatewayAttach(refused)
    with lock_decision(home):  # decided for the home asked about, kept for its resolved owner
        home = gateway_profile_home(home)
        flags = {"early": True} if early else {}  # see ensure_gateway_runtime
        receipt = (ensure_gateway_runtime(home, timeout=timeout, idle_exit=True, **flags) if start
                   else discover_gateway_endpoint(home, timeout=min(timeout, DISCOVER_TIMEOUT)))
        if not start and recover and not attachable(receipt):
            receipt = ensure_gateway_runtime(home, timeout=timeout, idle_exit=True, **flags)
    if not attachable(receipt):
        return GatewayAttach(receipt)
    return GatewayAttach(receipt, mint_ticket(home, receipt.endpoint))


def mint_ticket(home: str | Path, endpoint, *, purpose: str = "interactive", scope: str | None = None) -> str:
    """One single-use ``purpose`` ticket from the owner at ``endpoint`` (an attachable discovery's).
    ``scope="host"`` (interactive only) asks for the grant Desktop's local socket gets: every
    profile the gateway serves. A failed mint (control socket I/O, a refused or changed grant)
    raises ``TicketUnavailable``."""
    from hermes_cli.gateway_client import _session_ticket
    from hermes_cli.gateway_runtime_discovery import DiscoveryError

    try:
        # A profile served by the default multiplexer has no socket of its own; the host mints its ticket.
        # An attach asks exactly as it always has (no ``purpose`` argument: the owner's default).
        return _session_ticket(Path(home), endpoint, **({} if purpose == "interactive" else {"purpose": purpose}),
                               **({"scope": scope} if scope else {}))
    except DiscoveryError as exc:
        raise TicketUnavailable(exc.reason, exc.bounded_detail(500)) from exc
    except (OSError, ValueError) as exc:
        # Raw socket errors and replies are not echoed (paths, peer data): a bounded class name only.
        raise TicketUnavailable(type(exc).__name__) from exc
