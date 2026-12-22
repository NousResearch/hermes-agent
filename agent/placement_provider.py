"""Placement Provider ABC and public contract for remote subagent execution.

A placement provider decides WHERE a delegated ``delegate_task`` child executes: locally
(the default), on a connected remote worker device supplying a ``DeviceRoute``, or on a
saved SSH machine resolved inside Hermes core. It is orthogonal to
:class:`agent.delegation_provider.DelegationProvider` (which decides which model/profile
runs the child) so both can apply to the same task.

Providers register in-process via :meth:`PluginContext.register_placement_provider`
(placement handles carry live routes and teardown callbacks that cannot cross process IPC).
"""

from __future__ import annotations

import abc
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from agent.provider_base import ProviderBase as _ProviderBase
from hermes_cli._startup_fast import project_root_str
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)


class PlacementError(Exception):
    """Raised when a remote placement cannot be planned, validated, or acquired."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "PLACEMENT_FAILED",
        details: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details: dict[str, Any] = dict(details) if isinstance(details, Mapping) else {}


@dataclass(frozen=True)
class PlacementPlan:
    """Pre-construction placement intent returned by :meth:`PlacementProvider.plan_task`.

    ``kind`` is ``"local"`` (inherit default local execution), ``"device"`` (remote worker
    providing a ``DeviceRoute``), or ``"ssh"`` (saved SSH machine resolved inside core).
    """

    kind: str = "device"
    target_id: str = ""
    ssh_machine_id: str = ""
    profile_id: str = ""
    allow_cua: bool = False
    reason: str = ""
    spec: Any = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    allow_browser: bool = False
    allow_browser_check: Optional[Callable[[], bool]] = None
    cdp_url: Optional[str] = None

    @property
    def is_remote(self) -> bool:
        """True when this plan targets a remote device or SSH machine."""
        return self.kind in ("device", "ssh")


@dataclass
class PlacementHandle:
    """Acquired remote execution lease bound to a single delegated child run.

    ``enrolled_target_id`` must be a hub-assigned stable identity (``device:<id>`` or
    ``ssh:<id>``) — never a ``task_id`` and never an untrusted worker-supplied descriptor.
    """

    enrolled_target_id: str
    kind: str = "device"
    lease_id: str = ""
    worker_id: str = ""
    ssh_machine_id: str = ""
    route: Any = None
    remote_cwd: str = ""
    os_name: str = ""
    arch: str = ""
    shell: str = ""
    label: str = ""
    allow_cua: bool = False
    allow_cua_check: Optional[Callable[[], bool]] = None
    path_hints: Mapping[str, str] = field(default_factory=dict)
    release_fn: Optional[Callable[..., Any]] = None
    cancel_fn: Optional[Callable[[], Any]] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    allow_browser: bool = False
    allow_browser_check: Optional[Callable[[], bool]] = None
    cdp_url: Optional[str] = None


class PlacementProvider(_ProviderBase):
    """Abstract base class for a pluggable remote-placement provider."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Stable short identifier matched by ``placement.provider`` (or sole active provider)."""

    @property
    def rule_revision(self) -> int:
        """Monotonic revision bumped when saved user rules or profiles change.

        Included in tool-definition cache keys so new sessions pick up updated parameter
        schemas without mutating them when workers go online/offline or telemetry shifts.
        """
        return 0

    @property
    def summary(self) -> str:
        """One user-facing line describing this provider."""
        return ""

    def is_available(self) -> bool:
        """Whether this provider can currently serve placement calls. Must not do network I/O."""
        return True

    def task_parameters(self, config: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """Extra per-task JSON-schema properties merged into ``delegate_task`` ``tasks.items.properties``.

        Must be deterministic for a given ``(config, rule_revision)`` so the prompt prefix stays
        cached. Collisions with core fields or active delegation provider parameters are rejected.
        """
        return {}

    def description(self, config: Mapping[str, Any]) -> str:
        """Optional guidance appended to ``delegate_task``'s description (same caching rule)."""
        return ""

    @abc.abstractmethod
    def plan_task(self, task: Mapping[str, Any], config: Mapping[str, Any]) -> Optional[PlacementPlan]:
        """Return a :class:`PlacementPlan` before child construction, or ``None`` for local execution.

        Must not acquire a lease or start remote work. Raise :class:`PlacementError` to refuse
        the task (fails closed; core never falls back to local execution). Implementations may
        optionally accept a ``rule_revision`` keyword argument to honor a pinned session revision.
        """

    @abc.abstractmethod
    def acquire(
        self,
        plan: PlacementPlan,
        child_task_id: str,
        session_id: Optional[str],
    ) -> PlacementHandle:
        """Atomically reserve and bind a remote target inside ``_ChildRun.seed_workspace()``."""

    def list_named_devices(self) -> tuple[Mapping[str, Any], ...]:
        """Return enrolled named devices exposed to the main agent via ``device="<id>"``.

        Entries carry ``id``, ``label``, ``summary``, ``allow_cua``, and ``kind`` (default ``"worker"``).
        """
        return ()

    def resolve_named_device(self, device_id: str) -> Any | None:
        """Return a ``DeviceRoute`` for *device_id*, or ``None`` when unknown to this provider."""
        return None


def list_sanitized_ssh_machines() -> tuple[dict[str, str], ...]:
    """Return saved SSH machines opted into ``agentExec`` with only ``id``, ``label``, ``kind``.

    Never exposes hostnames, IP addresses, ports, usernames, key paths, tokens, or headers.
    """
    from tools.user_device.machines import list_agent_machines

    return tuple(
        {
            "id": str(machine["id"]),
            "label": str(machine.get("label") or machine["id"]),
            "kind": "ssh",
        }
        for machine in list_agent_machines()
    )


def _public_identity_category(value: str) -> str | None:
    """Name the public process identity that *value* exactly equals, or ``None``.

    Read on every call: ``AI_AGENT`` is set during startup and the Hermes home is per profile.
    """
    candidate = value.strip()
    if not candidate:
        return None  # never match an unset variable
    env = os.environ
    if candidate == env.get("AI_AGENT", "").strip():
        return "agent id"
    pids = (str(os.getpid()), str(os.getppid()), env.get("MANAGERPID", ""), env.get("SYSTEMD_EXEC_PID", ""))
    if candidate in {pid.strip() for pid in pids}:
        return "process id"
    roots = (get_hermes_home(), Path(os.path.expanduser("~")), Path(project_root_str()))
    if candidate in {str(root) for root in roots}:
        return "path"
    # ``parts`` has no empty entries; it does hold the root separator, which must not be masked either.
    if any(candidate in root.parts for root in roots):
        return "path component"
    return None


def register_secret_redaction_value(value: str) -> None:
    """Register an exact secret value for unconditional model-egress redaction.

    Wraps :func:`agent.redact.register_vault_redaction_value` so placement plugins can
    protect forwarded secrets without importing private core modules. Stored in memory
    only, scoped to the active profile, and bounded per profile.

    A value that exactly equals the process's own public identity is refused with a warning
    that names the category, never the value: the ``AI_AGENT`` id, this process's, its parent's
    or its service manager's PID, and the full path or any single component of the Hermes home,
    the user's home or the checkout. Masking one would corrupt every link, path and log line.
    A secret that merely contains such a string is still registered.
    """
    if not isinstance(value, str) or not value:
        return
    category = _public_identity_category(value)
    if category is not None:
        logger.warning("Refused to register a redaction value: it is this process's public %s, not a secret", category)
        return
    from agent.redact import register_vault_redaction_value

    register_vault_redaction_value(value)


__all__ = [
    "PlacementError",
    "PlacementHandle",
    "PlacementPlan",
    "PlacementProvider",
    "list_sanitized_ssh_machines",
    "register_secret_redaction_value",
]
