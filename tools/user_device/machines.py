"""Saved SSH machines the agent may run tools on via ``device="<id>"``.

Reads the shared machine registry (``hermes_cli.gateway_connections``) and exposes only ``kind="ssh"``
entries explicitly opted in with ``agentExec: true``. Pinned onto ``agent.agent_machines`` on first
read (matching :func:`tools.user_device.descriptor.agent_user_device`) so mid-session registry edits
never mutate the agent's tool schemas or cached system prompt.
"""
from __future__ import annotations

import contextvars
import logging
import threading
from typing import Any, Mapping, Optional

from hermes_cli.gateway_connections import find_connection, read_registry
from hermes_cli.gateway_connections_normalize import RESERVED_DEVICE_NAMES
from hermes_cli.gateway_connections_ssh_transport import SshReachError, validate_key_path, validate_ssh_target
from hermes_cli.machine_facts import normalize_description, normalize_facts

logger = logging.getLogger(__name__)


def _machine_entry(entry: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    if entry.get("kind") != "ssh" or entry.get("agentExec") is not True:
        return None
    mid = str(entry.get("id") or "").strip()
    host = str(entry.get("host") or "").strip()
    if not mid or not host or mid in RESERVED_DEVICE_NAMES:
        return None
    user = str(entry.get("user") or "").strip()
    port = int(entry.get("port") or 22)
    key_path = str(entry.get("keyPath") or "").strip()
    try:
        validate_ssh_target(host, user, port)
        if key_path:
            validate_key_path(key_path)
    except SshReachError as exc:
        logger.warning("Skipping unsafe SSH machine %r: %s", mid, exc)
        return None
    label = " ".join(str(entry.get("label") or mid).split()) or mid
    return {"id": mid, "label": label, "host": host, "user": user, "port": port, "key_path": key_path,
            "description": normalize_description(entry.get("description")),
            "facts": normalize_facts(entry.get("facts"))}


def list_agent_machines() -> tuple[dict[str, Any], ...]:
    """Enabled SSH machines from the shared gateway-connections registry, sorted by id."""
    try:
        registry = read_registry()
    except Exception:
        logger.debug("Could not read saved machines for agent device list", exc_info=True)
        return ()
    rows = [
        item for entry in (registry.get("connections") or ())
        if isinstance(entry, Mapping) and (item := _machine_entry(entry)) is not None
    ]
    rows.sort(key=lambda item: item["id"])
    return tuple(rows)


def agent_machines(agent: Any) -> tuple[dict[str, Any], ...]:
    """The enabled SSH machines *agent* was built with, pinned on first read."""
    if "agent_machines" not in getattr(agent, "__dict__", {}):
        machines = list_agent_machines()
        try:
            agent.agent_machines = machines
        except AttributeError:
            return machines
    raw = getattr(agent, "agent_machines", ())
    return tuple(raw) if isinstance(raw, (list, tuple)) else ()


def find_agent_machine(device_id: str) -> Optional[dict[str, Any]]:
    """The enabled SSH machine matching *device_id*, else None."""
    for machine in list_agent_machines():
        if machine["id"] == device_id:
            return machine
    return None


def machine_target(machine: Mapping[str, Any]) -> str:
    """Human-readable ``[user@]host[:port]`` summary for *machine*."""
    host = str(machine.get("host") or "")
    user = str(machine.get("user") or "")
    port = int(machine.get("port") or 22)
    base = f"{user}@{host}" if user else host
    return f"{base}:{port}" if port != 22 else base


_measured: set[str] = set()


def measure_new_machine(machine: Mapping[str, Any]) -> None:
    """Measure a machine saved without a probe (Settings, an older Hermes) once it has answered a tool call,
    so the next chat knows its hardware. In the background, at most once per process; this chat's prompt stays."""
    if machine.get("facts") or machine["id"] in _measured:
        return
    _measured.add(machine["id"])

    def run() -> None:
        from hermes_cli.machines_cmd import probe_and_save_facts  # health: allow PLC0415 -- the CLI module imports machine_target from here
        try:
            if entry := find_connection(machine["id"]):
                probe_and_save_facts(entry)
        except Exception:
            logger.warning("Could not measure SSH machine %r; run `hermes machines test %s`",
                           machine["id"], machine["id"], exc_info=True)

    context = contextvars.copy_context()
    threading.Thread(target=context.run, args=(run,), name="measure-machine", daemon=True).start()


def ssh_machine_overrides(machine: Mapping[str, Any]) -> dict[str, Any]:
    """Per-task terminal overrides that bind a task to *machine* over SSH without syncing local Hermes state."""
    return {
        "env_type": "ssh",
        "ssh_host": str(machine["host"]),
        "ssh_user": str(machine.get("user") or ""),
        "ssh_port": int(machine.get("port") or 22),
        "ssh_key": str(machine.get("key_path") or ""),
        "ssh_sync_files": False,
        "ssh_passthrough_env": False,
        "ssh_allow_empty_user": True,
    }
