"""Which background processes belong to a session, for ``process.list`` / ``process.kill`` (``methods_tools``).

Bodies are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare.
"""

from __future__ import annotations

from .method_ctx import bind_module


def _session_process_keys(session: dict) -> frozenset:
    """The registry ``session_key`` values this session's processes carry: its key plus the stored ids it
    continues by compression (a rotation re-anchors ``session_key`` on the continuation, while a process
    keeps the id it was spawned under), the lineage the owner's ``process.list`` follows too."""
    from gateway.session_ancillary import _compression_lineage
    live, key = _live_session_agent_db(session), str(session.get("session_key") or "")
    return _compression_lineage(live[2] if live else None, key) | {key}


def _session_profile_record(session: dict) -> str:
    """The profile whose processes are this session's (``process_owner``): its own home, not the RPC's scope."""
    from hermes_constants import get_process_hermes_home
    from terminal_backends.process_owner import profile_record
    return profile_record(session.get("profile_home") or get_process_hermes_home())


def _owns_process(session: dict, proc, keys: frozenset) -> bool:
    """Whether *proc* is this session's: one of its *keys*, started in its profile (a session an API client
    named can exist in two profiles)."""
    from terminal_backends.process_owner import started_in_profile
    return str(getattr(proc, "session_key", "") or "") in keys and started_in_profile(
        proc, _session_profile_record(session))


def _session_processes(session: dict) -> list:
    """Background processes owned by this session (registry session_key in its compression lineage)."""
    # Ownership filter (#42674, #35652): a turn finishing in session B must not consume an event that belongs to
    # session A. This is the DISPLAYED list (``list_sessions`` hides gone records); ``process.kill`` checks
    # ``_owns_process`` directly so a retained record with live descendants stays stoppable.
    from terminal_backends.process_registry import process_registry
    keys = _session_process_keys(session)
    owned = []
    for entry in process_registry.list_sessions():
        proc = process_registry.get(entry["session_id"])
        if proc is not None and _owns_process(session, proc, keys):
            entry["output_tail"] = (proc.output_buffer or "")[-4000:]  # the 200-char list preview is too thin for the viewer
            owned.append(entry)
    return owned


def register(server) -> None:
    bind_module(globals(), server)
