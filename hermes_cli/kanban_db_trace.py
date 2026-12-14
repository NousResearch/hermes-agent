"""Identity trace stamped on every card-creating path (ALPHA-LOT, incident t_c3fc6fe8).

A card written by a raw CLI/API call used to land with ``created_by='-'`` (or an
unattributed internal label) and no trace of WHO wrote it: no session, no host,
no process. The hourly alpha canary detects recurrences; this trace is what
answers "who" when one fires.

Every ``created`` event in ``task_events`` now carries a ``trace`` payload::

    {
      "transport": "cli" | "api" | "ui" | "internal",
      "actor":     {"profile": ..., "session": ..., "creator": ...},
      "hostname":  "<writer host>",
      "pid":       <writer pid>,
      "label":     "cli:<hostname>:<pid>"
    }

``label`` is the fallback identity for a card created without a known session:
``created_by`` stays untouched on the ``tasks`` row, but the event carries
``cli:<host>:<pid>`` so a ``'-'`` creator is still attributable.

Read-only for the creator: the payload holds no credential — only the
profile/session ids the runtime already publishes, plus hostname and pid. It is
computed inside ``create_task`` (plus the decompose fan-out, which writes its
own ``created`` events), so no caller had to change for the trace to exist.

Transport inference, in order (first match wins):

1. ``ui``       — ``HERMES_PLUGIN_HOST_PROCESS=1``: the dashboard/desktop REST
                 door runs inside the plugin-host child (plugin_isolation).
                 Checked first because that child inherits dispatcher env.
2. ``cli``      — argv is a ``hermes kanban …`` mutation (create / swarm /
                 decompose / specify / import): an operator typed it.
3. ``api``      — an agent runtime: ``HERMES_KANBAN_TASK`` (dispatcher-owned
                 worker) or ``HERMES_SESSION_ID`` (session/API call).
4. ``internal`` — anything else (graph builders, watchers, tests).

An explicit ``transport=`` argument (validated against ``CREATION_TRANSPORTS``)
always wins, so callers that KNOW their surface say so instead of being guessed.
"""

from __future__ import annotations

import os
import socket
import sys
from typing import Any, Optional

# The transports a creation event may declare. An unknown explicit value falls
# back to ``internal`` rather than raising: tracing must never block a create.
CREATION_TRANSPORTS = ("cli", "api", "ui", "internal")

# ``hermes kanban …`` subcommands that write cards (a mutation, not a read).
_CLI_KANBAN_MUTATIONS = frozenset({
    "create", "new", "swarm", "decompose", "specify", "import",
})

# Hard cap per field: env/session values are short by contract, but a hostile or
# corrupted environment must not turn the audit payload into a data dump.
_MAX_FIELD = 128


def _clean(value: Any, default: str = "") -> str:
    """``str(value)`` trimmed and length-capped; ``default`` for None/empty."""
    if value is None:
        return default
    text = str(value).strip()
    return text[:_MAX_FIELD] if text else default


def _infer_transport() -> str:
    """Best-effort transport for THIS process (see the module docstring)."""
    # 1. Dashboard/desktop REST: the plugin-host child. It inherits the
    #    dispatcher's worker env, so it must be classified before the api probe.
    if os.environ.get("HERMES_PLUGIN_HOST_PROCESS") == "1":
        return "ui"
    # 2. An operator's `hermes kanban <mutation>` (argv[0] is the interpreter).
    argv = [str(a) for a in sys.argv[1:]]
    if "kanban" in argv and any(tok in _CLI_KANBAN_MUTATIONS for tok in argv):
        return "cli"
    # 3. An agent runtime: a dispatched worker, or any session-scoped call.
    if os.environ.get("HERMES_KANBAN_TASK", "").strip():
        return "api"
    if os.environ.get("HERMES_SESSION_ID", "").strip():
        return "api"
    return "internal"


def _profile_name() -> Optional[str]:
    """The profile this process runs FOR, when the runtime knows one."""
    try:
        from hermes_cli.profiles import current_profile_name

        return current_profile_name(None) or None
    except Exception:
        return None


def creator_trace(
    *,
    transport: Optional[str] = None,
    created_by: Optional[str] = None,
    session_id: Optional[str] = None,
) -> dict:
    """The identity trace for one card-creating write (never raises, never None).

    ``transport``: explicit surface (``cli|api|ui|internal``); inferred when
    omitted. ``created_by`` / ``session_id``: the caller's own labels, used as
    the actor when the environment adds nothing. Hostname/pid are always the
    writing process's own, so a card with no session is still attributable.
    """
    explicit = _clean(transport).lower()
    resolved = explicit if explicit in CREATION_TRANSPORTS else _infer_transport()

    env_session = _clean(os.environ.get("HERMES_SESSION_ID"))
    session = _clean(session_id) or env_session or None
    profile = _clean(_profile_name()) or None
    creator = _clean(created_by) or None

    actor: dict[str, Optional[str]] = {"profile": profile, "session": session, "creator": creator}
    try:
        host = _clean(socket.gethostname(), default="unknown")
    except Exception:
        host = "unknown"
    pid = -1
    try:
        pid = os.getpid()
    except Exception:
        pass

    return {
        "transport": resolved,
        "actor": actor,
        "hostname": host,
        "pid": pid,
        "label": f"{resolved}:{host}:{pid}",
    }