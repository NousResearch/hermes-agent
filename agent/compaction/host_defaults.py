"""``CompactionHostDefaults``: the agent attributes compaction reads that agent init does not always set.

Compaction used to read these with ``getattr(agent, name, default)``, each site repeating its own default.
They are declared here once, as class-level defaults on the agent (``AIAgent`` inherits this class), so a
reader reads a declared attribute that ty checks and a misspelt name fails loudly instead of silently
taking a default. An instance assignment shadows the class default, so writers are unchanged.

Only immutable values (``bool``, ``int``, ``float``, ``str``, ``None``, tuples) may be declared here: a
class attribute is shared by every instance until one assigns its own.

Not every host is an ``AIAgent``: the gateway-backed ``GatewayAgent`` and the agent-shaped owners the gateway
and TUI build for one compaction carry only part of these slots. For the few slots those hosts reach, a narrow
role below (``PendingEngineNoticeSlot`` ...) and its reader answer the slot's default when a host lacks it,
instead of a probe at every call site.

Importing this module loads only the standard library.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

__all__ = [
    "CompactionHostDefaults", "CompressionReportSlot", "CompressionTimeoutMirror", "CompressorHost",
    "EngineSessionDbSlot", "PendingEngineNoticeSlot", "ToolSchemaHost", "compression_report",
    "compression_timeout_mirror", "context_engine_of", "engine_session_db", "pending_engine_notice",
    "tool_schemas",
]


@runtime_checkable
class PendingEngineNoticeSlot(Protocol):
    """A host that has staged (or cleared) a deferred context-engine notice. A host that never staged one
    (``GatewayAgent``, a one-compaction owner) has nothing pending."""

    _pending_context_engine_compression_notification: object | None


@runtime_checkable
class EngineSessionDbSlot(Protocol):
    """A host holding the plugin engine's ``SessionDB`` (``context_engine_session_db``)."""

    _context_engine_session_db: Any


@runtime_checkable
class CompressionReportSlot(Protocol):
    """A gateway-backed host: its owner's compaction report lands here (``GatewayAgent.compression_summary``)."""

    compression_summary: dict[str, Any] | None


@runtime_checkable
class CompressionTimeoutMirror(Protocol):
    """A host carrying the attribute mirror of the owned-compression timeout outcome."""

    _last_compression_timed_out: bool | None


@runtime_checkable
class ToolSchemaHost(Protocol):
    """A host with the tool schemas its requests send (``AIAgent.tools``)."""

    tools: Any


@runtime_checkable
class CompressorHost(Protocol):
    """A host that owns a context engine. A surface's compaction owner may delegate the whole attempt
    (``_compress_context``) without one."""

    context_compressor: Any


def context_engine_of(host: object) -> Any:
    """The host's context engine; None for a host that delegates compaction without one."""
    return host.context_compressor if isinstance(host, CompressorHost) else None


def pending_engine_notice(host: object) -> object | None:
    """The host's staged context-engine notice; None when it has none."""
    return host._pending_context_engine_compression_notification if isinstance(host, PendingEngineNoticeSlot) else None


def engine_session_db(host: object) -> Any:
    """The plugin engine ``SessionDB`` the host opened; None when it holds none."""
    return host._context_engine_session_db if isinstance(host, EngineSessionDbSlot) else None


def compression_report(host: object) -> dict[str, Any] | None:
    """The owner's compaction report a gateway-backed host carries; None for a local agent (or none yet)."""
    report = host.compression_summary if isinstance(host, CompressionReportSlot) else None
    return report if isinstance(report, dict) else None


def compression_timeout_mirror(host: object) -> bool:
    """Whether the host's attribute mirror says the owned compression timed out."""
    return isinstance(host, CompressionTimeoutMirror) and host._last_compression_timed_out is True


def tool_schemas(host: object) -> Any:
    """The host's tool schemas; None for a host that sends none."""
    return host.tools if isinstance(host, ToolSchemaHost) else None


class CompactionHostDefaults:
    """Class-level defaults for the compaction latches, notices and flags an agent may not have set yet."""

    # --- turn latches -------------------------------------------------------------------------------------
    _compression_skipped_due_to_lock: bool = False
    _compression_blocked_transient: bool = False

    # --- modes (native / manual) --------------------------------------------------------------------------
    # Route verdict: this route rejected ``context_management`` (set by turn recovery, reset per route).
    _native_compaction_rejected: bool = False
    # The live Codex app-server session (``CodexAppServerSession``); None until a Codex-owned turn opens one.
    _codex_session: Any = None
    # Explicit prompt-cache scope for native manual compaction; None uses ``session_id``.
    _prompt_cache_scope: str | None = None
    # The owner's report a gateway-backed ``_compress_context`` leaves for ``compress_now``; None locally.
    compression_summary: dict[str, Any] | None = None

    # --- modes (prepared) / recovery / engine bindings ----------------------------------------------------
    # ``(output-cap inputs, reserve)`` of the last main-turn request (``prepared.note_output_reserve``).
    _noted_output_reserve: tuple | None = None
    # ``(session_id, running pass)`` while preflight deferred compression for a running prepared pass.
    _deferred_prepared_pass: tuple | None = None
    # (``_pending_context_engine_compression_notification``, which ``_engine_bindings`` also reads and writes, is
    # declared in the conversation_compression section below.)

    # --- persistence (locks / store) / feasibility --------------------------------------------------------
    _compression_activity_heartbeat_interval: float = 60.0
    _active_compression_lock_holder: str | None = None
    _last_compression_timed_out: bool | None = None
    _checkpoint_gate_suppression_count: int = 0
    _compression_feasibility_checked: bool = False
    _compression_feasibility_route: tuple | None = None
    _last_feasibility_notice: str | None = None
    _compression_warning: str | None = None

    # --- conversation_compression --------------------------------------------------------------------------
    # Once-per-session notice dedup slots (the value last warned about).
    _last_compression_lock_warning_sid: str | None = None
    _last_compression_lock_error_sid: str | None = None
    _last_memory_context_unsupported_engine: str | None = None
    _last_compression_summary_warning: str | None = None
    _last_aux_fallback_warning_key: tuple[str | None, str | None] | None = None
    _compaction_prompt_drift_logged: bool = False
    # Lease refresh cadence override (None: derived from the lease TTL).
    _compression_lock_refresh_interval: float | None = None
    # Set by detached gateway compression, which must keep the seeded prompt and tool snapshot.
    _retain_seeded_system_prompt: bool = False
    # Holder of the session turn lease while a turn runs (None between turns).
    _active_session_turn_lease_holder: str | None = None
    # A deferred context-engine notice (``agent.context_engine.host.DeferredEngineNotice``) awaiting the host's
    # commit; named by ``PENDING_CONTEXT_ENGINE_NOTIFICATION``.
    _pending_context_engine_compression_notification: object | None = None

