"""``CompactionHostDefaults``: the agent attributes compaction reads that agent init does not always set.

Compaction used to read these with ``getattr(agent, name, default)``, each site repeating its own default.
They are declared here once, as class-level defaults on the agent (``AIAgent`` inherits this class), so a
reader reads a declared attribute that ty checks and a misspelt name fails loudly instead of silently
taking a default. An instance assignment shadows the class default, so writers are unchanged.

Only immutable values (``bool``, ``int``, ``float``, ``str``, ``None``, tuples) may be declared here: a
class attribute is shared by every instance until one assigns its own.

Importing this module loads only the standard library.
"""

from __future__ import annotations

from typing import Any

__all__ = ["CompactionHostDefaults"]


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

