"""Session-cumulative usage for a local viewer (wave A2 / CALLMAP W3).

Main's HermesCLI read its status bar (context, ``◷`` latency, ``t/s``, the spinner's ``↓ N tok``),
``/usage`` and the exit summary straight off the in-process agent's ``session_*`` counters,
``context_compressor`` and ``get_rate_limit_state()``. On the session authority the agent lives in
the gateway, so the same numbers are projected here: published as ``session.usage`` after every API
call and at turn end of every turn a session owns (a messaging chat open in Desktop has viewers
too), and returned by the ``session.stats`` verb.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import time

_COUNTERS = (("input_tokens", "session_input_tokens"), ("output_tokens", "session_output_tokens"),
             ("cache_read_tokens", "session_cache_read_tokens"),
             ("cache_write_tokens", "session_cache_write_tokens"),
             ("prompt_tokens", "session_prompt_tokens"), ("completion_tokens", "session_completion_tokens"),
             ("total_tokens", "session_total_tokens"), ("reasoning_tokens", "session_reasoning_tokens"),
             ("api_calls", "session_api_calls"))
# The output-token count at the start of the viewer's current turn (``↓ N tok`` on main's spinner).
TURN_BASE_ATTR = "_viewer_turn_output_base"


def _finite(value):
    return round(float(value), 2) if value is not None and value == value and 0 < value < 1e6 else None


def _context(agent, compressor) -> dict:
    """Main's status-bar context figures (``_get_status_bar_snapshot``), read off the engine's
    ``ContextSnapshot`` (no prompt figure while it awaits the first reading after a compaction)."""
    from agent.compaction.ui.display import context_snapshot
    snapshot = context_snapshot(agent, compressor=compressor) if compressor is not None else None
    if snapshot is None:
        return {"last_prompt_tokens": 0, "context_tokens": 0, "context_length": None,
                "config_context_length": None, "context_source": None, "compression_count": 0}
    from agent.compaction.host_views import compaction_config_of
    last = snapshot.prompt_tokens
    tokens = last
    with contextlib.suppress(Exception):
        from agent.compaction.context_accounting import anchored_context_tokens
        messages = getattr(agent, "_session_messages", None)
        anchored = anchored_context_tokens(messages if isinstance(messages, list) else [],
                                           getattr(agent, "_turn_base_usage_anchor", None),
                                           charge_stale_thinking=False)
        if anchored is not None and anchored > 0:
            tokens = anchored
    length = max(0, snapshot.context_window)
    return {"last_prompt_tokens": last, "context_tokens": min(tokens, length) if length else tokens,
            "context_length": length or None,
            "config_context_length": compaction_config_of(agent).config_context_length,
            "context_source": snapshot.source,
            "compression_count": snapshot.compression_count}


def _rate_limit(agent):
    with contextlib.suppress(Exception):
        state = agent.get_rate_limit_state()
        if state is not None and dataclasses.is_dataclass(state) and not isinstance(state, type):
            return dataclasses.asdict(state)
    return None


def _gauge_payload(gauges) -> dict | None:
    """The status bar's one allowance from a window plan's gauge list (reply headers or the cached
    account snapshot): a full allowance is what blocks, so it wins over today's; a passed reset is no
    longer current."""
    from agent.usage_gauges import binding_gauge
    binding = binding_gauge(gauges)
    day = next((g for g in gauges if g.id == "day" and g.scope == "all"), None)
    gauge = binding if binding is not None and binding.full else (day or binding)
    if gauge is None:
        return None
    reset = getattr(gauge, "resets_at_ms", None)
    if isinstance(reset, int) and 0 < reset <= int(time.time() * 1000):
        return None
    return {"id": gauge.id, "label": gauge.label, "used_bp": int(gauge.used_bp),
            "resets_at_ms": gauge.resets_at_ms}


def plan_gauge(agent) -> dict | None:
    """Window plans only: the allowance the status bar shows at a glance (today's, else the one that binds),
    from the reply headers the agent already tracks — no extra round trip, None for everyone else."""
    with contextlib.suppress(Exception):
        state = getattr(agent, "_credits_state", None)
        if getattr(state, "is_usage_window", False) is True:  # `is True`: a Mock agent's attribute is not a plan
            return _gauge_payload(state.gauges)
    return None


def account_plan_gauge() -> dict | None:
    """Window plans only, cache-only: the allowance from the signed-in account's last usage-window
    snapshot, which the model pickers already fetched. A resumed chat has no reply headers in this
    process yet, so this keeps the status bar's allowance (and its show/hide row) on screen without a
    new round trip; signed-out accounts and non-window plans have no snapshot and answer None."""
    with contextlib.suppress(Exception):
        from agent.credits_tracker import _window_seed_fields
        from hermes_cli.nous_account import cached_nous_portal_account_info
        window = getattr(cached_nous_portal_account_info(any_age=True), "usage_window", None)
        fields = _window_seed_fields(window)
        if fields is not None:
            return _gauge_payload(fields["gauges"])
    return None


def usage_stats(agent) -> dict:
    """The frozen ``session.usage`` / ``session.stats`` dict; zeros before the first turn built an agent."""
    stats: dict = {key: int(getattr(agent, attr, 0) or 0) for key, attr in _COUNTERS}
    stats.update(_context(agent, getattr(agent, "context_compressor", None)))
    avg_latency = tps = None
    with contextlib.suppress(Exception):
        latencies = list(getattr(agent, "_api_latency_history", None) or [])
        outputs = list(getattr(agent, "_api_output_history", None) or [])
        if n := min(len(latencies), len(outputs)):
            total = sum(latencies[-n:])
            avg_latency = _finite(total / n)
            tps = _finite(sum(outputs[-n:]) / total) if total > 0 else None
    active = 0
    with contextlib.suppress(Exception):
        from agent.subagents.background import active_count
        active = active_count()
    base = getattr(agent, TURN_BASE_ATTR, None)
    stats.update(avg_latency_s=avg_latency, tokens_per_s=tps,
                 last_turn_tokens=max(0, stats["output_tokens"] - base) if isinstance(base, int) else 0,
                 rate_limit=_rate_limit(agent) if agent is not None else None, active_subagents=active,
                 model=str(getattr(agent, "model", "") or ""), provider=str(getattr(agent, "provider", "") or ""),
                 fallback_model=(str(getattr(agent, "model", "") or "") or None)
                 if getattr(agent, "_fallback_activated", False) is True else None)
    if (gauge := plan_gauge(agent)) is not None:  # absent off a window plan, as on the embedded path
        stats["plan_gauge"] = gauge
    if (warm_until := safe_warm_until(agent)) is not None:
        stats["prompt_cache_warm_until"] = warm_until
    if (miss := safe_cache_miss(agent)) is not None:
        stats["prompt_cache_miss"] = miss
    return stats


def safe_cache_miss(agent) -> dict | None:
    """Why the latest prompt-cache miss happened (``prompt_cache_miss``); None before a reply, never raises."""
    with contextlib.suppress(Exception):
        from agent.prompt_cache_lifecycle.miss import miss_payload
        return miss_payload(agent)
    return None


def held_cache_miss(authority, ref, tip: str | None = None) -> dict | None:
    """:func:`safe_cache_miss` for a session no agent holds: the ledger this owner holds for the transcript the
    session's context lives in now (its compression tip; *tip* when the caller already resolved it for the same
    read). Never the logical id's: after /new that still names the ended conversation's ledger, so the fresh chat
    shows nothing until its first reply. Never raises."""
    with contextlib.suppress(Exception):
        from agent.prompt_cache_lifecycle.miss import held_payload
        from gateway.session_tui_reads import _context_id
        return held_payload(authority.profile_id, tip or _context_id(authority, ref))
    return None


def safe_warm_until(agent) -> float | None:
    """The live/cold indicator's end (``prompt_cache_warm_until``); None when unknown, never raises."""
    with contextlib.suppress(Exception):
        from agent.prompt_cache_clock import prompt_cache_warm_until
        warm_until = prompt_cache_warm_until(agent) if agent is not None else None
        return round(warm_until, 3) if warm_until is not None else None
    return None


def stored_warm_until(authority, ref) -> float | None:
    """:func:`safe_warm_until` for a session no agent holds (a resume after a restart): its saved clock,
    checked against the stored context generation and route. None when unknown, never raises."""
    with contextlib.suppress(Exception):
        from agent.prompt_cache_clock import current_generation, stored_prompt_cache_warm_until
        from gateway.session_persistence import authority_persistence
        from gateway.session_tui_reads import _context_id, _saved_route
        store = authority_persistence(authority)
        tip = _context_id(authority, ref)
        row = store.sessions.get(tip)
        if row is not None:
            warm_until = stored_prompt_cache_warm_until(row.prompt_cache_clock, session_id=tip,
                                                        generation=current_generation(store.usage, tip),
                                                        saved_route=_saved_route(row))
            return round(warm_until, 3) if warm_until is not None else None
    return None


def status_bar_extras(agent) -> dict:
    """The embedded ``_get_usage`` view's ``plan_gauge`` and ``cache_warm_until``, each only when known."""
    extras: dict = {}
    if (gauge := plan_gauge(agent)) is not None:
        extras["plan_gauge"] = gauge
    if (warm_until := safe_warm_until(agent)) is not None:
        extras["cache_warm_until"] = warm_until
    if (miss := safe_cache_miss(agent)) is not None:
        extras["cache_miss"] = miss
    return extras


def carried_compression_count(live, agent=None) -> int:
    """Compactions of this conversation: main's agent counted them on its compressor for the
    session's life. A canonical compress evicts the gateway's agent (a session boundary), so the
    count rides the live session and seeds the successor (``seed_compression_count``)."""
    from agent.compaction.host_views import agent_engine
    from agent.compaction.ui.display import engine_outcome
    own = engine_outcome(agent_engine(agent)).compression_count
    carried = getattr(live, "compression_count", 0)
    return max(carried if isinstance(carried, int) else 0, own if isinstance(own, int) else 0)


def note_compression(authority, ref, live, agent=None, *, committed_target=None) -> None:
    """A committed (never an exact-retried) compress: one more compaction than the evicted agent saw
    (``agent``: the session's agent when the caller already holds it, e.g. one an eviction released)."""
    if agent is None:
        with contextlib.suppress(AttributeError, KeyError):  # a runner without an agent cache has none
            agent = authority.agent(ref)
    live.compression_count = carried_compression_count(live, agent) + 1
    _store_compression_count(authority, ref, live, committed_target)


def _compression_count_target(authority, ref) -> str:
    """The row holding the conversation's stored compaction count: the active transcript (compression tip)."""
    from gateway.session_tui_reads import _context_id
    return _context_id(authority, ref)


def stored_compression_count(authority, ref) -> int:
    """The compactions the active transcript's row recorded (``_store_compression_count`` writes it): what a
    snapshot read with no agent since a restart, whose live count is gone, reports. 0 when unreadable, never raises:
    a display read never fails the resume it rides on."""
    from gateway.session_persistence import authority_persistence
    with contextlib.suppress(Exception):
        return authority_persistence(authority).lineage.compression_count(_compression_count_target(authority, ref))
    return 0


def _store_compression_count(authority, ref, live, committed_target) -> None:
    """Keep the active transcript's row at least at the live count (#146153): a compaction no local agent committed
    (the gateway's own compress, whose compressor was never bound to the row) would otherwise be lost on restart,
    when the live count is gone and the next agent restores the row's. ``committed_target`` is the transcript a
    canonical compress receipt names (after a reset it is not the logical id's tip); that commit counts from the
    stored value when it leads a live count a restart left cold. Best-effort: the live count stands."""
    from gateway.session_persistence import authority_persistence

    with contextlib.suppress(Exception):  # health: allow BLE001 -- display bookkeeping never fails the commit
        lineage = authority_persistence(authority).lineage
        target = committed_target or _compression_count_target(authority, ref)
        stored = lineage.compression_count(target)
        # Only a new canonical receipt uses an unbound compressor. A background agent
        # may already have counted its own commit before publishing the live frame.
        if committed_target:
            live.compression_count = max(live.compression_count, stored + 1)
        if live.compression_count > stored:
            lineage.set_compression_count(target, live.compression_count)


def _transcript_mark(authority, ref) -> tuple:
    """What the published compacted size priced: the tip, its newest active row, and the model calls the
    store counted. A later turn (any surface) records a call; a rewind retires the newest rows."""
    from gateway.session_persistence import authority_persistence
    from gateway.session_tui_reads import _context_id
    store = authority_persistence(authority)
    tip = _context_id(authority, ref)
    row = store.sessions.get(tip)
    calls = int(row.as_session_row().get("api_call_count") or 0) if row is not None else None
    return tip, store.messages.active_watermark(tip).last_active, calls


def compacted_context(authority, ref, live, agent) -> dict:
    """The compacted size ``publish_compacted_context`` showed, for readers that would otherwise answer 0
    (no agent since the compaction evicted it, or one not used yet), while the transcript it priced is
    the one stored: {} once a turn's call measured it or a rewind removed rows. Never raises."""
    record = getattr(live, "compacted_context", None)
    if not record or (agent is not None and getattr(agent, "session_api_calls", 0)):
        return {}
    with contextlib.suppress(Exception):
        tip, newest, calls = _transcript_mark(authority, ref)
        was_tip, was_newest, was_calls = record["mark"]
        if tip == was_tip and calls == was_calls and newest is not None and was_newest is not None \
                and newest >= was_newest:
            return dict(record["stats"])
    if live.compacted_context is record:  # a newer compaction's record, published during these reads, stays
        live.compacted_context = None
    return {}


def seed_compression_count(live, agent) -> None:
    from agent.compaction.host_views import agent_engine
    compressor = agent_engine(agent)
    if live is not None and compressor is not None:
        with contextlib.suppress(Exception):
            compressor.compression_count = carried_compression_count(live, agent)


def tui_usage(stats: dict) -> dict:
    """``stats`` in main's TUI ``Usage`` shape (``tui_gateway/server.py::_get_usage``): the fields its
    status bar (context used/max/bar, ``◷`` latency, ``t/s``, ``cmp`` badge, cache hit) and ``/usage``
    read off ``message.complete.usage``. Absent figures are omitted, never fabricated as zeros."""
    usage = {"model": stats.get("model") or "", "input": stats.get("input_tokens") or stats.get("prompt_tokens") or 0,
             "output": stats.get("output_tokens") or stats.get("completion_tokens") or 0,
             "reasoning": stats.get("reasoning_tokens") or 0, "prompt": stats.get("prompt_tokens") or 0,
             "completion": stats.get("completion_tokens") or 0, "total": stats.get("total_tokens") or 0,
             "calls": stats.get("api_calls") or 0}
    if isinstance(stats.get("cache_read_tokens"), int):
        usage["cache_read"] = stats["cache_read_tokens"]
    if isinstance(stats.get("cache_write_tokens"), int):
        usage["cache_write"] = stats["cache_write_tokens"]
    used, maximum = stats.get("last_prompt_tokens") or 0, stats.get("context_length") or 0
    if used and maximum:
        # The same ``ContextSnapshot.usage_fields`` every meter shows: current occupancy, clamped.
        from agent.compaction.facts import CONTEXT_SOURCES, ContextSnapshot
        source = stats.get("context_source") or "provider_usage"
        usage.update(ContextSnapshot(
            prompt_tokens=used, context_window=maximum, threshold_tokens=0, usage_ratio=used / maximum,
            compression_count=stats.get("compression_count") or 0, strategy="",
            source=source if source in CONTEXT_SOURCES else "local_estimate").usage_fields())
    if stats.get("context_source") is not None:  # a compressor, sized or not (``_get_usage``'s ``if comp``)
        usage["compressions"] = stats.get("compression_count") or 0
    prompt_total, cache_read = stats.get("prompt_tokens") or 0, stats.get("cache_read_tokens") or 0
    if prompt_total > 0 and cache_read > 0:
        usage["cache_hit_pct"] = max(0, min(100, round(cache_read / prompt_total * 100)))
    for key, source_key in (("avg_latency_s", "avg_latency_s"), ("avg_tps", "tokens_per_s")):
        if isinstance(stats.get(source_key), (int, float)):
            usage[key] = round(float(stats[source_key]), 1)
    if isinstance(stats.get("active_subagents"), int):
        usage["active_subagents"] = stats["active_subagents"]
    if isinstance(stats.get("plan_gauge"), dict):
        usage["plan_gauge"] = stats["plan_gauge"]
    if isinstance(stats.get("prompt_cache_warm_until"), (int, float)):
        usage["cache_warm_until"] = stats["prompt_cache_warm_until"]
    if isinstance(stats.get("prompt_cache_miss"), dict):
        usage["cache_miss"] = stats["prompt_cache_miss"]
    return usage


def usage_frame(stats: dict) -> dict:
    """The ``session.usage`` event payload: BOTH views of the same counters, in one frame.

    ``SessionUsagePayload`` (``tui_gateway/contracts/events.py``) allows either view — the TUI
    ``usage`` object (``server._start_usage_ticker``) or the session-cumulative counters at the top
    level — and the readers on the far end want different halves. The classic CLI
    (``hermes_cli.gateway_connection.SessionState.apply_event``) keeps the top-level counters
    whenever they are present and ignores the nested view; ACP (``acp_adapter.gateway_server``)
    reads only the top level; a Desktop bundle older than ``usageFromTick`` reads only
    ``payload.usage``, so its context / cache-hit / tokens-per-second meters render their empty
    placeholder for as long as the frame carries the counters alone. Publishing both serves every
    viewer from one frame, and leaves the counters untouched for every existing consumer.

    ``usage`` is the standard status-bar projection of the embedded ticker's ``server._get_usage``
    view, with two exceptions: ``dev_credits_spent_micros`` (``HERMES_DEV_CREDITS`` only) is not
    carried, and ``avg_latency_s`` / ``avg_tps`` are rounded from the counters' two decimals rather
    than the raw values, so they can differ by 0.1 at a rounding boundary. A Desktop bundle that
    reads only ``payload.usage`` fills its meters here too. The
    top-level counters on this event are deprecated: new viewers read ``usage`` (or call
    ``session.stats`` for the counters). Before they can be dropped, these readers must move off
    them: the classic CLI's ``SessionState.apply_event`` → ``GatewayAgent.apply_session_usage``,
    ACP's ``_project_usage`` (``usage_update`` / ``turn_usage``), and the flat branch of
    ``usageFromTick`` (Desktop and Ink).
    """
    return {"usage": tui_usage(stats), **stats}


def _live_stats(owner, agent) -> dict:
    """``usage_stats`` with the session's own compaction count: a messaging turn's agent is never seeded
    with it (``seed_compression_count``), and its frames must agree with the snapshot a viewer opened on."""
    stats = usage_stats(agent)
    if owner is not None:
        stats["compression_count"] = carried_compression_count(owner[0].sessions.get(owner[1]), agent)
    return stats


def publish_usage(turn, agent, *, record: bool = False) -> None:
    """One ``session.usage`` frame on the viewer's stream; never breaks the turn. At turn end
    (``record``) the same dict rides the captured execution result, so the turn's
    ``message.complete`` carries main's ``usage`` (``session_settlement_recovery.completion_payload``)."""
    if agent is None:
        return
    with contextlib.suppress(Exception):
        stats = _live_stats(turn._approval_owner, agent)
        turn._publish_execution("session.usage", usage_frame(stats))
        if record:
            from gateway.session_results import execution_result
            captured = execution_result.get()
            if captured is not None:
                captured["session_usage"] = stats


def idle_usage_publisher(owner, agent):
    """The agent's ``prompt_cache_callback`` for a session's viewers: one ``session.usage`` frame on the
    session's own stream, which outlives the turn's execution, so a keep-alive between turns moves every
    viewer's live/cold indicator (and the totals it billed) instead of leaving it to go cold at the old end.
    An agent the session no longer runs (``/model``, ``/new`` evicted it mid-refresh) publishes nothing."""
    if owner is None:
        return None
    authority, session_id, _generation = owner

    def publish() -> None:
        from gateway.session_contract import SessionRef
        live = authority.sessions.get(session_id)
        if live is not None and authority.agent(SessionRef(authority.profile_id, session_id)) is agent:
            live.event_stream.publish(session_id, usage_frame(_live_stats(owner, agent)), event_type="session.usage")
    return publish


def publish_cold_cache(live, session_id) -> None:
    """Tell a session's viewers its prompt cache is cold now: a committed model switch, compaction or reset
    rewrote the prefix, and the evicted agent that held the old window will publish nothing more."""
    live.compacted_context = None  # the rewrite this frame reports replaced what a compaction showed
    live.event_stream.publish(session_id, {"prompt_cache_warm_until": 0.0}, event_type="session.usage")


def publish_compacted_context(runner, session_key, compacted_id, compacting_agent, messages,
                              session_agent=None):
    """A compaction no viewer's turn ran (cache edge, idle, a messaging ``/compress``) committed: record
    the compacted transcript's size (an estimate until the next request reports real usage) as what
    ``session.stats`` and resume snapshots answer, and return the send of one partial frame telling the
    session's viewers (cold cache, that size, the count). The caller sends it once the old agent is
    evicted, so a snapshot read when the frame lands agrees with it. None without a live session (a
    messaging-only chat); never raises into the compaction."""
    with contextlib.suppress(Exception):
        from agent.compaction.modes.manual import estimate_request_tokens
        from gateway.session_contract import SessionRef
        from gateway.session_detached import _route_authority
        # The conversation that compacted (its id from before the commit), never the key's current
        # route: a /resume during the summary points the key at another conversation.
        authority = _route_authority(runner, runner.session_store, session_key)
        if authority is None:
            return
        owner = authority.logical_owner(compacted_id)
        if (live := authority.sessions.get(owner)) is None:
            return
        ref = SessionRef(authority.profile_id, owner)
        # The session's own agent prices the system prompt and tools its next request sends; the
        # throwaway agent that compacted loads the default toolsets and would overstate them. An
        # eviction-triggered compaction already released it from the cache, so the job passes it in.
        own = session_agent or authority.agent(ref)
        priced_by = own or compacting_agent
        note_compression(authority, ref, live, own)
        frame: dict = {"prompt_cache_warm_until": 0.0, "compression_count": live.compression_count}
        tokens = estimate_request_tokens(priced_by, messages)
        from agent.compaction.route_plan import route_plan_for_agent
        length = max(0, route_plan_for_agent(priced_by).context_window)
        if tokens > 0:
            shown = min(tokens, length) if length else tokens
            frame.update(last_prompt_tokens=shown, context_tokens=shown, context_source="local_estimate")
        if length:
            frame["context_length"] = length
        live.compacted_context = None
        with contextlib.suppress(Exception):  # unmarked (no store to read): readers keep answering as before
            live.compacted_context = {"mark": _transcript_mark(authority, ref), "stats": {key: frame[key] for key in (
                "last_prompt_tokens", "context_tokens", "context_source", "context_length") if key in frame}}
        return lambda: live.event_stream.publish(owner, frame, event_type="session.usage")
    return None


_STORED_COUNTERS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")


def _stored_row_counters(row: dict) -> tuple[dict[str, int], int, str]:
    """One stored row's token counters, call count and model, tolerating a missing field."""
    counts = {key: max(0, int(row.get(key) or 0)) for key in _STORED_COUNTERS}
    return counts, max(0, int(row.get("api_call_count") or 0)), str(row.get("model") or "")


def _cumulative_usage(counts: dict[str, int], api_calls: int, model: str = "") -> dict:
    """The canonical cumulative usage shape (``CanonicalUsage``): input excludes cache, the prompt
    adds cache reads/writes back, and the total is prompt + output."""
    prompt = counts["input_tokens"] + counts["cache_read_tokens"] + counts["cache_write_tokens"]
    return {**counts, "prompt_tokens": prompt, "completion_tokens": counts["output_tokens"],
            "total_tokens": prompt + counts["output_tokens"], "api_calls": int(api_calls), "model": model or ""}


def _stored_stats(row: dict) -> dict:
    """A session row's cumulative counters in ``usage_stats``' shape. The row's ``input_tokens`` excludes cache
    reads and writes, so the prompt total adds them back for the cache hit rate."""
    counts, api_calls, model = _stored_row_counters(row)
    return _cumulative_usage(counts, api_calls, model)


def _continuation_path(store, start, tip):
    """Ids from *start* to *tip* when *tip* reaches *start* through compression continuations only, else None."""
    path, current = [tip], tip
    while current != start and len(path) <= 200:
        row = store.sessions.get(current)
        if not row or not store.lineage.is_compression_child(row):
            return None
        current = row.parent_session_id
        path.append(current)
    return path[::-1] if current == start else None


def _compression_ancestors(store, session_id):
    """Root-first ids of the sessions *session_id* continues by compression, excluding itself."""
    ancestors, current = [], store.sessions.get(session_id)
    while current and store.lineage.is_compression_child(current) and len(ancestors) < 200:
        parent = current.parent_session_id
        if parent in ancestors or parent == session_id:
            break
        ancestors.append(parent)
        current = store.sessions.get(parent)
    return ancestors[::-1]


def stored_session_usage(store, session_id, *, tip=None, model=None) -> dict:
    """Cumulative stored usage for *session_id*'s compression lineage, in ``usage_stats``' shape.

    *store* is the sync persistence handle (run off the event loop). The rows summed are
    *session_id*'s compression ancestors plus the verified continuation path to *tip* when the
    turn ended on a child compression created (worker settlement); stale siblings and branches
    never count. Missing rows contribute zero; an unknown session yields a zeroed mapping."""
    path = _continuation_path(store, session_id, tip) if tip and tip != session_id else None
    ids = list(dict.fromkeys([*_compression_ancestors(store, session_id), *(path or [session_id])]))
    rows = [row for sid in ids if (row := store.sessions.get(sid)) is not None]
    counts = {key: 0 for key in _STORED_COUNTERS}
    api_calls, last_model = 0, ""
    for row in rows:
        row_counts, calls, row_model = _stored_row_counters(row.as_session_row())
        for key in _STORED_COUNTERS:
            counts[key] += row_counts[key]
        api_calls += calls
        if row_model:
            last_model = row_model
    return _cumulative_usage(counts, api_calls, str(model or "") or last_model)


def snapshot_usage(authority, ref, agent) -> dict | None:
    """The status-bar ``usage`` a resume / ``session.info`` snapshot carries, so a viewer switching to the
    session paints its own cache hit and ``t/s`` instead of the last-viewed session's. An agent that has
    called the model answers as its ``session.usage`` frames do; otherwise (no agent since a restart, or one
    not used yet) the stored row answers, with no ``t/s`` since latency is not stored."""
    if agent is not None and getattr(agent, "session_api_calls", 0):
        result = usage_stats(agent)
        result["compression_count"] = carried_compression_count(authority.sessions.get(ref.session_id), agent)
        return tui_usage(result)
    from gateway.session_persistence import authority_persistence
    row = authority_persistence(authority).sessions.get(ref.session_id)
    if row is None:
        return None
    live = authority.sessions.get(ref.session_id)
    # The live count leads while this process holds one; after a restart only the row remembers the compactions.
    count = max(carried_compression_count(live, agent), stored_compression_count(authority, ref))
    stats = {**_stored_stats(row.as_session_row()), **compacted_context(authority, ref, live, agent),
             "compression_count": count}
    # The stored row has no allowance, but this process may already know one: the session's own reply
    # headers on a still-built agent, else the account snapshot the pickers cached. A reopened window-plan
    # chat therefore paints its gauge (and keeps its show/hide row) before the first turn runs.
    gauge = plan_gauge(agent) or account_plan_gauge()
    if gauge is not None:
        stats["plan_gauge"] = gauge
    usage = tui_usage(stats)
    # A stored row is a known count even with no compressor bound (``tui_usage`` keys it on one): reported beside the
    # row's totals, never alone, so a client never paints the count over zeroed totals.
    usage["compressions"] = count
    # An agent built but not used yet restores the saved clock itself; with none, the store answers.
    warm_until = safe_warm_until(agent) if agent is not None else stored_warm_until(authority, ref)
    if warm_until is not None:
        usage["cache_warm_until"] = warm_until
    if agent is None and (miss := held_cache_miss(authority, ref)) is not None:
        usage["cache_miss"] = miss
    return usage


async def account_usage(connection, ref, params):
    """``session.account_usage {session_id}``: the CLI's /usage account blocks for the route this
    session runs (``_session_runtime``: its agent's, else the one its next turn resolves, so
    ``provider: auto`` is the saved login), fetched off the loop in the owning profile's scope:
    the provider's plan limits, then the Nous section whenever Nous is signed in (``nous_usage_view``), with
    the same read's dollar model on a Nous route (``nous_usage``: the classic CLI's two-bar block)."""
    import asyncio
    from agent.account_usage import account_limit_lines
    from agent.account_usage_nous import nous_usage_view
    from agent.billing_usage import usage_model_wire
    from agent.billing_links import is_nous_inference_route
    from gateway.session_authorities import owner_scope
    from gateway.session_llm_oneshot import _session_runtime
    from hermes_cli.auth import AuthError
    from gateway.session_local_migration import local_segment_owner
    ref = local_segment_owner(connection.authority, connection.actor, ref)
    await connection.authority.resolve(connection.actor, ref)
    authority = connection.authority
    runtime = _session_runtime(authority, ref)
    credits_state = getattr(authority.agent(ref), "_credits_state", None)  # the last reply's Nous gauges

    def fetch():
        with owner_scope(authority):
            try:
                route = runtime() or {}
            except AuthError:  # signed out: no route to report limits or a Nous balance for
                route = {}
            provider, base_url = route.get("provider") or "", route.get("base_url") or ""
            lines = account_limit_lines(provider, base_url=base_url or None, api_key=route.get("api_key"))
            nous_route = is_nous_inference_route(provider, base_url)
            nous, usage = nous_usage_view(nous_route=nous_route, credits_state=credits_state)
        dollars = usage_model_wire(usage)
        return {"lines": lines, "nous_lines": nous, "nous_route": nous_route} | ({"nous_usage": dollars} if dollars else {})
    return await asyncio.to_thread(fetch)


async def stats(connection, ref, params):
    """``session.stats {session_id}``: the same dict ``session.usage`` carries."""
    from persistence.core.errors import AuthorityRefusal
    if set(params) - {"session_id", "profile"}:
        raise AuthorityRefusal("invalid_params")
    from gateway.session_local_migration import local_segment_owner
    ref = local_segment_owner(connection.authority, connection.actor, ref)
    await connection.authority.resolve(connection.actor, ref)
    agent = connection.authority.agent(ref)
    live = connection.authority.sessions.get(ref.session_id)
    result = usage_stats(agent) | await asyncio.to_thread(compacted_context, connection.authority, ref, live, agent)
    result["compression_count"] = carried_compression_count(live, agent)
    if agent is None:
        warm_until = await asyncio.to_thread(stored_warm_until, connection.authority, ref)
        if warm_until is not None:
            result["prompt_cache_warm_until"] = warm_until
        if (miss := await asyncio.to_thread(held_cache_miss, connection.authority, ref)) is not None:
            result["prompt_cache_miss"] = miss
    return result
