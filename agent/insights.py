"""Session Insights Engine: aggregates the SQLite state DB into usage insights (tokens, cost estimates, tool/skill
usage, activity, model/platform breakdowns). ``InsightsEngine(db).generate(days=30)`` → ``format_terminal(report)``."""

import contextlib
import json
import time
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent.usage_pricing import CanonicalUsage, estimate_usage_cost, format_cost_label, format_duration_compact, has_known_pricing
from hermes_cli.timefmt import coerce_epoch
from hermes_time import safe_strftime
import itertools

_TOKEN_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
_SKILL_TOOLS = {"skill_view", "skill_manage"}


def _fmt_est_cost(est_cost: float) -> str:
    """Shared label helper so sub-cent totals render at 4dp, not "~$0.00".

    Routes through ``format_cost_label`` so sub-cent aggregates render at 4dp instead of collapsing to
    "~$0.00" (#79220 bug class — the same dishonesty this module's cost buckets exist to fix, #77223).
    """
    return format_cost_label(Decimal(str(est_cost)))


def _estimate_cost(session_or_model: dict[str, Any] | str, input_tokens: int = 0, output_tokens: int = 0, *, cache_read_tokens: int = 0,
                   cache_write_tokens: int = 0, provider: Optional[str] = None, base_url: Optional[str] = None) -> tuple[float, str]:
    """Estimate the USD cost for a session row or a model/token tuple."""
    if isinstance(session_or_model, dict):
        s = session_or_model
        model = s.get("model") or ""
        usage = CanonicalUsage(**{k: s.get(k) or 0 for k in _TOKEN_KEYS})
        provider, base_url = s.get("billing_provider"), s.get("billing_base_url")
    else:
        model = session_or_model or ""
        usage = CanonicalUsage(input_tokens, output_tokens, cache_read_tokens, cache_write_tokens)
    result = estimate_usage_cost(model, usage, provider=provider, base_url=base_url)
    return float(result.amount_usd or 0.0), result.status


def _bar_chart(values: list[int], max_width: int = 20) -> list[str]:
    peak = max(values) if values else 1
    return ["" for _ in values] if peak == 0 else ["█" * max(1, int(v / peak * max_width)) if v > 0 else "" for v in values]


def _short_model(model: Optional[str]) -> str:
    """Display name: strip the provider prefix; empty → "unknown"."""
    return (model or "unknown").split("/")[-1]


def _parse_json(raw: Any, kind: type) -> Any:
    """JSON-decode *raw* when it is a string; the value if it is a *kind*, else None."""
    try:
        if isinstance(raw, str):
            raw = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    return raw if isinstance(raw, kind) else None


def _iter_functions(raw_calls: Any):
    """Yield the ``function`` dict of every well-formed entry in a tool_calls column."""
    for call in _parse_json(raw_calls, list) or []:
        if isinstance(call, dict):
            yield call.get("function", {})


def _hour12(hr: int) -> str:
    return f"{hr % 12 or 12}{'AM' if hr < 12 else 'PM'}"


def _day(ts: Any) -> str:
    return safe_strftime(datetime.fromtimestamp(ts), "%b %d") if ts and (ts := coerce_epoch(ts)) else "?"


_RESULT_DIMENSIONS = ("tool", "skill", "connector")


def _request_charge(row: dict) -> float:
    """What one ledger row cost: the provider-reported figure when present, else the estimate."""
    actual = row.get("actual_cost_usd")
    return float(actual if actual is not None else (row.get("estimated_cost_usd") or 0.0))


def compute_result_charges(requests: list[dict], spans: list[dict]) -> dict[str, Any]:
    """Join main-loop request charges to the tool results each request actually carried.

    A name's ``shared_charge`` sums every request that carried at least one of its results, so shares
    overlap whenever a request carried results of several names (and across dimensions always);
    ``sole_charge`` sums only requests whose carried results in that dimension all belong to it, so a
    dimension's sole charges never exceed ``charge_with_results``. Only that total is a bill."""
    carried: dict[tuple[str, int], dict[str, set[str]]] = defaultdict(lambda: {d: set() for d in _RESULT_DIMENSIONS})
    for span in spans:
        names = {"tool": span.get("tool_name") or "", "skill": span.get("skill") or "", "connector": span.get("connector") or ""}
        for seq in range(int(span["first_seq"]), int(span["last_seq"]) + 1):
            entry = carried[(span["session_id"], seq)]
            for dim, name in names.items():
                if name:
                    entry[dim].add(name)
    main = [r for r in requests if r.get("seq") is not None]
    shares = {d: defaultdict(lambda: {"requests": 0, "shared_charge": 0.0, "sole_charge": 0.0, "prompt_tokens": 0})
              for d in _RESULT_DIMENSIONS}
    with_results = 0
    charge_with_results = 0.0
    for row in main:
        entry = carried.get((row["session_id"], int(row["seq"])))
        if not entry or not any(entry.values()):
            continue
        charge = _request_charge(row)
        prompt = sum(int(row.get(k) or 0) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens"))
        with_results += 1
        charge_with_results += charge
        for dim, names in entry.items():
            for name in names:
                share = shares[dim][name]
                share["requests"] += 1
                share["shared_charge"] += charge
                share["prompt_tokens"] += prompt
                if len(names) == 1:
                    share["sole_charge"] += charge
    return {
        "requests": len(main), "charge": sum(_request_charge(r) for r in main),
        "requests_with_results": with_results, "charge_with_results": charge_with_results,
        "dimensions": {dim: sorted(({"name": name, **share} for name, share in shares[dim].items()),
                                   key=lambda x: (x["shared_charge"], x["requests"], x["name"]), reverse=True)
                       for dim in _RESULT_DIMENSIONS},
    }


_WINDOW_TOKENS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens")
_WINDOW_KINDS = ("main", "child", "auxiliary")


def _request_kind(row: dict) -> str:
    """``auxiliary`` for a side-model task, ``child`` for a delegated subagent's call, else ``main``."""
    if row.get("task"):
        return "auxiliary"
    return "child" if row.get("source") == "subagent" else "main"


def _empty_bucket() -> dict[str, Any]:
    return {"requests": 0, **dict.fromkeys(_WINDOW_TOKENS, 0), "observed_usd": 0.0, "estimated_usd": 0.0, "unpriced_requests": 0}


def _add_to_bucket(bucket: dict[str, Any], row: dict) -> None:
    bucket["requests"] += 1
    for key in _WINDOW_TOKENS:
        bucket[key] += int(row.get(key) or 0)
    if row.get("actual_cost_usd") is not None:
        bucket["observed_usd"] += float(row["actual_cost_usd"])
    elif row.get("estimated_cost_usd") is not None:
        bucket["estimated_usd"] += float(row["estimated_cost_usd"])
    else:
        bucket["unpriced_requests"] += 1


def spend_window_report(rows: list[dict], unrecorded: dict, *, provider: str | None = None,
                        source: str | None = None) -> dict[str, Any]:
    """Itemize the ledger rows of one time window: each recorded request counted once, split into input,
    cache read, cache write, output and reasoning tokens, by main / child (subagent) / auxiliary work, with
    provider-reported (observed) spend kept apart from estimates. *unrecorded* (replies in the window with
    no ledger row) is passed through so missing data shows instead of reading as zero. The ``rows`` list is
    the redacted export: times, kinds, routes and numbers only, never a session, message or person."""
    providers = sorted({r.get("billing_provider") or "" for r in rows} - {""})
    sources = sorted({r.get("source") or "" for r in rows} - {""})
    kept = [r for r in rows if (not provider or r.get("billing_provider") == provider) and (not source or r.get("source") == source)]
    total, by_kind = _empty_bucket(), {kind: _empty_bucket() for kind in _WINDOW_KINDS}
    export = []
    for row in kept:
        kind = _request_kind(row)
        _add_to_bucket(total, row)
        _add_to_bucket(by_kind[kind], row)
        export.append({
            "recorded_at": row.get("recorded_at"), "kind": kind, "task": row.get("task") or "", "model": row.get("model") or "",
            "provider": row.get("billing_provider") or "", "source": row.get("source") or "",
            "api_calls": int(row.get("api_call_count") or 1), **{k: int(row.get(k) or 0) for k in _WINDOW_TOKENS},
            "observed_usd": row.get("actual_cost_usd"), "estimated_usd": None if row.get("actual_cost_usd") is not None else row.get("estimated_cost_usd"),
        })
    return {"total": total, "by_kind": by_kind, "providers": providers, "sources": sources,
            "unrecorded": {"sessions": int(unrecorded.get("sessions") or 0), "replies": int(unrecorded.get("replies") or 0)},
            "rows": export}


class InsightsEngine:
    """Analyzes session history through the usage analytics reads of a session store."""

    def __init__(self, db, *, persistence=None):
        self.db = db
        self.persistence = persistence

    @contextlib.contextmanager
    def _analytics(self):
        """The usage analytics of the engine's handle, else of a reader opened beside ``db`` for one read."""
        if self.persistence is not None:
            yield self.persistence.usage_analytics
            return
        from persistence_assembly import open_persistence_reader
        with open_persistence_reader(Path(self.db.db_path)) as reader:
            yield reader.usage_analytics

    def generate(self, days: int = 30, source: str | None = None) -> dict[str, Any]:
        """Generate a complete insights report for the last ``days`` days, optionally filtered by source platform."""
        cutoff = time.time() - (days * 86400)
        # Drain the async accounting queue so counters are exact: the writer's when the engine holds one,
        # else the store's when it has one.
        from agent.agent_init_session import writer_interface

        store = writer_interface(self.persistence, self.db)
        flush = store.usage.flush_usage if store is not None else getattr(self.db, "flush_token_counts", None)
        if callable(flush):
            flush()
        sessions = self._get_sessions(cutoff, source)
        tool_usage = self._get_tool_usage(cutoff, source)
        skill_usage = self._get_skill_usage(cutoff, source)
        message_stats = self._get_message_stats(cutoff, source)
        if not sessions:
            return {"days": days, "source_filter": source, "empty": True, "overview": {}, "models": [], "platforms": [], "tools": [],
                    "skills": self._compute_skill_breakdown([]), "activity": {}, "top_sessions": []}
        models = self._compute_model_breakdown(sessions, cutoff, source)
        return {
            "days": days, "source_filter": source, "empty": False, "generated_at": time.time(),
            "overview": self._compute_overview(sessions, message_stats, models),
            "models": models,
            "platforms": self._compute_platform_breakdown(sessions),
            "tools": self._compute_tool_breakdown(tool_usage),
            "skills": self._compute_skill_breakdown(skill_usage),
            "activity": self._compute_activity_patterns(sessions),
            "top_sessions": self._compute_top_sessions(sessions),
            "result_charges": self._get_result_charges(cutoff, source),
        }

    def get_usage_breakdown(self, days: int = 30, source: str | None = None) -> dict[str, Any]:
        """Analytics-usage payload (tools + skills) without a full generate(); the
        instr()-prefiltered skill query loads only skill_view/skill_manage messages."""
        cutoff = time.time() - (days * 86400)
        return {"tools": self._compute_tool_breakdown(self._get_tool_usage(cutoff, source)),
                "skills": self._compute_skill_breakdown(self._get_skill_usage(cutoff, source))}

    # ---------------------------------------------------------------- Reads

    def _get_sessions(self, cutoff: float, source: str | None = None) -> list[dict]:
        # Coerce the two epoch columns once at load: one corrupt/TEXT cell must degrade to "unknown"
        # for that session, never abort the whole report (#99959).
        with self._analytics() as analytics:
            rows = analytics.insight_sessions(started_since=cutoff, source=source)
        for row in rows:
            for col in ("started_at", "ended_at"):
                row[col] = coerce_epoch(row.get(col), session_id=row.get("id"), field=col)
        return rows

    def _get_tool_usage(self, cutoff: float, source: str | None = None) -> list[dict]:
        """Tool call counts from two sources: ``tool_name`` on 'tool' rows (set
        by the gateway) and ``tool_calls`` JSON on assistant rows (covers CLI,
        where tool_name is not populated). The two views are reconciled PER
        SESSION (max — they describe the same calls), then summed across
        sessions: a global max dropped every call from a session that only
        carried the other representation (#9814)."""
        with self._analytics() as analytics:
            tool_names = analytics.insight_tool_result_counts(started_since=cutoff, source=source)
            tool_calls = analytics.insight_tool_call_payloads(started_since=cutoff, source=source)
        by_session_tool = Counter()
        for row in tool_names:
            by_session_tool[(row["session_id"], row["tool_name"])] += row["count"]
        calls_by_session_tool = Counter()
        for row in tool_calls:
            try:
                names = filter(None, (fn.get("name") for fn in _iter_functions(row["tool_calls"])))
                calls_by_session_tool.update((row["session_id"], name) for name in names)
            except (TypeError, AttributeError):
                continue
        tool_counts = Counter()
        for key in set(by_session_tool) | set(calls_by_session_tool):
            tool_counts[key[1]] += max(by_session_tool.get(key, 0), calls_by_session_tool.get(key, 0))
        return [{"tool_name": name, "count": count} for name, count in tool_counts.most_common()]

    def _get_skill_usage(self, cutoff: float, source: str | None = None) -> list[dict]:
        """Extract per-skill usage from assistant tool calls."""
        skill_counts: dict[str, dict[str, Any]] = {}
        with self._analytics() as analytics:
            rows = analytics.insight_skill_call_payloads(started_since=cutoff, source=source)
        for row in rows:
            timestamp = row["timestamp"]
            for func in _iter_functions(row["tool_calls"]):
                tool_name = func.get("name")
                if tool_name not in _SKILL_TOOLS:
                    continue
                skill_name = (_parse_json(func.get("arguments"), dict) or {}).get("name")
                if not isinstance(skill_name, str) or not skill_name.strip():
                    continue
                entry = skill_counts.setdefault(skill_name, {"skill": skill_name, "view_count": 0, "manage_count": 0, "last_used_at": None})
                entry["view_count" if tool_name == "skill_view" else "manage_count"] += 1
                if timestamp is not None and (entry["last_used_at"] is None or timestamp > entry["last_used_at"]):
                    entry["last_used_at"] = timestamp
        return list(skill_counts.values())

    def _get_message_stats(self, cutoff: float, source: str | None = None) -> dict:
        with self._analytics() as analytics:
            return analytics.insight_message_stats(started_since=cutoff, source=source)

    def _get_result_charges(self, cutoff: float, source: str | None = None) -> dict[str, Any]:
        """Request charges joined to the tool results each request carried (``compute_result_charges``)."""
        with self._analytics() as analytics:
            requests = analytics.insight_requests(started_since=cutoff, source=source)
            spans = analytics.insight_request_result_spans(started_since=cutoff, source=source)
        from agent.request_ledger import attribution_enabled
        return {**compute_result_charges(requests, spans), "attribution_enabled": attribution_enabled()}

    def _get_model_usage(self, cutoff: float, source: str | None = None) -> list[dict]:
        """Per-model usage rows; [] on a store from before them, so the caller falls back to the per-session aggregate."""
        with self._analytics() as analytics:
            return analytics.insight_model_usage(started_since=cutoff, source=source)

    # -------------------------------------------------------------- Compute

    def _compute_overview(self, sessions: list[dict], message_stats: dict, models: Optional[list[dict]] = None) -> dict:
        # Per-model breakdown includes auxiliary usage rows (vision/compression/
        # titles) plus reconciled residuals, while session counters carry
        # main-loop usage only — sum the breakdown when available so overview
        # totals match the per-model table and aux spend isn't undercounted.
        rows = models or sessions
        total_input, total_output, total_cache_read, total_cache_write = (sum(int(r.get(k) or 0) for r in rows) for k in _TOKEN_KEYS)
        total_tokens = total_input + total_output + total_cache_read + total_cache_write
        total_tool_calls = sum(s.get("tool_call_count") or 0 for s in sessions)
        total_messages = sum(s.get("message_count") or 0 for s in sessions)
        total_cost = actual_cost = 0.0
        models_with_pricing, models_without_pricing, status_counts = set(), set(), Counter()
        for s in sessions:
            model = s.get("model") or ""
            estimated, status = _estimate_cost(s)
            # A stored provider-reported charge is the bill: a route with no catalog entry is priced, not unknown.
            if s.get("actual_cost_usd") is not None and s.get("cost_status") == "actual":
                estimated, status = float(s.get("estimated_cost_usd") or s["actual_cost_usd"]), "actual"
            total_cost += estimated
            actual_cost += s.get("actual_cost_usd") or 0.0
            status_counts[status] += 1
            known = status == "actual" or has_known_pricing(model, s.get("billing_provider"), s.get("billing_base_url"))
            (models_with_pricing if known else models_without_pricing).add(_short_model(model))
        if models:  # the per-model rows carry auxiliary spend (and its reported part) the session rows lack
            total_cost = sum(float(m.get("cost") or 0.0) for m in models)
            actual_cost = sum(float(m.get("actual_cost") or 0.0) for m in models)
        # Guard against negative durations from clock drift.
        durations = [s["ended_at"] - s["started_at"] for s in sessions
                     if s.get("started_at") and s.get("ended_at") and s["ended_at"] > s["started_at"]]
        started = [s["started_at"] for s in sessions if s.get("started_at")]
        n = len(sessions)
        return {
            "total_sessions": n, "total_messages": total_messages, "total_tool_calls": total_tool_calls,
            "total_input_tokens": total_input, "total_output_tokens": total_output,
            "total_cache_read_tokens": total_cache_read, "total_cache_write_tokens": total_cache_write,
            "total_tokens": total_tokens, "estimated_cost": total_cost, "actual_cost": actual_cost,
            "total_hours": sum(durations) / 3600 if durations else 0,
            "avg_session_duration": sum(durations) / len(durations) if durations else 0,
            "avg_messages_per_session": total_messages / n if sessions else 0,
            "avg_tokens_per_session": total_tokens / n if sessions else 0,
            "user_messages": message_stats.get("user_messages") or 0,
            "assistant_messages": message_stats.get("assistant_messages") or 0,
            "tool_messages": message_stats.get("tool_messages") or 0,
            "date_range_start": min(started) if started else None,
            "date_range_end": max(started) if started else None,
            "models_with_pricing": sorted(models_with_pricing),
            "models_without_pricing": sorted(models_without_pricing),
            "unknown_cost_sessions": status_counts["unknown"],
            "included_cost_sessions": status_counts["included"],
        }

    def _compute_model_breakdown(self, sessions: list[dict], cutoff: float, source: str | None = None) -> list[dict]:
        """Tokens/cost per model from session_model_usage, so a session that
        switched models via ``/model`` splits across every model it used.
        Sessions without per-model rows (pre-table data) fall back to their
        single recorded aggregate. Tool calls aren't tied to an API call, so
        they stay attributed to the session's recorded model."""
        count_keys = _TOKEN_KEYS + ("reasoning_tokens", "api_call_count")
        model_data = defaultdict(lambda: {"sessions": set(), **dict.fromkeys(_TOKEN_KEYS, 0), "reasoning_tokens": 0, "total_tokens": 0,
                                          "api_calls": 0, "tool_calls": 0, "cost": 0.0, "actual_cost": 0.0})

        def _accumulate(model, provider, base_url, session_id, counts: dict[str, int], *,
                        stored_cost=None, actual_cost=None, cost_status=None):
            model = model or "unknown"
            d: dict[str, Any] = model_data[_short_model(model)]
            d["sessions"].add(session_id)
            for key in _TOKEN_KEYS + ("reasoning_tokens",):
                d[key] += counts[key]
            d["total_tokens"] += sum(counts[k] for k in _TOKEN_KEYS)
            d["api_calls"] += counts["api_call_count"]
            if stored_cost is None:
                estimate, status = _estimate_cost(model, counts["input_tokens"], counts["output_tokens"], cache_read_tokens=counts["cache_read_tokens"],
                                                  cache_write_tokens=counts["cache_write_tokens"], provider=provider or None, base_url=base_url)
            else:
                estimate, status = float(stored_cost or 0.0), cost_status or "unknown"
            d["cost"] += estimate
            d["actual_cost"] += float(actual_cost or 0.0)
            d["cost_status"] = status
            d["has_pricing"] = status == "actual" or has_known_pricing(model, provider or None, base_url) or d.get("has_pricing", False)
        usage_totals = defaultdict(lambda: dict.fromkeys(count_keys, 0) | {"estimated_cost_usd": 0.0, "actual_cost_usd": 0.0})
        for r in self._get_model_usage(cutoff, source):
            totals: dict[str, Any] = usage_totals[r["session_id"]]
            counts = {key: r[key] or 0 for key in count_keys}
            for key in count_keys:
                totals[key] += counts[key]
            totals["estimated_cost_usd"] += r["estimated_cost_usd"] or 0.0
            totals["actual_cost_usd"] += r["actual_cost_usd"] or 0.0
            _accumulate(r["model"], r["billing_provider"], r.get("billing_base_url"), r["session_id"], counts,
                        stored_cost=r["estimated_cost_usd"] if r.get("cost_status") or r.get("cost_source") else None,
                        actual_cost=r["actual_cost_usd"], cost_status=r.get("cost_status"))
        # Reconcile against the aggregate row: covers legacy sessions,
        # interrupted migrations, and absolute cumulative updates without
        # double-counting already-attributed route deltas.
        for s in sessions:
            totals = usage_totals[s["id"]]
            residual = {k: max(0, (s.get(k) or 0) - totals[k]) for k in _TOKEN_KEYS + ("api_call_count",)}
            residual["reasoning_tokens"] = 0
            residual_cost = max(0.0, float(s.get("estimated_cost_usd") or 0.0) - totals["estimated_cost_usd"])
            residual_actual = max(0.0, float(s.get("actual_cost_usd") or 0.0) - totals["actual_cost_usd"])
            if any(residual.values()) or residual_cost or residual_actual:
                _accumulate(s.get("model"), s.get("billing_provider"), s.get("billing_base_url"), s["id"], residual,
                            stored_cost=residual_cost, actual_cost=residual_actual, cost_status=s.get("cost_status"))
        for s in sessions:
            if s.get("tool_call_count"):
                model_data[_short_model(s.get("model"))]["tool_calls"] += s["tool_call_count"]
        # Models seen only via tool-call attribution never hit _accumulate —
        # default has_pricing/cost_status so the output shape is uniform for JSON consumers.
        defaults = (("has_pricing", False), ("cost_status", "unknown"))
        result = [{"model": model, **data, "sessions": len(data["sessions"]), **{k: v for k, v in defaults if k not in data}}
                  for model, data in model_data.items()]
        return sorted(result, key=lambda x: (x["total_tokens"], x["sessions"]), reverse=True)

    def _compute_platform_breakdown(self, sessions: list[dict]) -> list[dict]:
        platform_data = defaultdict(lambda: {"sessions": 0, "messages": 0, **dict.fromkeys(_TOKEN_KEYS, 0), "total_tokens": 0, "tool_calls": 0})
        for s in sessions:
            d = platform_data[s.get("source") or "unknown"]
            d["sessions"] += 1
            d["messages"] += s.get("message_count") or 0
            for k in _TOKEN_KEYS:
                d[k] += s.get(k) or 0
                d["total_tokens"] += s.get(k) or 0
            d["tool_calls"] += s.get("tool_call_count") or 0
        return sorted(({"platform": platform, **data} for platform, data in platform_data.items()), key=lambda x: x["sessions"], reverse=True)

    def _compute_tool_breakdown(self, tool_usage: list[dict]) -> list[dict]:
        """Ranked tool list with percentages."""
        total_calls = sum(t["count"] for t in tool_usage)
        return [{"tool": t["tool_name"], "count": t["count"], "percentage": (t["count"] / total_calls * 100) if total_calls else 0} for t in tool_usage]

    def _compute_skill_breakdown(self, skill_usage: list[dict]) -> dict[str, Any]:
        """Per-skill usage → summary + ranked list."""
        total_skill_loads = sum(s["view_count"] for s in skill_usage)
        total_skill_edits = sum(s["manage_count"] for s in skill_usage)
        total_skill_actions = total_skill_loads + total_skill_edits
        top_skills = [{
            "skill": skill["skill"], "view_count": skill["view_count"], "manage_count": skill["manage_count"], "total_count": total_count,
            "percentage": (total_count / total_skill_actions * 100) if total_skill_actions else 0, "last_used_at": skill.get("last_used_at"),
        } for skill in skill_usage for total_count in (skill["view_count"] + skill["manage_count"],)]
        top_skills.sort(key=lambda s: (s["total_count"], s["view_count"], s["manage_count"], s["last_used_at"] or 0, s["skill"]), reverse=True)
        return {
            "summary": {"total_skill_loads": total_skill_loads, "total_skill_edits": total_skill_edits,
                        "total_skill_actions": total_skill_actions, "distinct_skills_used": len(skill_usage)},
            "top_skills": top_skills,
        }

    def _compute_activity_patterns(self, sessions: list[dict]) -> dict:
        """Activity by day of week, hour, and active-day streak."""
        day_counts, hour_counts, daily_counts = Counter(), Counter(), Counter()  # weekday (0=Monday), hour, "YYYY-MM-DD"
        for s in sessions:
            ts = s.get("started_at")
            if not ts:
                continue
            dt = datetime.fromtimestamp(ts)
            day_counts[dt.weekday()] += 1
            hour_counts[dt.hour] += 1
            daily_counts[dt.strftime("%Y-%m-%d")] += 1
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        day_breakdown = [{"day": day_names[i], "count": day_counts.get(i, 0)} for i in range(7)]
        hour_breakdown = [{"hour": i, "count": hour_counts.get(i, 0)} for i in range(24)]
        max_streak = 0
        if daily_counts:
            dates = [datetime.strptime(d, "%Y-%m-%d") for d in sorted(daily_counts)]
            current_streak = max_streak = 1
            for prev, cur in itertools.pairwise(dates):
                current_streak = current_streak + 1 if (cur - prev).days == 1 else 1
                max_streak = max(max_streak, current_streak)
        return {"by_day": day_breakdown, "by_hour": hour_breakdown, "busiest_day": max(day_breakdown, key=lambda x: x["count"]),
                "busiest_hour": max(hour_breakdown, key=lambda x: x["count"]), "active_days": len(daily_counts), "max_streak": max_streak}

    _TOP_METRICS = (
        ("Most messages", lambda s: s.get("message_count") or 0, "{} msgs"),
        ("Most tokens", lambda s: (s.get("input_tokens") or 0) + (s.get("output_tokens") or 0), "{:,} tokens"),
        ("Most tool calls", lambda s: s.get("tool_call_count") or 0, "{} calls"),
    )

    def _compute_top_sessions(self, sessions: list[dict]) -> list[dict]:
        """Notable sessions (longest, most messages, most tokens, most tool calls)."""
        top = []
        timed = [s for s in sessions if s.get("started_at") and s.get("ended_at")]
        if timed:
            longest = max(timed, key=lambda s: s["ended_at"] - s["started_at"])
            top.append({"label": "Longest session", "session_id": longest["id"][:16],
                        "value": format_duration_compact(longest["ended_at"] - longest["started_at"]), "date": _day(longest["started_at"])})
        for label, metric, fmt in self._TOP_METRICS:
            best = max(sessions, key=metric)
            value = metric(best)
            if value > 0:
                top.append({"label": label, "session_id": best["id"][:16], "value": fmt.format(value), "date": _day(best.get("started_at"))})
        return top

    # ------------------------------------------------------------- Formatting

    @staticmethod
    def _section(title: str) -> list[str]:
        return [f"  {title}", "  " + "─" * 56]

    @staticmethod
    def _cost_total(o: dict) -> str:
        """The priced total, worded by what backs it: catalog estimate, provider-reported charges, or a mix;
        marked partial when sessions without any price sit outside it (never folded in as $0)."""
        total, reported = o.get("estimated_cost", 0.0), o.get("actual_cost", 0.0) or 0.0
        if total <= 0:
            return ""
        if reported <= 0:
            text = f"{_fmt_est_cost(total)} estimated"
        elif reported >= total - 1e-9:
            text = f"{_fmt_est_cost(total).lstrip('~')} provider-reported"
        else:
            text = f"{_fmt_est_cost(total)} ({_fmt_est_cost(reported).lstrip('~')} provider-reported, rest estimated)"
        if unknown := o.get("unknown_cost_sessions", 0):
            text += f" (partial: {unknown} unpriced session(s) not counted)"
        return text

    @classmethod
    def _cost_lines(cls, o: dict, templates: tuple) -> list[str]:
        """One formatted line per non-zero cost bucket (priced total, included, unknown)."""
        # Cost breakdown — surface the three buckets so subscription-included and unknown-cost sessions are
        # visible instead of silently collapsing to $0. See #77223.
        values = (cls._cost_total(o), o.get("included_cost_sessions", 0), o.get("unknown_cost_sessions", 0))
        return [tpl.format(v) for tpl, v in zip(templates, values) if v]

    def format_terminal(self, report: dict) -> str:
        """Format the insights report for terminal display (CLI)."""
        if report.get("empty"):
            src = f" (source: {report['source_filter']})" if report.get("source_filter") else ""
            return f"  No sessions found in the last {report.get('days', 30)} days{src}."
        o = report["overview"]
        period_label = f"Last {report['days']} days"
        if report.get("source_filter"):
            period_label += f" ({report['source_filter']})"
        padding = 58 - len(period_label) - 2
        left_pad = padding // 2
        lines = [
            "",
            "  ╔══════════════════════════════════════════════════════════╗",
            "  ║                    📊 Hermes Insights                    ║",
            f"  ║{' ' * left_pad} {period_label} {' ' * (padding - left_pad)}║",
            "  ╚══════════════════════════════════════════════════════════╝",
            "",
        ]
        if (start := coerce_epoch(o.get("date_range_start"))) is not None and (end := coerce_epoch(o.get("date_range_end"))) is not None:
            start_str = safe_strftime(datetime.fromtimestamp(start), "%b %d, %Y")
            end_str = safe_strftime(datetime.fromtimestamp(end), "%b %d, %Y")
            lines += [f"  Period: {start_str} — {end_str}", ""]
        lines += self._section("📋 Overview") + [
            f"  Sessions:          {o['total_sessions']:<12}  Messages:        {o['total_messages']:,}",
            f"  Tool calls:        {o['total_tool_calls']:<12,}  User messages:   {o['user_messages']:,}",
            f"  Input tokens:      {o['total_input_tokens']:<12,}  Output tokens:   {o['total_output_tokens']:,}",
            f"  Total tokens:      {o['total_tokens']:,}",
        ]
        if o["total_hours"] > 0:
            lines.append(f"  Active time:       ~{format_duration_compact(o['total_hours'] * 3600):<11}  Avg session:     ~{format_duration_compact(o['avg_session_duration'])}")
        lines += [f"  Avg msgs/session:  {o['avg_messages_per_session']:.1f}", ""]
        # Cost buckets: show included/unknown sessions instead of collapsing to $0.
        cost_lines = self._cost_lines(o, ("  Total:              {}", "  Included:           {} session(s) (subscription — no provider invoice)",
                                          "  Unknown:            {} session(s) (no pricing data)"))
        if cost_lines:
            lines += self._section("💰 Cost") + cost_lines + [""]
        if report["models"]:
            lines += self._section("🤖 Models Used") + [f"  {'Model':<30} {'Sessions':>8} {'Tokens':>12}"]
            lines += [f"  {m['model'][:28]:<30} {m['sessions']:>8} {m['total_tokens']:>12,}" for m in report["models"]] + [""]
        platforms = report["platforms"]
        if len(platforms) > 1 or (platforms and platforms[0]["platform"] != "cli"):
            lines += self._section("📱 Platforms") + [f"  {'Platform':<14} {'Sessions':>8} {'Messages':>10} {'Tokens':>14}"]
            lines += [f"  {p['platform']:<14} {p['sessions']:>8} {p['messages']:>10,} {p['total_tokens']:>14,}" for p in platforms] + [""]
        if report["tools"]:
            lines += self._section("🔧 Top Tools") + [f"  {'Tool':<28} {'Calls':>8} {'%':>8}"]
            lines += [f"  {t['tool']:<28} {t['count']:>8,} {t['percentage']:>7.1f}%" for t in report["tools"][:15]]
            if len(report["tools"]) > 15:
                lines.append(f"  ... and {len(report['tools']) - 15} more tools")
            lines.append("")
        skills = report.get("skills", {})
        top_skills = skills.get("top_skills", [])
        if top_skills:
            lines += self._section("🧠 Top Skills") + [f"  {'Skill':<28} {'Loads':>7} {'Edits':>7} {'Last used':>11}"]
            for skill in top_skills[:10]:
                last_used = _day(skill.get("last_used_at")) if skill.get("last_used_at") else "—"
                lines.append(f"  {skill['skill'][:28]:<28} {skill['view_count']:>7,} {skill['manage_count']:>7,} {last_used:>11}")
            summary = skills.get("summary", {})
            lines += [f"  Distinct skills: {summary.get('distinct_skills_used', 0)}  Loads: {summary.get('total_skill_loads', 0):,}  "
                      f"Edits: {summary.get('total_skill_edits', 0):,}", ""]
        lines += self._result_charge_lines(report.get("result_charges") or {})
        act = report.get("activity", {})
        if act.get("by_day"):
            lines += self._section("📅 Activity Patterns")
            bars = _bar_chart([d["count"] for d in act["by_day"]], max_width=15)
            lines += [f"  {d['day']}  {bar:<15} {d['count']}" for bar, d in zip(bars, act["by_day"])] + [""]
            busy_hours = [h for h in sorted(act["by_hour"], key=lambda x: x["count"], reverse=True) if h["count"] > 0][:5]
            if busy_hours:
                hour_strs = [f"{_hour12(h['hour'])} ({h['count']})" for h in busy_hours]
                lines.append(f"  Peak hours: {', '.join(hour_strs)}")
            if act.get("active_days"):
                lines.append(f"  Active days: {act['active_days']}")
            if act.get("max_streak") and act["max_streak"] > 1:
                lines.append(f"  Best streak: {act['max_streak']} consecutive days")
            lines.append("")
        if report.get("top_sessions"):
            lines += self._section("🏆 Notable Sessions")
            lines += [f"  {ts['label']:<20} {ts['value']:<18} ({ts['date']}, {ts['session_id']})" for ts in report["top_sessions"]] + [""]
        return "\n".join(lines)

    _DIMENSION_LABELS = (("tool", "Tool"), ("skill", "Skill"), ("connector", "Connector"))

    def _result_charge_lines(self, rc: dict) -> list[str]:
        """The "charges by tool result" section; when no recorded request carried a result, one line
        saying the (default-off) attribution opt-in is off, else nothing."""
        if not rc.get("requests_with_results"):
            if rc.get("attribution_enabled", True):
                return []
            return self._section("🧾 Charges by Tool Result") + [
                "  Off: requests record tokens and cost, not which tool results they carried.",
                "  Turn on for this profile (local only, never sent): hermes config set privacy.local_request_attribution true", ""]
        lines = self._section("🧾 Charges by Tool Result") + [
            f"  Requests carrying tool results: {rc['requests_with_results']:,} of {rc['requests']:,}"
            f"  ({_fmt_est_cost(rc['charge_with_results'])} of {_fmt_est_cost(rc['charge'])})"]
        for dim, label in self._DIMENSION_LABELS:
            rows = rc["dimensions"].get(dim) or []
            if not rows:
                continue
            lines += ["", f"  {label:<28} {'Requests':>8} {'Shared':>11} {'Sole':>11}"]
            lines += [f"  {r['name'][:28]:<28} {r['requests']:>8,} {_fmt_est_cost(r['shared_charge']):>11} "
                      f"{_fmt_est_cost(r['sole_charge']) if r['sole_charge'] else '—':>11}" for r in rows[:10]]
        lines.append("  Shared overlaps when one request carried several results; only the total above is a bill.")
        if not rc.get("attribution_enabled", True):
            lines.append("  Attribution is off now: these are earlier requests; new ones are not attributed.")
        return lines + [""]

    def format_gateway(self, report: dict) -> str:
        """Format the insights report for gateway/messaging (shorter)."""
        if report.get("empty"):
            return f"No sessions found in the last {report.get('days', 30)} days."
        o = report["overview"]
        lines = [
            f"📊 **Hermes Insights** — Last {report['days']} days\n",
            f"**Sessions:** {o['total_sessions']} | **Messages:** {o['total_messages']:,} | **Tool calls:** {o['total_tool_calls']:,}",
            f"**Tokens:** {o['total_tokens']:,} (in: {o['total_input_tokens']:,} / out: {o['total_output_tokens']:,})",
        ]
        if o["total_hours"] > 0:
            lines.append(f"**Active time:** ~{format_duration_compact(o['total_hours'] * 3600)} | **Avg session:** ~{format_duration_compact(o['avg_session_duration'])}")
        lines.append("")
        cost_parts = self._cost_lines(o, ("{}", "{} included (subscription)", "{} unknown"))
        if cost_parts:
            lines += [f"**Cost:** {' | '.join(cost_parts)}", ""]
        if report["models"]:
            lines += ["**🤖 Models:**"] + [f"  {m['model'][:25]} — {m['sessions']} sessions, {m['total_tokens']:,} tokens" for m in report["models"][:5]] + [""]
        if len(report["platforms"]) > 1:
            lines += ["**📱 Platforms:**"] + [f"  {p['platform']} — {p['sessions']} sessions, {p['messages']:,} msgs" for p in report["platforms"]] + [""]
        if report["tools"]:
            lines += ["**🔧 Top Tools:**"] + [f"  {t['tool']} — {t['count']:,} calls ({t['percentage']:.1f}%)" for t in report["tools"][:8]] + [""]
        skills = report.get("skills", {})
        if skills.get("top_skills"):
            lines.append("**🧠 Top Skills:**")
            for skill in skills["top_skills"][:5]:
                suffix = f", last used {_day(skill['last_used_at'])}" if skill.get("last_used_at") else ""
                lines.append(f"  {skill['skill']} — {skill['view_count']:,} loads, {skill['manage_count']:,} edits{suffix}")
            lines.append("")
        rc = report.get("result_charges") or {}
        if rc.get("requests_with_results"):
            top = (rc["dimensions"].get("tool") or [])[:3]
            lines += [f"**🧾 Requests carrying tool results:** {rc['requests_with_results']:,} of {rc['requests']:,} "
                      f"({_fmt_est_cost(rc['charge_with_results'])})"]
            lines += [f"  {t['name']} — {t['requests']:,} requests, {_fmt_est_cost(t['shared_charge'])} shared" for t in top] + [""]
        act = report.get("activity", {})
        if act.get("busiest_day") and act.get("busiest_hour"):
            lines.append(f"**📅 Busiest:** {act['busiest_day']['day']}s ({act['busiest_day']['count']} sessions), {_hour12(act['busiest_hour']['hour'])} ({act['busiest_hour']['count']} sessions)")
            if act.get("active_days"):
                lines.append(f"**Active days:** {act['active_days']}")
            if act.get("max_streak", 0) > 1:
                lines.append(f"**Best streak:** {act['max_streak']} consecutive days")
        return "\n".join(lines)
