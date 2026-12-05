"""Raw-YAML config and token/cost analytics dashboard routes.

Extracted from ``hermes_cli.web_server``; app state and helpers are late-bound through
:mod:`hermes_cli.web_deps` (cycle-safe, monkeypatch-friendly).
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional

import hermes_yaml as yaml
from fastapi import APIRouter, HTTPException, Query
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError
from ruamel.yaml.nodes import MappingNode, ScalarNode, SequenceNode

from hermes_cli.config import get_config_path, read_raw_config
from hermes_cli.web_deps import late
from hermes_cli.web_routers._common import corrupt_store_as_status, http_failure
from hermes_cli.web_routers.config_env import (
    DASHBOARD_SECRET_PLACEHOLDER,
    _redact_dashboard_secrets,
    _redact_secret_tree,
    _restore_dashboard_secrets,
)
from hermes_cli.web_server_profiles import (
    _approval_mode_of, _aux_task_summary, _aux_usage_rows, _broadcast_gateway_session_info, _is_other_profile, _merge_aux_into_by_model,
)
from hermes_cli.web_models import RawConfigUpdate

logger = logging.getLogger(__name__)

router = APIRouter()

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_open_session_db_for_profile = late("_open_session_db_for_profile", "hermes_cli.web_server_sessions")
_session_db_path_for_profile = late("_session_db_path_for_profile", "hermes_cli.web_server_sessions")
_profile_scope = late("_profile_scope", "hermes_cli.web_server_profiles")
save_config = late("save_config", "hermes_cli.config")

# ── Raw YAML config ──────────────────────────────────────────────────────────


# dashboard login secrets (basic_auth / oauth) must not leave the server through the
# raw-YAML editor either. Values are located on the composed node graph and spliced out of the original
# text, so the editor still shows the file byte-for-byte apart from the secrets.
def _mapping_value(node: MappingNode, wanted: str):
    for key_node, value_node in node.value:
        if isinstance(key_node, ScalarNode) and key_node.value == wanted:
            return value_node
    return None


def _dashboard_secret_spans(node: MappingNode, yaml_text: str):
    dashboard = _mapping_value(node, "dashboard")
    if not isinstance(dashboard, MappingNode):
        return set()

    spans = set()

    def _walk(mapping: MappingNode, depth: int = 0):
        if depth > 20:
            return
        for key_node, value_node in mapping.value:
            if not isinstance(key_node, ScalarNode):
                continue
            if isinstance(value_node, ScalarNode):
                # Reuse the settings endpoint's exact secret predicate, including
                # its empty-string and ${ENV_VAR} exclusions.
                redacted = _redact_secret_tree({key_node.value: value_node.value})
                if redacted.get(key_node.value) == DASHBOARD_SECRET_PLACEHOLDER:
                    spans.add((value_node.start_mark.index, value_node.end_mark.index))
            else:
                _walk_container(value_node, depth + 1)

    def _walk_container(node, depth: int):
        if depth > 20:
            return
        if isinstance(node, MappingNode):
            _walk(node, depth)
        elif isinstance(node, SequenceNode):
            for item in node.value:
                _walk_container(item, depth + 1)

    for section in ("basic_auth", "oauth"):
        section_node = _mapping_value(dashboard, section)
        if isinstance(section_node, MappingNode):
            _walk(section_node)
    return spans


def _collect_secret_values(loaded) -> list:
    """Dashboard secret values in a constructed config (merge keys / aliases already expanded)."""
    if not isinstance(loaded, dict) or not isinstance(loaded.get("dashboard"), dict):
        return []
    values = []

    def _collect(orig, red, depth=0):
        if depth > 20:
            return
        if isinstance(orig, dict) and isinstance(red, dict):
            for k, v in orig.items():
                if red.get(k) == DASHBOARD_SECRET_PLACEHOLDER and v != DASHBOARD_SECRET_PLACEHOLDER:
                    values.append(v)
                else:
                    _collect(v, red.get(k), depth + 1)
        elif isinstance(orig, list) and isinstance(red, list):
            for o, r in zip(orig, red):
                _collect(o, r, depth + 1)

    _collect(loaded, _redact_dashboard_secrets(loaded))
    return values


def _merged_secret_spans(node, yaml_text: str, composer) -> set:
    """Spans of every scalar that holds a dashboard secret of the CONSTRUCTED config.

    The key-name walk can be routed around by a YAML merge key at the root or dashboard level
    (``dashboard: {<<: *defaults}``). Secret values are taken from the config as both the app's loader
    and this YAML 1.1 composer construct it, and each scalar node is compared by its own constructed
    value (type + value) as well as its source text, so ``0x1F`` / ``1_000`` / ``1.5e10`` spellings
    cannot slip past a ``str()`` comparison. Fail closed: an identical value elsewhere is masked too."""
    secrets = _collect_secret_values(yaml.safe_load(yaml_text))
    try:
        secrets += _collect_secret_values(composer.constructor.construct_document(node))
    except (YAMLError, ValueError, TypeError):  # the safe_load values above still apply
        logger.debug("dashboard secret scan: composer construction failed", exc_info=True)
    if not secrets:
        return set()
    typed = {(type(v), v) for v in secrets if isinstance(v, (str, int, float))}
    texts = {str(v) for v in secrets}
    spans, seen, stack = set(), set(), [node]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        if isinstance(n, ScalarNode):
            try:
                c = composer.constructor.construct_object(n, deep=True)
            except (YAMLError, ValueError, TypeError):  # source-text comparison still applies
                c = None
            if n.value in texts or (isinstance(c, (str, int, float)) and (type(c), c) in typed):
                spans.add((n.start_mark.index, n.end_mark.index))
        elif isinstance(n, MappingNode):
            for k, v in n.value:
                stack += [k, v]
        elif isinstance(n, SequenceNode):
            stack += list(n.value)
    return spans


def _redact_dashboard_secrets_in_yaml(yaml_text: str) -> str:
    """Redact dashboard credentials without re-serializing the raw editor text."""
    composer = YAML(typ="safe", pure=True)
    composer.version = (1, 1)
    node = composer.compose(yaml_text)
    if not isinstance(node, MappingNode):
        return yaml_text
    spans = _dashboard_secret_spans(node, yaml_text) | _merged_secret_spans(node, yaml_text, composer)
    for start, end in sorted(spans, reverse=True):
        yaml_text = yaml_text[:start] + DASHBOARD_SECRET_PLACEHOLDER + yaml_text[end:]
    return yaml_text


@router.get("/api/config/raw")
async def get_config_raw(profile: Optional[str] = None):
    """Raw config.yaml text plus its resolved path.

    ``path`` is resolved inside ``_profile_scope`` so the Config page header
    shows the file the switched profile actually reads/writes — /api/status's
    ``config_path`` is machine-global and always reports the dashboard
    process's own profile, which is wrong under the global profile switcher.
    """
    def _run():
        from hermes_cli.config_backend import supports_file_tooling
        if not supports_file_tooling():
            # The raw editor shows the file's bytes; a non-file backend has no file.
            raise HTTPException(status_code=409, detail="This config backend has no raw config file")
        with _profile_scope(profile):
            path = get_config_path()
        if not path.exists():  # config-reader: ok — file tooling (gated above)
            return {"yaml": "", "path": str(path)}
        yaml_text = path.read_text(encoding="utf-8-sig")  # config-reader: ok — file tooling (gated above)
        return {"yaml": _redact_dashboard_secrets_in_yaml(yaml_text), "path": str(path)}

    return await asyncio.to_thread(_run)


@router.put("/api/config/raw")
async def update_config_raw(body: RawConfigUpdate, profile: Optional[str] = None):
    def _run():
        try:
            parsed = yaml.safe_load(body.yaml_text)
        except yaml.YAMLError as e:
            raise HTTPException(status_code=400, detail=f"Invalid YAML: {e}")
        if not isinstance(parsed, dict):
            raise HTTPException(status_code=400, detail="YAML must be a mapping")
        with _profile_scope(body.profile or profile):
            # the placeholder means "unchanged" — swap the stored secret back in.
            parsed = _restore_dashboard_secrets(parsed, read_raw_config())
            # Full-document replacement: the editor owns the whole file; never
            # merge omitted sections back from disk.
            # See #62723.
            approvals_mode_changed = _approval_mode_of(parsed) != _approval_mode_of(read_raw_config())
            save_config(parsed, merge_existing=False)
        # Same indicator refresh as the schema-driven save.
        if approvals_mode_changed and not _is_other_profile(body.profile or profile):
            _broadcast_gateway_session_info()
        return {"ok": True}

    with http_failure("PUT /api/config/raw failed", 500, detail="Internal server error"):
        return await asyncio.to_thread(_run)


def _get_usage_analytics(days: int = 30, profile: Optional[str] = None):
    from agent.insights import InsightsEngine

    persistence = _open_session_db_for_profile(profile, read_only=True)
    try:
        cutoff = time.time() - (days * 86400)
        analytics = persistence.usage_analytics
        # Local calendar day, per-row (DST-correct), the same day /insights uses (agent/insights.py).
        daily = analytics.daily_usage(started_after=cutoff)

        by_model = analytics.session_usage_by_model(started_after=cutoff)

        # Fold in auxiliary usage (vision, compression, ...) from session_model_usage.
        # Aux calls never touch the sessions counters, so this is add-only — no double count.
        # Without it the models list shows only the main agent model even when aux models are actively
        # burning tokens (issue #23270).
        aux_rows = _aux_usage_rows(persistence, cutoff)
        by_model = _merge_aux_into_by_model(by_model, aux_rows)

        totals = analytics.session_usage_totals(started_after=cutoff)
        usage = InsightsEngine(None, persistence=persistence).get_usage_breakdown(days=days)

        return {
            "daily": daily,
            "by_model": by_model,
            "by_task": _aux_task_summary(aux_rows),  # "what is compression costing me"
            "totals": totals,
            "period_days": days,
            "skills": usage["skills"],
            "tools": usage["tools"],  # per-tool-name counts; desktop aggregates per toolset
        }
    finally:
        persistence.close()


@router.get("/api/analytics/usage")
async def get_usage_analytics(
    days: int = Query(30, ge=1, le=365),
    profile: Optional[str] = None,
):
    """``days`` is clamped to 1-365 (idea from #74778): huge or non-positive
    values would force expensive full-history SQL and InsightsEngine work, or
    produce empty/inverted time windows. The UI only offers 7/30/90-day
    presets."""
    with corrupt_store_as_status(_session_db_path_for_profile(profile)):
        return await asyncio.to_thread(_get_usage_analytics, days, profile)


_USAGE_KEYS = (
    "input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens",
    "estimated_cost", "actual_cost", "api_calls", "tool_calls",
)


def _has_usage(row: dict[str, Any]) -> bool:
    return any((row.get(key) or 0) != 0 for key in _USAGE_KEYS)


def _fold_session_only_rows(raw_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fold model rows that carry no billing_provider and no usage into the single
    accounted provider row for that model.

    Session rows can be created before the first billable call finishes; if that early row
    records only the model name while a later row has real accounting, the Models page used
    to show a duplicate "0 tokens / — API calls" card. Only folds when ownership is
    unambiguous (exactly one provider row).
    """
    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    for row in raw_rows:
        rows_by_model.setdefault(row.get("model") or "", []).append(row)

    rows: list[dict[str, Any]] = []
    for model_rows in rows_by_model.values():
        provider_rows = [r for r in model_rows if r.get("billing_provider")]
        if len(provider_rows) != 1:
            rows.extend(model_rows)
            continue
        target = provider_rows[0]
        for row in model_rows:
            if row is target or row.get("billing_provider") or _has_usage(row):
                continue
            target["sessions"] = (target.get("sessions") or 0) + (row.get("sessions") or 0)
            target["last_used_at"] = max(target.get("last_used_at") or 0, row.get("last_used_at") or 0)
            total_tokens = (target.get("input_tokens") or 0) + (target.get("output_tokens") or 0)
            sessions = target.get("sessions") or 0
            target["avg_tokens_per_session"] = total_tokens / sessions if sessions else 0
        rows.append(target)
        rows.extend(
            r for r in model_rows
            if r is not target and (r.get("billing_provider") or _has_usage(r))
        )
    return rows


def _model_capabilities(provider: str, model_name: str) -> dict:
    """models.dev capability metadata for the card; {} when unknown or lookup fails."""
    try:
        from agent.models_dev import get_model_capabilities
        mc = get_model_capabilities(provider=provider, model=model_name)
    except Exception:
        return {}
    if mc is None:
        return {}
    return {
        "supports_tools": mc.supports_tools,
        "supports_vision": mc.supports_vision,
        "supports_reasoning": mc.supports_reasoning,
        "context_window": mc.context_window,
        "max_output_tokens": mc.max_output_tokens,
        "model_family": mc.model_family,
    }


_AUX_SUMMED_KEYS = (
    "input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens", "estimated_cost", "api_calls",
)


def _merge_aux_into_rows(raw_rows: list[dict[str, Any]], aux_rows: list[dict[str, Any]]) -> None:
    """Add auxiliary usage onto the matching (model, billing_provider) row in place.

    Aux calls happen inside sessions the sessions-derived row already counted, so
    ``sessions`` is never added onto an existing row; only an aux-only pair (no
    sessions-derived row) gets a new row that carries its own session count.
    """
    index: dict[tuple, dict[str, Any]] = {
        (row.get("model") or "", row.get("billing_provider") or ""): row
        for row in raw_rows
    }
    for aux in aux_rows:
        key = (aux.get("model") or "unknown", aux.get("billing_provider") or "")
        target: dict[str, Any] | None = index.get(key)
        if target is None:
            target = {
                "model": key[0],
                "billing_provider": key[1],
                **{k: 0 for k in _AUX_SUMMED_KEYS},
                "actual_cost": 0,
                "sessions": aux.get("sessions") or 0,
                "tool_calls": 0,
                "last_used_at": None,
                "avg_tokens_per_session": 0,
            }
            index[key] = target
            raw_rows.append(target)
        for k in _AUX_SUMMED_KEYS:
            target[k] = (target.get(k) or 0) + (aux.get(k) or 0)
        if aux.get("last_used_at") is not None:
            target["last_used_at"] = max(target.get("last_used_at") or 0, aux["last_used_at"])
        sessions = target.get("sessions") or 0
        if sessions:
            target["avg_tokens_per_session"] = (
                (target.get("input_tokens") or 0) + (target.get("output_tokens") or 0)
            ) / sessions


_MODEL_CARD_KEYS = (
    "input_tokens", "output_tokens", "cache_read_tokens", "reasoning_tokens",
    "estimated_cost", "actual_cost", "sessions", "api_calls", "tool_calls",
    "last_used_at", "avg_tokens_per_session",
)


def _attach_tool_calls(persistence, cutoff: float, raw_rows: list[dict[str, Any]]) -> None:
    """Fill the ``tool_calls`` card metric for per-call rows, in place.

    Tool calls are session-level data (``sessions.tool_call_count``), not per API
    call, so they cannot come from the per-call usage rows. Attribute each
    session-window (model, billing_provider) tool-call total to the card of the
    pair its sessions row records — the session's last active route — falling
    back to any card of that model when the pair has no per-call row (route
    switched after the last call). Never zeroes the metric (#71778).
    """
    pair_rows = persistence.usage_analytics.session_tool_calls_by_route(started_after=cutoff)
    by_pair = {
        (r.get("model") or "", r.get("billing_provider") or ""): r.get("tool_calls") or 0
        for r in pair_rows
    }
    index: dict[tuple, dict[str, Any]] = {}
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in raw_rows:
        row["tool_calls"] = 0
        index.setdefault((row["model"], row.get("billing_provider") or ""), row)
        by_model.setdefault(row["model"], []).append(row)
    for (model, provider), calls in by_pair.items():
        target = index.get((model, provider)) or (by_model.get(model) or [None])[0]
        if target is not None:
            target["tool_calls"] += calls


def _get_models_analytics(days: int = 30, profile: Optional[str] = None):
    """Per-model token/cost/session breakdown plus models.dev capability metadata."""
    from persistence.core.errors import TransientStoreError

    persistence = _open_session_db_for_profile(profile, read_only=True)
    try:
        cutoff = time.time() - (days * 86400)
        analytics = persistence.usage_analytics

        # Main usage from session_model_usage: every API call's delta lands there
        # with the model/provider active at call time, so a mid-session /model
        # switch (or a silent fallback rewrite) splits across the pairs that
        # actually ran. The sessions table keeps only the final pair, and
        # grouping it attributed the whole session to it (#71778). Insights
        # (_compute_model_breakdown) reads the same table.
        try:
            raw_rows = analytics.call_usage_by_route(started_after=cutoff)
        except TransientStoreError:
            raw_rows = []
        if not raw_rows:
            # No per-call rows in the window (pre-table DB): fall back to the
            # sessions aggregate, which for those sessions is the only source.
            raw_rows = analytics.session_usage_by_route(started_after=cutoff)
        else:
            _attach_tool_calls(persistence, cutoff, raw_rows)

        # Aux usage (vision/compression/title/approval/...) is folded into the
        # (model, provider) row the sessions query already produced. #23270 made
        # aux-only models visible; _aux_usage_rows groups by (model, task,
        # provider), so appending each row emitted one card per aux task beside
        # the main card, and their session counts summed past
        # totals.total_sessions (#89631). Only a pair with no sessions-derived
        # row becomes a new row, carrying its own session count.
        _merge_aux_into_rows(raw_rows, _aux_usage_rows(persistence, cutoff))

        rows = _fold_session_only_rows(raw_rows)
        rows.sort(
            key=lambda r: (r.get("input_tokens") or 0) + (r.get("output_tokens") or 0),
            reverse=True,
        )

        models = [
            {
                "model": row["model"],
                "provider": row.get("billing_provider") or "",
                **{key: row[key] for key in _MODEL_CARD_KEYS},
                "capabilities": _model_capabilities(row.get("billing_provider") or "", row["model"]),
            }
            for row in rows
        ]

        totals = analytics.session_usage_totals(started_after=cutoff, model_rows_only=True)
        # Counted over the same merged row set the cards come from, so a model
        # reached only through auxiliary usage is in the header as well as on
        # the page (#89631).
        totals["distinct_models"] = len({row["model"] for row in rows})

        return {"models": models, "totals": totals, "period_days": days}
    finally:
        persistence.close()


@router.get("/api/analytics/models")
async def get_models_analytics(
    days: int = Query(30, ge=1, le=365),
    profile: Optional[str] = None,
):
    """Return model analytics without blocking the serving event loop."""
    with corrupt_store_as_status(_session_db_path_for_profile(profile)):
        return await asyncio.to_thread(_get_models_analytics, days, profile)
