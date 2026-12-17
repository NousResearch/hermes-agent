"""P0 dispatch guard wired at Hermes delegation route resolution.

The guard is a fail-closed admission check for P0 routes. It is deliberately
scoped: a route is P0 when its lane is in ``p0_policy.allowed_lanes`` or when
the parent agent is itself pinned to one of those lanes' primary models. Non-P0
routes are allowed so ordinary free/quick delegation keeps working.

The guard reads ``p0_policy`` from the runtime config. It is inert
(``runtime_guardrail != enforced_pre_dispatch``) unless an operator explicitly
turns it on; turning it on is a separate apply step after the staging drill.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, UTC
from pathlib import Path
from typing import Any, Mapping, Optional
from urllib.parse import urlparse

import hermes_yaml as yaml

logger = logging.getLogger("tools.p0_dispatch_guard")

TIER0_EXACT = frozenset({
    ("openrouter", "openrouter/free"),
    ("nous", "upstage/solar-mini-4-5:free"),
})
TIER0_HOSTS = {"openrouter.ai", "openrouter"}
KNOWN_IMPLICIT_PROVIDERS = {"nous"}
PLUGIN_TOOL_BASES = {
    "delegate_to_agy",
    "agy_advanced_routing",
    "delegate_to_codex",
    "codex_advanced_routing",
}
FULL_INVARIANT_HEADER_POLICIES = frozenset({
    "model_allowlist_only",
    "header_plus_model_allowlist",
})
FULL_INVARIANT_TOOL_BOUNDARY = "tool_executor"


def norm_tool(tool: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (tool or "").strip().lower())


def is_forbidden_tool(tool: str, forbidden_tools: set[str]) -> bool:
    n = norm_tool(tool)
    forbidden = {norm_tool(t) for t in forbidden_tools}
    if n in forbidden:
        return True
    for base in PLUGIN_TOOL_BASES:
        bn = norm_tool(base)
        if n == bn or n.startswith(bn + "_") or n.startswith(bn + "."):
            return True
    return False


def _model_map_options(cfg: Mapping[str, Any]) -> list[dict[str, Any]]:
    return list(
        ((cfg.get("delegation") or {}).get("backends") or {}).get("model_map", {})
        .get("options", [])
    )


def lane_option(cfg: Mapping[str, Any], name: str) -> Optional[dict[str, Any]]:
    return next((o for o in _model_map_options(cfg) if o.get("name") == name), None)


def _normalise_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "provider": entry.get("provider"),
        "model": entry.get("model"),
        "base_url": entry.get("base_url"),
    }


def resolve_entries(cfg: Mapping[str, Any], lane: str) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Resolve a lane/default/alias to explicit provider/model entries.

    A lane must carry an explicit ``fallback_providers`` list (an empty list is
    valid for single-model lanes); a missing/null key fails closed rather than
    inheriting the global chain.
    """
    model_cfg = cfg.get("model") or {}
    aliases = model_cfg.get("aliases") or {}
    if lane == "default" or lane in aliases:
        model = model_cfg.get("default") if lane == "default" else aliases.get(lane)
        provider = model_cfg.get("provider")
        if not model or not provider:
            return None, "default/alias incomplete (missing model/provider)"
        return [_normalise_entry({"provider": provider, "model": model})], None

    opt = lane_option(cfg, lane)
    if opt is None:
        return None, "lane option missing"
    if "fallback_providers" not in opt:
        return None, "fallback_providers key missing (explicit [] required)"
    raw = opt.get("fallback_providers")
    if raw is None or not isinstance(raw, list):
        return None, "fallback_providers null/not a list"

    primary = _normalise_entry(opt)
    if not primary.get("provider") or not primary.get("model"):
        return None, "incomplete lane primary (provider-only or missing model)"
    entries = [primary]
    entries.extend(_normalise_entry(fb) for fb in raw if isinstance(fb, Mapping))
    return entries, None


def route_forbidden(cfg: Mapping[str, Any], entries: list[dict[str, Any]] | None) -> str | None:
    """Return a reason when any resolved entry is incomplete/unknown/Tier-0."""
    if entries is None:
        return "route resolution returned no entries"
    policy = cfg.get("p0_policy") or {}
    non_p0 = policy.get("non_p0_default") or {}
    if policy.get("non_p0_default_allowed_for_p0") is False and non_p0:
        np = non_p0.get("provider")
        nm = non_p0.get("model")
        if np and nm:
            for entry in entries:
                if entry.get("provider") == np and entry.get("model") == nm:
                    return "non-P0 default is not allowed for P0"
    providers = cfg.get("providers") or {}
    for entry in entries:
        provider = entry.get("provider")
        model = entry.get("model")
        if not provider or not model:
            return "incomplete route (provider-only or missing model)"
        provider_l = str(provider).lower()
        if provider_l == "moa" and policy.get("moa_allowed_for_p0") is not True:
            return "MoA provider is not allowed for P0 (moa_allowed_for_p0 must be true to opt in)"
        if (str(provider).lower(), model) in TIER0_EXACT:
            return f"Tier-0 route {provider}/{model}"
        if model.endswith(":free") and provider_l in {"openrouter", "nous"}:
            return f"Tier-0 free model {provider}/{model}"
        if provider_l not in providers and provider_l not in KNOWN_IMPLICIT_PROVIDERS:
            return f"unknown provider: {provider}"
        base = (providers.get(provider) or {}).get("base_url") or ""
        host = (urlparse(base).hostname or provider).lower()
        if host in TIER0_HOSTS:
            return f"Tier-0 host: {host}"
    return None


def _allowed_lanes(cfg: Mapping[str, Any]) -> set[str]:
    return set((cfg.get("p0_policy") or {}).get("allowed_lanes") or [])


def _forbidden_lanes(cfg: Mapping[str, Any]) -> set[str]:
    return set((cfg.get("p0_policy") or {}).get("forbidden_lanes") or [])


def _worker_map(cfg: Mapping[str, Any]) -> dict[str, str]:
    return dict((cfg.get("p0_policy") or {}).get("worker_lane_map") or {})


def _default_lane(cfg: Mapping[str, Any]) -> Optional[str]:
    value = ((cfg.get("delegation") or {}).get("backends") or {}).get("model_map", {}).get("default")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _parent_lane(cfg: Mapping[str, Any], parent_agent: Any) -> str | None:
    """Explicit parent lane when the runtime knows it.

    The delegate route label is authoritative: it is the model_map lane the
    parent was actually built from. ``_lane_id`` may be a node6 worker id
    (not a model_map lane) from the pre-dispatch hook, so only use it when it
    is a known lane/worker mapping; otherwise fall through to the route label
    and then to the model/provider classification in ``_parent_is_p0``. This
    avoids mistaking a node6 worker for a P0/non-P0 lane.
    """
    known_lanes = _allowed_lanes(cfg) | _forbidden_lanes(cfg) | set(_worker_map(cfg))
    route = getattr(parent_agent, "delegate_route", None) or getattr(parent_agent, "_route", None)
    route_label = None
    if isinstance(route, Mapping):
        label = route.get("label")
        if isinstance(label, str) and label.strip():
            route_label = label.strip()

    # A known route label wins. A default/worker label that is not a lane
    # must not hide a known parent lane.
    if route_label in known_lanes:
        return route_label
    fallback_lane = route_label

    for attr in ("_lane_id", "lane_id"):
        value = getattr(parent_agent, attr, None)
        if isinstance(value, str) and value.strip():
            value = value.strip()
            if value in known_lanes:
                return value
            if fallback_lane is None:
                fallback_lane = value
    return fallback_lane


def _parent_is_p0(cfg: Mapping[str, Any], parent_agent: Any) -> bool:
    """True when the parent is pinned to a P0 lane's primary model.

    This is the explicit parent-side signal: a P0 parent may not delegate onto a
    Tier-0/forbidden lane, and a P0 lane child is P0 even when the parent is a
    plain non-P0 parent. It deliberately does not infer P0 from free text in
    the task goal.
    """
    lane = _parent_lane(cfg, parent_agent)
    if lane:
        if lane in _allowed_lanes(cfg):
            return True
        if lane in _forbidden_lanes(cfg):
            return False
    parent_model = getattr(parent_agent, "model", None)
    parent_provider = getattr(parent_agent, "provider", None)
    if not parent_model:
        return False
    for lane in _allowed_lanes(cfg):
        opt = lane_option(cfg, lane)
        if not opt:
            continue
        if str(opt.get("model")) == str(parent_model):
            if opt.get("provider") and parent_provider:
                if str(opt.get("provider")).lower() == str(parent_provider).lower():
                    return True
            elif not opt.get("provider"):
                return True
    return False


def _effective_lane(cfg: Mapping[str, Any], route: Mapping[str, Any]) -> str | None:
    lane = route.get("label")
    if isinstance(lane, str) and lane.strip():
        return lane.strip()
    # A worker_id from the node6 pool is not a model_map lane. The explicit map
    # is authoritative; do not guess from the worker name.
    worker = route.get("worker_id")
    if isinstance(worker, str) and worker.strip():
        return _worker_map(cfg).get(worker.strip())
    return _default_lane(cfg)


def _p0_verdict(
    cfg: Mapping[str, Any],
    route: Mapping[str, Any],
    parent_agent: Any,
) -> tuple[bool, str | None]:
    """Return (is_p0, lane_or_reason)."""
    lane = _effective_lane(cfg, route)
    if lane is None:
        # No lane and no mapped worker: the parent's own route. Only P0 when
        # the parent is a P0 lane; otherwise this is a non-P0 parent route.
        if _parent_is_p0(cfg, parent_agent):
            return True, "default"
        return False, None

    allowed = _allowed_lanes(cfg)
    parent_p0 = _parent_is_p0(cfg, parent_agent)
    if lane in allowed:
        return True, lane
    # A forbidden/unknown lane is P0 only when the parent is P0; a non-P0
    # parent may keep using its ordinary free/quick lane. This is what keeps
    # the guard non-blocking for non-P0 delegation.
    if parent_p0:
        return True, lane
    return False, lane


def _route_is_explicit(route: Mapping[str, Any], cfg: Mapping[str, Any]) -> bool:
    """Whether the route carries an explicit lane/worker mapping rather than a bare default."""
    label = route.get("label")
    if isinstance(label, str) and label.strip():
        return True
    worker = route.get("worker_id")
    if isinstance(worker, str) and worker.strip():
        return worker.strip() in _worker_map(cfg)
    return False


def _policy_guard_issues(cfg: Mapping[str, Any]) -> list[str]:
    """Fail-closed policy validation: missing HITL or an unknown tool policy is a denial."""
    policy = cfg.get("p0_policy") or {}
    issues: list[str] = []
    hitl = policy.get("hitl") or {}
    for key in ("requires_owner", "escalation", "safe_state"):
        if key not in hitl:
            issues.append(f"p0_policy.hitl.{key} missing")
    if hitl.get("auto_resume_to_tier0") is not False:
        issues.append("p0_policy.hitl.auto_resume_to_tier0 must be false")
    mode = ((policy.get("tool_policy") or {}).get("mode"))
    if mode not in ("forbidden_only", "allowlist"):
        issues.append(f"p0_policy.tool_policy.mode unsupported: {mode!r}")
    elif mode == "allowlist" and not policy.get("allowed_tools"):
        issues.append("p0_policy.tool_policy.mode=allowlist requires allowed_tools")
    if policy.get("runtime_guardrail") == "enforced_pre_dispatch" and policy.get("full_invariant") is not True:
        issues.append(
            "p0_policy.runtime_guardrail=enforced_pre_dispatch requires full_invariant: true"
        )
    if policy.get("full_invariant") is True:
        if policy.get("lane_header_policy") not in FULL_INVARIANT_HEADER_POLICIES:
            issues.append(
                "p0_policy.full_invariant requires lane_header_policy in "
                f"{sorted(FULL_INVARIANT_HEADER_POLICIES)}; got {policy.get('lane_header_policy')!r}"
            )
        if policy.get("tool_boundary") != FULL_INVARIANT_TOOL_BOUNDARY:
            issues.append(
                "p0_policy.full_invariant requires tool_boundary "
                f"{FULL_INVARIANT_TOOL_BOUNDARY!r}; got {policy.get('tool_boundary')!r}"
            )
        if policy.get("moa_allowed_for_p0") is not False:
            issues.append("p0_policy.full_invariant requires moa_allowed_for_p0: false")
    return issues


def _load_live_config() -> dict[str, Any]:
    """Load the live runtime config for the tool boundary.

    Returns ``{}`` only when the config is unreadable; callers must then fail
    closed for P0 plugin tools (see :func:`check_tool_policy`).
    """
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        if isinstance(cfg, dict) and cfg:
            return cfg
    except Exception:
        pass
    try:
        import hermes_yaml as yaml

        return yaml.safe_load((Path.home() / ".hermes" / "config.yaml").read_text()) or {}
    except Exception:
        return {}


def check_tool_policy(
    cfg: Mapping[str, Any],
    parent_agent: Any,
    tool: str,
) -> dict[str, Any]:
    """Admission check for a direct tool call (plugin/tool-boundary gap).

    Delegation routes are guarded by :func:`check_route`; tools bypass that
    path (notably ``delegate_to_agy``/``delegate_to_codex`` plugin handlers).
    A P0 parent may not call a forbidden plugin/tool, and full-invariant
    configs must have the tool boundary wired. Non-P0 parents are allowed so
    ordinary free/quick tool use is unaffected.
    """
    policy = cfg.get("p0_policy") or {}
    if not policy:
        if is_forbidden_tool(tool, PLUGIN_TOOL_BASES):
            return {
                "allowed": False,
                "p0": True,
                "lane": None,
                "tool": tool,
                "reason": "P0 plugin tool blocked: p0_policy missing; fail-closed",
                "exit": 3,
            }
        return {"allowed": True, "p0": False, "lane": None, "tool": tool,
                "reason": "no p0_policy; non-plugin tool allowed", "exit": 0}

    if not _parent_is_p0(cfg, parent_agent):
        return {"allowed": True, "p0": False, "lane": _parent_lane(cfg, parent_agent),
                "tool": tool, "reason": "non-P0 parent; P0 tool policy not applicable",
                "exit": 0}

    lane = _parent_lane(cfg, parent_agent) or "default"
    forbidden_tools = set(policy.get("forbidden_tools") or [])
    if is_forbidden_tool(tool, forbidden_tools):
        return {"allowed": False, "p0": True, "lane": lane, "tool": tool,
                "reason": f"forbidden P0 tool: {tool}", "exit": 2}
    if policy.get("full_invariant") is True or policy.get("runtime_guardrail") == "enforced_pre_dispatch":
        for issue in _policy_guard_issues(cfg):
            return {"allowed": False, "p0": True, "lane": lane, "tool": tool,
                    "reason": f"p0_policy invalid; fail-closed: {issue}", "exit": 3}
    mode = ((policy.get("tool_policy") or {}).get("mode"))
    if mode == "allowlist":
        allowed_tools = {norm_tool(t) for t in (policy.get("allowed_tools") or [])}
        if norm_tool(tool) not in allowed_tools:
            return {"allowed": False, "p0": True, "lane": lane, "tool": tool,
                    "reason": f"tool not in p0_policy.allowed_tools: {tool}", "exit": 2}
    return {"allowed": True, "p0": True, "lane": lane, "tool": tool,
            "reason": "P0 parent tool allowed", "exit": 0}


def p0_tool_block(
    parent_agent: Any,
    tool: str,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return a block payload when a P0 parent attempts a forbidden tool.

    ``cfg=None`` loads the live config; if it is unreadable, plugin tools are
    denied and other tools are allowed (the tool boundary is the plugin
    execution surface, not every possible shell escape).
    """
    if cfg is None:
        cfg = _load_live_config()
    result = check_tool_policy(cfg, parent_agent, tool)
    if result.get("allowed"):
        return None
    return {"reason": result.get("reason", "P0 tool blocked"), "lane": result.get("lane"),
            "exit": int(result.get("exit") or 3)}


def decide(
    cfg: Mapping[str, Any],
    lane: str | None,
    tool: str | None = None,
) -> dict[str, Any]:
    """Pure decision for an explicit lane/tool (used by tests and the CLI).

    Returns ``allowed`` (bool), ``exit`` (0 allow, 2 forbidden, 3 fail-closed),
    and a human-readable reason. It does not write audit logs.
    """
    policy = cfg.get("p0_policy") or {}
    allowed_lanes = _allowed_lanes(cfg)
    forbidden_lanes = _forbidden_lanes(cfg)
    forbidden_tools = set(policy.get("forbidden_tools") or [])
    if not allowed_lanes or not forbidden_lanes or not forbidden_tools:
        return {"allowed": False, "reason": "p0_policy incomplete; fail-closed", "exit": 3}
    for issue in _policy_guard_issues(cfg):
        return {"allowed": False, "reason": f"p0_policy invalid; fail-closed: {issue}", "exit": 3}
    if not lane:
        return {"allowed": False, "reason": "missing lane; fail-closed", "exit": 3}

    effective_lane = _worker_map(cfg).get(lane, lane)
    if effective_lane != lane:
        lane = effective_lane
    if lane in forbidden_lanes:
        return {"allowed": False, "reason": f"forbidden lane for P0: {lane}", "exit": 2}
    if lane not in allowed_lanes:
        return {"allowed": False, "reason": f"lane not in p0_policy.allowed_lanes: {lane}", "exit": 2}
    if tool and is_forbidden_tool(tool, forbidden_tools):
        return {"allowed": False, "reason": f"forbidden P0 tool: {tool}", "exit": 2}
    if (policy.get("tool_policy") or {}).get("mode") == "allowlist" and tool:
        allowed_tools = {norm_tool(t) for t in (policy.get("allowed_tools") or [])}
        if norm_tool(tool) not in allowed_tools:
            return {"allowed": False, "reason": f"tool not in p0_policy.allowed_tools: {tool}", "exit": 2}

    entries, resolve_error = resolve_entries(cfg, lane)
    if resolve_error:
        return {"allowed": False, "reason": f"route resolution failed: {resolve_error}", "exit": 3}
    forbidden_reason = route_forbidden(cfg, entries)
    if forbidden_reason:
        exit_code = 3 if forbidden_reason.startswith(
            ("incomplete route", "route resolution returned no entries", "unknown provider")
        ) else 2
        return {"allowed": False, "reason": forbidden_reason, "exit": exit_code}
    return {
        "allowed": True,
        "lane": lane,
        "tool": tool,
        "resolved_route": entries,
        "reason": "explicit allowed P0 lane with safe route",
        "exit": 0,
    }


def check_route(
    cfg: Mapping[str, Any],
    route: Mapping[str, Any],
    parent_agent: Any = None,
    tool: str | None = None,
    *,
    enforce: bool | None = None,
    log_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Check one resolved delegation route for P0 compliance.

    ``enforce=None`` follows ``p0_policy.runtime_guardrail``; ``enforced_pre_dispatch``
    enables the gate, any other value keeps it inert and logs that fact. The
    function returns the same shape as :func:`decide`, plus ``p0`` and the
    effective lane. It never resolves credentials or calls a provider.
    """
    policy = cfg.get("p0_policy") or {}
    if enforce is None:
        enforce = policy.get("runtime_guardrail") == "enforced_pre_dispatch"

    if enforce:
        # Fail closed before any scope inference: with the gate enabled, an
        # absent/incomplete policy cannot be allowed to fall through.
        if (not policy.get("allowed_lanes") or not policy.get("forbidden_lanes")
                or not policy.get("forbidden_tools")):
            return {"allowed": False, "p0": True, "lane": _effective_lane(cfg, route),
                    "reason": "p0_policy incomplete/invalid; fail-closed with guard enabled",
                    "exit": 3}
        issues = _policy_guard_issues(cfg)
        if issues:
            return {"allowed": False, "p0": True, "lane": _effective_lane(cfg, route),
                    "reason": "p0_policy invalid; fail-closed: " + "; ".join(issues),
                    "exit": 3}

    lane = _effective_lane(cfg, route)
    p0, effective = _p0_verdict(cfg, route, parent_agent)
    if not p0:
        result = {
            "allowed": True,
            "p0": False,
            "lane": lane,
            "reason": "non-P0 route; P0 guard not applicable",
            "exit": 0,
        }
    elif not enforce:
        result = {
            "allowed": True,
            "p0": True,
            "lane": effective,
            "reason": f"P0 lane {effective!r}; guard inert (runtime_guardrail != enforced_pre_dispatch)",
            "exit": 0,
        }
    else:
        if policy.get("require_explicit_lane") and not _route_is_explicit(route, cfg):
            result = {
                "allowed": False,
                "p0": True,
                "lane": effective,
                "reason": "P0 requires an explicit lane; bare default/alias is refused",
                "exit": 2,
            }
        else:
            result = decide(cfg, effective, tool)
            result["p0"] = True
            result["lane"] = effective

    if log_path:
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "lane": effective,
            "tool": tool,
            "p0": result.get("p0"),
            "route": dict(route),
            "resolved_route": result.get("resolved_route"),
            **{k: v for k, v in result.items() if k not in {"p0", "lane", "tool"}},
        }
        try:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            with Path(log_path).open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
        except Exception as exc:  # audit failure must not silently allow a P0 route
            logger.error("P0 guard audit log write failed: %s", exc)
            if result.get("p0") and result.get("allowed"):
                return {**result, "allowed": False,
                        "reason": f"audit log write failed: {exc}", "exit": 3}
    return result


def append_decision(log_path: str | os.PathLike[str], result: dict[str, Any],
                    lane: str | None, tool: str | None) -> None:
    record = {
        "ts": datetime.now(UTC).isoformat(),
        "lane": lane,
        "tool": tool,
        **result,
    }
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(log_path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")


DEFAULT_CONFIG = Path.home() / ".hermes/cache/scratch/KAN-390/config.yaml.full_staged"


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--lane")
    ap.add_argument("--tool")
    ap.add_argument("--log")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        # The standalone artifact owns the CLI self-test; this module is wired
        # through check_route() and covered by tests/tools/test_p0_dispatch_guard.py.
        print(json.dumps({"allowed": False, "reason": "use cache/scratch/KAN-390/p0_dispatch_guard.py --self-test", "exit": 3}))
        return 3

    if not args.lane:
        print(json.dumps({"allowed": False, "reason": "missing --lane; fail-closed", "exit": 3}))
        return 3
    try:
        cfg = yaml.safe_load(Path(args.config).read_text()) or {}
    except Exception as exc:
        print(json.dumps({"allowed": False, "reason": f"unreadable config: {exc}", "exit": 3}))
        return 3
    result = decide(cfg, args.lane, args.tool)
    if args.log:
        try:
            append_decision(args.log, result, args.lane, args.tool)
        except Exception as exc:
            print(json.dumps({"allowed": False, "reason": f"audit log write failed: {exc}", "exit": 3}))
            return 3
    print(json.dumps(result, ensure_ascii=False))
    return result["exit"]


if __name__ == "__main__":
    raise SystemExit(main())