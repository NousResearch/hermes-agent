"""Typed domain models for the MCP engine: boundary specs, policies, timeouts, and outcomes."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Literal, Mapping

from tools.mcp.state import _resolve_tool_timeout, mcp_server_enabled


class ToolFilterMode(str, Enum):
    UNRESTRICTED = "unrestricted"
    DENY_ALL = "deny_all"
    ALLOW = "allow"
    DENY = "deny"


class ServerLifecyclePhase(str, Enum):
    LAZY_CACHED = "lazy_cached"
    CONNECTING = "connecting"
    READY = "ready"
    AUTH_REQUIRED = "auth_required"
    RECONNECTING = "reconnecting"
    PARKED = "parked"
    STOPPED = "stopped"
    FAILED = "failed"


class CallOutcomeKind(str, Enum):
    NOT_SENT = "not_sent"
    COMPLETED = "completed"
    OUTCOME_UNCERTAIN = "outcome_uncertain"
    AUTH_REQUIRED = "auth_required"


@dataclass(frozen=True, kw_only=True, slots=True)
class CallOutcome:
    kind: CallOutcomeKind
    payload: str = ""
    reason: str = ""

    @property
    def reached_server(self) -> bool:
        return self.kind in (CallOutcomeKind.COMPLETED, CallOutcomeKind.OUTCOME_UNCERTAIN)


@dataclass(frozen=True, kw_only=True, slots=True)
class ToolFilterPolicy:
    mode: ToolFilterMode = ToolFilterMode.UNRESTRICTED
    patterns: tuple[str, ...] = ()

    @classmethod
    def from_raw(cls, raw: Any) -> ToolFilterPolicy:
        if not isinstance(raw, Mapping):
            return cls()
        include = raw.get("include")
        if isinstance(include, list):
            pats = tuple(str(p) for p in include)
            if not pats:
                return cls(mode=ToolFilterMode.DENY_ALL)
            return cls(mode=ToolFilterMode.ALLOW, patterns=pats)
        exclude = raw.get("exclude")
        if isinstance(exclude, list) and exclude:
            return cls(mode=ToolFilterMode.DENY, patterns=tuple(str(p) for p in exclude))
        return cls()

    def allows(self, tool_name: str, matcher: Callable[[str, set[str]], bool]) -> bool:
        if self.mode is ToolFilterMode.UNRESTRICTED:
            return True
        if self.mode is ToolFilterMode.DENY_ALL:
            return False
        pattern_set = set(self.patterns)
        if self.mode is ToolFilterMode.ALLOW:
            return matcher(tool_name, pattern_set)
        return not matcher(tool_name, pattern_set)


@dataclass(frozen=True, kw_only=True, slots=True)
class TimeoutPolicy:
    startup_grace_s: float = 2.0
    connect_s: float = 60.0
    catalog_s: float = 30.0
    call_s: float = 300.0
    oauth_wait_s: float = 300.0
    legacy_http_keepalive_s: float = 180.0

    @property
    def http_read_s(self) -> float:
        return max(300.0, self.call_s)


def _canonical_digest(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


_VIEW_POLICY_KEYS = frozenset({
    "enabled",
    "tools",
    "timeout",
    "trust",
    "required",
    "tool_costs",
    "default_tool_cost",
    "spend_limit",
    "cost_currency",
    "supports_parallel_tool_calls",
})


@dataclass(frozen=True, kw_only=True, slots=True)
class TransportIdentity:
    """Changing any field here requires reconnecting the server on reconcile."""

    transport: Literal["stdio", "http", "unknown"]
    command: str | None = None
    args: tuple[str, ...] = ()
    url: str | None = None
    cwd: str | None = None
    auth_mode: Literal["none", "bearer", "oauth"] = "none"
    protocol: str = "auto"
    extra_digest: str = ""


@dataclass(frozen=True, kw_only=True, slots=True)
class ViewPolicy:
    """Changing any field here hot-swaps in place without reconnecting."""

    enabled: bool = True
    tool_policy: ToolFilterPolicy = ToolFilterPolicy()
    timeout_s: float = 300.0
    trust: Literal["full", "untrusted"] = "full"
    required: bool = False
    parallel_calls: bool = False
    costs_digest: str = ""


@dataclass(frozen=True, kw_only=True, slots=True)
class ServerSpec:
    name: str
    transport_identity: TransportIdentity
    view_policy: ViewPolicy

    @classmethod
    def from_config(cls, name: str, cfg: Mapping[str, Any]) -> ServerSpec:
        is_http = bool(cfg.get("url"))
        is_stdio = bool(cfg.get("command"))
        transport: Literal["stdio", "http", "unknown"] = "http" if is_http else ("stdio" if is_stdio else "unknown")

        raw_auth = str(cfg.get("auth") or "").lower().strip()
        headers = cfg.get("headers") if isinstance(cfg.get("headers"), Mapping) else {}
        auth_mode: Literal["none", "bearer", "oauth"] = (
            "oauth" if raw_auth == "oauth" else ("bearer" if headers else "none")
        )
        raw_args = cfg.get("args")
        args_tuple = tuple(str(a) for a in raw_args) if isinstance(raw_args, (list, tuple)) else ()
        non_view = {k: v for k, v in cfg.items() if k not in _VIEW_POLICY_KEYS}

        identity = TransportIdentity(
            transport=transport,
            command=str(cfg["command"]) if is_stdio else None,
            args=args_tuple,
            url=str(cfg["url"]) if is_http else None,
            cwd=str(cfg["cwd"]) if cfg.get("cwd") else None,
            auth_mode=auth_mode,
            protocol=str(cfg.get("protocol") or "auto").lower().strip(),
            extra_digest=_canonical_digest(non_view),
        )

        raw_trust = str(cfg.get("trust") or "full").lower().strip()
        trust: Literal["full", "untrusted"] = "untrusted" if raw_trust != "full" else "full"
        cost_fields = {
            k: cfg[k]
            for k in ("tool_costs", "default_tool_cost", "spend_limit", "cost_currency")
            if k in cfg
        }
        policy = ViewPolicy(
            enabled=mcp_server_enabled(dict(cfg)),
            tool_policy=ToolFilterPolicy.from_raw(cfg.get("tools")),
            timeout_s=_resolve_tool_timeout(dict(cfg)),
            trust=trust,
            required=bool(cfg.get("required", False)),
            parallel_calls=bool(cfg.get("supports_parallel_tool_calls", False)),
            costs_digest=_canonical_digest(cost_fields) if cost_fields else "",
        )
        return cls(name=name, transport_identity=identity, view_policy=policy)
