"""Conservative per-turn intent routing for prompt and tool economy.

The route is deliberately request-local.  ``AIAgent.tools`` and the canonical
session prompt are immutable session facts because changing either mid-session
breaks provider prefix-cache reuse.  This module only decides what the current
request is allowed to send.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable


TIER_FAST = 0
TIER_LOOKUP = 1
TIER_DEEP = 2

FAST_MAX_OUTPUT_TOKENS = 400
LOOKUP_MAX_OUTPUT_TOKENS = 800
LOOKUP_MAX_TOOL_ROUNDS = 1

_ACTION_RE = re.compile(
    r"\b(?:apply|build|commit|create\s+(?:a\s+)?file|delete|deploy|debug|edit|execute|"
    r"install|implement|investigate|lint|patch|push|refactor|review|run|save|schedule|test|validate|"
    r"write\s+(?:to|into)\s+"
    r"(?:the\s+)?(?:file|repo|repository)|cron|multi[- ]file|terminal|browser|web\s+search|"
    r"search\s+the\s+web|call\s+(?:the\s+)?api|look\s+(?:at|into|up)|inspect|"
    r"analy[sz]e|audit|scan|check\s+(?:this|that)|review\s+(?:this|that)|"
    r"read\s+(?:this|that)|open\s+(?:this|that))\b|(?:/moa\b|/model\b)",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_FILE_RE = re.compile(
    r"(?:\b[A-Za-z0-9_.-]+\.(?:py|js|jsx|ts|tsx|json|md|txt|yaml|yml|toml|csv|sql|sh|ps1|ini|cfg)\b|"
    r"(?:[A-Za-z]:[\\/]|(?:\.{0,2}[\\/]))[^\s,;:]+|"
    r"\b(?:file|path|directory|folder)\s+['\"`]?[A-Za-z0-9_.-]+(?:[\\/][A-Za-z0-9_.-]+)*)",
    re.IGNORECASE,
)
_FILE_LOOKUP_RE = re.compile(
    r"\b(?:file|path|directory|folder|contents?|read|show|open|find|locate|search|grep|look\s+in)\b",
    re.IGNORECASE,
)
_FILE_OPERATION_RE = re.compile(
    r"\b(?:read|show|open|find|locate|search|grep|look\s+in)\b",
    re.IGNORECASE,
)
_BARE_FILE_LOOKUP_RE = re.compile(
    r"\b(?:read|show|open|find|locate)\s+['\"`]?[A-Za-z0-9_.-]+\b",
    re.IGNORECASE,
)
_RUNTIME_LOOKUP_RE = re.compile(
    r"\b(?:port|process(?:es)?|service|daemon|socket|disk|memory|cpu|os|operating\s+system|"
    r"environment|localhost|local\s+machine|running|listening|installed|version|time|date|timezone)\b",
    re.IGNORECASE,
)
_CURRENT_STATE_RE = re.compile(
    r"\b(?:current|latest|today|now|right\s+now|news|weather|stock|price|exchange\s+rate|"
    r"live|online|available)\b",
    re.IGNORECASE,
)
_LOCAL_SCOPE_RE = re.compile(
    r"\b(?:this\s+machine|the\s+machine|locally|installed|on\s+this\s+computer|"
    r"local(?:host|\s+machine)?|my\s+machine|running|listening|service|daemon|"
    r"process(?:es)?|port|socket|disk|memory|cpu|os|operating\s+system|environment|"
    r"timezone|current\s+(?:time|date)|what\s+time\s+is\s+it|what\s+date\s+is\s+it)\b",
    re.IGNORECASE,
)
_REMOTE_WORKFLOW_RE = re.compile(
    r"\b(?:on|from|in|inside|through|via)\s+(?:the\s+)?"
    r"(?:mac(?:book)?|windows|pc|desktop|remote\s+(?:host|machine))\b"
    r"|\b(?:use|with|through)\s+(?:your\s+)?(?:vision|computer|remote|desktop|browser)\s+tools?\b"
    r"|\b(?:photos?|pictures?|images?|screen\s*shots?)\b.*\b(?:folder|file|identify|recognize|inspect|name|title)\b",
    re.IGNORECASE,
)
_SIMPLE_MATH_RE = re.compile(r"^[\s\d()+\-*/%.=^,$]+$")
_SIMPLE_CUE_RE = re.compile(
    r"\b(?:hello|hi|hey|thanks?|thank\s+you|good\s+(?:morning|afternoon|evening)|"
    r"how\s+are\s+you|who\s+are\s+you)[.!?]*",
    re.IGNORECASE,
)
_BRIDGE_MARKER_RE = re.compile(
    r"^(?:\[\s*(?:ack|acknowledged|status|no\s+reply\s+needed)\s*\]|"
    r"(?:ack|acknowledged|status|status\s+update|no\s+reply\s+needed))$",
    re.IGNORECASE,
)
_ACTION_FOLLOWUP_RE = re.compile(
    r"^(?:(?:yes|y|yeah|yep|ok|okay)(?:\s+(?:go|go\s+ahead|do\s+it|do\s+this|now))?|"
    r"go(?:\s+ahead)?|do\s+(?:it|this)|run(?:\s+(?:it|this))?|continue|proceed|"
    r"retry|try\s+again|start(?:\s+it)?|execute|apply\s+it|fix\s+it|"
    r"check\s+it|look\s+into\s+it|now)[.!?]?$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class IntentRoute:
    """The request-local contract selected for one inbound turn."""

    tier: int
    label: str
    allowed_tool_names: frozenset[str] | None = None
    max_tool_rounds: int | None = None
    max_output_tokens: int | None = None
    skip_heavy_context: bool = False
    bridge_short_circuit: bool = False

    @property
    def is_fast(self) -> bool:
        return self.tier == TIER_FAST

    @property
    def is_lookup(self) -> bool:
        return self.tier == TIER_LOOKUP

    def allows_tool_call(self, tool_name: str, completed_tool_rounds: int = 0) -> bool:
        """Return whether a model-emitted call is legal for this route."""
        if self.tier == TIER_DEEP:
            return True
        if self.tier == TIER_FAST:
            return False
        if self.max_tool_rounds is not None and completed_tool_rounds >= self.max_tool_rounds:
            return False
        return tool_name in (self.allowed_tool_names or frozenset())


def _text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        try:
            from agent.message_content import flatten_message_text

            return flatten_message_text(value).strip()
        except Exception:
            return " ".join(str(part) for part in value).strip()
    return str(value or "").strip()


def is_bridge_noop(
    message: Any, *, turn_author: dict[str, Any] | None = None,
    display_kind: str | None = None,
) -> bool:
    """Recognize only machine-authored ACK/status markers that need no model turn.

    Human messages are never suppressed by this predicate.  ``display_kind`` is
    intentionally limited to the gateway's internal notification kinds so a
    client cannot turn a normal user message into a no-op by naming a kind.
    """
    marker = _text(message)
    if not marker or not _BRIDGE_MARKER_RE.fullmatch(marker):
        return False
    author_is_bot = isinstance(turn_author, dict) and turn_author.get("is_bot") is True
    internal_kind = display_kind in {
        "internal_notification", "process_complete", "async_delegation_complete",
    }
    return author_is_bot or internal_kind


def _deep_route(label: str = "deep") -> IntentRoute:
    return IntentRoute(TIER_DEEP, label)


def classify_intent(
    message: Any, *, turn_author: dict[str, Any] | None = None,
    display_kind: str | None = None, force_deep: bool = False,
) -> IntentRoute:
    """Classify conservatively; uncertainty always goes to the full route."""
    if is_bridge_noop(message, turn_author=turn_author, display_kind=display_kind):
        return IntentRoute(
            TIER_FAST, "bridge-noop", max_output_tokens=FAST_MAX_OUTPUT_TOKENS,
            skip_heavy_context=True, bridge_short_circuit=True,
        )
    return _deep_route("explicit-deep" if force_deep else "profile-default")


def _tool_name(tool: Any) -> str:
    if not isinstance(tool, dict):
        return ""
    function = tool.get("function")
    if isinstance(function, dict):
        return str(function.get("name") or "")
    return str(tool.get("name") or "")


def tools_for_route(
    tools: Iterable[dict[str, Any]] | None, route: IntentRoute | None,
    completed_tool_rounds: int = 0,
) -> list[dict[str, Any]]:
    """Return a request-local tool list without mutating the session registry."""
    source = list(tools or [])
    if route is None or route.tier == TIER_DEEP:
        return source
    if route.tier == TIER_FAST or (
        route.max_tool_rounds is not None and completed_tool_rounds >= route.max_tool_rounds
    ):
        return []
    allowed = route.allowed_tool_names or frozenset()
    return [tool for tool in source if _tool_name(tool) in allowed]


def clamp_output_tokens(api_kwargs: dict[str, Any], route: IntentRoute | None) -> None:
    """Clamp provider-specific output keys in place for Tier 0/1 requests."""
    cap = route.max_output_tokens if route is not None else None
    if not isinstance(cap, int) or cap <= 0 or route.tier == TIER_DEEP:
        return

    token_keys = (
        "max_tokens", "max_completion_tokens", "max_output_tokens", "maxTokens",
    )

    def _clamp(container: dict[str, Any]) -> None:
        for key in token_keys:
            value = container.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > cap:
                container[key] = cap

    _clamp(api_kwargs)
    for key in ("extra_body", "inferenceConfig", "inference_config"):
        nested = api_kwargs.get(key)
        if isinstance(nested, dict):
            _clamp(nested)


def bridge_short_circuit_result(conversation_history: Any) -> dict[str, Any]:
    """Return the normal result shape for a machine bridge no-op."""
    return {
        "final_response": "[SILENT]",
        "messages": list(conversation_history) if isinstance(conversation_history, list) else [],
        "api_calls": 0,
        "tools": [],
        "completed": True,
        "failed": False,
        "interrupted": False,
        "turn_exit_reason": "bridge_short_circuit",
    }
