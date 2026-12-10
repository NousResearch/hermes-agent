"""Tool-result budget defaults, config loading, and threshold resolution."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agent.model_metadata import CHARS_PER_TOKEN
from hermes_cli.config import load_config_readonly
from tools.registry import registry

logger = logging.getLogger(__name__)

# Never overridden; read_file=inf prevents infinite persist->read->persist loops.
PINNED_THRESHOLDS: dict[str, float] = {"read_file": float("inf")}

# Single source of truth for the defaults.
DEFAULT_RESULT_SIZE_CHARS: int = 100_000
DEFAULT_TURN_BUDGET_CHARS: int = 200_000
DEFAULT_PREVIEW_SIZE_CHARS: int = 1_500

# Tighter per-result default for ``mcp_`` tools: MCP servers routinely return
# un-paginated 20-50K payloads that sail under the generic 100K threshold; spillover
# keeps the full payload on disk. Config: ``tool_budget.mcp_result_size_chars``.
DEFAULT_MCP_RESULT_SIZE_CHARS: int = 50_000
# Same prefix the untrusted-content wrapper keys on (agent/tool_dispatch_helpers.py).
MCP_TOOL_PREFIX: str = "mcp_"


@dataclass(frozen=True)
class BudgetConfig:
    """Immutable per-result, per-turn, preview, and per-tool budget values."""

    default_result_size: int = DEFAULT_RESULT_SIZE_CHARS
    turn_budget: int = DEFAULT_TURN_BUDGET_CHARS
    preview_size: int = DEFAULT_PREVIEW_SIZE_CHARS
    mcp_result_size: int = DEFAULT_MCP_RESULT_SIZE_CHARS
    tool_overrides: dict[str, int] = field(default_factory=dict)

    def resolve_threshold(self, tool_name: str) -> int | float:
        """Resolve pinned -> override -> MCP prefix -> registry -> default."""
        if tool_name in PINNED_THRESHOLDS:
            return PINNED_THRESHOLDS[tool_name]
        if tool_name in self.tool_overrides:
            return self.tool_overrides[tool_name]
        if tool_name.startswith(MCP_TOOL_PREFIX):
            return min(self.mcp_result_size, self.default_result_size)
        registry_value = registry.get_max_result_size(
            tool_name, default=self.default_result_size
        )
        if registry_value == float("inf"):
            return registry_value
        return min(registry_value, self.default_result_size)


# Default config -- matches the historical hardcoded behavior exactly.
DEFAULT_BUDGET = BudgetConfig()


def _positive_int(value: Any, default: int) -> int:
    """Return a positive integer value, or *default* on any invalid input."""
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return parsed if parsed > 0 else default


def _tool_overrides(value: Any) -> dict[str, int]:
    """Return valid positive per-tool thresholds; malformed entries are ignored."""
    if not isinstance(value, dict):
        return {}
    overrides: dict[str, int] = {}
    for tool_name, raw_threshold in value.items():
        if not isinstance(tool_name, str) or not tool_name:
            continue
        threshold = _positive_int(raw_threshold, 0)
        if threshold > 0:
            overrides[tool_name] = threshold
    return overrides


def configured_budget() -> BudgetConfig:
    """Build defaults plus the ``config.yaml`` ``tool_budget`` block.

    Supported keys are ``result_size_chars``, ``mcp_result_size_chars`` and
    ``tool_overrides``. Any config read error or malformed/missing block falls
    back to the exact historical ``DEFAULT_BUDGET`` object.
    """
    try:
        data = load_config_readonly()
        block = data.get("tool_budget") if isinstance(data, dict) else None
    except Exception:
        logger.debug("tool_budget config unreadable; using defaults", exc_info=True)
        return DEFAULT_BUDGET
    if not isinstance(block, dict):
        return DEFAULT_BUDGET

    result_size = _positive_int(
        block.get("result_size_chars"), DEFAULT_RESULT_SIZE_CHARS
    )
    mcp_result_size = _positive_int(
        block.get("mcp_result_size_chars"), DEFAULT_MCP_RESULT_SIZE_CHARS
    )
    tool_overrides = _tool_overrides(block.get("tool_overrides"))
    if (
        result_size == DEFAULT_RESULT_SIZE_CHARS
        and mcp_result_size == DEFAULT_MCP_RESULT_SIZE_CHARS
        and not tool_overrides
    ):
        return DEFAULT_BUDGET
    return BudgetConfig(
        default_result_size=result_size,
        mcp_result_size=mcp_result_size,
        tool_overrides=tool_overrides,
    )


# Same rough chars-per-token the estimator uses; a smaller divisor would UNDER-protect small models.
_CHARS_PER_TOKEN: int = CHARS_PER_TOKEN
# Window fraction ONE result / the WHOLE turn's tool output may occupy — well
# under 1.0 since system prompt, schemas, history and the reply all compete.
_PER_RESULT_WINDOW_FRACTION: float = 0.15
_PER_TURN_WINDOW_FRACTION: float = 0.30
# Floors so a tiny model still gets a usable result, never a 0-char budget.
_MIN_RESULT_SIZE_CHARS: int = 8_000
_MIN_TURN_BUDGET_CHARS: int = 16_000


def budget_for_context_window(context_length: int | None) -> BudgetConfig:
    """Return configured budgets capped for the active model context window."""
    configured = configured_budget()
    if not context_length or context_length <= 0:
        return configured
    window_chars = context_length * _CHARS_PER_TOKEN
    return BudgetConfig(
        default_result_size=min(
            configured.default_result_size,
            max(
                _MIN_RESULT_SIZE_CHARS,
                int(window_chars * _PER_RESULT_WINDOW_FRACTION),
            ),
        ),
        turn_budget=max(
            _MIN_TURN_BUDGET_CHARS,
            min(
                int(window_chars * _PER_TURN_WINDOW_FRACTION),
                configured.turn_budget,
            ),
        ),
        preview_size=configured.preview_size,
        mcp_result_size=configured.mcp_result_size,
        tool_overrides=configured.tool_overrides,
    )
