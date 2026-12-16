"""Mandatory references for a delegated child that must survive compaction.

The manifest is explicit and child-only: a caller lists skill names under the ``x-hermes-required-skills`` keyword
of the task's existing ``output_schema`` (JSON Schema ignores ``x-`` keywords, so the tool schema and prompts do
not grow; the key is stripped before the contract is shown or validated). Nothing is inferred from summary, user
or tool text, and skills outside the manifest are never reloaded.

Each child owns one :class:`RequiredContext` on its compressor (instance state, never class state). It resolves the
manifest once with the same ``skill_view`` resolver the model uses, restores each strictly redacted body into every handoff
that lost it, and records a failure when a skill is missing or the bodies exceed the restore budget. The pre-API
gate (``agent/turn_preflight_gate.py``) ends the turn before the next inference on that failure, and
``child_run._validate_child_output_schema`` propagates it past the output-schema retry.
"""

from __future__ import annotations

import json
import weakref
from typing import Any, Optional

MANIFEST_KEY = "x-hermes-required-skills"
EXIT_REASON = "required_context_unavailable"
RESTORED_HEADING = "## Required References (restored)"
# Share of the child's compaction threshold the restored bodies may take; more would compact on every call.
BUDGET_FRACTION = 0.25


def split_manifest(schema: Any) -> tuple[Any, Optional[list[str]], Optional[str]]:
    """``(schema without the manifest key, names or None, error or None)``."""
    if not isinstance(schema, dict) or MANIFEST_KEY not in schema:
        return schema, None, None
    raw = schema[MANIFEST_KEY]
    if not isinstance(raw, list) or not raw or not all(isinstance(n, str) and n.strip() for n in raw):
        return None, None, f"output_schema.{MANIFEST_KEY} must be a non-empty list of skill names."
    stripped = {k: v for k, v in schema.items() if k != MANIFEST_KEY}
    return stripped or None, list(dict.fromkeys(n.strip() for n in raw)), None


def _load_skill(name: str) -> Optional[str]:
    from tools.skills_tool import skill_view
    try:
        data = json.loads(skill_view(name, reference_only=True))
    except (OSError, ValueError, TypeError, RuntimeError):
        return None
    content = data.get("content") if data.get("success") else None
    return content if isinstance(content, str) and content.strip() else None


def _retained_texts(messages: list[dict[str, Any]]) -> list[str]:
    from agent.redact import redact_derived_text
    from session_rules.turns import _content_text_for_contains
    texts = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        text = _content_text_for_contains(msg.get("content"))
        texts.append(text)
        if msg.get("role") == "tool" and text.lstrip().startswith("{"):
            try:
                data = json.loads(text)
            except (ValueError, RecursionError):
                continue
            if isinstance(data, dict) and data.get("success") is True and isinstance(data.get("content"), str):
                texts.append(redact_derived_text(data["content"]))
    return texts


class RequiredContext:
    """One child's mandatory references: resolved once, restored within budget, failure recorded."""

    def __init__(self, names: list[str], *, child: Any = None) -> None:
        self._child = weakref.ref(child) if child is not None else None
        self.names = tuple(names)
        self.resolve_count = 0
        self.failure: Optional[str] = None
        self._bodies: Optional[dict[str, str]] = None
        self._missing: list[str] = []

    def _resolve(self) -> dict[str, str]:
        if self._bodies is None:
            self.resolve_count += 1
            loaded = {n: _load_skill(n) for n in self.names}
            from agent.redact import redact_derived_text
            self._bodies = {n: redact_derived_text(b) for n, b in loaded.items() if b is not None}
            self._missing = [n for n, b in loaded.items() if b is None]
        return self._bodies

    def check(self, threshold_tokens: int) -> Optional[str]:
        """The stop message when a required skill is missing or over budget, else None. Sticky once set."""
        if self._child is not None and "skill_view" not in (getattr(self._child(), "valid_tool_names", None) or ()):
            self.failure = "Required skills cannot be read: skill_view is unavailable to this child."
        if self.failure:
            return self.failure
        from agent.model_metadata import estimate_tokens_rough
        bodies = self._resolve()
        budget = int(max(threshold_tokens, 0) * BUDGET_FRACTION)
        need = sum(estimate_tokens_rough(b) for b in bodies.values())
        if self._missing:
            self.failure = (f"Required skill(s) {', '.join(self._missing)} could not be loaded; the delegated task "
                            "cannot continue without them.")
        elif need > budget:
            self.failure = (f"Required skills {', '.join(self.names)} need ~{need} tokens, over this child's restore "
                            f"budget of {budget} tokens; the delegated task cannot continue within its context.")
        return self.failure

    def with_restored(self, summary: str, kept: list[dict[str, Any]], threshold_tokens: int) -> str:
        """*summary* plus each required body no kept message carries verbatim (none when the check failed)."""
        if self.check(threshold_tokens):
            return summary
        texts = [summary, *_retained_texts(kept)]
        lost = [(n, b) for n, b in self._resolve().items() if not any(b in t for t in texts)]
        if not lost:
            return summary
        parts = [f"### skill: {n}\n{b}" for n, b in lost]
        return f"{summary}\n\n{RESTORED_HEADING}\n" + "\n\n".join(parts)


def split_restored(content: str, end_marker: str, size: int | None) -> tuple[str, str]:
    """Use the compressor's length, not a heading that could also occur inside a skill or summary."""
    end = len(content.rstrip()) - len(end_marker) - 2
    if not isinstance(size, int) or not 0 < size <= end:
        return content, ""
    start = end - size
    if not content.startswith(f"\n\n{RESTORED_HEADING}\n", start):
        return content, ""
    return content[:start], content[start:end]


def salvage_keeps_references(agent: Any, candidate: list[dict[str, Any]]) -> bool:
    """Reject a salvage that cut a required body out of a retained tool row or the summary itself."""
    rc = getattr(getattr(agent, "context_compressor", None), "required_context", None)
    if not isinstance(rc, RequiredContext) or not rc._bodies:
        return True
    texts = _retained_texts(candidate)
    return all(any(body in text for text in texts) for body in rc._bodies.values())


def stop_message(agent: Any) -> Optional[str]:
    """Pre-inference verdict for *agent*: None unless it is a child holding a failed manifest."""
    cc = getattr(agent, "context_compressor", None)
    rc = getattr(cc, "required_context", None)
    if not isinstance(rc, RequiredContext):
        return None
    return rc.check(int(getattr(cc, "threshold_tokens", 0) or 0))


def propagate_failure(result: dict[str, Any], retry: Optional[dict[str, Any]] = None) -> bool:
    """Mark *result* failed when it (or the schema-retry *retry*) stopped on the manifest; True when it did."""
    src = retry if isinstance(retry, dict) and retry.get("turn_exit_reason") == EXIT_REASON else result
    if src.get("turn_exit_reason") != EXIT_REASON:
        return False
    text = src.get("final_response") or "Required context unavailable."
    result.update(failed=True, completed=False, error=text, final_response=text,
                  turn_exit_reason=EXIT_REASON, failure_reason=EXIT_REASON)
    return True
