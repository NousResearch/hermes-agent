"""Turn gate: a configured skill must be loaded before a matching turn answers.

``skills.required_load`` in config.yaml lists rules that code-gate a prompt-text
discipline ("load the X skill before answering Y questions"): each rule is
``{match: <regex>, skill: <name>, action: "block"|"flag"}`` (action defaults to
``flag``). A rule fires when the typed user message matches ``match``
(case-insensitive) and the skill is NOT loaded this session — loaded means a
``skill_view`` tool call for it appears in the session messages, or it is in the
session's ``skills.auto_load`` list. ``block`` vetoes the turn exactly like a
``pre_llm_call`` hook veto (the typed prompt is withheld, no inference runs);
``flag`` injects a one-line reminder into the turn's user-message context, which
rides the sanctioned injection channel and never touches the system prompt.

The gate fails OPEN: a malformed rule, an unreadable config or any exception
never breaks a turn — it logs and contributes nothing.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

_ACTIONS = frozenset({"block", "flag"})


@dataclass(frozen=True)
class SkillLoadGateVerdict:
    """``action``: ``"block"`` (veto the turn) or ``"flag"`` (inject the reminder
    as turn context). ``message`` is the directive text for both."""

    action: str
    skill: str
    message: str


def _rule_match(rule: Any, index: int) -> Optional[re.Pattern]:
    """Compiled ``match`` regex of a rule, or None when the rule is malformed
    (warn-and-skip, mirroring the shell-hook config parser)."""
    if not isinstance(rule, dict):
        logger.warning("skills.required_load[%d] must be a mapping; skipping", index)
        return None
    pattern = rule.get("match")
    if not isinstance(pattern, str) or not pattern.strip():
        logger.warning("skills.required_load[%d] is missing a non-empty 'match' regex; skipping", index)
        return None
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        logger.warning("skills.required_load[%d] matcher %r is invalid (%s); skipping", index, pattern, exc)
        return None


def _rule_skill(rule: Any, index: int) -> Optional[str]:
    if not isinstance(rule, dict):
        return None
    skill = rule.get("skill")
    if not isinstance(skill, str) or not skill.strip():
        logger.warning("skills.required_load[%d] is missing a non-empty 'skill' name; skipping", index)
        return None
    return skill.strip()


def _rule_action(rule: Any, index: int) -> str:
    if not isinstance(rule, dict):
        return "flag"
    action = rule.get("action", "flag")
    if not isinstance(action, str) or action.strip().lower() not in _ACTIONS:
        logger.warning("skills.required_load[%d] action %r is not one of %s; using 'flag'",
                       index, action, sorted(_ACTIONS))
        return "flag"
    return action.strip().lower()


def loaded_skill_names(messages: list[Any], auto_load: Any = None) -> set[str]:
    """Skills loaded this session: every ``skill_view`` tool-call name in
    ``messages`` plus the session's ``skills.auto_load`` names (auto-loaded into
    every new session, so they count as loaded from turn one)."""
    from agent.context_compressor_tail import skill_view_names_by_call_id

    names = set(skill_view_names_by_call_id([m for m in messages if isinstance(m, dict)]).values())
    if isinstance(auto_load, (list, tuple, set)):
        names.update(str(name) for name in auto_load if isinstance(name, str) and name.strip())
    return names


def evaluate_skill_load_gate(
    user_message: Any, messages: list[Any], rules: Any, auto_load: Any = None,
) -> Optional[SkillLoadGateVerdict]:
    """Pure gate decision: the first rule whose ``match`` regex hits the typed
    message while its ``skill`` is not loaded. ``None`` when no rule fires."""
    if not isinstance(rules, (list, tuple)) or not rules:
        return None
    text = user_message if isinstance(user_message, str) else str(user_message or "")
    if not text:
        return None
    loaded = loaded_skill_names(messages, auto_load)
    for index, rule in enumerate(rules):
        matcher = _rule_match(rule, index)
        if matcher is None:
            continue
        skill = _rule_skill(rule, index)
        if skill is None:
            continue
        if not matcher.search(text) or skill in loaded:
            continue
        action = _rule_action(rule, index)
        return SkillLoadGateVerdict(
            action=action, skill=skill,
            message=(f"Skill-load gate: load the '{skill}' skill (skill_view) before "
                     f"answering this {skill} question — it is not loaded in this session."),
        )
    return None


def run_skill_load_gate(agent: Any, *, original_user_message: Any,
                        messages: list[Any]) -> Optional[SkillLoadGateVerdict]:
    """Config-driven wrapper around :func:`evaluate_skill_load_gate` for the turn
    prologue. Fails OPEN: any config or evaluation error contributes nothing."""
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        skills_cfg = cfg.get("skills") if isinstance(cfg, dict) else None
        rules = skills_cfg.get("required_load") if isinstance(skills_cfg, dict) else None
        auto_load = skills_cfg.get("auto_load") if isinstance(skills_cfg, dict) else None
        return evaluate_skill_load_gate(original_user_message, messages, rules, auto_load)
    except Exception as exc:
        logger.warning("skill-load gate failed open: %s", exc, exc_info=True)
        return None