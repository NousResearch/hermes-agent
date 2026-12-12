"""Both skill-bearing review prompts state skill_manage's bare-name rule.

skill_manage's create validates the name with ``VALID_NAME_RE``, which has no '/'; a
category-prefixed name ('productivity/journal') is refused, and the category belongs in
create's separate ``category`` argument (tools/skill_manager_tool.py `_validate_name`).
Without the rule in the prompts, the review fork — which sees categorized names — burns
create calls the tool refuses.
"""

from agent.background_review import _COMBINED_REVIEW_PROMPT, _SKILL_REVIEW_PROMPT

_RULE_MARKERS = ("BARE skill name", "separate category argument")


def test_bare_name_rule_is_in_both_skill_prompts():
    for marker in _RULE_MARKERS:
        assert marker in _SKILL_REVIEW_PROMPT
        assert marker in _COMBINED_REVIEW_PROMPT
