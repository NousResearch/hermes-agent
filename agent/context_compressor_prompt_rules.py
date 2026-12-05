"""Rule text and helpers for the compaction summarizer prompt.

Epistemic stance: compression sheds qualifier words first ("probably", "I suspect", "unconfirmed"),
which either hardens an untested hypothesis into a fact the resumed agent acts on, or drops it and
loses the investigative thread. Asking for stance as an explicit labelled field rather than an inline aside
keeps it through compression (arXiv:2608.06953). Both strings are interpolated into the summarizer
prompt only (never the system prompt or the persisted handoff prefix), so the cached prefix is
untouched; f-string interpolation does not re-parse them, so braces in them are safe.

``compression.summary_instructions``, when set, replaces the structured section template (batch) and
the merge paragraph (micro); it is concatenated, never formatted, so braces in it stay literal.
"""

from session_rules.turns import HISTORICAL_TASK_HEADING

UNVERIFIED_SECTION_HEADING = "## Unverified / Working Hypotheses"

EPISTEMIC_STANCE_RULE = (
    "Never restate an uncertain claim (suspicion, hypothesis, unverified inference) as fact: list "
    f'each under {UNVERIFIED_SECTION_HEADING} as "UNVERIFIED: <claim> — <basis>". '
)

UNVERIFIED_HYPOTHESES_SECTION = f"""

{UNVERIFIED_SECTION_HEADING}
[UNVERIFIED: <claim> — <basis so far>, one per line. If none, write "None."]"""


def _today_for_prompt() -> str:
    """Date-only (user tz) for temporal anchoring; "" when the clock fails. Cache-safe: the summary is outside the prefix."""
    try:
        # Date-only granularity matches system_prompt.py:337 (PR #20451) and the user's configured timezone
        # via hermes_time.now(). The compaction summary is a mid-conversation message that is NOT part of
        # the cached prefix, so a date here never affects prompt-cache stability. Resolved defensively — a
        # clock failure must never block compaction.
        from hermes_time import now as _hermes_now
        return _hermes_now().strftime("%Y-%m-%d")
    except Exception:  # pragma: no cover - clock resolution is best-effort
        return ""


# The summarizer's task statement, fresh (False) or iterative update (True).
_SUMMARY_TASK = {
    False: "Create a structured checkpoint summary for the conversation after earlier turns are compacted. The summary should preserve enough detail for continuity without re-reading the original turns.",
    True: "You are updating a context compaction summary. A previous compaction produced the summary below. New conversation turns have occurred since then and need to be incorporated.",
}

# (iterative, configured) -> the lead-in before the outcome rules.
_OUTCOME_LEAD = {
    (False, False): "Use this exact structure:\n\n",
    (False, True): "",
    (True, False): f"""Update the summary using this exact structure. PRESERVE all existing information that is still relevant. ADD new completed actions to the numbered list (continue numbering). Move items from "In Progress" to "Completed Actions" when done. Move answered questions to "Resolved Questions". Update "Active State" to reflect current state. Remove information only if it is clearly obsolete. CRITICAL: Update "{HISTORICAL_TASK_HEADING}" to reflect the user's most recent unfulfilled input — this includes any question, decision request, or discussion turn that the assistant has not yet answered. Only write "None" if the last exchange was fully resolved.\n\n""",
    (True, True): "Update the previous summary using these rules:\n\n",
}


def configured_summary_instructions(raw: object) -> str:
    """``compression.summary_instructions`` when set; "" for empty, whitespace-only and non-string values."""
    return raw if isinstance(raw, str) and raw.strip() else ""


def summary_task_instructions(preamble: str, outcome_rules: str, *, iterative: bool, configured: bool) -> str:
    """The summarizer's system text: preamble, task statement, then the outcome rules (template or configured)."""
    return f"{preamble}\n\n{_SUMMARY_TASK[iterative]}\n\n{_OUTCOME_LEAD[iterative, configured]}{outcome_rules}"
