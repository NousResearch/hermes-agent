"""Proposal-mode prompts for ``/learn --propose``, ``--revise`` and ``--approve``.

:func:`agent.learn_prompt.build_learn_prompt` hands every request here first; a request that does
not open with one of those flags returns ``None`` and gets the normal /learn prompt. The returned
prompt opens with the ``[/learn:propose]`` / ``[/learn:revise]`` marker that
:mod:`agent.learn.review_turn` reads to run the turn read-only.
"""

from __future__ import annotations

from typing import Optional

# The runtime renders the review and binds approval to its digest. A model reply is never approval.
_PROPOSAL_MODE = """\
PROPOSAL ONLY. Do not change any file, skill or memory in this turn.
Use read-only discovery. Check trusted project instructions and existing skills for overlap.
Choose rule for a repository convention, skill for a reusable procedure, memory for a
personal fact, or skip for a duplicate or one-off. Never put personal facts in shared files.
Return one JSON object without markdown or commentary:
{"lessons":[{"kind":"rule","destination":"AGENTS.md","evidence":"brief source quote",
"reason":"why it belongs here and any overlap","before":"","after":"complete new text"}]}
For a rule use the repository instruction filename; for a skill use its skill name.
A personal fact cannot be saved from a proposal: give it kind skip and say in reason
that it belongs in memory. Return exact complete before and after text, preserving
unrelated content. Use empty before for a new destination. For skip leave destination,
before and after empty. On revision return the complete updated set, not just the
changed row. Do not invent missing source text. Hermes renders the unified diff
(Proposal v1, v2, ...); only the user's /learn --approve of the current version saves it."""


def build_proposal_prompt(req: str) -> Optional[str]:
    """Prompt for a stripped /learn request opening with a proposal flag, else ``None``."""
    parts = req.split(maxsplit=1)
    if not parts or parts[0] not in {"--propose", "--revise", "--approve"}:
        return None
    if parts[0] == "--approve":
        # Only a host-side command handler may approve. Never forward approval to a writer turn.
        return ("[/learn:propose] /learn --approve runs only in the CLI, where Hermes saves the reviewed "
                "proposal itself. Tell the user that. Do not call tools or make changes.")
    mode = parts[0][2:]
    lesson = parts[1] if len(parts) == 2 else "Review the corrections in this conversation."
    return f"[/learn:{mode}] {_PROPOSAL_MODE}\n\nTHE REQUEST:\n{lesson}\n\n"
