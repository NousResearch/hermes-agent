"""What the user typed, read back from the prompt a built-in command sent in its place.

``/plan``, ``/implement``, ``/learn``, ``/init`` and ``/blueprint`` submit a prompt written for the model, and
that prompt is the stored user row. Transcripts, titles and previews show the command instead. The markers below
are the builders' own words (``agent/plan_prompt.py``, ``agent/implement_prompt.py``, ``agent/learn_prompt.py``,
``hermes_cli/init_command.py``, ``hermes_cli/blueprint_cmd.py``). Chats keep the prompt they were sent with, so a reworded builder needs its
new marker here beside the old one.
"""

from __future__ import annotations

import re
from typing import Optional

# How each prompt opens. Whitespace is loose: a preview flattens the newlines before it asks.
_PLAN = re.compile(r"\[/plan — plan mode\]\s+For this turn, you are in PLAN MODE")
_IMPLEMENT = re.compile(r"\[/implement — implement mode\]\s+For this turn, you are in IMPLEMENT MODE")
_LEARN = re.compile(r"\[/learn\] The user wants you to learn a reusable skill from")
_INIT = re.compile(r"\[/init\] The user wants you to (?:generate an|UPDATE the existing) AGENTS\.md")
_BLUEPRINT = re.compile(r"Set up the '[^\n]*' automation for me \(automation blueprint '([^'\n]+)'\)\. [^\n]*\s+"
                        r"Ask me for each of these, one at a time, offering the default in brackets")

_PLAN_TASK = "\nTask to plan:\n"
_PLAN_TASK_END = "\n\nWrite the plan for an implementer with zero context"
_IMPLEMENT_PLAN = "\nPlan to implement:\n"
_IMPLEMENT_PLAN_END = "\n\nOpen the plan with your file tools before anything else"
_LEARN_REQUEST = "\n\nTHE REQUEST:\n"
_LEARN_REQUEST_END = "\n\nThe request is open-ended and may mix two kinds of content"
# Stands in for the request of a bare ``/learn``.
_LEARN_DEFAULT = "the workflow we just went through in this conversation — review "
_INIT_NOTES = "\nUSER NOTES — honor these while authoring (they override the defaults above where they conflict):\n"
_ATTACHED_CONTEXT = "\n\n--- Attached Context ---\n"

# Attachments stay with the command: a client draws them and sends them again from this text. Refs stand on
# their own lines ahead of the prompt (the kinds the gateway reads a command behind); the turn's images and
# clips are stored after it.
_LEADING_REFS = re.compile(r"(?:@(?:image|file|url):[^\n]+\n)+\n*", re.IGNORECASE)
_TRAILING_ATTACHMENTS = re.compile(
    r"(?:\n+(?:@(?:image|file):|\[(?:Image|Audio|Video) attached(?: at)?: |\[Video frames from |\[screenshot)[^\n]+)+\s*\Z")


def _between(prompt: str, before: str, after: str) -> str:
    """The text from the first *before* to the last *after* (the typed text may quote either), else ``""``."""
    return prompt.partition(before)[2].rpartition(after)[0].strip()


def split_leading_refs(text: str) -> tuple[str, str]:
    """*text* as (the attachment refs ahead of it, the rest)."""
    refs = _LEADING_REFS.match(text)
    return (refs.group(), text[refs.end():]) if refs else ("", text)


def typed_prompt_command(content: str) -> Optional[str]:
    """``/plan add a cache`` for the prompt that command sent, else None. The command alone when it was typed
    alone, or when *content* is an excerpt that stops before the typed text. Attachments keep their place."""
    lead, prompt = split_leading_refs(content)
    attached = _TRAILING_ATTACHMENTS.search(prompt)
    trail = attached.group().rstrip() if attached else ""
    prompt = prompt[:attached.start()] if attached else prompt
    if blueprint := _BLUEPRINT.match(prompt):
        command, typed = "/blueprint", blueprint.group(1)
    elif _PLAN.match(prompt):
        command, typed = "/plan", _between(prompt, _PLAN_TASK, _PLAN_TASK_END)
    elif _IMPLEMENT.match(prompt):
        command, typed = "/implement", _between(prompt, _IMPLEMENT_PLAN, _IMPLEMENT_PLAN_END)
    elif _LEARN.match(prompt):
        command, typed = "/learn", _between(prompt, _LEARN_REQUEST, _LEARN_REQUEST_END)
        if typed.startswith(_LEARN_DEFAULT):
            typed = ""
    elif _INIT.match(prompt):
        # The notes end the prompt, after any AGENTS.md it quotes.
        _, found, notes = prompt.rpartition(_INIT_NOTES)
        command, typed = "/init", notes.partition(_ATTACHED_CONTEXT)[0].strip() if found else ""
    else:
        return None
    return lead + f"{command} {typed}".rstrip() + trail
