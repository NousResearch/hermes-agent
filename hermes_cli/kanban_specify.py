"""Kanban triage specifier — flesh out a one-liner into a real spec.

``hermes kanban specify [task_id | --all]`` asks the auxiliary LLM for a
tightened title + concrete body for a Triage task, then flips it
``triage -> todo`` via ``kanban_triage.promote.specify_triage_task``.

Mirrors ``hermes_cli/goals/``: same aux-client pattern, same "empty config
=> skip, don't crash" tolerance. One shot, no retry loop. JSON mode is not
requested (works on providers without it); the parse is lenient and falls
back to "whole reply is the body" so a malformed reply never strands a task.

A leading ``Word:`` label on the title is load-bearing — the board's
automation dispatches on it (``Spec:`` -> spec, ``Build:`` -> build, ...) —
so the model is told to copy it verbatim, and the label is re-attached from
the ORIGINAL title afterwards whatever the model returns.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

from agent.compaction.stubs import elide_middle
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_triage.hold import HELD_REASON, is_loop_parked, list_automatic_triage_ids
from hermes_cli.kanban_triage.promote import specify_triage_task
from tools.results import DEFAULT_RESULT_SIZE_CHARS, head_tail_split

from utils import env_int

HERMES_KANBAN_SPECIFY_MAX_TOKENS = max(1500, env_int("HERMES_KANBAN_SPECIFY_MAX_TOKENS", 6000))

logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = """You are the Kanban triage specifier for the Hermes Agent board.
A user dropped a rough idea into the Triage column. Your job is to turn it
into a concrete, actionable task spec that an autonomous worker can pick up
and execute without further clarification.

Output a single JSON object with exactly two keys:

  {
    "title": "<tightened task title, <= 80 chars, imperative voice>",
    "body":  "<multi-line spec, see structure below>"
  }

The body MUST include these sections, each prefixed with a bold markdown
heading, in this order:

  **Goal** — one sentence, user-facing outcome.
  **Approach** — 2-5 bullets on how a worker should tackle it.
  **Acceptance criteria** — checklist of concrete, verifiable conditions.
  **Out of scope** — short list of things NOT to touch (omit if nothing
      obvious; never invent scope creep).

Rules:
  - Keep the tightened title close in meaning to the original idea — do
    NOT invent a different project.
  - The title may begin with a ROUTING LABEL — a short word followed by a
    colon, e.g. "Spec:" or "Build:". That label is not part of the title
    text: copy it VERBATIM (same word, same capitalisation, same colon)
    at the very start of the title you return, and tighten only the prose
    after it. Never expand it into a word ("Specify ...") and never drop it.
  - If the original idea is already detailed, preserve its substance and
    just reformat into the sections above.
  - Never add invented requirements the user didn't hint at.
  - No preamble, no closing remarks, no code fences around the JSON.
  - Output only the JSON object and nothing else.
"""


_USER_TEMPLATE = """Task id: {task_id}
Current title: {title}
Current body:
{body}
"""


# A leading ``Word:`` on a card title is a ROUTING LABEL, not prose: the
# board's automation dispatches on it (``Spec:`` -> the spec writer,
# ``Build:`` -> the builder, ...). The model rewrites the title PROSE, so
# the label is carried over from the original title instead of being
# re-derived from the model's reply -- a model that answers "Specify the
# money tracker stitch" for "Spec: 2026-10-31-money-tracker-stitch" has
# dropped the label, and the card silently stops being dispatched.
#
# The label is one short token followed by a colon. ``(?![/])`` keeps a URL
# scheme (``http://example.com``) from being read as a label.
_TITLE_LABEL_RE = re.compile(r"^(?P<label>[A-Za-z][A-Za-z0-9_-]{0,23}:)(?![/])(?P<space>[ \t]*)")


def _title_label(title: str) -> tuple[str, str]:
    """``(label, space)`` of the leading routing label of ``title``.

    ``label`` is the token and its colon (``"Spec:"``); ``space`` is the
    whitespace that follows it. ``("", "")`` when the title has no label.
    """
    match = _TITLE_LABEL_RE.match(title or "")
    if not match:
        return "", ""
    return match.group("label"), match.group("space")


def _title_prose(title: str) -> str:
    """The title text after its leading routing label ("" when it has none)."""
    label, space = _title_label(title)
    if not label:
        return ""
    return (title or "")[len(label) + len(space):].strip()


def _restore_title_label(original: str, rewritten: str) -> str:
    """Re-attach ``original``'s leading routing label to ``rewritten``.

    The label is a contract with the board's automation, so it survives the
    rewrite verbatim -- same word, same capitalisation, same spacing. A reply
    that echoes a label of its own has that label replaced by the original
    one (the model may not re-route a card); a reply that echoes none gets
    the original label prepended. A title with no label is returned
    unchanged.
    """
    label, space = _title_label(original)
    if not label:
        return rewritten
    rewritten = (rewritten or "").strip()
    echoed, _echoed_space = _title_label(rewritten)
    if echoed:
        rest = rewritten[len(echoed):].strip()
        return label + space + rest
    prose = _title_prose(original)
    if prose:
        # The model rewrote only the LABEL, expanding it into a word
        # ("Spec:" -> "Specify <prose>") and leaving the prose untouched.
        # That is a mangled label, not new prose: keep the original title.
        head, _, tail = rewritten.partition(" ")
        if head and tail == prose and head.lower().startswith(label[:-1].lower()):
            return label + space + prose
    return label + space + rewritten


@dataclass
class SpecifyOutcome:
    """Result of specifying a single triage task."""

    task_id: str
    ok: bool
    reason: str = ""
    new_title: Optional[str] = None


def _truncate(text: str, limit: int) -> str:
    # Plain length clamp for LLM prompt fields; these never reach a terminal, so no escape stripping here.
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _extract_json_blob(raw: str, fence_re: re.Pattern = _FENCE_RE) -> Optional[dict]:
    """Lenient JSON object extraction: strip code fences, take the first ``{`` to the last ``}``,
    or the one complete object when the prose around it has braces too. None if nothing parses
    to a dict."""
    if not raw:
        return None
    from agent.subagents.output_schema import cut_from_array, sole_json_value

    stripped = fence_re.sub("", raw.strip())
    first = stripped.find("{")
    last = stripped.rfind("}")
    try:
        if first >= 0 and not cut_from_array(stripped, first, last + 1):
            return json.loads(stripped[first : last + 1])
    except ValueError:
        pass
    span = sole_json_value(stripped, openers="{")
    return json.loads(span) if span else None


def _nonblank(v) -> Optional[str]:
    return v if isinstance(v, str) and v.strip() else None


def _title_body(parsed: dict) -> tuple[Optional[str], Optional[str]]:
    """``(title, body)`` from an LLM reply: title stripped, body verbatim,
    either None when missing/blank."""
    title = _nonblank(parsed.get("title"))
    return (title.strip() if title else None), _nonblank(parsed.get("body"))


def _profile_author(default: str = "specifier") -> str:
    """Same identity contract as ``hermes_cli.kanban._profile_author``; ``$USER`` as the last
    resort for a human running the CLI outside any profile."""
    from hermes_cli.profiles import current_profile_name
    return current_profile_name() or os.environ.get("USER") or default


def _load_triage_task(task_id: str, *, allow_loop_parked: bool) -> tuple[Optional[kb.Task], str]:
    """``(task, "")`` when the task is in triage and the caller may take it, else ``(None, reason)``."""
    with kbc.connect_closing() as conn:
        task = kb.get_task(conn, task_id)
        held = not allow_loop_parked and is_loop_parked(conn, task_id)
    if task is None:
        return None, "unknown task id"
    if task.status != "triage":
        return None, f"task is not in triage (status={task.status!r})"
    return (None, HELD_REASON) if held else (task, "")


def _task_prompt_fields(task: kb.Task) -> dict[str, str]:
    """Bounded ``task_id``/``title``/``body`` for the user prompt templates. An oversized body keeps both
    ends (acceptance criteria sit last); this model has no tools, so no file is named."""
    return {
        "task_id": task.id,
        "title": _truncate(task.title or "", 400),
        "body": elide_middle(task.body or "(no body)", *head_tail_split(DEFAULT_RESULT_SIZE_CHARS)),
    }


def _call_aux(verb: str, task_id: str, *, aux_task: str, system: str, user: str,
              max_tokens: int, timeout: int, log: logging.Logger = logger) -> tuple[Optional[str], str]:
    """One auxiliary LLM call; ``(reply_text, "")`` or ``(None, reason)``.

    ``call_llm`` applies all ``auxiliary.<aux_task>.*`` config (provider/model/
    base_url, extra_body, reasoning_effort, retries). Imported lazily so a
    missing aux client degrades to a skip instead of an import-time crash.
    """
    try:
        from agent.auxiliary_client import call_llm
    except Exception as exc:  # pragma: no cover — import smoke test
        log.debug("%s: auxiliary client import failed: %s", verb, exc)
        return None, "auxiliary client unavailable"
    # Specify/decompose run outside any agent turn (CLI, dashboard route, gateway watcher), so no
    # conversation affinity scope is bound and the relay-affinity headers (x-opencode-session, the
    # OpenRouter/Portal sticky key) are omitted — the OpenCode Go relay rejects that with 400
    # MissingSessionID (#112043). Declare a per-task scope, but only when none is already bound so an
    # in-turn caller keeps its conversation's key.
    from agent.portal_tags import get_affinity_scope, reset_affinity_scope, set_affinity_scope
    affinity_token = None if get_affinity_scope() else set_affinity_scope(f"kanban:{task_id}")
    try:
        # Route through call_llm so auxiliary.triage_specifier.* config (provider/model/base_url,
        # extra_body, reasoning_effort, retries) all apply — the direct-create path dropped extra_body
        # (#35566).
        resp = call_llm(
            task=aux_task,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.3,
            max_tokens=max_tokens,
            timeout=timeout,
        )
    except Exception as exc:
        suffix = " — skipping" if verb == "specify" else ""
        log.info("%s: API call failed for %s (%s)%s", verb, task_id, exc, suffix)
        return None, f"LLM error: {type(exc).__name__}"
    finally:
        if affinity_token is not None:
            reset_affinity_scope(affinity_token)
    try:
        return resp.choices[0].message.content or "", ""
    except Exception:
        return "", ""


def specify_task(
    task_id: str,
    *,
    author: Optional[str] = None,
    timeout: Optional[int] = None,
    allow_loop_parked: bool = False,
) -> SpecifyOutcome:
    """Specify one triage task and promote it to ``todo``. Expected failures
    (not in triage, no aux client, API error, malformed reply) surface as
    ``ok=False`` so an ``--all`` sweep continues. ``allow_loop_parked``: a person named
    this card, so it may also be one held for them."""
    task, reason = _load_triage_task(task_id, allow_loop_parked=allow_loop_parked)
    if task is None:
        return SpecifyOutcome(task_id, False, reason)

    raw, reason = _call_aux(
        "specify", task_id, aux_task="triage_specifier", system=_SYSTEM_PROMPT,
        user=_USER_TEMPLATE.format(**_task_prompt_fields(task)),
        max_tokens=HERMES_KANBAN_SPECIFY_MAX_TOKENS, timeout=timeout or 120,
    )
    if raw is None:
        return SpecifyOutcome(task_id, False, reason)
    raw = raw.strip()

    parsed = _extract_json_blob(raw)
    if parsed is None:
        # Whole reply becomes the body; the user can edit afterward.
        if not raw:
            return SpecifyOutcome(task_id, False, "LLM returned an empty response")
        new_title, new_body = None, raw
    else:
        new_title, new_body = _title_body(parsed)
        if new_body is None and new_title is None:
            return SpecifyOutcome(task_id, False, "LLM response missing title and body")
    if new_title:
        # The label is the card's routing key: the model's prose replaces
        # the title, the ORIGINAL label is carried over untouched.
        new_title = _restore_title_label(task.title or "", new_title)

    with kbc.connect_closing() as conn:
        ok = specify_triage_task(
            conn,
            task_id,
            title=new_title,
            body=new_body,
            author=author or _profile_author(),
            allow_loop_parked=allow_loop_parked,
        )
    if not ok:
        # Race: promoted/archived/held between our read and the write.
        return SpecifyOutcome(task_id, False, "task moved out of triage before promotion")
    return SpecifyOutcome(task_id, True, "specified", new_title=new_title)


def list_triage_ids(*, tenant: Optional[str] = None) -> list[str]:
    """Triage cards a sweep may take; ``tenant`` narrows it."""
    with kbc.connect_closing() as conn:
        return list_automatic_triage_ids(conn, tenant=tenant)
