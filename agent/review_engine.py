"""Shared engine for the /review command — every surface calls this.

/review spawns an independent, full-privilege background subagent (the same async rail as
``delegate_task(background=true)``) to review whatever the recent conversation presented, plus the
git changes the command names (``agent.review_targets``);
its result re-enters the spawning session as a normal async-delegation completion.
Model routing: ``auxiliary.review`` when configured, else the parent agent's credentials,
passed as ``credentials_cfg`` to ``delegate_task`` so native-SDK providers, api_mode
detection and credential pools behave identically to ``delegation.provider`` pins.
Surfaces (CLI/gateway ``/review``, TUI/Desktop) snapshot, call :func:`start_review`, print the note.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Optional

from agent.review_targets import UnknownRef, git_changes, parse_request
from agent.subagents.steer_notice import missed_steer_note, missed_steer_of

logger = logging.getLogger(__name__)

# How many recent chat messages (user + assistant turns) the reviewer gets.
DEFAULT_CONTEXT_MESSAGES = 10

# Per-message excerpt cap: generous (a PR summary/diff excerpt is exactly what the
# reviewer needs) but bounded against a pathological turn.
_MESSAGE_CHAR_CAP = 12_000

_REVIEW_GOAL = (
    "Act as an independent senior reviewer. Thoroughly review the work presented in the conversation excerpt "
    "provided in your context: investigate any code, pull request, branch, commit, documentation, design, or other "
    "artifact it references (open the PR, read the diff, run the code or tests where feasible) rather than judging "
    "from the excerpt alone. Produce a full, structured review: what the work does, whether it is correct and "
    "complete, concrete defects or risks found (with file/line references where possible), what was verified vs. "
    "only read, and a clear final verdict with recommended next steps."
)


def _message_text(message: dict[str, Any]) -> str:
    """Display text of a message; multimodal parts are joined, non-text parts noted."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [str(part.get("text") or "") if part.get("type") == "text" else f"[{part.get('type', 'attachment')}]"
                 for part in content if isinstance(part, dict)]
        return "\n".join(p for p in parts if p)
    return ""


def snapshot_recent_messages(messages: list[dict[str, Any]], limit: int = DEFAULT_CONTEXT_MESSAGES) -> list[dict[str, str]]:
    """Last ``limit`` user/assistant messages with text as {role, text}, oldest first (system, tool and
    pure tool-call stubs excluded)."""
    out: list[dict[str, str]] = []
    for message in reversed(list(messages or [])):
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "")
        text = _message_text(message).strip() if role in ("user", "assistant") else ""
        if not text:
            continue
        if len(text) > _MESSAGE_CHAR_CAP:
            text = text[:_MESSAGE_CHAR_CAP] + "\n[... truncated ...]"
        out.append({"role": role, "text": text})
        if len(out) >= limit:
            break
    out.reverse()
    return out


def collect_parent_loaded_skills(parent_agent, messages: list[dict[str, Any]], limit: int = 8) -> list[str]:
    """Skills the parent was operating under: launch-preloaded (marker in ``ephemeral_system_prompt``)
    first, then ``skill_view`` loads from history, deduped, capped at ``limit`` (a reviewer told to load 30
    skills would burn its budget before working)."""
    names: list[str] = []
    prompt = str(getattr(parent_agent, "ephemeral_system_prompt", "") or "")
    candidates = [m.group(1) for m in re.finditer(r'with the "([^"]+)" skill\s+preloaded', prompt)]
    for message in messages or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for tool_call in message.get("tool_calls") or []:
            fn = tool_call.get("function") or {} if isinstance(tool_call, dict) else {}
            if fn.get("name") != "skill_view":
                continue
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except Exception:
                continue
            # Only whole-skill loads seed the reviewer; a reference-file read is a detail
            # of the parent's task covered by loading the SKILL.md.
            if isinstance(args, dict) and not args.get("file_path"):
                candidates.append(str(args.get("name") or ""))
    for name in candidates:
        cleaned = name.strip()
        if cleaned and cleaned not in names:
            names.append(cleaned)
    return names[:limit]


def build_review_task(snapshot: list[dict[str, str]], user_prompt: str = "", loaded_skills: Optional[list[str]] = None,
                      image_count: int = 0, git_target: str = "", git_context: str = "") -> tuple:
    """Compose a viewer-friendly goal and the complete reviewer briefing."""
    focus = " ".join([*git_target.split(), *user_prompt.split()])
    goal = f"Review: {focus}" if focus else "Review recent work"
    if len(goal) > 80:
        goal = goal[:79].rstrip() + "…"
    # The goal is also the live worker label; keep the full instructions in context.
    lines = [
        _REVIEW_GOAL,
        "",
        "You were spawned by the /review command. The following is an excerpt of the most recent conversation "
        "between the user and their primary agent. It is your starting evidence — the work to "
        "review is referenced in it.",
        "",
        "--- Recent conversation (oldest first) ---",
    ]
    for message in snapshot:
        lines += [f"[{'USER' if message['role'] == 'user' else 'PRIMARY AGENT'}]", message["text"], ""]
    lines.append("--- End of conversation excerpt ---")
    if git_context:
        lines += ["", "The user asked for a review of these git changes. Review all of them, not only what the "
                  "conversation mentions:", "", "--- Git changes ---", git_context, "--- End of git changes ---"]
    if loaded_skills:
        skill_list = ", ".join(loaded_skills)
        lines += [
            "",
            "The primary agent was operating under these loaded skills: "
            f"{skill_list}. Before reviewing, load each with "
            "skill_view(name=...) and treat their conventions, invariants, "
            "and review standards as binding for your assessment — the work "
            "was produced under them and must be judged against them.",
        ]
    if user_prompt.strip():
        lines += ["", "Additional review instructions from the user:", user_prompt.strip()]
    if image_count:
        lines += ["", f"The user attached {image_count} image(s) to this /review request (shown with your "
                  "task); they are part of your evidence."]
    lines += [
        "",
        "Your review is delivered back into that conversation, addressed to "
        "the primary agent and its user. Be direct and specific; do not "
        "soften findings.",
    ]
    return goal, "\n".join(lines)


def _load_review_credentials_cfg() -> Optional[dict[str, Any]]:
    """``auxiliary.review`` as a delegation-credentials dict, or None when unconfigured (provider auto/empty
    and no model/base_url) so the reviewer inherits the parent's credentials."""
    try:
        from hermes_cli.config import load_config_readonly
        review = (load_config_readonly().get("auxiliary") or {}).get("review") or {}
    except Exception:
        return None
    if not isinstance(review, dict):
        return None

    cfg = {k: str(review.get(k) or "").strip() for k in ("provider", "model", "base_url", "api_key", "api_mode")}
    if cfg["provider"].lower() == "auto":
        cfg["provider"] = ""
    if not (cfg["provider"] or cfg["model"] or cfg["base_url"]):
        return None
    return cfg


def _review_reasoning_effort() -> Any:
    """``auxiliary.review.reasoning_effort``, or None to inherit (empty, or a level Hermes does not know)."""
    from hermes_cli.config import load_config_readonly
    from hermes_constants import parse_reasoning_effort
    review = (load_config_readonly().get("auxiliary") or {}).get("review")
    effort = review.get("reasoning_effort") if isinstance(review, dict) else None
    if effort in (None, ""):
        return None
    if parse_reasoning_effort(effort) is None:
        logger.warning("Unknown auxiliary.review.reasoning_effort '%s', using the subagent level", effort)
        return None
    return effort


def start_review(parent_agent, messages: list[dict[str, Any]], user_prompt: str = "",
                 images: Optional[list[str]] = None, sender_id: Optional[str] = None) -> dict[str, Any]:
    """Dispatch the reviewer subagent; returns the parsed ``delegate_task`` dict (``status: "dispatched"`` +
    ``delegation_id``, or the synchronous result on channels without async completions). Raises ValueError
    when there is nothing to review or the dispatch is rejected/errored. ``sender_id``: the messaging user who
    asked (``parent_agent`` is the session's, so it may be the previous speaker's)."""
    if parent_agent is None:
        raise ValueError("No active agent — send a message first.")
    snapshot = snapshot_recent_messages(messages)
    if not snapshot:
        raise ValueError("Nothing to review yet — the conversation is empty.")
    effort, target, instructions = parse_request(user_prompt)
    changes = ""
    try:
        changes = git_changes(target) if target else ""
    except UnknownRef:
        if not instructions:
            raise
        # "commit messages for clarity" is a sentence, not a commit.
        target, instructions = None, f"{' '.join(target or ())} {instructions}"
    skills = collect_parent_loaded_skills(parent_agent, messages)
    goal, context = build_review_task(snapshot, instructions, skills, image_count=len(images or []),
                                      git_target=" ".join(target or ()), git_context=changes)
    # The finished review comes back with its briefing. The chat would pay for the diff on every later turn.
    _, echo = build_review_task(snapshot, instructions, skills, image_count=len(images or []),
                                git_context="(the reviewer got the diff; it is not repeated here)" if changes else "")
    credentials_cfg = _load_review_credentials_cfg()

    from agent.subagents.spawn import delegate_task
    raw = delegate_task(goal=goal, context=context, background=True, parent_agent=parent_agent, credentials_cfg=credentials_cfg,
                        images=list(images) if images else None, sender_id=sender_id,
                        reasoning_effort=effort or _review_reasoning_effort(), context_echo=echo)
    try:
        result = json.loads(raw)
    except Exception:
        result = None
    if isinstance(result, dict) and result.get("error"):
        raise ValueError(str(result["error"]))
    if not isinstance(result, dict):
        raise ValueError(f"Review dispatch failed: {raw!r}")
    result.setdefault("review_model", (credentials_cfg or {}).get("model") or "")
    return result


_REVIEW_TEXT_CAP = 4000


def _stop_note(entry: dict[str, Any], has_text: bool) -> str:
    """Why this reviewer ended before finishing, or ``""`` when it completed.

    Read from the child's ``status`` as well as ``error``/``truncated``: an interrupt
    with no partial text carries only ``status="interrupted"`` and the loop's
    "Operation interrupted." placeholder as its summary.
    """
    status = str(entry.get("status") or "")
    if entry.get("error"):
        reason = str(entry["error"])
    elif status not in ("", "completed"):
        reason = f"reviewer ended with status {status!r}"
    elif entry.get("truncated"):
        return "⚠ Reviewer hit its iteration budget; this review may be incomplete."
    elif entry.get("exit_reason") == "incomplete":
        return "⚠ Reviewer stopped before finishing; this review may be incomplete."
    else:
        return ""
    return f"⚠ Review stopped early: {reason}" if has_text else f"Error: {reason}"


def _extract_review_text(result: dict[str, Any], cap: int = _REVIEW_TEXT_CAP) -> str:
    """Unwrap a ``delegate_task`` result to human-readable text of at most ``cap`` chars.

    ``results`` is a list of ``{task_index, status, summary, ...}`` entries.
    ``json.dumps`` on it leaks the transport envelope (``[{"task_index": ...}]``)
    and leaves every newline as a literal ``\\n`` escape, so chat surfaces that
    render markdown receive one unreadable line: fenced code, headings and lists
    never render. Prefer the ``summary`` text, which is already markdown prose.
    The cap trims the review text, never the stop reason appended after it.
    """
    res = result.get("results", result)
    if res is None:
        res = result
    if isinstance(res, list):
        texts: list[str] = []
        notes: list[str] = []
        for entry in res:
            if not isinstance(entry, dict):
                continue
            summary = entry.get("summary")
            has_text = bool(isinstance(summary, str) and summary.strip())
            if has_text:
                texts.append(summary.strip())
            if note := _stop_note(entry, has_text):
                notes.append(note)
            if steer := missed_steer_of(entry):
                notes.append(missed_steer_note(steer))
        body = "\n\n".join(texts)
        tail = "\n\n".join(notes)
        tail_limit = max(cap // 2, cap - (len(body) + 2 if body else 0))
        if len(tail) > tail_limit:
            tail = tail[: max(0, tail_limit - 1)].rstrip() + "…"
        budget = cap - (len(tail) + 2 if tail else 0)
        if len(body) > budget:
            body = body[: budget - 1].rstrip() + "…"
        return "\n\n".join(p for p in (body, tail) if p) or "(no reviewer output)"
    if isinstance(res, dict):
        summary = res.get("summary")
        if isinstance(summary, str) and summary.strip():
            return summary.strip()[:cap]
        return json.dumps(res, ensure_ascii=False)[:cap]
    if isinstance(res, str):
        return res[:cap]
    return json.dumps(res, ensure_ascii=False)[:cap]


def format_dispatch_note(result: dict[str, Any], user_prompt: str = "") -> str:
    """Human-facing one-liner for a successful dispatch. Shared by surfaces."""
    if result.get("status") == "dispatched":
        return "Review started. Results will return here."
    model = str(result.get("review_model") or "").strip()
    model_note = f" on {model}" if model else ""
    focus_note = f" (focus: {user_prompt.strip()})" if user_prompt.strip() else ""
    entries = result.get("results")
    stopped = isinstance(entries, list) and any(isinstance(e, dict) and _stop_note(e, True) for e in entries)
    # Synchronous fallback (channels that cannot route async completions).
    return (
        f"⚖ Review {'stopped early' if stopped else 'completed'} synchronously{model_note}{focus_note} — "
        f"results:\n{_extract_review_text(result)}"
    )
