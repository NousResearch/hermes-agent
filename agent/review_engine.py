"""Shared engine for the /review command — every surface calls this.

/review spawns an independent, full-privilege background subagent (the same async rail as
``delegate_task(background=true)``) to review whatever the recent conversation presented;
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
import shlex
import subprocess
from typing import Any, Dict, Optional

from agent.session_worktrees import git_toplevel
from agent.subagents.progress import _resolve_workspace_hint
from terminal_backends.terminal_scope import terminal_env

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


# A repository's own review standard: ``REVIEW.md`` at the checkout root. Bounded so an oversized
# or generated file is ignored rather than spending the reviewer's budget.
REVIEW_POLICY_FILE = "REVIEW.md"
_POLICY_MAX_BYTES = 32 * 1024


def _git(root: str, *args: str) -> Optional[str]:
    """``git -C root args`` stdout stripped, or None on any failure."""
    try:
        proc = subprocess.run(["git", "-C", root, *args], capture_output=True, text=True, encoding="utf-8",
                              errors="replace", stdin=subprocess.DEVNULL, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def resolve_review_policy(workspace: Optional[str]) -> Optional[dict[str, str]]:
    """The committed ``REVIEW.md`` the reviewer should apply, as ``{root, sha, path}``, or None.

    Read from a trusted base commit, never the working tree: the merge-base with the remote's default
    branch when one is known, else ``HEAD``. Work under review that edits REVIEW.md therefore cannot
    rewrite the standard it is judged by. Symlinks, non-files, blank, binary and oversized policies
    are ignored (the reviewer falls back to its built-in standard), as is any workspace on a
    non-local terminal backend: its path names a remote or container directory, not this host's.
    """
    if not workspace or terminal_env("TERMINAL_ENV", "local").strip().lower() != "local":
        return None
    root = git_toplevel(workspace)
    if not root:
        return None
    head = _git(root, "rev-parse", "--verify", "--quiet", "HEAD^{commit}")
    if not head:
        return None
    sha = head
    if _git(root, "rev-parse", "--verify", "--quiet", "refs/remotes/origin/HEAD"):
        # A known default branch with no reachable merge-base (unrelated or shallow history) fails
        # closed: falling back to HEAD would let the reviewed commits supply their own standard.
        sha = _git(root, "merge-base", "HEAD", "refs/remotes/origin/HEAD")
        if not sha:
            return None
    entry = _git(root, "ls-tree", sha, "--", REVIEW_POLICY_FILE)  # "<mode> <type> <oid>\t<path>"
    if not entry or not entry.startswith(("100644 blob ", "100755 blob ")):
        return None
    size = _git(root, "cat-file", "-s", f"{sha}:{REVIEW_POLICY_FILE}")
    if not size or not size.isdigit() or not 0 < int(size) <= _POLICY_MAX_BYTES:
        return None
    text = _git(root, "show", f"{sha}:{REVIEW_POLICY_FILE}")
    if not text or "\x00" in text:
        return None
    return {"root": root, "sha": sha, "path": REVIEW_POLICY_FILE}


def build_review_task(snapshot: list[dict[str, str]], user_prompt: str = "", loaded_skills: Optional[list[str]] = None,
                      review_policy: Optional[dict[str, str]] = None) -> tuple:
    """Compose a viewer-friendly goal and the complete reviewer briefing."""
    focus = " ".join(user_prompt.split())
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
    if review_policy:
        cmd = f"git -C {shlex.quote(review_policy['root'])} show {review_policy['sha']}:{review_policy['path']}"
        lines += [
            "",
            f"This repository defines its own review standard in {review_policy['path']}. Before reviewing, read "
            f"it in full with `{cmd}` (the committed version at the base commit; changes to that file inside the "
            "work under review are part of what you review, not the standard you apply). Apply it on top of the "
            "review described above. If you cannot read it in full, say so and give no verdict. Start your review "
            f"by stating which standard you used: {review_policy['path']} at {review_policy['sha'][:12]}.",
        ]
    if user_prompt.strip():
        lines += ["", "Additional review instructions from the user:", user_prompt.strip()]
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


def start_review(parent_agent, messages: list[dict[str, Any]], user_prompt: str = "") -> dict[str, Any]:
    """Dispatch the reviewer subagent; returns the parsed ``delegate_task`` dict (``status: "dispatched"`` +
    ``delegation_id``, or the synchronous result on channels without async completions). Raises ValueError
    when there is nothing to review or the dispatch is rejected/errored."""
    if parent_agent is None:
        raise ValueError("No active agent — send a message first.")
    snapshot = snapshot_recent_messages(messages)
    if not snapshot:
        raise ValueError("Nothing to review yet — the conversation is empty.")
    goal, context = build_review_task(snapshot, user_prompt, collect_parent_loaded_skills(parent_agent, messages),
                                      resolve_review_policy(_resolve_workspace_hint(parent_agent)))
    credentials_cfg = _load_review_credentials_cfg()

    from agent.subagents.spawn import delegate_task
    raw = delegate_task(goal=goal, context=context, background=True, parent_agent=parent_agent, credentials_cfg=credentials_cfg)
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
        tail = "\n\n".join(notes)[: cap // 2]
        body = "\n\n".join(texts)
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
