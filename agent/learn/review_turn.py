"""Read-only runtime for ``/learn --propose`` and ``/learn --revise`` turns.

The /learn builder (``agent/learn/prompt.py``) opens a proposal turn's prompt with a marker:
``[/learn:propose]`` or ``[/learn:revise]`` (optionally followed by a space and a revision id).
That turn must not change anything, whatever the model does: the prompt only asks for it, so this
module enforces it in the runtime, for that one turn only.

* :func:`begin_turn` / :func:`end_turn` bracket one ``run_conversation`` call; the mode is read from
  THAT turn's user message only (never from history), and cleared on every exit so the next turn
  runs with the full toolset.
* :func:`refusal` is the deny-by-default check every tool execution path calls: only
  :data:`READ_ONLY_TOOLS` run; anything else (writes, terminal, code, memory, skill_manage,
  delegation, the Tool Search bridge, MCP, plugins, a name the model invented) is refused.
* Tool definitions stay stable across turns for prompt caching. Enforcement happens at dispatch.
* :func:`suppresses_learning_side_effects` turns off the turn-end memory sync and the background
  memory/skill review, which would otherwise write from the proposal turn.
* :func:`render_review` stages the turn's JSON answer as the session's pending proposal
  (:class:`agent.learn.proposal.ProposalStore`, kept under ``$HERMES_HOME/learn/proposals``) and
  replaces the answer with the exact diffs, the version and the digest. Nothing is written.
* :func:`approve_command` is the only save path: the user's own ``/learn --approve v<N> <digest>``
  (a host-side slash handler, never a model turn). Every target is re-read and must still match the
  text the proposal was diffed against; :mod:`agent.learn.save` then saves all files or none.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

from agent.learn import overlap, save
from agent.learn.proposal import (
    Current, LessonKind, ProposalError, ProposalScope, ProposalStore, ProposalView, StagedChange,
)
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

PROPOSE = "propose"
REVISE = "revise"

# Narrow discovery only: local reads, skill reads, a page fetch. Nothing that runs code, writes,
# delegates, reaches a bridge, or acts for the user.
READ_ONLY_TOOLS = frozenset({"read_file", "search_files", "skill_view", "skills_list", "web_extract"})

# The marker opens a line, after at most a shared-session sender label (``[Alice] `` from
# gateway.session.label_shared_sender); gateways may put reply / media / channel notes on lines above
# it. A marker quoted mid-line (a user asking about it) is not a proposal turn.
_MARKER_RE = re.compile(r"(?m)^[ \t]*(?:\[[^\]\n]*\][ \t]+)?\[/learn:(propose|revise)\](?=\s|$)")

_active: contextvars.ContextVar[tuple[str, ProposalScope, int] | None] = contextvars.ContextVar(
    "learn_review_mode", default=None
)

_REFUSAL = (
    "{tool} is not available in a /learn proposal turn: this turn is read-only and nothing may be "
    "written, run or saved until the user approves a proposal. Available here: {allowed}. "
    "Show the proposal instead."
)


def _message_text(user_message: Any) -> str:
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, list):
        return "\n".join(
            str(part.get("text") or "") for part in user_message
            if isinstance(part, dict) and part.get("type") in (None, "text", "input_text")
        )
    return ""


def detect_mode(user_message: Any) -> Optional[str]:
    """``"propose"`` / ``"revise"`` when this turn's message carries the marker, else ``None``."""
    match = _MARKER_RE.search(_message_text(user_message))
    return match.group(1) if match else None


def begin_turn(agent: Any, user_message: Any) -> contextvars.Token:
    """Set this turn's mode on the agent and the context (worker threads inherit the context)."""
    mode = detect_mode(user_message)
    if mode is None:
        agent._learn_review_mode = None
        return _active.set(None)
    scope = ProposalScope(str(getattr(agent, "session_id", "") or "default"), str(get_hermes_home()), _project_root())
    generation = _store().begin(scope)
    agent._learn_review_mode = mode
    return _active.set((mode, scope, generation))


def end_turn(agent: Any, token: contextvars.Token) -> None:
    agent._learn_review_mode = None
    _active.reset(token)


def active_mode(agent: Any = None) -> Optional[str]:
    turn = _active.get()
    mode = turn[0] if turn else getattr(agent, "_learn_review_mode", None)
    return mode if mode in (PROPOSE, REVISE) else None


def refusal(tool_name: str, agent: Any = None) -> Optional[str]:
    """Why *tool_name* may not run in this read-only turn, or ``None`` (always ``None`` outside one)."""
    if active_mode(agent) is None or tool_name in READ_ONLY_TOOLS:
        return None
    return _REFUSAL.format(tool=tool_name or "This tool", allowed=", ".join(sorted(READ_ONLY_TOOLS)))


def suppresses_learning_side_effects(agent: Any) -> bool:
    return active_mode(agent) is not None


_LOCAL_ONLY = "/learn proposals require a local workspace. No project or skill files were changed."


def _local_workspace() -> bool:
    from terminal_backends.terminal_scope import terminal_env
    return terminal_env("TERMINAL_ENV", "local") == "local"


def unsupported_runtime_message(agent: Any) -> Optional[str]:
    """A review turn on a runtime whose tool loop Hermes does not own is refused, not run."""
    if active_mode(agent) is None:
        return None
    if not _local_workspace():
        return _LOCAL_ONLY
    if getattr(agent, "api_mode", "") == "codex_app_server":
        return (
            "/learn --propose cannot run on the codex app-server runtime: its own shell and file "
            "tools run outside Hermes, so the proposal turn could not be kept read-only. Switch to "
            "a Hermes-run model for this command."
        )
    return None


# Project rules go only to the repository's own instruction files; skills only by plain name.
RULE_FILES = frozenset({"AGENTS.md", "CLAUDE.md", ".cursorrules", ".hermes.md"})
_SKILL_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_APPROVE_RE = re.compile(r"v?(\d+)\s+([0-9a-f]{12,64})")
_STORES: dict[Path, ProposalStore] = {}


def _store() -> ProposalStore:
    state_dir = get_hermes_home() / "learn" / "proposals"
    return _STORES.setdefault(state_dir, ProposalStore(state_dir))


def _project_root() -> str:
    """The session's project, through the same cwd ladder the file tools and context files read (a
    gateway's process cwd and env are not the session's workspace)."""
    if not _local_workspace():
        return "<non-local>"  # withdraw any prior approval without inspecting controller paths
    from agent.runtime_cwd import resolve_agent_cwd
    from agent.skill_utils import find_project_root
    return str(find_project_root() or resolve_agent_cwd().resolve())


def _target(scope: ProposalScope, kind: LessonKind, destination: str) -> Path:
    """Trusted resolution of a model-chosen destination; anything else is refused."""
    if not _local_workspace() or scope.project == "<non-local>":
        raise ProposalError(_LOCAL_ONLY)
    if kind is LessonKind.RULE and destination in RULE_FILES:
        return Path(scope.project) / destination
    if kind is LessonKind.SKILL and _SKILL_NAME.fullmatch(destination):
        return save.skill_md_path(destination)
    raise ProposalError(f"{kind.value} destination {destination!r} cannot be saved from a proposal")


def _reader(scope: ProposalScope):
    def read(kind: LessonKind, destination: str) -> Current:
        return save.bind(_target(scope, kind, destination))
    return read


MAX_OVERLAP_SOURCES = 1000


def _trusted_sources(scope: ProposalScope) -> list[tuple[str, str, str]]:
    """``(label, location, text)`` of the project's existing instruction files and the installed
    skills, read by Hermes (never the model) for the overlap check; unreadable ones are skipped."""
    from agent.skill_utils import get_all_skills_dirs
    from tools.skill_manager_tool import _iter_skill_dirs
    found: list[tuple[str, Path]] = [(name, Path(scope.project) / name) for name in sorted(RULE_FILES)]
    for root in get_all_skills_dirs():
        if root.exists():
            found += [(f"skill {d.name}", d / "SKILL.md") for d in _iter_skill_dirs(root)]
    out = []
    for label, path in found[:MAX_OVERLAP_SOURCES]:
        try:
            current = save.bind(path)
        except (OSError, ProposalError):
            continue
        if current.text:
            out.append((label, current.location, current.text))
    return out


def _reviewer(scope: ProposalScope):
    """Hermes' own overlap decision per change: a full duplicate of a trusted source is held back."""
    sources = _trusted_sources(scope)

    def review(change: StagedChange) -> tuple[str, bool]:
        finding = overlap.check(change.before, change.after,
                                ((label, text) for label, where, text in sources if where != change.location))
        return finding.note, finding.duplicate
    return review


def _applier(scope: ProposalScope):
    """All-or-nothing writer (``agent.learn.save``): every target re-resolved and re-verified against
    its reviewed location and bytes at write time, skill targets through the skill_manage content
    gates, any failure rolled back."""
    def apply(changes: tuple[StagedChange, ...]) -> None:
        save.apply_all([
            save.Target(_target(scope, c.kind, c.destination), c.before, c.after, c.creates, c.location, c.state,
                        skill=c.destination if c.kind is LessonKind.SKILL else None)
            for c in changes], session_id=scope.session_id)
    return apply


def _format_view(view: ProposalView) -> str:
    rows = [f"Proposal v{view.version} (digest {view.digest[:12]}): nothing has been written.", ""]
    for n, lesson in enumerate(view.lessons, 1):
        where = f"{lesson.kind.value} -> {lesson.destination}" if lesson.kind is not LessonKind.SKIP else "skip"
        rows.append(f"{n}. {where}: {lesson.reason} (evidence: {lesson.evidence})")
        if n <= len(view.notes) and view.notes[n - 1]:
            rows.append(f"   Hermes overlap check: {view.notes[n - 1]}")
    for change, diff in zip(view.changes, view.diffs, strict=True):
        # Unchanged context can itself contain a closing Markdown fence.
        width = max((len(run) for run in re.findall(r"`{3,}", diff)), default=2) + 1
        fence = "`" * width
        rows += ["", f"Saves to {change.location}", f"{fence}diff", diff.rstrip("\n"), fence]
    rows += ["", f"Save exactly this: /learn --approve v{view.version} {view.digest[:12]}",
             "Ask for changes: /learn --revise <what to change>"]
    return "\n".join(rows)


def render_review(agent: Any, answer: Any) -> Any:
    """Stage a review turn's JSON answer as the pending proposal and show its exact diffs.

    Any revision, even an invalid one, withdraws the previous proposal so it can no longer be saved."""
    if active_mode(agent) is None or not isinstance(answer, str) or not answer:
        return answer
    turn = _active.get()
    if turn is None:
        return "Proposal context expired. Nothing was written."
    _, scope, generation = turn
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer.strip())
    try:
        view = _store().stage(scope, json.loads(text), _reader(scope), generation=generation,
                              review=_reviewer(scope))
    except ValueError as exc:  # JSONDecodeError and ProposalError
        logger.info("learn proposal not staged (session=%s): %s", scope.session_id, exc)
        _store().discard(scope, generation=generation)
        return f"{answer}\n\nProposal not staged: {exc}. Nothing was written and no earlier proposal can be saved."
    return _format_view(view)


def approve_command(session_id: str, arg: str) -> str:
    """``/learn --approve v<N> <digest>``: the user's consent to save exactly the reviewed version."""
    if not _local_workspace():
        return _LOCAL_ONLY
    match = _APPROVE_RE.fullmatch(arg.strip())
    if not match:
        return "Usage: /learn --approve v<N> <digest> (both are printed under the proposal)."
    store = _store()
    scope = store.scope_for_session(session_id)
    view = store.pending(scope) if scope else None
    if scope is None or view is None:
        return "No pending /learn proposal in this session. Nothing was written."
    version, prefix = int(match.group(1)), match.group(2)
    digest = view.digest if view.digest.startswith(prefix) else prefix
    try:
        changes = store.approve(scope, version, digest, _reader(scope), _applier(scope))
    except save.IncompleteRestore as exc:
        return f"Save failed and some changes could not be undone: {exc}"
    except ProposalError as exc:
        return f"Not saved: {exc}. Nothing was written."
    saved = ", ".join(c.location for c in changes) or "nothing (no lesson needed a change)"
    return f"Saved Proposal v{version}: {saved}"
