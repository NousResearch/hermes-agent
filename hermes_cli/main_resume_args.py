"""``hermes chat`` session-argument steps split out of ``hermes_cli.main``: ``--in DIR``, ``--resume
@claude/@codex`` imports, and recreating a removed ``--tui -w`` worktree a resumed session needs (N8)."""

import os
import re
import sys
from dataclasses import dataclass
from typing import Optional

from persistence.conversation.search import SearchSort


def apply_in_dir(args) -> None:
    """--in DIR: chdir first so workspace-scoped lookups key off DIR; pins the session there."""
    in_dir = getattr(args, "in_dir", None)
    if not in_dir:
        return
    # Git Bash / MSYS hands us POSIX-style paths (`--in ~` → `/c/Users/x`);
    # translate drive-root spellings to native Windows form. No-op elsewhere.
    from terminal_backends.local import _msys_to_windows_path

    _target_dir = os.path.abspath(os.path.expanduser(_msys_to_windows_path(in_dir)))
    if not os.path.isdir(_target_dir):
        print(f"Error: --in directory not found: {in_dir}")
        sys.exit(1)
    try:
        os.chdir(_target_dir)
    except OSError as e:
        print(f"Error: cannot enter --in directory {in_dir}: {e}")
        sys.exit(1)
    # Every cwd consumer (resolve_agent_cwd -> Codex app-server thread cwd, the
    # terminal tool, context-file discovery) prefers TERMINAL_CWD over the process
    # cwd, so a value inherited from a parent surface, the shell or .env outlives
    # this chdir and re-homes the session in the old directory (#106220). Refresh
    # it. An unset variable stays unset: the backends then derive from the new
    # process cwd (local exports it at cli import, docker mounts it, ssh and
    # container backends keep their own remote/sandbox default).
    if os.environ.get("TERMINAL_CWD", "").strip():
        from hermes_cli.terminal_env import claim_session_cwd
        claim_session_cwd(_target_dir)
    args.no_restore_cwd = True


def import_foreign_resume(args) -> None:
    """--resume @claude / @codex: import a foreign session and resume it."""
    _resume_foreign = getattr(args, "resume", None)
    if not (isinstance(_resume_foreign, str) and _resume_foreign.strip().lower() in ("@claude", "@codex")):
        return
    from hermes_cli.foreign_sessions import import_foreign_session, pick_foreign_session

    _picked = pick_foreign_session(_resume_foreign.strip().lower().lstrip("@"))
    if _picked is None:
        sys.exit(1)
    try:
        _imported_id = import_foreign_session(_picked.source, _picked.path)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)
    print(f"✓ Imported as {_imported_id} — resuming it now.")
    print(f"  (later: hermes --resume {_imported_id})")
    args.resume = _imported_id


@dataclass(frozen=True, slots=True)
class PullRequestRef:
    """A pull/merge request, as precise as the user gave it: a full URL pins provider, host,
    repository (``owner/name``, GitLab subgroups included) and number; ``owner/name#N`` leaves the
    host open; ``#N`` names only the number."""

    number: int
    repo: Optional[str] = None
    host: Optional[str] = None
    kind: str = "pull"  # URL path segment: ``pull`` (GitHub style) or ``merge_requests`` (GitLab)

    @property
    def provider(self) -> str:
        return "gitlab" if self.kind == "merge_requests" else "github"

    @property
    def label(self) -> str:
        if self.host and self.repo:
            segment = "-/merge_requests" if self.provider == "gitlab" else self.kind
            return f"https://{self.host}/{self.repo}/{segment}/{self.number}"
        return f"{self.repo or ''}#{self.number}"

    def covers(self, found: "PullRequestRef") -> bool:
        """``found`` (always a full URL) is the request this reference names."""
        return (self.number == found.number
                and (self.repo is None or self.repo.lower() == (found.repo or "").lower())
                and (self.host is None or (self.host.lower() == (found.host or "").lower()
                                           and self.kind == found.kind)))


_PR_URL = re.compile(r"https?://(?P<host>[\w.-]+(?::\d+)?)/(?P<repo>[\w.-]+(?:/[\w.-]+)+?)/(?:-/)?"
                     r"(?P<kind>pull|merge_requests)/(?P<number>\d+)(?!\d)", re.IGNORECASE)
_PR_SHORT = re.compile(r"(?:(?P<repo>[\w.-]+/[\w.-]+)?#)?(?P<number>\d+)")


def _ref_from_url(match: re.Match) -> PullRequestRef:
    return PullRequestRef(int(match["number"]), match["repo"], match["host"], match["kind"].lower())


def parse_pull_request_ref(text: str) -> Optional[PullRequestRef]:
    """A PR/MR URL, ``owner/name#N``, ``#N`` or a bare number → its reference; anything else → None."""
    value = (text or "").strip()
    match = _PR_URL.match(value)
    if match and value[match.end():][:1] in ("", "/", "?", "#"):  # .../pull/42/files, ...?w=1 too
        return _ref_from_url(match)
    if match := _PR_SHORT.fullmatch(value):
        return PullRequestRef(int(match["number"]), match["repo"])
    return None


@dataclass(frozen=True, slots=True)
class PullRequestChat:
    """The newest chat in this profile that names one pull request."""

    ref: PullRequestRef
    session_id: str
    title: str
    last_seen: float


def find_pull_request_chats(store, ref: PullRequestRef) -> list[PullRequestChat]:
    """One entry per distinct pull request ``ref`` covers, newest mention first, from this profile's
    own message search (archived chats included). Local only: no network call, no checkout."""
    prefix = f"{ref.repo}/" if ref.repo else ""
    kinds = [ref.kind] if ref.host else ["pull", "merge_requests"]
    tails = [f"{prefix}{'-/' if kind == 'merge_requests' and prefix else ''}{kind}/{ref.number}" for kind in kinds]
    newest: dict[PullRequestRef, tuple[float, str]] = {}
    for tail in tails:
        for hit in store.search.search_messages(f'"{tail}"', limit=200, sort=SearchSort.NEWEST,
                                                fields=("session_id", "snippet", "timestamp")):
            text = (hit.snippet or "").replace(">>>", "").replace("<<<", "")
            for match in _PR_URL.finditer(text):
                found = _ref_from_url(match)
                if hit.session_id and ref.covers(found) and (hit.timestamp or 0) > newest.get(found, (-1.0, ""))[0]:
                    newest[found] = (hit.timestamp or 0, hit.session_id)
    chats = []
    for found, (seen, session_id) in newest.items():
        record = store.sessions.get(session_id)
        chats.append(PullRequestChat(found, session_id, (record.title if record else None) or session_id, seen))
    return sorted(chats, key=lambda chat: chat.last_seen, reverse=True)


@dataclass(frozen=True, slots=True)
class PullRequestResume:
    """Where a PR reference leads: the chat's session id, or None with the lines saying why not."""

    session_id: Optional[str]
    lines: tuple[str, ...] = ()


def resolve_pull_request_resume(store, value: str, *, pick=None) -> Optional[PullRequestResume]:
    """``value`` as a pull request → the chat that worked on it. None when ``value`` is not a PR
    reference, or is a bare number no chat names as one (the caller's "Session not found" stands).
    A reference several repositories share goes to ``pick(title, labels) -> index | None`` when
    given; otherwise the result lists every match so the user can repeat it with a full URL."""
    from agent.i18n import t

    ref = parse_pull_request_ref(value)
    if ref is None:
        return None
    chats = find_pull_request_chats(store, ref)
    if len(chats) == 1:
        return PullRequestResume(chats[0].session_id)
    if not chats:
        if value.strip().isdigit():
            return None
        return PullRequestResume(None, (t("cli.commands.resume.pr_not_found", ref=ref.label),
                                        t("cli.commands.resume.not_found_hint")))
    labels = [f"{chat.ref.label}  ·  {chat.title}" for chat in chats]
    if pick is not None:
        index = pick(t("cli.commands.resume.pr_pick_title", ref=ref.label), labels)
        return PullRequestResume(None if index is None else chats[index].session_id)
    return PullRequestResume(None, (t("cli.commands.resume.pr_ambiguous", ref=ref.label),
                                    *(f"  {label}" for label in labels)))


def pull_request_resume(value: str, pick=None) -> Optional[PullRequestResume]:
    """:func:`resolve_pull_request_resume` over the current profile's store, the chosen session
    projected to its live compression tip; None when ``value`` is no PR reference."""
    if parse_pull_request_ref(value) is None:
        return None
    from hermes_cli.main import _session_db
    with _session_db() as db:
        store = db.persistence
        found = resolve_pull_request_resume(store, value, pick=pick)
        if found is not None and found.session_id:
            return PullRequestResume(store.lineage.tip(found.session_id) or found.session_id)
        return found
    return None


def resolve_pull_request_arg(value: str) -> Optional[str]:
    """``--resume <pull request>`` → that chat's session id. Several repositories with that PR number
    ask which one on a terminal; a miss or an unanswered ambiguity exits 1."""
    pick = None
    if sys.stdin.isatty() and sys.stdout.isatty():
        from hermes_cli.curses_ui import curses_single_select as pick
    found = pull_request_resume(value, pick)
    if found is None or found.session_id:
        return None if found is None else found.session_id
    for line in found.lines:
        print(line, file=sys.stderr)
    sys.exit(1)


def recreate_resumed_tui_worktree(args) -> None:
    """A resumed session whose frozen cwd is a ``-w`` / ``--tui -w`` tree that quit removed gets that
    tree back before attaching, or the owner refuses every turn ``workspace_unavailable`` (N8)."""
    if not getattr(args, "resume", None) or getattr(args, "worktree", False):
        return
    from hermes_cli.session_worktree import restore
    tree = restore(args.resume)
    if tree:
        print(f"↪ recreated the session's worktree: {tree}")
