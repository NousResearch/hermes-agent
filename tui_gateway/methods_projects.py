"""Projects RPC surface: per-profile multi-folder workspaces, repo discovery, sidebar tree.
Bodies are rebound onto server.py's globals at install (method_ctx.bind_module)."""

from __future__ import annotations

import atexit
import concurrent.futures
import json
import os
import threading

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method


# JSON-RPC error codes: generic failure / id resolved to nothing / invalid argument.
_E_PROJECTS, _E_NO_PROJECT, _E_PROJECT_ARG = 5061, 5062, 5063


class _NoProject(Exception):
    """Raised inside a projects handler when ``params['id']`` resolves to None."""


def _projects_payload(conn) -> dict:
    from hermes_cli import projects_db as pdb
    return {
        "projects": [p.to_dict() for p in pdb.list_projects(conn, include_archived=True)],
        "active_id": pdb.get_active_id(conn)}


def _projects_method(name: str):
    """Register a projects RPC, injecting (pdb, conn) and unifying error mapping; profile-scoped
    so app-global remote mode reads that profile's ``projects.db``."""
    def decorator(fn):
        @method(name)
        @_registry.profile_scoped
        def handler(rid, params: dict) -> dict:
            try:
                from hermes_cli import projects_db as pdb
                with pdb.connect_closing() as conn:
                    return fn(rid, params, pdb, conn)
            except _NoProject:
                return _err(rid, _E_NO_PROJECT, "no such project")
            except ValueError as e:
                return _err(rid, _E_PROJECT_ARG, str(e))
            except Exception as e:
                return _err(rid, _E_PROJECTS, str(e))
        return handler
    return decorator


def _require_project(pdb, conn, params: dict):
    """The project named by ``params['id']`` (or raise ``_NoProject``)."""
    proj = pdb.get_project(conn, str(params.get("id") or ""))
    if proj is None:
        raise _NoProject
    return proj


def _pick(params: dict, *keys: str) -> dict:
    return {k: params.get(k) for k in keys}


def _register_project_mutator(suffix: str, fn_name: str, takes_path: bool, kwargs_of) -> None:
    """``projects.<suffix>``: resolve ``params['id']`` (5062 when missing), call
    ``pdb.<fn_name>(conn, id[, path], **kwargs_of(params))``, answer with the refreshed project."""
    @_projects_method(f"projects.{suffix}")
    def _(rid, params, pdb, conn) -> dict:
        proj = _require_project(pdb, conn, params)
        args = (str(params.get("path") or ""),) if takes_path else ()
        getattr(pdb, fn_name)(conn, proj.id, *args, **kwargs_of(params))
        return _ok(rid, {"project": pdb.get_project(conn, proj.id).to_dict()})


_register_project_mutator(
    "update", "update_project", False,
    lambda p: _pick(p, "name", "description", "icon", "color", "board_slug"))
_register_project_mutator(
    "add_folder", "add_folder", True,
    lambda p: {"label": p.get("label"), "is_primary": bool(p.get("is_primary"))})
_register_project_mutator("remove_folder", "remove_folder", True, lambda p: {})
_register_project_mutator("set_primary", "set_primary", True, lambda p: {})


@_projects_method("projects.list")
def _(rid, params, pdb, conn) -> dict:
    return _ok(rid, _projects_payload(conn))


@_projects_method("projects.get")
def _(rid, params, pdb, conn) -> dict:
    return _ok(rid, {"project": _require_project(pdb, conn, params).to_dict()})


@_projects_method("projects.create")
def _(rid, params, pdb, conn) -> dict:
    pid = pdb.create_project(
        conn, name=str(params.get("name") or ""), folders=params.get("folders") or [],
        **_pick(params, "slug", "primary_path", "description", "icon", "color", "board_slug"))
    if params.get("use"):
        pdb.set_active(conn, pid)
    from hermes_cli.observability.shared_metrics_signals import record_feature_used
    record_feature_used("projects")
    proj = pdb.get_project(conn, pid)
    return _ok(rid, {"project": proj.to_dict() if proj else None})


@_projects_method("projects.archive")
def _(rid, params, pdb, conn) -> dict:
    proj = _require_project(pdb, conn, params)
    (pdb.restore_project if params.get("restore") else pdb.archive_project)(conn, proj.id)
    return _ok(rid, _projects_payload(conn))


@_projects_method("projects.delete")
def _(rid, params, pdb, conn) -> dict:
    pdb.delete_project(conn, _require_project(pdb, conn, params).id)
    return _ok(rid, _projects_payload(conn))  # ty: ignore[unresolved-reference]


@_projects_method("projects.merge_preview")
def _(rid, params, pdb, conn) -> dict:
    from persistence_assembly import open_long_read
    source, target = str(params.get("source") or ""), str(params.get("target") or "")
    # _profile_db / _ok / git_probe are server.py globals this body is rebound onto.
    with _profile_db(params) as db:  # ty: ignore[unresolved-reference]
        if db is None:  # no chat store yet: nothing to move, the plan alone is the preview
            result = {"plan": pdb.plan_merge(conn, source, target).to_dict(), "memberships": []}
        else:
            with open_long_read(db) as reader:
                resolve = git_probe.resolve  # ty: ignore[unresolved-reference]
                result = merge_preview(pdb, conn, reader, source, target, resolve)
    return _ok(rid, result)  # ty: ignore[unresolved-reference]


@_projects_method("projects.merge")
def _(rid, params, pdb, conn) -> dict:
    plan = pdb.merge_projects(
        conn, str(params.get("source") or ""), str(params.get("target") or ""), keep=params.get("keep") or {})
    return _ok(rid, {**_projects_payload(conn), "plan": plan.to_dict()})  # ty: ignore[unresolved-reference]


@_projects_method("projects.unmerge")
def _(rid, params, pdb, conn) -> dict:
    pdb.unmerge_project(conn, str(params.get("id") or ""))
    return _ok(rid, _projects_payload(conn))  # ty: ignore[unresolved-reference]


@_projects_method("projects.filing_suggestions")
def _(rid, params, pdb, conn) -> dict:
    from persistence_assembly import open_long_read
    suggestions: list[dict] = []
    with _profile_db(params) as db:  # ty: ignore[unresolved-reference]
        if db is not None:
            with open_long_read(db) as reader:
                suggestions = filing_review(pdb, conn, reader, git_probe.resolve)  # ty: ignore[unresolved-reference]
    return _ok(rid, {"suggestions": suggestions})  # ty: ignore[unresolved-reference]


@_projects_method("projects.dismiss_filing_suggestion")
def _(rid, params, pdb, conn) -> dict:
    pdb.dismiss_filing_suggestion(conn, str(params.get("session_id") or ""), str(params.get("project_id") or ""))
    return _ok(rid, {"ok": True})  # ty: ignore[unresolved-reference]


@_projects_method("projects.set_active")
def _(rid, params, pdb, conn) -> dict:
    pdb.set_active(conn, _require_project(pdb, conn, params).id if params.get("id") else None)
    return _ok(rid, {"active_id": pdb.get_active_id(conn)})


@_projects_method("projects.for_cwd")
def _(rid, params, pdb, conn) -> dict:
    cwd = _completion_cwd(
        {"cwd": str(params.get("cwd") or "").strip()} if params.get("cwd") else {})
    proj = pdb.project_for_path(conn, cwd)
    return _ok(rid, {
        "project": proj.to_dict() if proj else None, "cwd": cwd,
        "branch": git_probe.branch(cwd)})


def _non_workspace_dirs() -> set[str]:
    """Never-a-workspace dirs: ``/``, the user's home, the dir homes live in, plus both POSIX
    spellings on every host (remote shells hand back Linux paths; promoting one mints a
    catch-all project)."""
    home = os.path.realpath(os.path.expanduser("~"))
    candidates = (os.sep, home, os.path.dirname(home), "/home", "/Users")
    return {os.path.normcase(os.path.realpath(path)) for path in candidates if path}


def _is_repo_junk(root: str) -> bool:
    """A git root never auto-surfaced as a project: a non-workspace dir or anything under
    HERMES_HOME. User-created projects pointing there are still honored."""
    if not root:
        return True
    from hermes_constants import get_hermes_home
    real = os.path.realpath(root)
    hermes_home = os.path.realpath(str(get_hermes_home()))
    return (
        os.path.normcase(real) in _non_workspace_dirs()
        or real == hermes_home
        or real.startswith(hermes_home + os.sep))


def _is_session_cwd_junk(cwd: str) -> bool:
    """A non-git cwd that stays in flat Recents. A DESCENDANT of HERMES_HOME may be an
    intentional prose/data workspace, so only HERMES_HOME itself is excluded here."""
    if not cwd:
        return True
    from hermes_constants import get_hermes_home
    real = os.path.normcase(os.path.realpath(cwd))
    hermes_home = os.path.normcase(os.path.realpath(str(get_hermes_home())))
    return real in _non_workspace_dirs() or real == hermes_home


def _repo_discovery_policy(raw: dict | None = None) -> dict:
    """Return the effective, profile-local Desktop repository scan policy."""
    from hermes_cli.config import DEFAULT_CONFIG
    defaults = DEFAULT_CONFIG["desktop"]
    source = raw if isinstance(raw, dict) else (_load_cfg().get("desktop") or {})
    if not isinstance(source, dict):
        source = {}

    def _get(short: str, long: str):
        return source.get(short, source.get(long, defaults[long]))

    def _paths(short: str, long: str) -> list[str]:
        values = _get(short, long)
        if not isinstance(values, list):
            return list(defaults[long])
        return [v.strip() for v in values if isinstance(v, str) and v.strip()]
    enabled = _get("enabled", "repo_scan_enabled")
    return {
        "enabled": enabled if isinstance(enabled, bool) else defaults["repo_scan_enabled"],
        "roots": _paths("roots", "repo_scan_roots"),
        "exclude_paths": _paths("exclude_paths", "repo_scan_exclude_paths")}


def _resolve_scan_path(raw: str, home: str) -> str:
    return os.path.abspath(os.path.join(home, os.path.expanduser(raw)))


def _repo_discovery_policy_key(policy: dict) -> str:
    home = os.path.expanduser("~")

    def _paths(values: list[str]) -> list[str]:
        return sorted({os.path.normcase(_resolve_scan_path(v, home)) for v in values})
    canonical = {
        "enabled": bool(policy["enabled"]), "roots": _paths(policy["roots"]),
        "exclude_paths": _paths(policy["exclude_paths"])}
    return json.dumps(canonical, sort_keys=True, separators=(",", ":"))


def _repo_discovery_policy_is_default(policy: dict) -> bool:
    from hermes_cli.config import DEFAULT_CONFIG
    return _repo_discovery_policy_key(policy) == _repo_discovery_policy_key(
        _repo_discovery_policy(DEFAULT_CONFIG["desktop"]))


def reconcile_repo_discovery_policy(conn, policy: dict) -> bool:
    """Drop stale cached discovery rows whenever the active repo_scan_* policy changed."""
    from hermes_cli import projects_db as pdb
    return pdb.reconcile_discovered_repos_policy(
        conn,
        _repo_discovery_policy_key(policy),
        preserve_unversioned=_repo_discovery_policy_is_default(policy),
    )


def _scan_discovered_repos_remote(conn, policy: dict) -> bool:
    """Backend-side disk scan of the policy roots into the discovery cache. Best-effort:
    failures log and leave the cache untouched. True only when the scan is authoritative
    (every root walked to completion, cap not hit) — only then is the cache write
    ``replace=True``; a partial/errored scan must MERGE, or a failed refresh blanks the sidebar.

    The desktop's native repo scan only runs on the local filesystem. On a remote gateway connection the
    host must scan its own disk so repos with zero Hermes sessions still appear in the sidebar (#81723).
    Mirrors the desktop's behavior: walk each root (bounded depth), find `.git` directories, record (root,
    label) pairs into the discovery cache.
    See #81723.
    """
    from hermes_cli import projects_db as pdb
    home = os.path.expanduser("~")
    roots = [_resolve_scan_path(r, home) for r in (policy.get("roots") or []) if isinstance(r, str) and r.strip()]
    excludes = [
        os.path.normcase(_resolve_scan_path(ex, home))
        for ex in (policy.get("exclude_paths") or []) if isinstance(ex, str) and ex.strip()]
    pairs: list[tuple[str, str | None]] = []
    seen: set[str] = set()
    authoritative = True

    def _is_excluded(path: str) -> bool:
        norm = os.path.normcase(path)
        return any(
            norm == ex or norm.startswith(ex.rstrip("/\\") + os.sep) for ex in excludes if ex)

    def _walk_error(err: OSError) -> None:
        # `os.walk` drops unreadable directories silently; an unread directory leaves the scan
        # incomplete, so it must merge. Excluded directories are pruned anyway.
        nonlocal authoritative
        if err.filename and _is_excluded(err.filename):
            return
        authoritative = False
        logger.debug(  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
            "discover_repos scan could not read %s", err.filename, exc_info=err)
    for root in roots:
        if not os.path.isdir(root):
            # `os.walk` on a missing root yields nothing; an unmounted volume must not wipe.
            authoritative = False
            logger.debug("discover_repos scan root missing, skipping: %s", root)
            continue
        try:
            for dirpath, dirnames, _filenames in os.walk(root, onerror=_walk_error):
                if _is_excluded(dirpath):
                    dirnames[:] = []
                elif ".git" in dirnames:  # check BEFORE pruning hidden dirs — `.git` is hidden
                    if dirpath not in seen:
                        seen.add(dirpath)
                        pairs.append((dirpath, os.path.basename(dirpath)))
                    dirnames[:] = []  # don't hunt nested repos inside a repo
                else:
                    dirnames[:] = [
                        d for d in dirnames if not d.startswith(".") and d != "node_modules"]
                if len(pairs) >= 500:
                    break
        except Exception:
            authoritative = False
            logger.debug("discover_repos scan failed for root %s", root, exc_info=True)
        if len(pairs) >= 500:  # cap hit: the walk didn't cover the full roots
            authoritative = False
            break
    if pairs or (authoritative and roots):
        try:
            # Callers reconcile to this policy before scanning; if a newer policy's request
            # reconciled while this walk ran, the cache is its and this write is refused.
            pdb.record_discovered_repos(
                conn, pairs, replace=authoritative, policy_key=_repo_discovery_policy_key(policy),
                only_if_current_policy=True)
        except Exception:
            logger.debug("discover_repos cache write failed", exc_info=True)
            authoritative = False
    return authoritative


def _discover_repos_payload(
    db, *, conn=None, backfill: bool = True, include_cached: bool = True, persistence=None) -> list[dict]:
    """Merge cached filesystem-scanned repos with session-derived roots, junk-filtered, with
    session totals. ``backfill`` persists resolved roots onto session rows — kept OFF the
    per-turn tree path and done only on explicit refresh."""
    repos: dict[str, dict] = {}

    def _agg(root: str) -> dict:
        return repos.setdefault(
            root, {"root": root, "label": "", "sessions": 0, "last_active": 0.0})
    with contextlib.nullcontext(persistence) if persistence is not None else _persistence_for(db) as persistence:
        # No handle for a profile whose session store was never initialized (read-only foreign
        # handles never bootstrap it): the scan cache in projects.db is still authoritative.
        cwd_rows = list(persistence.sessions.distinct_session_cwds()) if persistence is not None else []
        # Parallel-warm the per-cwd git probes so a cold first paint doesn't serialize them.
        git_probe.warm_roots(str(r.cwd or "") for r in cwd_rows)
        cwd_to_root: dict[str, str] = {}
        for row in cwd_rows:
            cwd = str(row.cwd or "")
            root = git_probe.common_repo_root(cwd)
            if not root:
                continue
            cwd_to_root[cwd] = root
            if _is_repo_junk(root):
                continue
            agg = _agg(root)
            agg["sessions"] += int(row.sessions or 0)
            agg["last_active"] = max(agg["last_active"], float(row.last_active or 0))
        # A read-only handle (foreign-profile RPC) must not attempt the persistence write: it would
        # raise and be swallowed here, silently dropping the backfill. That profile's own gateway
        # backfills on its own refreshes.
        if backfill and persistence is not None and not persistence.read_only:
            try:
                persistence.sessions.backfill_repo_roots(cwd_to_root)
            except Exception:
                logger.debug("failed to backfill repo roots", exc_info=True)
    if include_cached:
        # `last_seen` is scan time, not user activity — never fold it into `last_active`.
        try:
            from hermes_cli import projects_db as pdb
            with (contextlib.nullcontext(conn) if conn is not None else pdb.connect_closing()) as c:
                for entry in pdb.list_discovered_repos(c):
                    root = str(entry.get("root") or "")
                    if root and not _is_repo_junk(root):
                        agg = _agg(root)
                        if entry.get("label"):
                            agg["label"] = entry["label"]
        except Exception:
            logger.debug("failed to read discovered repo cache", exc_info=True)
    out = sorted(repos.values(), key=lambda r: r["last_active"], reverse=True)
    for r in out:
        r["label"] = r["label"] or os.path.basename(r["root"].rstrip("/\\")) or r["root"]
    return out


# Not user conversations; subagent/compression children are dropped by include_children=False.
# Messaging-platform rows are user conversations, but the desktop lists them in their own
# per-platform Messaging section. With no workspace cwd they would all fall into Home too, so the
# same chat showed twice. Keep in step with MESSAGING_SESSION_SOURCE_IDS in
# apps/desktop/src/lib/session-source.ts: dropping a source the desktop does not render under
# Messaging would hide its rows from the sidebar entirely.
_MESSAGING_SESSION_SOURCES = (
    "telegram", "discord", "slack", "teams", "mattermost", "matrix", "signal", "whatsapp",
    "whatsapp_cloud", "bluebubbles", "photon", "homeassistant", "email", "sms", "irc", "line",
    "simplex", "buzz", "ntfy", "raft", "webhook", "api_server", "googlechat", "google_chat",
    "weixin", "wecom", "qqbot", "yuanbao", "dingtalk", "feishu",
)
_PROJECT_TREE_EXCLUDED_SOURCES = ["cron", "kanban", "oneshot", *_MESSAGING_SESSION_SOURCES]


def _project_tree_row(entry) -> dict:
    """Project a session listing entry to the minimal shape the sidebar renders (grouping fields +
    what ``SidebarSessionRow`` reads), minus the heavy columns."""
    s = entry.session
    return {
        "id": s.session_id, "_lineage_root_id": entry.lineage_root_id,
        "_lineage_ids": list(entry.lineage_ids) or None,
        "parent_session_id": s.parent_session_id, "_reset_from": s.reset_from, "_branched_from": s.branched_from,
        **({"fork_after_row_id": s.fork_after_row_id} if s.fork_after_row_id is not None else {}),
        **({"first_branch_message": entry.first_branch_message} if entry.first_branch_message else {}),
        "title": s.title, "title_source": None if s.title_source is None else s.title_source.value, "preview": entry.preview,
        "started_at": s.started_at or 0, "ended_at": s.ended_at, "last_active": entry.last_active or s.started_at or 0,
        "source": s.source, "archived": bool(s.archived), "pinned": bool(s.pinned),
        "message_count": s.message_count or 0, "tool_call_count": s.tool_call_count or 0,
        "input_tokens": s.input_tokens or 0, "output_tokens": s.output_tokens or 0,
        "actual_cost_usd": s.actual_cost_usd, "estimated_cost_usd": s.estimated_cost_usd, "model": s.model,
        "is_active": False, "cwd": s.cwd, "git_branch": s.git_branch, "git_repo_root": s.git_repo_root,
        "project_id": s.project_id}


def _tree_session_entries(
    persistence, session_limit: int | None, *, include_pinned: bool = False, include_preview: bool = True,
):
    """The session list entries the project tree groups (compact: selecting the system-prompt blob
    only to drop it costs tens of MB of reads)."""
    from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
    return persistence.sessions.list_sessions(
        SessionQuery(order=SessionOrder.LAST_ACTIVE, min_message_count=1, include_children=False,
                     exclude_sources=tuple(_PROJECT_TREE_EXCLUDED_SOURCES), include_archived=False,
                     include_pinned=include_pinned),
        SessionWindow(limit=session_limit, offset=0), compact_rows=True, include_preview=include_preview)


def _tree_session_rows(
    persistence, session_limit: int | None, *, include_pinned: bool = False, include_preview: bool = True,
) -> list[dict]:
    return [_project_tree_row(r) for r in _tree_session_entries(
        persistence, session_limit, include_pinned=include_pinned, include_preview=include_preview)]


def _tree_projects(pdb, conn) -> list[dict]:
    """Live projects for ``build_tree``, each with ``merged_ids``: the projects merged into it,
    whose filed chats it now shows."""
    merged: dict[str, list[str]] = {}
    for source_id, target_id in pdb.merge_aliases(conn).items():
        merged.setdefault(target_id, []).append(source_id)
    return [{**p.to_dict(), "merged_ids": merged.get(p.id, [])} for p in pdb.list_projects(conn)]


def merge_preview(pdb, conn, persistence, source: str, target: str, resolve=None) -> dict:
    """Dry run of folding ``source`` into ``target``: the field/folder plan plus every chat whose
    project changes or that sits in either project, from the sidebar's own grouping. Writes nothing."""
    from tui_gateway import project_tree
    plan = pdb.plan_merge(conn, source, target).to_dict()
    before = _tree_projects(pdb, conn)
    sessions = _tree_session_rows(persistence, None, include_pinned=True, include_preview=False)
    memberships = project_tree.membership_changes(
        before, project_tree.projects_after_merge(before, plan), sessions, resolve,
        watch=(plan["source"]["id"], plan["target"]["id"]))
    return {"plan": plan, "memberships": memberships}


def filing_review(pdb, conn, persistence, resolve=None) -> list[dict]:
    """Suggested projects for unfiled chats, matched locally on titles and project names;
    nothing is moved and no transcript is read."""
    return _filing_snapshot(pdb, conn, persistence, resolve)[0]


def _filing_snapshot(pdb, conn, persistence, resolve) -> tuple[list[dict], dict[str, int]]:
    """The review plus each listed chat's ``runtime_revision``, both from ONE session listing: a
    revision read later could already include a move the user made after this review."""
    from tui_gateway import project_tree
    entries = _tree_session_entries(persistence, None, include_pinned=True, include_preview=False)
    review = project_tree.filing_suggestions(
        _tree_projects(pdb, conn), [_project_tree_row(e) for e in entries], pdb.filing_dismissals(conn), resolve)
    return review, {e.session.session_id: e.session.runtime_revision for e in entries}


def filing_choices(pdb, conn, persistence, picks: dict[str, str], resolve=None) -> list[dict]:
    """Validate the user's picks (``{chat id: project id or slug}``) against the current review and
    return one ``{session_id, expected_revision, project_id, project, title}`` per pick. Each chat
    must still be suggested and each project one of ITS candidates (a tie is settled only by the
    user naming one); any bad pick raises ``ValueError`` naming every problem, so nothing is filed."""
    rows, revisions = _filing_snapshot(pdb, conn, persistence, resolve)
    review = {row["id"]: row for row in rows}
    choices, problems = [], []
    for chat, ref in picks.items():
        row, project = review.get(chat), pdb.get_project(conn, ref)
        candidates = {c["project_id"]: c["name"] for c in (row or {}).get("candidates", ())}
        if row is None:
            problems.append(f"{chat} is not an unfiled chat with a suggestion")
        elif project is None or project.id not in candidates:
            problems.append(f"{ref} is not suggested for {chat} (suggested: {', '.join(candidates.values())})")
        else:
            choices.append({"session_id": chat, "expected_revision": revisions[chat],
                            "project_id": project.id, "project": project.name, "title": row["title"]})
    if problems:
        raise ValueError("nothing filed: " + "; ".join(problems))
    return choices


def _project_tree_inputs(
    persistence, session_limit: int | None, *, include_discovered: bool, include_pinned: bool = False,
    include_preview: bool = True,
) -> tuple[list[dict], list[dict], list[dict], str | None]:
    """Gather (sessions, projects, discovered_repos, active_id) for build_tree.
    ``include_discovered`` is the zero-session-repo overview tier; drill-in skips it (and
    the distinct-cwd scan + git probes) on that per-turn path."""
    sessions = _tree_session_rows(
        persistence, session_limit, include_pinned=include_pinned, include_preview=include_preview)
    # Parallel-warm the git cache so build_tree's resolver doesn't cold-probe each cwd in turn.
    git_probe.warm_roots(s["cwd"] for s in sessions if s.get("cwd"))
    from hermes_cli import projects_db as pdb
    policy = _repo_discovery_policy()
    policy_key = _repo_discovery_policy_key(policy)
    with pdb.connect_closing() as conn:
        if include_discovered:
            pdb.reconcile_discovered_repos_policy(
                conn, policy_key, preserve_unversioned=_repo_discovery_policy_is_default(policy))
        projects = _tree_projects(pdb, conn)
        active_id = pdb.get_active_id(conn)
        # backfill stays off the hot tree path — grouping uses the live resolver.
        discovered = []
        if include_discovered:
            discovered = _discover_repos_payload(
                None, conn=conn, backfill=False, include_cached=policy["enabled"], persistence=persistence)
    return sessions, projects, discovered, active_id


def _per_build_memo(fn):
    """``fn`` memoized for one build: ``build_tree`` asks per SESSION, not per path, and each
    check resolves symlinks. Never shared, so concurrent builds can't clear each other's."""
    memo: dict = {}

    def cached(path):
        if path not in memo:
            memo[path] = fn(path)
        return memo[path]
    return cached


def _coalesced_tree_build(key: tuple, build):
    """Run ``build()`` for ``key`` (profile + every arg that shapes the reply), sharing it with
    identical requests that arrive before it starts reading. A request arriving mid-build never
    gets that build (it may predate a write the caller saw): it queues ONE follow-up build that
    every arrival shares until that follow-up starts reading. ``_TREE_BUILD_SLOTS`` caps builds across keys, since parallel
    builds contend for the GIL and finish later than running them in turn."""
    with _TREE_BUILD_LOCK:
        slot = _TREE_BUILDS.setdefault(key, {"queued": None, "running": None})
        future, ahead = slot["queued"], slot["running"]
        leader = future is None
        if leader:
            future = slot["queued"] = concurrent.futures.Future()
    if not leader:
        return future.result()
    if ahead is not None:
        concurrent.futures.wait([ahead])
    _TREE_BUILD_SLOTS.acquire()
    with _TREE_BUILD_LOCK:
        slot["queued"], slot["running"] = None, future
    # Waiters wake only after this build has left the slot and the cap: woken first, a queued
    # follow-up could take the other permit, mark itself running, and then be wiped here.
    try:
        result = build()
    except BaseException as exc:
        _finish_tree_build(key, slot, future)
        future.set_exception(exc)
        raise
    _finish_tree_build(key, slot, future)
    future.set_result(result)
    return result


def _finish_tree_build(key: tuple, slot: dict, future) -> None:
    with _TREE_BUILD_LOCK:
        if slot["running"] is future:
            slot["running"] = None
        if slot["queued"] is None and slot["running"] is None and _TREE_BUILDS.get(key) is slot:
            del _TREE_BUILDS[key]
    _TREE_BUILD_SLOTS.release()


# Tree RPCs run on their own workers: a request waiting for a shared build or a build slot must
# never hold one of the shared RPC pool's workers (session.resume, session.list, ...).
_TREE_RPC_METHODS = frozenset({"projects.tree", "projects.project_sessions"})
_tree_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="tui-tree")
atexit.register(lambda: _tree_pool.shutdown(wait=False, cancel_futures=True))
_TREE_BUILD_LOCK = threading.Lock()
_TREE_BUILDS: dict[tuple, dict] = {}
_TREE_BUILD_CAP = 2
_TREE_BUILD_SLOTS = threading.BoundedSemaphore(_TREE_BUILD_CAP)


def _build_project_tree(
    db, *, preview_limit: int, hydrate: bool, session_limit: int | None, include_discovered: bool, persistence=None,
    only_project_id: str | None = None, include_pinned: bool = False, include_lane_counts: bool = False,
    collect_sessions: dict | None = None, fetched_count_out: list[int] | None = None, include_preview: bool = True,
) -> tuple[dict, str | None]:
    """Gather inputs and run the one authoritative builder. Returns (tree, active_id)."""
    from tui_gateway import project_tree
    with contextlib.nullcontext(persistence) if persistence is not None else _persistence_for(db) as persistence:
        sessions, projects, discovered, active_id = _project_tree_inputs(
            persistence, session_limit, include_discovered=include_discovered, include_pinned=include_pinned,
            include_preview=include_preview)
    if fetched_count_out is not None:
        fetched_count_out[:] = [len(sessions)]
    # build_tree also resolves declared project folders and discovered roots — warm them too.
    git_probe.warm_roots(
        [str(f.get("path") or "") for p in projects for f in (p.get("folders") or [])]
        + [str(r.get("root") or "") for r in discovered])
    tree = project_tree.build_tree(
        projects, sessions, discovered, git_probe.resolve, preview_limit=preview_limit,
        hydrate=hydrate, is_junk_root=_per_build_memo(_is_repo_junk),
        is_junk_cwd=_per_build_memo(_is_session_cwd_junk), exists=_per_build_memo(os.path.isdir),
        only_project_id=only_project_id, include_lane_counts=include_lane_counts,
        collect_sessions=collect_sessions)
    return tree, active_id


def register(server) -> None:
    """Publish this module's helpers + handlers onto ``server``, rebound to its globals."""
    bind_module(globals(), server, skip=("_",))
