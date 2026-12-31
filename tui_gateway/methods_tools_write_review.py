"""/memory and /skills write-approval review for ``command.dispatch`` (``methods_tools``).

Bodies are rebound onto server.py's globals (method_ctx.bind_module) and reference them bare.
"""

from __future__ import annotations

import contextlib

from .method_ctx import bind_module

# The review surface (pending / approve / reject / diff / approval) is owned by the shared handler
# hermes_cli/write_approval_commands.handle_pending_subcommand, which the classic CLI and the
# messaging gateway already reach. Desktop/TUI clients normally get it through slash.exec ->
# _SlashWorker (a private HermesCLI), but command.dispatch is their FALLBACK stage — with no
# route here, a failed worker turned every /memory into the routing refusal "not a quick/
# plugin/bundle/skill command: memory", so staged writes had no review path at all.
#
# The store must resolve under the SAME home as the command, which is why these run inside the
# dispatcher's `_session_home_scope(session)` block: `load_on_disk_store()` reads the profile's
# MEMORY.md/USER.md and its memory char limits (see the scope note on `_session_home_scope`,
# #110695).
_MEMORY_USAGE = ("Unknown /memory subcommand. "
                 "Use: pending, approve <id>, reject <id>, approval <on|off>.")
_SKILLS_USAGE = ("Unknown /skills subcommand here. "
                 "Use: pending, approve <id>, reject <id>, diff <id>, approval <on|off>. "
                 "(Search/install/browse are terminal-side.)")


def _pending_subcommand_store(session):
    """Memory store for the session's own profile: the live agent's store when there is one, else a
    freshly loaded on-disk store — mirroring cli.py's /memory handler and the gateway's (Desktop/TUI
    sessions have no long-lived agent store). ``None`` when even that fails, which the shared handler
    reports as "memory store unavailable" instead of claiming the write was applied."""
    if session:
        with contextlib.suppress(Exception):
            store = getattr(session.get("agent"), "_memory_store", None)
            if store is not None:
                return store
    with contextlib.suppress(Exception):
        return _tools_mod("tools.memory_tool").load_on_disk_store()  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    return None


def _write_approval_mode_setter(subsystem: str):
    """Persist ``<subsystem>.write_approval`` into the SESSION's profile config (this runs inside
    ``_session_home_scope``, so ``_write_config_key`` writes the right profile's config.yaml)."""
    return lambda enabled: _write_config_key(f"{subsystem}.write_approval", bool(enabled))


def _run_pending_review(rid, subsystem: str, arg: str, session, *, unknown: str):
    from hermes_cli.write_approval_commands import handle_pending_subcommand
    from approval import write_approval as wa
    out = handle_pending_subcommand(
        subsystem, (arg or "").split(),
        memory_store=_pending_subcommand_store(session) if subsystem == wa.MEMORY else None,
        set_mode_fn=_write_approval_mode_setter(subsystem))
    return _exec_out(rid, out if out is not None else unknown)  # ty: ignore[unresolved-reference]  # method_ctx binds server globals


def _is_skills_review(arg) -> bool:
    """Whether ``/skills <arg>`` is the staged-write review, by the registry-declared slice
    (``CommandDef("skills", desktop_subcommands=...)`` in hermes_cli/commands.py)."""
    sub = (arg or "").split()
    allowed = getattr(_tools_mod("hermes_cli.commands").resolve_command("skills"), "desktop_subcommands", None) or ()  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    return bool(sub) and sub[0].lower() in allowed


def _hosted_review_refusal(name: str, arg, *, slash_worker: bool = False) -> str | None:
    """Why this caller may not review staged writes: a hosted caller's are not this host's. Asked before any
    stage, so neither the profile's config nor its pending writes are read."""
    if name == "memory":
        return _tools_mod("tools.context").host_feature_refusal("builtin_memory", "/memory")  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    if name != "skills":
        return None
    if slash_worker:
        from hermes_cli.skills_review import SKILLS_REVIEW_VERBS
        words = arg.split(maxsplit=1)
        review = bool(words) and words[0].lower() in SKILLS_REVIEW_VERBS
    else:
        review = _is_skills_review(arg)
    if review:
        return _tools_mod("tools.context").host_feature_refusal("skills", "/skills")  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
    return None


def _cmd_memory(rid, params, session, name, arg):
    """/memory — review staged memory writes, approve/reject them, toggle the gate."""
    return _run_pending_review(rid, "memory", arg, session, unknown=_MEMORY_USAGE)


def _cmd_skills(rid, params, session, name, arg):
    """/skills write-approval subcommands only; the hub subcommands stay with the slash worker.

    Returns None (falls through to the routing refusal, unchanged behaviour) for anything outside
    the review surface — ``search``/``install``/``browse``/``inspect`` are the CLI skills hub's,
    never a staged-write review."""
    if not _is_skills_review(arg):
        return None
    sub = arg.split()
    from approval import write_approval as wa
    # The gate being off must not strand writes that are already staged (gateway parity): still
    # answer when a pile exists, and point at the toggle when there is nothing to review.
    if (sub[0].lower() not in {"approval", "mode"} and not wa.write_approval_enabled(wa.SKILLS)
            and wa.pending_count(wa.SKILLS) == 0):
        return _exec_out(rid, "Skill write approval is off (skills.write_approval). "  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
                              "Enable it with /skills approval on, then review staged writes "
                              "with /skills pending.")
    return _run_pending_review(rid, "skills", arg, session, unknown=_SKILLS_USAGE)


_REVIEW_BUILTINS = {"memory": _cmd_memory, "skills": _cmd_skills}


def register(server) -> None:
    bind_module(globals(), server)
