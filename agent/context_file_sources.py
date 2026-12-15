"""Per-file manifest of the context/instruction files behind the ``/context`` "Rules" figure.

Read-only: enumerates the same candidates ``build_context_files_prompt`` loads (through
``agent.prompt_builder.discover_context_files`` — one discovery walk, so the listing cannot drift from the
prompt) and reports, per file, its size and whether it was loaded, truncated over the context-file cap,
shadowed by a higher-priority context type, blocked by the injection scan (or, for the user's own SOUL.md,
flagged but loaded), empty/unreadable, skipped by the containment check, or suppressed by the install-tree guard. Nothing here builds a prompt or touches the truncation-warning ContextVar, so it
is free of cache impact.

For a live agent the manifest is the record taken when its prompt was built (``record_loaded_context_sources``)
plus every nested hint file the session pulled in on first touch (``SubdirectoryHintTracker.loaded_sources``),
reconciled against disk: a loaded file edited since is ``changed`` (the session keeps the copy it loaded) and
one that appeared after the build is ``added`` (never loaded); each loaded file is re-read at its own path, so
one shadowed by a later override still reads as loaded and one gone, emptied or unreadable says which.
Entries carry a content digest, never content.

Approximations (the manifest re-derives, it does not re-render): the truncation check sizes the raw
``## label`` section, so a .hermes.md whose YAML frontmatter the builder strips can read a few chars larger
here, and the AGENTS.md directory-chain cap (applied to the merged chain after per-file caps) is not modelled.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agent import prompt_builder as _pb
from agent.model_metadata import estimate_tokens_rough

logger = logging.getLogger(__name__)

# status -> (glyph, note shown after the token count; "" = none)
_STATUS_DISPLAY = {
    "loaded": ("✓", ""),
    "truncated": ("◐", "truncated — over context_file_max_chars"),
    "shadowed": ("○", "not loaded — higher-priority context type wins"),
    "blocked": ("✗", "not loaded — blocked by the prompt-injection scan"),
    "flagged": ("⚠", "loaded — matched prompt-injection pattern(s); review the file"),
    "empty": ("○", "not loaded — empty file"),
    "unreadable": ("✗", "not loaded — could not be read"),
    "skipped": ("✗", "not loaded — resolves outside the project or to a protected file"),
    "suppressed": ("○", "not loaded — cwd fell back to the Hermes install tree"),
    "changed": ("◑", "loaded — changed on disk since; this session keeps the loaded copy"),
    "added": ("○", "not loaded — appeared after this session's prompt was built"),
    "duplicate": ("○", "not loaded — same content already loaded"),
    "deleted": ("◑", "loaded — deleted on disk since; this session keeps the loaded copy"),
    "emptied": ("◑", "loaded — now empty on disk; this session keeps the loaded copy"),
    "unreadable_now": ("◑", "loaded — can't be read on disk now; this session keeps the loaded copy"),
    "unrecorded": ("?", "on disk now — this resumed prompt was built earlier, what it loaded is unknown"),
}

_LOADED_STATUSES = frozenset({"loaded", "truncated", "flagged", "changed", "deleted", "emptied", "unreadable_now"})

# Why a startup file is in the prompt, by discovery type (``prompt_builder._CONTEXT_FILE_CANDIDATES``).
_STARTUP_REASONS = {
    "hermes_md": "nearest .hermes.md up to the git root", "agents_md": "AGENTS.md chain, git root to cwd",
    "claude_md": "CLAUDE.md in cwd", "cursorrules": "cursor rules in cwd", "soul": "profile identity",
}


def content_digest(content: str) -> str:
    """Short sha256 of a context file's text: identifies the loaded revision without carrying its content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:12] if content else ""


def _entry(label: str, path: Path, content: str, status: str, kind: str = "") -> dict[str, Any]:
    return {
        "label": label, "path": str(path), "chars": len(content), "est_tokens": estimate_tokens_rough(content),
        "loaded": status in _LOADED_STATUSES, "status": status,
        "digest": content_digest(content), "scope": "startup", "reason": _STARTUP_REASONS.get(kind, ""),
    }


def _empty_status(path: Path) -> str:
    """A file the builder read as "" is either genuinely empty or unreadable (permissions, timeout)."""
    try:
        return "unreadable" if path.stat().st_size > 0 else "empty"
    except OSError:
        return "unreadable"


def _loaded_status(content: str, rendered_len: int, max_chars: int, user_authored: bool = False) -> str:
    """Same scan the builder runs (``_scan_context_content``): a hit replaces a project file with a BLOCKED
    marker; the user's own SOUL.md (*user_authored*) still loads and is reported as ``flagged``."""
    if _pb._scan_for_threats(content.lstrip("\ufeff"), scope="context"):
        return "flagged" if user_authored else "blocked"
    return "truncated" if rendered_len > max_chars else "loaded"


def list_context_file_sources(
    cwd: Optional[str] = None, context_length: Optional[int] = None, allow_install_tree_fallback: bool = False,
    home_override: Path | None = None, skip_soul: bool = False,
) -> list[dict[str, Any]]:
    """One dict per context file Hermes considered, in the builder's priority order.

    Same signature semantics as ``build_context_files_prompt`` (``cwd=None`` → launch dir, install-tree guard
    unless *allow_install_tree_fallback*). Keys: ``label``, ``path``, ``chars``, ``est_tokens``, ``loaded``
    and ``status`` ∈ loaded / truncated / flagged / shadowed / blocked / empty / unreadable / skipped / suppressed.
    """
    cwd_path = _pb._context_cwd_path(cwd)
    max_chars = _pb._get_context_file_max_chars(context_length)
    suppressed = cwd_path is not None and _pb._project_context_suppressed(cwd, cwd_path, allow_install_tree_fallback)
    sources: list[dict[str, Any]] = []
    winner: Optional[str] = None
    for kind, label, path, content in _pb.discover_context_files(cwd_path) if cwd_path is not None else ():
        if content is None:  # refused by containment; stat would follow the link to the refused target
            content, status = "", "skipped"
        elif not content:
            status = _empty_status(path)
        elif suppressed:
            status = "suppressed"
        elif winner in (None, kind):
            winner = kind
            # The builder caps the rendered ``## label`` section, not the raw file.
            status = _loaded_status(content, len(f"## {label}\n\n{content}"), max_chars)
        else:
            status = "shadowed"
        sources.append(_entry(label, path, content, status, kind))

    if not skip_soul:
        home = Path(home_override) if home_override is not None else _pb.get_hermes_home()
        soul_path = home / "SOUL.md"
        if _pb._exists_or_denied(soul_path):
            content = _pb._read_context_file(soul_path) or ""  # None only with a containment root
            status = (_loaded_status(content, len(content), max_chars, user_authored=True) if content
                      else _empty_status(soul_path))
            sources.append(_entry("SOUL.md", soul_path, content, status, "soul"))
    return sources


def _disk_sources_for_agent(agent: Any) -> list[dict[str, Any]]:
    """The manifest as disk reads now, resolved exactly like ``agent.system_prompt._context_files_part``
    (session cwd, install-tree policy per platform, the agent's own profile home)."""
    from agent.runtime_cwd import resolve_context_cwd
    from agent.system_prompt import _agent_home
    launch_artifact = getattr(agent, "_context_cwd_is_launch_artifact", False)
    cwd = resolve_context_cwd(include_session_override=not launch_artifact)
    ctx_len = getattr(getattr(agent, "context_compressor", None), "context_length", None)
    return list_context_file_sources(
        cwd=str(cwd) if cwd is not None else None, context_length=ctx_len if isinstance(ctx_len, int) else None,
        allow_install_tree_fallback=getattr(agent, "platform", None) in ("cli", "tui"), home_override=_agent_home(agent),
    )


def _pinned(sources: list[dict[str, Any]], built: dict[str, str]) -> list[dict[str, Any]]:
    """Pin the listing to the text the build put in the prompt (``prompt_builder.capture_loaded_context``):
    a save between the build and this listing must not swap in the new revision's digest, size or status."""
    out = []
    for src in sources:
        text = built.get(src["path"])
        if text is None:
            out.append({**src, "status": "added", "loaded": False} if src.get("loaded") else src)
            continue
        status = src["status"] if src.get("loaded") or src["status"] == "blocked" else "loaded"
        out.append({**src, "chars": len(text), "est_tokens": estimate_tokens_rough(text),
                    "digest": content_digest(text), "status": status, "loaded": status != "blocked"})
    listed = {src["path"] for src in sources}
    out += [_entry(Path(path).name, Path(path), text, "loaded") for path, text in built.items() if path not in listed]
    return out


def record_loaded_context_sources(agent: Any, built: Optional[dict[str, str]] = None) -> None:
    """Remember which context files this agent's prompt was just built from (called by the prompt build with
    the ``{path: text}`` it captured). In-memory only: nothing reaches the prompt; a failure leaves
    ``/context`` on its disk-read fallback."""
    if getattr(agent, "skip_context_files", False):
        return
    try:
        sources = _disk_sources_for_agent(agent)
        agent._context_sources_at_load = _pinned(sources, built) if built is not None else sources
    except Exception:  # health: allow BLE001 -- observability must never break a prompt build
        logger.debug("could not record loaded context sources", exc_info=True)


def forget_loaded_context_sources(agent: Any) -> None:
    """Session boundary (``/new``, ``/resume`` on the same agent): the next chat reports only what
    it loads itself. Its prompt is rebuilt (and re-recorded) at its first turn; nested hints re-arm."""
    agent._context_sources_at_load = None
    tracker = getattr(agent, "_subdirectory_hints", None)
    if hasattr(tracker, "reset_session"):
        tracker.reset_session()


def carry_loaded_context_sources(agent: Any) -> Callable[[Any], None]:
    """``/branch``: the branch copies this chat's transcript and prompt, so it keeps what they loaded. Returns
    ``apply(target)``, which puts the record (startup and nested) on *target* after its session reset; nested
    rules already injected are not offered again. Nothing is shared with the source agent."""
    recorded = getattr(agent, "_context_sources_at_load", None)
    recorded = [dict(src) for src in recorded] if isinstance(recorded, list) else None
    tracker = getattr(agent, "_subdirectory_hints", None)
    state = tracker.loaded_state() if hasattr(tracker, "loaded_state") else None

    def apply(target: Any) -> None:
        target._context_sources_at_load = recorded
        target_tracker = getattr(target, "_subdirectory_hints", None)
        if state is not None and hasattr(target_tracker, "adopt_loaded_state"):
            target_tracker.adopt_loaded_state(state)
    return apply


def _digest_now(path: Path) -> str:
    """What *path* holds now, read like its loader read it (stripped text): its digest, or ``missing`` /
    ``empty`` / ``unreadable`` (permissions, undecodable bytes, a read timeout)."""
    try:
        text = _pb._read_text_with_timeout(path)
    except FileNotFoundError:
        return "missing"
    except (OSError, UnicodeDecodeError, ValueError):
        return "unreadable"
    if text is None:
        return "unreadable"
    return content_digest(text.strip()) or "empty"


_DRIFT_STATUS = {"missing": "deleted", "empty": "emptied", "unreadable": "unreadable_now"}


def _drift(src: dict[str, Any]) -> dict[str, Any]:
    """A loaded entry against its own path now (never against discovery, which can stop before it): ``deleted``
    / ``emptied`` / ``unreadable_now`` / ``changed``, else as loaded."""
    if not src.get("loaded"):
        return src
    now = _digest_now(Path(src["path"]))
    if now in _DRIFT_STATUS:
        return {**src, "status": _DRIFT_STATUS[now]}
    return {**src, "status": "changed"} if now != src.get("digest") else src


def _reconciled(recorded: list[dict[str, Any]], now: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """*recorded* (load time) re-checked path by path; a file disk shows with content the record never saw
    (an override written later, say) is ``added``."""
    out = [_drift(src) for src in recorded]
    seen = {src["path"] for src in recorded}
    out += [{**src, "status": "added", "loaded": False} for src in now if src["path"] not in seen and src["chars"]]
    return out


def context_file_sources_for_agent(agent: Any) -> list[dict[str, Any]]:
    """The manifest for a live agent: the load-time record (startup files, then nested files loaded on first
    touch) reconciled against disk. With no record but a prompt already in hand (a resumed session reusing
    its stored prompt) the disk read is reported as ``unrecorded``: what that prompt loaded is unknown."""
    if getattr(agent, "skip_context_files", False):
        return []
    now = _disk_sources_for_agent(agent)
    recorded = getattr(agent, "_context_sources_at_load", None)
    if isinstance(recorded, list):
        sources = _reconciled(recorded, now)
    elif getattr(agent, "_cached_system_prompt", None):
        sources = [{**src, "status": "unrecorded"} if src.get("loaded") else src for src in now]
    else:
        sources = now  # not built yet: the disk read is what the first build will load
    tracker = getattr(agent, "_subdirectory_hints", None)
    return sources + [_drift(src) for src in getattr(tracker, "loaded_sources", ())]


def render_context_file_lines(sources: list[dict[str, Any]]) -> list[str]:
    """Plain-text ``Context files`` block for ``/context``; [] when nothing was found."""
    if not sources:
        return []
    width = max(len(str(src.get("label") or "")) for src in sources)
    lines = ["Context files"]
    for src in sources:
        glyph, note = _STATUS_DISPLAY.get(str(src.get("status") or ""), ("•", ""))
        if src.get("scope") == "subdirectory" and src.get("loaded"):
            note = f"{note}; " if note else ""
            note += str(src.get("reason") or "loaded on first touch")
        if src.get("loaded") and src.get("digest"):
            note = f"{note} · " if note else ""
            note += f"sha256:{str(src['digest'])[:8]}"
        suffix = f"  ({note})" if note else ""
        lines.append(f"{glyph} {src.get('label') or ''!s:<{width}} ~{int(src.get('est_tokens') or 0):>9,} tokens{suffix}")
    return lines
