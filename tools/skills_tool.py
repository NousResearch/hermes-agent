#!/usr/bin/env python3
"""Skills Tool — list and view skill documents (progressive disclosure). A skill is a directory
holding SKILL.md (YAML frontmatter + instructions) plus optional references/, templates/, assets/,
scripts/. `skills_list` returns name/description only; `skill_view` returns full content and
linked files. Sibling modules (skills_tool_setup / _plugin / _dedup) re-export here."""

import contextvars
import copy
import hashlib
import json
import logging
import os
import sys
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple

from hermes_constants import get_hermes_home
from home_retirement import per_home
from hermes_platform.host.filesystems import MountTableWatch, filesystem_type
from tools.registry import registry, tool_error
from hermes_cli.config import cfg_get
from agent.skill_utils import (
    EXCLUDED_SKILL_DIRS as _EXCLUDED_SKILL_DIRS,
    SKILL_SUPPORT_DIRS as _SKILL_SUPPORT_DIRS,
    is_skill_support_path as _is_skill_support_path,
)
from tools.skills_tool_setup import (
    SkillReadinessStatus, _build_setup_note, _capture_required_environment_variables,
    _get_required_environment_variables, _is_env_var_persisted, _is_remote_env_backend)
from agent import skill_utils
from tools import skill_revocation, skills_tool_plugin
from tools.skills_tool_plugin import (
    MAX_DESCRIPTION_LENGTH, MAX_NAME_LENGTH, _INJECTION_PATTERNS, _fail, _json,
    _mark_background_review_read, _preprocess_skill, _read_skill_text, _safe_frontmatter,
    _serve_plugin_skill, _serve_skill_file, _truncate_description)
from tools.skills_tool_dedup import dedup_skill_view, reset_skill_view_dedup
from tools.gateway_skills import list_gateway_skills, resolve_gateway_skill_view
from tools.skill_provenance import is_background_review
from hermes_cli import plugins
from hermes_cli.profile_env import load_env_file
from utils.path_safety import validate_within_dir

logger = logging.getLogger(__name__)

# Per-session discovery cache: {cache_key: (signature, timestamp, skills_list)}. Signature =
# every catalog directory's mtime and child-dir names, walked like the catalog itself (an install
# under an existing category such as ``mlops/training/`` moves only that dir's mtime) + the disabled
# set (config-only change, no mtime) + platform; the TTL bounds staleness from in-place SKILL.md
# edits, which no directory signature can see.
_SKILLS_CACHE: dict = per_home({})
_SKILLS_CACHE_TTL_SECONDS = 30.0
# Deepest directory the signature descends to below a root (a skill sits at <cat>/<sub>/<skill>/).
_SIGNATURE_MAX_DEPTH = 6


def clear_skills_cache() -> None:
    """Drop the scanned catalog so the next listing re-scans (explicit reloads must not wait out the TTL)."""
    global _PARSE_MEMO_GEN
    _SKILLS_CACHE.clear()
    with _PARSE_MEMO_LOCK:  # a parse already in flight must not republish after this purge
        _PARSE_MEMO_GEN += 1
        _PARSE_MEMO.clear()
        _NAME_STAT_CACHE.clear()
        _DEVICE_STAMPS_TRUSTED.clear()


def _walk_dir_tree_signature(
    root: str, sig: list, depth: int, ancestors: frozenset[tuple[int, int]], rel: str = "",
) -> None:
    """Recursive worker for :func:`_dir_tree_signature` carrying visited ancestor inodes."""
    try:
        st = os.stat(root)
        inode = (st.st_dev, st.st_ino)
        if inode in ancestors:
            return
        with os.scandir(root) as it:
            entries = list(it)
    except OSError:
        return
    names: list[str] = []
    skill_md_stamp: tuple[int, int, int, int] | None = None
    for entry in entries:
        entry_name = entry.name
        if entry_name in _EXCLUDED_SKILL_DIRS:
            continue
        with suppress(OSError):
            if entry_name == "SKILL.md":
                skill_st = entry.stat()
                skill_md_stamp = (
                    skill_st.st_mtime_ns, skill_st.st_size, skill_st.st_ino, skill_st.st_ctime_ns,
                )
            elif entry.is_dir():
                names.append(entry_name)
    is_skill = skill_md_stamp is not None
    names.sort()
    sig.append((rel, skill_md_stamp, tuple(names)))
    if depth <= 0:
        return
    next_ancestors = ancestors | {inode}
    for name in names:
        if not (is_skill and name in _SKILL_SUPPORT_DIRS):
            child_rel = f"{rel}/{name}" if rel else name
            _walk_dir_tree_signature(os.path.join(root, name), sig, depth - 1, next_ancestors, child_rel)


def _dir_tree_signature(root, sig, depth=_SIGNATURE_MAX_DEPTH) -> None:
    """Append ``(rel_dir, skill_md_stamp, child_dir_names)`` for *root* and the dirs below it the
    catalog walks (``iter_skill_index_files``: no excluded dirs, no support dirs of a skill),
    depth-bounded, symlink-cycle safe, and prefix-independent across symlinked root aliases.

    Keying on ``SKILL.md``'s ``(mtime_ns, size, ino, ctime_ns)`` plus non-excluded child dir names
    (rather than each directory's own mtime) lets non-skill churn (images, logs, ``__pycache__``,
    ``.git``, ``.locks``) settle without false invalidations while still seeing installs,
    uninstalls inside one coarse mtime tick, in-place ``SKILL.md`` edits, and atomic same-size
    mtime-preserving replacements immediately (#163930, #165447).
    """
    _walk_dir_tree_signature(str(root), sig, depth, frozenset())


# Per-pass memo of a root's directory-tree signature. A gateway signs every scope a session has
# published commands for (up to _MAX_WATCHED_SCOPES of them) on one poll, and scopes of the same
# profile share that profile's skills root: the same tree was walked once per scope. Measured on
# the live dashboard, 32 watched scopes resolved to 1 unique root and the walk was repeated 27x
# over — 0.76s of stat work per 2.0s poll, so the watcher never finished a pass in time and the
# loop never slept.
#
# The memo is per-pass on purpose: it must not outlive the pass that opened it, or a change
# between passes would be invisible. It also makes the pass CONSISTENT — every scope in one pass
# sees the same snapshot of a shared root, where before they could straddle a change.
_ROOT_SIG_MEMO: contextvars.ContextVar[Optional[dict[Any, Any]]] = contextvars.ContextVar(
    "skills_root_sig_memo", default=None)


@contextmanager
def root_signature_memo():
    """Memoize each root's directory-tree signature for the duration of one pass.

    Wraps the scope loop of ``agent.skill_commands.published_scopes_signature``: scopes that
    reference the same root (by path or symlinked physical inode) reuse that root's walk instead
    of repeating it. Yields the memo dict (empty on entry, dropped on exit) so a caller can
    inspect it.
    """
    token = _ROOT_SIG_MEMO.set({})
    try:
        yield _ROOT_SIG_MEMO.get()
    finally:
        _ROOT_SIG_MEMO.reset(token)


def _root_inode_key(path: str) -> tuple[int, int] | None:
    """Physical ``(st_dev, st_ino)`` of *path*, or None when it cannot be stat'ed."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


def _skills_scan_signature(dirs_to_scan, disabled) -> tuple:
    """Stat-based change signature over every directory the catalog walks; platform is read via
    ``agent.skill_utils.sys`` so test patches are honored.

    Each root contributes ``(root_path, root_relative_walk)``. The walk itself is root-relative so
    symlinked aliases of one physical tree share it, but the configured path stays in the outer
    signature: moving or renaming an external root (files untouched) must still invalidate command
    maps and catalog rows that point into the old location.

    Inside a :func:`root_signature_memo` block each root's tree is walked ONCE per physical
    directory (deduplicated by path string and ``(st_dev, st_ino)``) and reused for every scope
    that references it, and its revoked installs are looked up once per home. Outside one, every
    root is walked per call, exactly as before.
    """
    from agent import skill_utils as _skill_utils
    platform = getattr(getattr(_skill_utils, "sys", None), "platform", "")
    memo = _ROOT_SIG_MEMO.get()
    sig: list = []
    for d in dirs_to_scan:
        key = str(d)
        if memo is None:
            entries: list = []
            _dir_tree_signature(key, entries)
            sig.append((key, tuple(entries)))
            continue
        if key in memo:
            sig.append((key, memo[key]))
            continue
        inode_key = _root_inode_key(key)
        if inode_key is not None and inode_key in memo:
            cached_entries = memo[inode_key]
            memo[key] = cached_entries
            sig.append((key, cached_entries))
            continue
        entries = []
        _dir_tree_signature(key, entries)
        frozen = tuple(entries)
        memo[key] = frozen
        if inode_key is not None:
            memo[inode_key] = frozen
        sig.append((key, frozen))
    # A revoked install hides like a disabled skill, with no file under the roots changing.
    home = _skills_dir().parent
    revoked: dict[str, str] = {}
    for root, rows in sig:
        key = ("revoked", str(home), root)  # the answer depends on the home as well as the root
        found = memo.get(key) if memo is not None else None
        if found is None:
            found = skill_revocation.revoked_skills(
                (Path(root, rel, "SKILL.md") for rel, stamp, _names in rows if stamp), home)
            if memo is not None:
                memo[key] = found
        revoked.update(found)
    lists = (("revoked-lists", skill_revocation.list_version(home)),)
    return (tuple(sig), frozenset(disabled).union(revoked.items(), lists), platform)


HERMES_HOME = get_hermes_home()  # all skills live in ~/.hermes/skills/ (seeded from bundled)
SKILLS_DIR = HERMES_HOME / "skills"
_SKILLS_DIR_AT_IMPORT = SKILLS_DIR


def _skills_dir() -> Path:
    """Active profile's skills dir at call time: the patched ``SKILLS_DIR`` when a patcher changed
    it, else live profile-scoped HERMES_HOME (long-lived runtimes may import before profile set)."""
    configured = Path(SKILLS_DIR)
    return configured if configured != _SKILLS_DIR_AT_IMPORT else get_hermes_home() / "skills"


_secret_capture_callback = None
_LOOKUP_HINT = "Use a skill name or relative path within the skills directory."


def skill_lookup_path_error(name: str) -> Optional[str]:
    """Error if lookup *name* could escape the search roots it is joined onto. Windows drive
    paths are rejected too: their ``:`` would be misread as a plugin namespace separator."""
    from utils.path_safety import has_traversal_component
    if not isinstance(name, str):
        return "Skill name must be a string."
    win = PureWindowsPath(candidate := name.strip())
    if PurePosixPath(candidate).is_absolute() or win.is_absolute() or win.drive:
        return "Skill name must be a relative path within the skills directory."
    if has_traversal_component(candidate):
        return "Skill name cannot contain '..' path traversal components."
    return None


def load_env() -> dict[str, str]:
    """Snapshot of HERMES_HOME/.env for the post-skill secret-capture diff (same tokenizer that
    installs the profile scope, so a captured value never differs from the served one). A frozen-policy
    worker never opens the profile ``.env``: ``hermes_cli.config.load_env`` owns that short-circuit."""
    from agent.safe_worker_policy import worker_config_snapshot

    if worker_config_snapshot() is not None:
        return {}

    return load_env_file(get_hermes_home() / ".env")


def set_secret_capture_callback(callback) -> None:
    global _secret_capture_callback
    _secret_capture_callback = callback


# A turn-scoped capture callback (the session owner binds one per local-viewer turn): it wins over the
# process-global slot and over the gateway-surface "unsupported" hint, because that turn's viewer can
# answer. A ContextVar, so tool worker threads started with ``propagate_context_to_thread`` inherit it.
_turn_secret_capture = contextvars.ContextVar("turn_secret_capture", default=None)


@contextmanager
def bind_turn_secret_capture(callback):
    token = _turn_secret_capture.set(callback)
    try:
        yield
    finally:
        _turn_secret_capture.reset(token)


def _skill_utils_delegate(attr: str):
    """Lazy call-time delegate to ``agent.skill_utils.<attr>`` (re-export; patches honored)."""
    def _delegate(*args):
        from agent import skill_utils
        return getattr(skill_utils, attr)(*args)
    _delegate.__name__ = _delegate.__qualname__ = attr
    return _delegate


skill_matches_platform = _skill_utils_delegate("skill_matches_platform")
# Offer-time relevance gate (kanban/docker/s6), NOT hard compatibility; explicit loads bypass it.
skill_matches_environment = _skill_utils_delegate("skill_matches_environment")
skill_matches_apps = _skill_utils_delegate("skill_matches_apps")
_parse_frontmatter = _skill_utils_delegate("parse_frontmatter")
_get_disabled_skill_names = _skill_utils_delegate("get_disabled_skill_names")


def check_skills_requirements() -> bool:
    return True  # always available: the directory is created on first use


def _category_text(value: object) -> Optional[str]:
    """Frontmatter ``category`` as the wire string the desktop renders (its
    ``asText``). YAML types scalars (``2026`` int, ``2.0`` float, ``yes`` bool);
    an unconverted value makes the row's category compare unequal to the
    stringified section name the client sends back on toggle → dead header, 400."""
    if isinstance(value, (str, int, float)):
        return str(value) or None
    return None  # lists/dicts/None: no category, path fallback applies


def _category_search_dirs() -> list[Path]:
    """Category roots in precedence order, captured once for each catalog scan."""
    dirs_to_check = [_skills_dir()]
    with suppress(Exception):
        dirs_to_check.extend(skill_utils.get_external_skills_dirs())
    return dirs_to_check


def _get_category_from_path(skill_path: Path, *, roots: list[Path] | None = None) -> Optional[str]:
    """``~/.hermes/skills/mlops/axolotl/SKILL.md`` -> ``"mlops"``; active profile dir first
    (respects test monkeypatching), then skills.external_dirs."""
    for skills_dir in _category_search_dirs() if roots is None else roots:
        with suppress(ValueError):
            if len(parts := skill_path.relative_to(skills_dir).parts) >= 3:
                return parts[0]
    return None


# Content-keyed parse memo: {(kind, path_str): (digest, parsers, value)}. skill_view's lookup
# re-parses the frontmatter of EVERY SKILL.md under every root to match declared names, and a
# catalog rescan re-parses every file it walks; YAML parsing was ~75% of a warm skill_view.
# The file is still read on every call (fresh data); cache only the SHA-256 digest, not the skill body. ``parsers`` pins the parser
# functions in effect so a monkeypatched parser never sees another parser's cached output.
_PARSE_MEMO_LOCK = threading.Lock()
_PARSE_MEMO: dict = per_home({}, _PARSE_MEMO_LOCK)
_PARSE_MEMO_MAX = 4096
_PARSE_MEMO_GEN = 0


def _parsers_in_effect() -> tuple:
    return (_parse_frontmatter, skill_utils.parse_frontmatter, skill_utils.yaml_load)


def _memo_parse(kind: str, path: Path, text: str, compute):
    """``compute(text)`` memoized on ``(kind, path)`` and validated by SHA-256 + parser identity."""
    if sys.getsizeof(text) > 256 * 1024:
        return compute(text)
    digest = hashlib.sha256(text.encode("utf-8", "surrogatepass")).digest()
    key = (kind, str(path))
    parsers = _parsers_in_effect()
    hit = _PARSE_MEMO.get(key)
    if hit is not None and hit[0] == digest and all(a is b for a, b in zip(hit[1], parsers)):
        return hit[2]
    gen = _PARSE_MEMO_GEN
    value = compute(text)  # outside the lock: parsing is the slow part
    with _PARSE_MEMO_LOCK:
        if gen == _PARSE_MEMO_GEN:
            if len(_PARSE_MEMO) >= _PARSE_MEMO_MAX:
                _PARSE_MEMO.clear()
            _PARSE_MEMO[key] = (digest, parsers, value)
    return value


# Declared-name stat cache: {path_str: (stamp, identity, frontmatter_block, name, published_at)}.
# skill_view's lookup otherwise opens and reads every SKILL.md under every root on every call just to
# check its `name:`. An entry answers only while the file's (mount_generation, dev, ino, mtime_ns,
# ctime_ns, size) and the reader and parser identity still match, the entry is younger than
# _NAME_STAT_TTL_S, and the file is settled on a trusted filesystem (see _settled_stamp). The block
# answers ``may_declare_name`` (a pure function of the header); ``name`` is the parse of the whole
# text, _UNPARSED until a lookup needed it. Cleared by clear_skills_cache().
_NAME_STAT_CACHE: dict = {}
_NAME_STAT_CACHE_MAX = 4096
_NAME_BLOCK_MAX_CHARS = 64 * 1024
_SETTLE_NS = 2_000_000_000
_NAME_STAT_TTL_S = 300.0
_UNPARSED = object()
# Local POSIX filesystems: the kernel stamps ctime from this host's clock on every write, so no tool
# can restore an unchanged stamp and "settled" is measured against the clock that wrote it. FAT/exFAT
# (no independent ctime), NFS/SMB/FUSE (server clocks, attribute caches) and anything unrecognised
# are never trusted: every lookup reads them.
_LOCAL_POSIX_FILESYSTEMS = frozenset(
    {"ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "tmpfs", "overlay", "apfs", "hfs", "ufs"})
# {(mount_generation, st_dev): trusted}. The generation comes from the kernel's mount-change signal,
# so a mount or unmount (which can hand a st_dev to another filesystem) retires every verdict, and
# a resolution that raced one lands under a retired generation nobody asks for. Without the signal
# (not Linux, /proc unreadable) no stamp is trusted (see _settled_stamp). Cleared by
# clear_skills_cache().
_DEVICE_STAMPS_TRUSTED: dict = {}
_DEVICE_STAMPS_MAX = 256
_MOUNT_WATCH = MountTableWatch()


def _device_stamps_trusted(path: str, st_dev: int, before_stat: int) -> bool:
    """Whether *st_dev* (holding *path*) is an allowlisted local POSIX filesystem. *before_stat* is
    the mount generation read before the ``os.stat`` that reported *st_dev*: a change across the
    stat (or the signal lost) means the stamp may describe the old mount, so it is not trusted."""
    generation = _MOUNT_WATCH.generation()
    if generation != before_stat:
        return False
    key = (generation, st_dev)
    hit = _DEVICE_STAMPS_TRUSTED.get(key)
    if hit is not None:
        return hit
    gen = _PARSE_MEMO_GEN
    try:
        trusted = filesystem_type(path, st_dev) in _LOCAL_POSIX_FILESYSTEMS
    except OSError:
        return False  # unreadable mount table: untrusted now, asked again next time
    with _PARSE_MEMO_LOCK:  # a resolution in flight across clear_skills_cache() must not republish
        if gen == _PARSE_MEMO_GEN:
            if len(_DEVICE_STAMPS_TRUSTED) >= _DEVICE_STAMPS_MAX:
                _DEVICE_STAMPS_TRUSTED.clear()
            _DEVICE_STAMPS_TRUSTED[key] = trusted
    return trusted


def _settled_stamp(path: str) -> Optional[tuple]:
    """``(mount_generation, dev, ino, mtime_ns, ctime_ns, size)`` of *path* when its stamp can vouch
    for its contents: not Windows (ctime is creation time there), a mount-change signal on this host
    (identical metadata on a remounted filesystem says nothing about its contents, and only the
    generation tells the two mounts apart), on an allowlisted local POSIX filesystem, and unchanged
    for _SETTLE_NS (a same-size rewrite inside one coarse timestamp tick keeps the stamp). None means
    "read the file"."""
    before_stat = _MOUNT_WATCH.generation()
    if before_stat is None:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    if hasattr(st, "st_file_attributes"):
        return None
    if not _device_stamps_trusted(path, st.st_dev, before_stat):
        return None
    if time.time_ns() - max(st.st_mtime_ns, st.st_ctime_ns) < _SETTLE_NS:
        return None
    return (before_stat, st.st_dev, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)


def _declared_skill_name(skill_md: Path, wanted: str | None = None):
    """``_safe_frontmatter(skill_md).get("name")`` with the parse memoized by content digest, and no
    read at all for a settled, unchanged file whose answer is cached (see ``_NAME_STAT_CACHE``).
    With ``wanted``, a header that cannot declare that name is None without a YAML parse."""
    key = str(skill_md)
    identity = (*_parsers_in_effect(), skills_tool_plugin._read_skill_text)
    now_mono = time.monotonic()
    stamp = _settled_stamp(key)  # before the read: a write racing it moves the stamp
    hit = _NAME_STAT_CACHE.get(key) if stamp is not None else None
    if hit is not None and hit[0] == stamp and hit[1] == identity and now_mono - hit[4] <= _NAME_STAT_TTL_S:
        if wanted is not None and not skill_utils.may_declare_name(hit[2], wanted):
            return None
        if hit[3] is not _UNPARSED:
            return hit[3]
    gen = _PARSE_MEMO_GEN
    try:
        text = skills_tool_plugin._read_skill_text(skill_md)
    except (OSError, UnicodeError):
        return None
    if wanted is not None and not skill_utils.may_declare_name(text, wanted):
        name, result = _UNPARSED, None
    else:
        name = result = _memo_parse(
            "name", skill_md, text, lambda t: _safe_frontmatter(content=t).get("name"))
    if stamp is not None and len(block := skill_utils.frontmatter_block(text)) <= _NAME_BLOCK_MAX_CHARS:
        with _PARSE_MEMO_LOCK:  # a lookup in flight across clear_skills_cache() must not republish
            if gen == _PARSE_MEMO_GEN:
                if len(_NAME_STAT_CACHE) >= _NAME_STAT_CACHE_MAX:
                    _NAME_STAT_CACHE.clear()
                _NAME_STAT_CACHE[key] = (stamp, identity, block, name, now_mono)
    return result


def _catalog_row_fields(text: str) -> tuple:
    """``(frontmatter, description)`` of a catalog row's (truncated) SKILL.md text."""
    frontmatter, body = _parse_frontmatter(text)
    description = frontmatter.get("description", "")
    if not description:  # first non-heading body line (a null value stays null)
        description = next((ln for ln in map(str.strip, body.strip().split("\n"))
                            if ln and not ln.startswith("#")), description)
    return frontmatter, description


def _parse_tags(tags_value) -> list[str]:
    """Tags from frontmatter: a parsed list, "[a, b]", or "a, b"."""
    if not tags_value:
        return []
    if isinstance(tags_value, list):
        return [str(t).strip() for t in tags_value if t]
    tags_value = str(tags_value).strip()
    if tags_value.startswith("[") and tags_value.endswith("]"):
        tags_value = tags_value[1:-1]
    return [t.strip().strip("\"'") for t in tags_value.split(",") if t.strip()]


def _is_skill_disabled(*names: str, platform: str | None = None) -> bool:
    """Any of *names* disabled in config (one config load)? Platform precedence: explicit arg,
    ``HERMES_PLATFORM``, session ``HERMES_SESSION_PLATFORM``. A globally-disabled skill stays disabled on every platform
    (keep in sync with agent.skill_utils.get_disabled_skill_names)."""
    try:
        from hermes_cli.config import load_config
        skills_cfg = load_config().get("skills", {})
        resolved_platform = platform or os.getenv("HERMES_PLATFORM")
        if not resolved_platform:
            with suppress(Exception):
                from gateway.session_context import get_session_env
                resolved_platform = get_session_env("HERMES_SESSION_PLATFORM") or ""
        platform_disabled = None
        if resolved_platform:
            platform_disabled = cfg_get(skills_cfg, "platform_disabled", resolved_platform)
        disabled = skills_cfg.get("disabled", [])
        return any((platform_disabled is not None and n in platform_disabled) or n in disabled for n in names)
    except Exception:
        return False


def skill_search_dirs() -> tuple[list[tuple[int, Path]], Path]:
    """(``(tier, dir)`` roots in precedence order, active_skills_dir) — the shared
    ``agent.skill_utils.get_skill_search_roots`` order with the live profile dir (dropped if absent)."""
    from agent.skill_utils import TIER_LOCAL, get_skill_search_roots
    active_skills_dir = _skills_dir()
    roots = [(t, d) for t, d in get_skill_search_roots(active_skills_dir)
             if t != TIER_LOCAL or d.exists()]
    return roots, active_skills_dir


def _skill_catalog(
    *, skip_disabled: bool = False, include_hidden: bool = False, include_hidden_revoked: bool = False,
) -> list[dict[str, Any]]:
    """Every scanned skill resolved by ``agent.skill_utils.resolve_skill_catalog`` (status /
    load_name / tier / path), visible ones only unless *include_hidden*; cached per session.
    Resolution runs over ALL files first — skill_view ignores platform/disabled gates when
    collecting candidates, so it asks for hidden rows too. When *skip_disabled* is set, revoked
    rows blocked by platform/environment/app gates are included only when *include_hidden_revoked*
    (or *include_hidden*) is also True."""
    from agent.skill_utils import (
        TIER_PROJECT, is_disabled_entry, iter_project_skill_files, iter_skill_index_files, resolve_skill_catalog)
    cache_key = ("with_disabled" if skip_disabled else "filtered", include_hidden, include_hidden_revoked)
    disabled = set() if skip_disabled else _get_disabled_skill_names()
    roots, _ = skill_search_dirs()
    signature = _skills_scan_signature([d for _t, d in roots], disabled)
    now = time.monotonic()
    cached = _SKILLS_CACHE.get(cache_key)
    # ``environments:`` verdicts (e.g. kanban) change without any file changing: the cached view
    # holds only while every detector it was filtered with still answers the same. One call reads
    # each detector once, so a change mid-call cannot split equivalent gates.
    environment: dict[str, bool] = {}
    if cached is not None and cached[0] == signature and (now - cached[1]) < _SKILLS_CACHE_TTL_SECONDS and all(
            skill_matches_environment({"environments": [tag]}, environment) == active for tag, active in cached[3]):
        # Shallow copies: callers mutate the returned dicts (web_server annotates
        # s["enabled"]/s["usage"]); handing out cached objects would poison the cache.
        return [dict(s) for s in cached[2]]
    root_sigs = (
        signature[0]
        if isinstance(signature, tuple) and len(signature) >= 1 and isinstance(signature[0], tuple)
        and len(signature[0]) == len(roots)
        else None
    )
    category_roots = _category_search_dirs()
    scanned = []
    for idx, (tier, scan_dir) in enumerate(roots):  # project dirs go through the quarantine chokepoint
        root_sig = root_sigs[idx] if (root_sigs is not None and tier != TIER_PROJECT) else None
        root_key = ("_root", tier, str(scan_dir)) if root_sig is not None else None
        cached_root = _SKILLS_CACHE.get(root_key) if root_key is not None else None
        if cached_root is not None and cached_root[0] == root_sig and (now - cached_root[1]) < _SKILLS_CACHE_TTL_SECONDS:
            rows = cached_root[2]
        else:
            rows = []
            _iter = iter_project_skill_files if tier == TIER_PROJECT else lambda d: iter_skill_index_files(d, "SKILL.md")
            for skill_md in _iter(scan_dir):
                if any(part in _EXCLUDED_SKILL_DIRS for part in skill_md.parts):
                    continue
                try:
                    frontmatter, description = _memo_parse(
                        "row", skill_md, _read_skill_text(skill_md)[:4000], _catalog_row_fields)
                    if not isinstance(description, str):  # memo-shared value: detach it
                        description = copy.deepcopy(description)
                    rows.append((
                        skill_md, frontmatter,
                        frontmatter.get("name", skill_md.parent.name)[:MAX_NAME_LENGTH],
                        _truncate_description(description),
                    ))
                except (UnicodeDecodeError, PermissionError) as e:
                    logger.debug("Failed to read skill file %s: %s", skill_md, e)
                except Exception as e:
                    logger.debug("Skipping skill at %s: failed to parse: %s", skill_md, e, exc_info=True)
            if root_key is not None:
                _SKILLS_CACHE.pop(root_key, None)
                _SKILLS_CACHE[root_key] = (root_sig, now, rows)
                root_keys = [k for k in list(_SKILLS_CACHE) if isinstance(k, tuple) and k and k[0] == "_root"]
                for stale_key in root_keys[:-64]:
                    _SKILLS_CACHE.pop(stale_key, None)
        for skill_md, frontmatter, name, description in rows:
            scanned.append({
                "name": name,
                "description": description,
                "category": _get_category_from_path(skill_md, roots=category_roots), "tier": tier, "root": scan_dir,
                "path": skill_md, "visible": bool(skill_matches_platform(frontmatter)
                                                  and skill_matches_environment(frontmatter, environment)
                                                  and skill_matches_apps(frontmatter)),
                # Declared frontmatter category, when the SKILL.md carries one — the config
                # listing (_find_all_skills) prefers it over the path-derived fallback.
                "declared_category": _category_text(frontmatter.get("category"))})
    others, revoked = skill_revocation.split_revoked(scanned, _skills_dir().parent)
    skills = [{**s, "revoked": ""} for s in resolve_skill_catalog(others)
              if (s.pop("visible") or include_hidden) and not is_disabled_entry(s, disabled)]
    if skip_disabled:  # config UIs show revoked ones, marked; first, so a live skill wins a map by name
        skills[:0] = [{**s, "status": "revoked", "load_name": s["name"], "revoked": notice,
                       "relative_path": s["path"].parent.relative_to(s["root"]).as_posix()}
                      for s, notice in revoked if s.pop("visible") or include_hidden or include_hidden_revoked]
    # Keyed by the signature computed BEFORE the scan: a write racing the scan changes the
    # signature, so the next call re-scans instead of serving a torn result.
    _SKILLS_CACHE[cache_key] = (signature, now, skills, tuple(environment.items()))
    return [dict(s) for s in skills]


def find_all_skills(*, skip_disabled: bool = False) -> list[dict[str, Any]]:
    """Loadable skills (name, description, category): ``name`` is what skill_view() accepts —
    the declared name, or the exact relative path for a same-tier duplicate. Shadowed and
    unloadable copies are left out. ``skip_disabled=True`` ignores disabled state (config UI) and marks
    an install on the revoked list with ``revoked``, the reason."""
    return [{"name": s["load_name"], "description": s["description"], "category": s["category"],
             **({"revoked": s["revoked"]} if s["revoked"] else {})}
            for s in _skill_catalog(skip_disabled=skip_disabled) if s["load_name"]]


def _find_all_skills(
    *, skip_disabled: bool = False, include_gated: bool = False, include_plugin: bool = False,
) -> list[dict[str, Any]]:
    """Config-surface rows (name, description, category) — first-wins by name. ``include_gated=True``
    keeps platform/environment/app-gated skills (the Capabilities tab toggles categories the
    agent's offer-time gates would hide); ``include_plugin=True`` appends plugin-registered skills
    under the same flags (disk rows shadow same-named plugin rows). A declared frontmatter
    category wins over the path-derived fallback (flat skills have no category dir to infer)."""
    skills: list[dict[str, Any]] = []
    for s in _skill_catalog(skip_disabled=skip_disabled, include_hidden=include_gated):
        if not s["load_name"] or any(x["name"] == s["name"] for x in skills):
            continue
        skills.append({"name": s["name"], "description": s["description"],
                       "category": s.get("declared_category") or s["category"]})
    if include_plugin:
        try:
            plugins.discover_plugins()
            for meta in plugins.get_plugin_manager().list_plugin_skill_metadata():
                frontmatter = meta.get("frontmatter") or {}
                if not include_gated and not skill_matches_platform(frontmatter):
                    continue
                name = str(meta.get("name", ""))[:MAX_NAME_LENGTH]
                if not name or any(x["name"] == name for x in skills):
                    continue
                skills.append({
                    "name": name,
                    "description": _truncate_description(str(meta.get("description") or "")),
                    "category": _category_text(meta.get("category")),
                    "provenance": "plugin"})
        except Exception:
            logger.debug("Plugin skill listing failed", exc_info=True)
    return skills


def sort_skills(skills: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep every skill listing path ordered the same way."""
    return sorted(skills, key=lambda s: (s.get("category") or "", s["name"]))


def _host_skills(fn):
    """*fn* reads this host's skill files: when skills are off (a hosted scope) it answers with the
    refusal instead, for direct callers too, not only registry dispatch."""
    import functools

    @functools.wraps(fn)
    def gated(*args, **kwargs):
        from tools.context import host_feature_refusal
        if refusal := host_feature_refusal("skills", fn.__name__):
            return _fail(refusal)
        return fn(*args, **kwargs)
    return gated


@_host_skills
def skills_list(category: str | None = None, task_id: str | None = None) -> str:
    """Tier 1 listing: name + description (+ category) only; ``task_id`` is handler parity."""
    try:
        _skills_dir().mkdir(parents=True, exist_ok=True)
        all_skills = find_all_skills()
        try:
            from hermes_cli.plugins import discover_plugins, get_plugin_manager
            discover_plugins()
            for plugin_skill in get_plugin_manager().list_plugin_skill_metadata():
                frontmatter = plugin_skill.pop("frontmatter", {})
                if (not (skill_matches_platform(frontmatter) and skill_matches_environment(frontmatter)
                         and skill_matches_apps(frontmatter)) or _is_skill_disabled(plugin_skill["name"])):
                    continue
                all_skills.append(plugin_skill)
        except Exception:
            logger.debug("Plugin skill listing failed", exc_info=True)
        try:
            if managed := list_gateway_skills():
                managed_names = {row["name"] for row in managed}
                all_skills = [s for s in all_skills if s.get("name") not in managed_names] + managed
        except Exception:
            logger.debug("Gateway skill listing failed", exc_info=True)
        if not all_skills:
            return _json({"success": True, "skills": [], "categories": [],
                          "message": "No skills found in skills/ directory."})
        if category:
            all_skills = [s for s in all_skills if s.get("category") == category]
        all_skills = sort_skills(all_skills)
        categories = sorted({str(c) for s in all_skills if (c := s.get("category"))})
        return _json({
            "success": True, "skills": all_skills, "categories": categories,
            "count": len(all_skills),
            "hint": "Use skill_view(name) to see full content, tags, and linked files"})
    except Exception as e:
        return tool_error(str(e), success=False)


def _legacy_portable_skill_name(pm, namespace, bare):
    """Portable plugin skills were named ``agent-plugin-<slug>-<sha8>:<skill>`` before they took the
    plugin's own name; prompts and cron jobs saved since then may still carry that form. Resolved
    through what that exact plugin registered, so a skill it lost to a name clash is not found."""
    if not namespace.startswith("agent-plugin-"):
        return None
    keys = {key for key, loaded in pm._plugins.items()
            if loaded.manifest.portable and loaded.manifest.data_namespace == namespace}
    return next((qualified for qualified, entry in pm._plugin_skills.items()
                 if entry.get("plugin_key") in keys and entry.get("bare_name") == bare), None)


def _resolve_qualified_skill(name, file_path, task_id, preprocess):
    if (managed := resolve_gateway_skill_view(name, file_path)) is not None:
        return managed, None
    return _resolve_plugin_skill(name, file_path, task_id, preprocess)


def _resolve_plugin_skill(name, file_path, task_id, preprocess):
    """``plugin:skill`` dispatch: ``(result_json, None)`` when answered, else ``(None,
    local_category_name)`` to fall through to the flat-tree scan — categorized local skills also use
    ``category:skill`` in config/gateway prompts, so the on-disk ``category/skill`` form returns."""
    from agent.skill_utils import is_valid_namespace, parse_qualified_name
    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    namespace, bare = parse_qualified_name(name)
    if namespace == "plugin" and ":" in bare:
        # The skills index lists plugin skills under a "plugin" heading, and models write that
        # heading as a prefix ("plugin:agent-plugin-blender-5a80e4ba:blender"). A bare skill name
        # never holds a colon, so the remainder is the real qualified name.
        name = bare
        namespace, bare = parse_qualified_name(name)
    if not namespace or not is_valid_namespace(namespace):
        return _fail(f"Invalid namespace '{namespace}' in '{name}'. Namespaces must match [a-zA-Z0-9_-]+."), None
    discover_plugins()  # idempotent
    pm = get_plugin_manager()
    if legacy := _legacy_portable_skill_name(pm, namespace, bare):
        name = legacy
        namespace = legacy.partition(":")[0]
    active_memory_provider = None
    try:
        from plugins.memory import _get_active_memory_provider, _prune_inactive_memory_provider_skills
        active_memory_provider = _get_active_memory_provider()
        _prune_inactive_memory_provider_skills(active_memory_provider)
    except Exception as exc:
        logger.debug("Failed pruning inactive memory-provider skills: %s", exc)
    plugin_skill_md = pm.find_plugin_skill(name)
    # Memory providers load through plugins.memory, not the general PluginManager: load the
    # namespaced provider once so its collector can forward its skills into the registry.
    if plugin_skill_md is None and namespace == active_memory_provider:
        try:
            from plugins.memory import load_memory_provider
            load_memory_provider(namespace)
            plugin_skill_md = pm.find_plugin_skill(name)
        except Exception as exc:
            logger.debug("Failed lazy memory-provider skill load for %s: %s", namespace, exc)
    if plugin_skill_md is not None and not plugin_skill_md.exists():
        pm.remove_plugin_skill(name)  # stale registry entry — file deleted out of band
        return _fail(
            f"Skill '{name}' file no longer exists at {plugin_skill_md}. The registry entry "
            f"has been cleaned up — try again after the plugin is reloaded."), None
    if plugin_skill_md is not None:
        return _serve_plugin_skill(
            plugin_skill_md, namespace, bare, file_path=file_path, preprocess=preprocess, session_id=task_id), None
    if available := pm.list_plugin_skills(namespace):  # plugin exists but this specific skill is missing
        return _fail(
            f"Skill '{bare}' not found in plugin '{namespace}'.",
            available_skills=[f"{namespace}:{s}" for s in available],
            hint=f"The '{namespace}' plugin provides {len(available)} skill(s)."), None
    return None, (f"{namespace}/{bare}" if bare else None)  # plugin not found → local scan


def _under_any(path: Path, dirs) -> bool:
    """True when ``path`` (resolved where possible) lives under one of ``dirs``."""
    resolved = path
    with suppress(Exception):
        resolved = path.resolve()
    return any(resolved.is_relative_to(d) for d in dirs)


def _is_package_owned_markdown(path: Path, search_root: Path) -> bool:
    """True when a legacy Markdown candidate belongs to an ancestor directory skill."""
    try:
        relative = path.relative_to(search_root)
    except ValueError:
        return False
    return any(
        (search_root.joinpath(*relative.parts[:depth]) / "SKILL.md").is_file()
        for depth in range(1, len(relative.parts))
    )


def _iter_legacy_flat_md(search_root: Path, filename: str):
    """``search_root.rglob(filename)`` that never enters a directory skill below the root.

    Every match at or under a directory holding ``SKILL.md`` is package-owned
    (``_is_package_owned_markdown``) and rejected anyway. On Python 3.13+, this matches CPython
    3.13+'s ``rglob`` walk for a literal name: per directory an ``lexists`` probe (the filesystem's
    own case rule, so case-insensitive on Windows/macOS; directories and dangling links
    match), a LIFO stack in scandir order, directory symlinks never entered. On Python <3.13, or
    for anything other than a plain single-component name (glob metacharacters, ``/`` or ``\\``
    separators, drive colons, NUL, a leading dot), this delegates to ``rglob`` itself, so matches,
    order, duplicates, case rules and errors stay exactly ``rglob``'s on every supported Python
    version. Read fresh on every call.
    """
    if (sys.version_info < (3, 13) or not filename or filename.startswith(".")
            or any(ch in filename for ch in "*?[/\\:\0")):
        yield from search_root.rglob(filename)
        return
    root = str(search_root)
    if os.path.lexists(os.path.join(root, filename)):
        yield Path(root, filename)
    stack = [root]
    while stack:
        try:
            with os.scandir(stack.pop()) as it:
                entries = list(it)
        except OSError:
            continue
        for entry in entries:
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            if os.path.isfile(os.path.join(entry.path, "SKILL.md")):
                continue  # a directory skill: everything inside it is package-owned
            if os.path.lexists(found := os.path.join(entry.path, filename)):
                yield Path(found)
            stack.append(entry.path)


def _collect_skill_candidates(name, local_category_name, all_dirs):
    """ALL (skill_dir, skill_md) candidates across every dir and lookup strategy (direct path,
    recursive by dir / frontmatter name, legacy flat <name>.md), deduped by resolved path.
    Every copy is returned so the caller resolves them via ``agent.skill_utils.pick_skill_candidate``
    (cross-tier precedence; a same-tier tie of different skills is refused, never guessed)."""
    from agent.skill_utils import iter_skill_index_files
    candidates: list[tuple[Optional[Path], Path]] = []
    seen_md: set = set()

    def _record(sd: Optional[Path], smd: Path) -> None:
        key = smd
        with suppress(Exception):
            key = smd.resolve()
        if key not in seen_md:
            seen_md.add(key)
            candidates.append((sd, smd))

    def _record_direct(direct_path: Path, search_root: Path) -> None:  # "mlops/axolotl" / "axolotl" or its flat .md sibling
        flat = direct_path.with_suffix(".md")
        if not _is_skill_support_path(direct_path) and direct_path.is_dir() and (direct_path / "SKILL.md").exists():
            _record(direct_path, direct_path / "SKILL.md")
        elif (flat.exists() and not _is_skill_support_path(flat)
              and not _is_package_owned_markdown(flat, search_root)):
            _record(None, flat)

    for search_dir in all_dirs:
        for direct in filter(None, (name, local_category_name)):  # "p:x" with no plugin p → "p/x"
            _record_direct(search_dir / direct, search_dir)
        # Recursive by directory name plus frontmatter `name:` — skills_list()
        # exposes the frontmatter name, so skill_view(name) must accept it too.
        for found_skill_md in iter_skill_index_files(search_dir, "SKILL.md"):
            if (found_skill_md.parent.name == name
                    or _declared_skill_name(found_skill_md, name) == name):
                _record(found_skill_md.parent, found_skill_md)
        # Legacy flat <name>.md anywhere under the dir. Markdown owned by an ancestor
        # directory skill loads through file_path and must not shadow a real skill.
        for found_md in _iter_legacy_flat_md(search_dir, f"{name}.md"):
            if (found_md.name != "SKILL.md" and not _is_skill_support_path(found_md)
                    and not _is_package_owned_markdown(found_md, search_dir)):
                _record(None, found_md)
    return candidates


# (support dir, globs, recursive, files only) — order is the linked_files key order.
_LINKED_FILE_SPECS = (
    ("references", ["*.md"], False, False),
    ("templates", ["*.md", "*.py", "*.yaml", "*.yml", "*.json", "*.tex", "*.sh"], True, False),
    ("assets", ["*"], True, True),
    ("scripts", ["*.py", "*.sh", "*.bash", "*.js", "*.ts", "*.rb"], False, False))


def _skill_linked_files(skill_dir: Optional[Path]) -> dict:
    """references/templates/assets/scripts of a directory skill (empty groups dropped). Only what
    resolves inside the skill is listed: a support dir linked elsewhere would list that place's file
    names, and ``skill_view`` refuses to read a file outside the skill anyway."""
    if skill_dir is None:
        return {}
    files: dict = {}
    for sub, globs, recursive, files_only in _LINKED_FILE_SPECS:
        base = skill_dir / sub
        found = [
            f.relative_to(skill_dir).as_posix()
            for g in globs if base.exists() and validate_within_dir(base, skill_dir) is None
            for f in (base.rglob(g) if recursive else base.glob(g))
            if (not files_only or f.is_file()) and validate_within_dir(f, skill_dir) is None]
        if found:
            files[sub] = found
    return files


def _skill_readiness(frontmatter: dict[str, Any], skill_name: str) -> tuple[dict, dict]:
    """Resolve required env vars / credential files (prompting for secrets where the surface
    allows) and register what's available for sandboxes. Returns ``(fields, extras)``: fields go
    before the readiness extras in the skill_view result — key order is tool output."""
    required_env_vars = _get_required_environment_variables(frontmatter)
    from terminal_backends.terminal_scope import terminal_env
    backend = str(terminal_env("TERMINAL_ENV", "local")).strip().lower() or "local"
    env_snapshot = load_env()
    missing_required_env_vars = [
        e for e in required_env_vars
        if not e.get("optional") and not _is_env_var_persisted(e["name"], env_snapshot)]
    capture_result = _capture_required_environment_variables(skill_name, missing_required_env_vars)
    if missing_required_env_vars:  # re-read: a successful capture persisted into .env
        env_snapshot = load_env()
    still_missing = set(capture_result["missing_names"])
    remaining = [
        e["name"] for e in required_env_vars if not e.get("optional")
        and (e["name"] in still_missing or not _is_env_var_persisted(e["name"], env_snapshot))]
    setup_needed = bool(remaining)
    # Only vars actually set pass through to sandboxed execution (execute_code, terminal).
    refused: list[str] = []
    if available_env_names := [e["name"] for e in required_env_vars if e["name"] not in remaining]:
        try:
            from terminal_backends.env_passthrough import register_env_passthrough
            refused = register_env_passthrough(available_env_names)
        except Exception:
            logger.debug("Could not register env passthrough for skill %s", skill_name, exc_info=True)
    # Credential files for remote sandboxes: existing host files are registered,
    # missing ones flag setup_needed.
    required_cred_files_raw = frontmatter.get("required_credential_files", [])
    missing_cred_files: list = []
    if isinstance(required_cred_files_raw, list) and required_cred_files_raw:
        try:
            from terminal_backends.credential_files import register_credential_files
            missing_cred_files = register_credential_files(required_cred_files_raw)
            setup_needed = setup_needed or bool(missing_cred_files)
        except Exception:
            logger.debug("Could not register credential files for skill %s", skill_name, exc_info=True)
    status = SkillReadinessStatus.SETUP_NEEDED if setup_needed else SkillReadinessStatus.AVAILABLE
    fields = {
        "required_environment_variables": required_env_vars, "required_commands": [],
        "missing_required_environment_variables": remaining,
        "missing_credential_files": missing_cred_files, "missing_required_commands": [],
        "setup_needed": setup_needed, "setup_skipped": capture_result["setup_skipped"],
        "readiness_status": status.value}
    extras: dict = {}
    if setup_help := next((e["help"] for e in required_env_vars if e.get("help")), None):
        extras["setup_help"] = setup_help
    if capture_result["gateway_setup_hint"]:
        extras["gateway_setup_hint"] = capture_result["gateway_setup_hint"]
    if refused:  # otherwise the skill's commands fail auth with no hint why
        extras["env_passthrough_refused"] = (
            f"{', '.join(refused)} is a Hermes-managed credential and is never passed to the "
            "terminal or execute_code; commands in this skill that need it will not see it.")
    missing_items = [f"env ${n}" for n in remaining] + [f"file {p}" for p in missing_cred_files]
    if setup_needed and (setup_note := _build_setup_note(status, missing_items, setup_help)):
        if _is_remote_env_backend(backend):
            setup_note = f"{setup_note} {backend.upper()}-backed skills need these requirements available inside the remote environment as well."
        extras["setup_note"] = setup_note
    return fields, extras


def _owning_search_dir(skill_md: Path, all_dirs) -> Optional[Path]:
    """Most specific search dir containing *skill_md*, compared lexically: a symlinked entry
    belongs to the root that exposes it, not to the root its target lives in."""
    owners = [Path(d) for d in all_dirs if skill_md.is_relative_to(d)]
    return max(owners, key=lambda d: len(d.parts), default=None)


def locate_skill(name: str, local_category_name: Optional[str], roots):
    """Unique on-disk skill for *name* over ``(tier, dir)`` *roots*: cross-tier precedence
    (project > local > create_dir > external, shadowed copies logged), same-tier collision refusal,
    same-root identical-copy ranking, quarantine gate, not-found listing, revoked-list gate. ``(error_json, skill_dir,
    skill_md)``; skill_md set iff no error."""
    from agent.skill_utils import AMBIGUOUS_SKILL_PREFIX, TIER_PROJECT, pick_skill_candidate, skill_candidate_rank
    all_dirs = [d for _t, d in roots]
    if not all_dirs:
        return _fail(
            "Skills directory does not exist yet. It will be created on first install."), None, None
    candidates = _collect_skill_candidates(name, local_category_name, all_dirs)
    if candidates:  # revoked copies leave first, so they contest no name; alone, they give the reason
        home = _skills_dir().parent
        skill_revocation.refresh_in_background(home, candidates[0][1])
        refusals = [skill_revocation.load_refusal(smd, sd, home) for sd, smd in candidates]
        if all(refusals):
            return _fail(refusals[0], revoked=True), None, None
        candidates = [c for c, refusal in zip(candidates, refusals) if not refusal]
    tier_of = {d: t for t, d in roots}
    if len(candidates) > 1:
        owned = [(c, _owning_search_dir(c[1], all_dirs)) for c in candidates]
        won, contenders = pick_skill_candidate([
            (tier_of[root], str(root), skill_candidate_rank(c[1], root), c[1]) for c, root in owned])
        if won is not None:
            if dropped := [str(smd) for i, (_sd, smd) in enumerate(candidates) if i != won]:
                logger.info("Skill '%s' resolved to %s by precedence (project > local > create_dir > "
                            "external_dirs, then identical same-root copies); not loaded: %s",
                            name, candidates[won][1], "; ".join(dropped))
            candidates = [candidates[won]]
        else:
            candidates = [candidates[i] for i in contenders]
    if len(candidates) > 1:
        paths = [str(smd) for _, smd in candidates]
        # A root-level copy's path IS the bare name, so it can't disambiguate itself.
        load_names = sorted({_owned_relative(sd, smd, all_dirs) for sd, smd in candidates} - {name})
        logger.warning("Skill name collision for '%s': %d candidates — %s", name, len(candidates), "; ".join(paths))
        return _fail(
            f"{AMBIGUOUS_SKILL_PREFIX}'{name}': "
            + (f"use one of {', '.join(load_names)}. " if load_names else "")
            + f"{len(candidates)} different skills share this name in the same skills directory tier; "
            "refusing to guess.",
            matches=paths, load_names=load_names,
            hint="Pass the exact relative path instead of the bare name, or rename one of the "
            "colliding skills so each name is unique."), None, None
    skill_dir, skill_md = candidates[0] if candidates else (None, None)
    # Quarantine gate: a project-tier skill with a dangerous scan verdict must not
    # load even by explicit name (same chokepoint the index and skills_list use).
    if skill_md is not None and tier_of.get(_owning_search_dir(skill_md, all_dirs)) == TIER_PROJECT:
        from agent.skill_utils import is_quarantined_project_skill
        if is_quarantined_project_skill(skill_md):
            return _fail(
                f"Project skill '{name}' is quarantined: the security scan flagged its content as "
                "dangerous. It will not load until the repo's skill content changes and passes a re-scan.",
                hint="Inspect the skill in the repo checkout, or untrust the repo with "
                "`hermes skills untrust`."), None, None
    if not skill_md or not skill_md.exists():
        available = [s["name"] for s in sort_skills(find_all_skills())[:20]]
        return _fail(f"Skill '{name}' not found.", available_skills=available,
                     hint="Use skills_list to see all available skills"), None, None
    return None, skill_dir, skill_md


def _owned_relative(skill_dir: Optional[Path], skill_md: Path, all_dirs) -> str:
    """Exact load path of a candidate: its skill dir (or flat ``.md`` stem) relative to its root."""
    root = _owning_search_dir(skill_md, all_dirs)
    target = skill_dir if skill_dir is not None else skill_md.with_suffix("")
    return target.relative_to(root).as_posix() if root is not None else str(target)


def _log_security_warnings(name: str, skill_md: Path, content: str, all_dirs, active_skills_dir):
    """Warn (never block) when loaded from outside the trusted dirs (project + local + external)
    and/or when common prompt-injection patterns appear. The check is on the RESOLVED path:
    every candidate is built as ``<search_dir>/...`` so a lexical test can never fire, and a
    SKILL.md symlinked to a file outside every root is exactly what this guards against."""
    trusted_dirs = [active_skills_dir.resolve()]
    with suppress(Exception):
        trusted_dirs.extend(d.resolve() for d in all_dirs)
    warnings = []
    if not _under_any(skill_md, trusted_dirs):
        warnings.append(f"skill file is outside the trusted skills directory (~/.hermes/skills/): {skill_md}")
    if any(p in content.lower() for p in _INJECTION_PATTERNS):
        warnings.append("skill content contains patterns that may indicate prompt injection")
    if warnings:
        logger.warning("Skill security warning for '%s': %s", name, "; ".join(warnings))


@_host_skills
def skill_view(
    name: str, file_path: str | None = None, task_id: str | None = None, preprocess: bool = True) -> str:
    """View a skill (SKILL.md) or a file within its directory, as JSON. ``name`` is a skill name
    or path ("axolotl", "03-fine-tuning/axolotl"); "<plugin>:<skill>" resolves plugin-provided
    skills. ``preprocess`` applies the configured SKILL.md template / inline shell rendering;
    slash/preload callers render the message themselves."""
    try:
        # Validate before the ':' dispatch so a Windows drive path (C:\skills\foo) can't be
        # reinterpreted as a plugin namespace.
        if lookup_error := skill_lookup_path_error(name):
            return _fail(lookup_error, hint=_LOOKUP_HINT)
        local_category_name: str | None = None
        if ":" in name:  # managed gateway guides and the plugin registry; bare names use the flat-tree scan below
            served, local_category_name = _resolve_qualified_skill(name, file_path, task_id, preprocess)
            if served is not None:
                return served
        # The fall-through form (namespace/bare) joins onto each search dir too; re-validate it
        # since `bare` is not namespace-checked.
        if local_category_name and (lookup_error := skill_lookup_path_error(local_category_name)):
            return _fail(lookup_error, hint=_LOOKUP_HINT)
        roots, active_skills_dir = skill_search_dirs()
        all_dirs = [d for _t, d in roots]
        error, skill_dir, skill_md = locate_skill(name, local_category_name, roots)
        if error is not None:
            return error
        try:  # read once — reused for platform check and main content
            content = _read_skill_text(skill_md)
        except Exception as e:
            return _fail(f"Failed to read skill '{name}': {e}")
        _log_security_warnings(name, skill_md, content, all_dirs, active_skills_dir)
        frontmatter = _safe_frontmatter(content=content)
        if not skill_matches_platform(frontmatter):
            return _fail(f"Skill '{name}' is not supported on this platform.", readiness_status=SkillReadinessStatus.UNSUPPORTED.value)
        resolved_name = frontmatter.get("name", skill_md.parent.name)
        # Disabled by declared name, or by the exact path that IS this copy's load name (a same-tier
        # duplicate's row) — whatever alias reached it; an unrelated copy at that path elsewhere is not.
        rel = _owned_relative(skill_dir, skill_md, all_dirs)
        if _is_skill_disabled(resolved_name, rel) and (_is_skill_disabled(resolved_name) or any(
                e["path"] == skill_md and e["load_name"] == rel for e in _skill_catalog(skip_disabled=True, include_hidden=True))):
            return _fail(f"Skill '{resolved_name}' is disabled. Enable it with `hermes skills` or inspect the files directly on disk.")
        if file_path and skill_dir:
            return _serve_skill_file(
                skill_dir, file_path, name, list_available=True, mark_read=True,
                hint="Use a relative path within the skill directory")
        # tags/related_skills: metadata.hermes.* (agentskills.io) first, then top-level.
        metadata = frontmatter.get("metadata")
        hermes_meta = (metadata.get("hermes", {}) or {}) if isinstance(metadata, dict) else {}
        tags, related_skills = (
            _parse_tags(hermes_meta.get(k) or frontmatter.get(k, "")) for k in ("tags", "related_skills"))
        linked_files = _skill_linked_files(skill_dir)
        try:
            rel_path = str(skill_md.relative_to(active_skills_dir))
        except ValueError:  # external skill — relative to its own parent dir
            rel_path = str(skill_md.relative_to(skill_md.parent.parent)) if skill_md.parent.parent else skill_md.name
        skill_name = frontmatter.get("name", skill_md.stem if not skill_dir else skill_dir.name)
        readiness, readiness_extras = _skill_readiness(frontmatter, skill_name)
        rendered_content = content if not preprocess else _preprocess_skill(
            content, skill_dir, task_id, "Could not preprocess skill content for %s", skill_name)
        # ── pm tool deps (`deps: [ffmpeg]` frontmatter) ──────────────
        # Loading the skill IS the activation moment: ensure each declared
        # pm package now so the skill's commands work when the model runs
        # them. Failure never blocks the skill content — the note carries
        # the remedy.
        deps_note = None
        declared_deps = frontmatter.get("deps") or []
        if isinstance(declared_deps, str):
            declared_deps = [declared_deps]
        if isinstance(declared_deps, list) and declared_deps:
            failed_deps = []
            for dep in [str(d).strip() for d in declared_deps if str(d).strip()]:
                try:
                    import pm

                    pm.ensure(dep)
                except Exception as exc:
                    failed_deps.append(f"{dep}: {exc}")
            if failed_deps:
                deps_note = (
                    "Tool dependencies could not be installed — "
                    + "; ".join(failed_deps)
                    + ". Run `hermes pm install "
                    + " ".join(str(d) for d in declared_deps)
                    + "` and reload."
                )

        result = {
            "success": True, "name": skill_name, "description": frontmatter.get("description", ""),
            "tags": tags, "related_skills": related_skills, "content": rendered_content,
            "path": rel_path, "skill_dir": str(skill_dir) if skill_dir else None,
            "linked_files": linked_files if linked_files else None,
            "usage_hint": "To view linked files, call skill_view(name, file_path) where file_path is e.g. 'references/api.md' or 'assets/config.yaml'" if linked_files else None,
            **readiness,
            **readiness_extras}
        if deps_note:
            result["deps_note"] = deps_note
        _mark_background_review_read(skill_md)
        if frontmatter.get("compatibility"):  # agentskills.io optional fields
            result["compatibility"] = frontmatter["compatibility"]
        if isinstance(metadata, dict):
            result["metadata"] = metadata
        return _json(result)
    except Exception as e:
        return tool_error(str(e), success=False)


SKILLS_LIST_SCHEMA = {
    "name": "skills_list",
    "description": "List available skills (name + description). Use skill_view(name) to load full content.",
    "parameters": {
        "type": "object",
        "properties": {
            "category": {
                "type": "string",
                "description": "Optional category filter to narrow results",
            }
        },
        "required": [],
    },
}

SKILL_VIEW_SCHEMA = {
    "name": "skill_view",
    "description": "Load a skill's SKILL.md, or one of its linked references, templates or scripts. The first call returns SKILL.md plus a 'linked_files' dict; call again with file_path to read one.",
    "parameters": {
        "type": "object",
        "properties": {
            "name": {
                "type": "string",
                "description": "The skill name (use skills_list to see available skills). For plugin-provided skills, use the qualified form 'plugin:skill'.",
            },
            "file_path": {
                "type": "string",
                "description": "OPTIONAL: Path to a linked file within the skill (e.g., 'references/api.md', 'templates/config.yaml', 'scripts/validate.py'). Omit to get the main SKILL.md content.",
            },
        },
        "required": ["name"],
    },
}

registry.register(
    name="skills_list", toolset="skills", schema=SKILLS_LIST_SCHEMA,
    handler=lambda args, **kw: skills_list(category=args.get("category"), task_id=kw.get("task_id")),
    check_fn=check_skills_requirements, emoji="📚")


def _skill_view_with_bump(args, **kw):
    """Invoke skill_view, then bump view_count/use on success (best-effort). Repeat-view dedup
    mirrors read_file's unchanged-stub: a result byte-identical to one already served for the
    same skill file in this session returns a short stub (cache cleared on context compression)."""
    name = args.get("name", "")
    task_id = kw.get("task_id")
    # The background-review fork shares the parent's task_id (prefix-cache parity). A stub there
    # (a) skips the read-mark its read-before-write guard requires and (b) lets it patch from a
    # possibly-pruned transcript copy (#95976). No dedup in the fork; None also keeps its views
    # out of the parent's bucket.
    dedup_task_id = None if is_background_review() else task_id
    result = skill_view(name, file_path=args.get("file_path"), task_id=task_id)
    with suppress(Exception):
        parsed = json.loads(result)
        if isinstance(parsed, dict) and parsed.get("success"):
            if (stub := dedup_skill_view(dedup_task_id, name, args.get("file_path"), parsed, result)) is not None:
                return stub
            # A review opens a skill to judge or patch it. Counting that as use would keep unused skills
            # fresh for the curator and make every edit look like the skill had been used again.
            if not is_background_review() and (resolved := parsed.get("name") or name):  # canonical name
                from tools.skill_usage import bump_use  # health: allow PLC0415 -- optional telemetry stays inside best-effort boundary
                # Viewing is actively loading the skill to act on it — that counts as use
                # (the curator's stale timer keys off last_used_at).
                bump_use(str(resolved), viewed=True, task_id=kw.get("task_id"), session_id=kw.get("session_id"))
    return result


registry.register(
    name="skill_view", toolset="skills", schema=SKILL_VIEW_SCHEMA, handler=_skill_view_with_bump,
    check_fn=check_skills_requirements, emoji="📚")
