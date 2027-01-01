"""A tool's output: size limits, trimming, saving large output to disk, classifying failures.

**Budget.** How many characters one result and one turn may put into context. Per-tool resolution:
pinned > config overrides > registry > default.

**Output limits.** The ``tool_output`` section of config.yaml:
``max_bytes`` (terminal output cap), ``max_lines`` (read_file pagination cap),
``max_line_length`` (per-line cap before '... [truncated]'). Defaults equal the
constants once hardcoded in terminal_tool / file_operations and the reader never
raises, so behaviour is unchanged when the section is absent or malformed.

**Truncation.** Head/tail truncation for oversized tool output (terminal, execute_code, MCP results).
One algorithm and one notice wording: 40% head (errors surface early) / 60% tail (the most
recent lines matter most) around a single ``... [<LABEL> TRUNCATED - N <unit> omitted out of
T total] ...`` marker, so downstream code that recognises the marker sees one shape. The limits
are the ones above; line-snapped, path-bearing footers (web/browser,
read_file pagination) are different products and stay separate.

**Storage.** Tool result persistence -- preserves large outputs instead of truncating. Layers against
context overflow: (1) per-tool caps inside each tool; (2) ``maybe_persist_tool_result`` —
output over the tool's threshold is persisted and replaced by a preview + path; canonical home
is ALWAYS host-side ``$HERMES_HOME/cache/spillover/{id}_{digest}.txt`` (works for sessions that never
ran a terminal), remote backends get the translated in-sandbox path (probed for readability)
else a copy in the sandbox temp dir; (3) ``enforce_turn_budget``.

**Classification.** Shared helpers for classifying tool result payloads.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shlex
import stat
import tempfile
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import PurePath
from collections.abc import Iterable
from typing import Any, Dict, NamedTuple
from uuid import uuid4

from agent.model_metadata import CHARS_PER_TOKEN
from session_rules.recovery import NO_EFFECT_TOOL_NAMES, tool_may_have_side_effect
from agent.redaction.exact_stream import redact_exact_values
import hermes_constants
from hermes_constants import hermes_home_key
from session_rules.media import (
    _ARCHIVE_NAME_RES, PRUNED_SUBDIR, SPILLOVER_SUBDIR, archive_refs_in_text, spillover_names_in_text,
)
from session_rules.tool_result_pairing import calls_for_rows
from tools.registry import _MAX_TOOL_ERROR_CHARS as _TOOL_ERROR_MAX_LEN, registry

logger = logging.getLogger(__name__)

# --- Budget ---

# Never overridden; read_file=inf prevents infinite persist->read->persist loops. skill_view=inf:
# a skill is the rulebook the model is about to act on, so it loads whole, the same as a skill
# preloaded with ``hermes -s``; a preview of it reads as "I have the skill" with the rules missing.
PINNED_THRESHOLDS: dict[str, float] = {"read_file": float("inf"), "skill_view": float("inf")}

# Single source of truth for the defaults.
DEFAULT_RESULT_SIZE_CHARS: int = 100_000
DEFAULT_TURN_BUDGET_CHARS: int = 200_000
DEFAULT_PREVIEW_SIZE_CHARS: int = 1_500

# Tighter per-result default for ``mcp_`` tools: MCP servers routinely return
# un-paginated 20-50K payloads that sail under the generic 100K threshold; spillover
# keeps the full payload on disk. Config: ``tool_budget.mcp_result_size_chars``.
DEFAULT_MCP_RESULT_SIZE_CHARS: int = 50_000
# Same prefix the untrusted-content wrapper keys on (agent/tool_dispatch_helpers.py).
MCP_TOOL_PREFIX: str = "mcp_"


def _configured_mcp_result_size() -> int:
    """Read ``tool_budget.mcp_result_size_chars`` via ``load_config_readonly`` (the
    sanctioned path; raw config.yaml parsing outside owner modules is test-guarded).
    Any error, missing key or non-positive value returns the built-in default.

    The ``tool_budget:`` block name is shared with the wider configurable-caps proposal (#80508) so the two
    can merge without a key rename.
    """
    try:
        from hermes_cli.config import load_config_readonly
        data = load_config_readonly()
        block = data.get("tool_budget") if isinstance(data, dict) else None
        raw = block.get("mcp_result_size_chars") if isinstance(block, dict) else None
        if raw is not None and int(raw) > 0:
            return int(raw)
    except Exception:
        pass
    return DEFAULT_MCP_RESULT_SIZE_CHARS


@dataclass(frozen=True)
class BudgetConfig:
    """Immutable budget constants: per-result threshold (``resolve_threshold``),
    per-turn aggregate (``turn_budget``) and inline snippet size (``preview_size``)."""

    default_result_size: int = DEFAULT_RESULT_SIZE_CHARS
    turn_budget: int = DEFAULT_TURN_BUDGET_CHARS
    preview_size: int = DEFAULT_PREVIEW_SIZE_CHARS
    mcp_result_size: int = DEFAULT_MCP_RESULT_SIZE_CHARS
    tool_overrides: dict[str, int] = field(default_factory=dict)

    def resolve_threshold(self, tool_name: str) -> int | float:
        """Priority: pinned -> tool_overrides -> mcp_ prefix -> registry per-tool -> default.
        MCP tools get ``mcp_result_size`` (no registry entry). MCP and registry values
        are capped at ``default_result_size`` so a context-scaled budget for a small
        model still constrains tools registering a fixed 100K ``max_result_size_chars``.

        For the default budget this is a no-op because both equal 100K; for a scaled-down budget it prevents
        a per-tool registry value from re-inflating the cap past the model's window (#23767).
        """
        if tool_name in PINNED_THRESHOLDS:
            return PINNED_THRESHOLDS[tool_name]
        if tool_name in self.tool_overrides:
            return self.tool_overrides[tool_name]
        if tool_name.startswith(MCP_TOOL_PREFIX):
            return min(self.mcp_result_size, self.default_result_size)
        registry_value = registry.get_max_result_size(tool_name, default=self.default_result_size)
        if registry_value == float("inf"):
            return registry_value
        return min(registry_value, self.default_result_size)


# Default config -- matches the historical hardcoded behavior exactly.
DEFAULT_BUDGET = BudgetConfig()

# Same rough chars-per-token the estimator uses; a smaller divisor would UNDER-protect small models.
_CHARS_PER_TOKEN: int = CHARS_PER_TOKEN
# Window fraction ONE result / the WHOLE turn's tool output may occupy — well
# under 1.0 since system prompt, schemas, history and the reply all compete.
_PER_RESULT_WINDOW_FRACTION: float = 0.15
_PER_TURN_WINDOW_FRACTION: float = 0.30
# Floors so a tiny model still gets a usable result, never a 0-char budget.
_MIN_RESULT_SIZE_CHARS: int = 8_000
_MIN_TURN_BUDGET_CHARS: int = 16_000


def budget_for_context_window(context_length: int | None) -> BudgetConfig:
    """Return a BudgetConfig scaled to the model's context window: the fixed
    defaults suit 200K+ models but on 65K one result/turn can fill the window.
    The proportional value is clamped to the defaults as a CAP (large models
    stay byte-identical) and floored so a usable preview always survives.

    The fixed defaults (100K result / 200K turn chars) are correct for large (200K+ token) models but blind
    to small ones: on a 65K-token model a single tool result persisted at the 100K-char threshold, or a
    200K-char turn budget (~50K tokens), can by itself approach or exceed the whole window and force an
    oversized request (#23767).
    """
    mcp_result_size = _configured_mcp_result_size()
    if not context_length or context_length <= 0:
        if mcp_result_size == DEFAULT_MCP_RESULT_SIZE_CHARS:
            return DEFAULT_BUDGET
        return BudgetConfig(mcp_result_size=mcp_result_size)
    window_chars = context_length * _CHARS_PER_TOKEN
    return BudgetConfig(
        default_result_size=max(_MIN_RESULT_SIZE_CHARS, min(int(window_chars * _PER_RESULT_WINDOW_FRACTION), DEFAULT_RESULT_SIZE_CHARS)),
        turn_budget=max(_MIN_TURN_BUDGET_CHARS, min(int(window_chars * _PER_TURN_WINDOW_FRACTION), DEFAULT_TURN_BUDGET_CHARS)),
        preview_size=DEFAULT_PREVIEW_SIZE_CHARS,
        mcp_result_size=mcp_result_size,
    )


# --- Output limits ---

DEFAULT_MAX_BYTES = 50_000       # terminal_tool.MAX_OUTPUT_CHARS
DEFAULT_MAX_LINES = 2000         # file_operations.MAX_LINES
DEFAULT_MAX_LINE_LENGTH = 2000   # file_operations.MAX_LINE_LENGTH
# Keyed by profile home: the multiplexed gateway serves every profile from one process, so a
# single slot would hand the launch profile's limits to every other profile.
_cached_limits: dict[str, dict[str, int]] = {}


def _coerce_int(value: Any, default: int, minimum: int) -> int:
    """Return ``value`` as an int >= ``minimum``, or ``default`` on any issue."""
    try:
        iv = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return default if iv < minimum else iv


def _coerce_positive_int(value: Any, default: int) -> int:
    return _coerce_int(value, default, 1)  # positive int, or ``default`` on any issue


def get_tool_output_limits() -> dict[str, int]:
    """Resolved ``{max_bytes, max_lines, max_line_length}``; never raises. Cached per profile
    home for the process — ``_reset_tool_output_limits_cache()`` forces a fresh read."""
    key = hermes_home_key()
    cached = _cached_limits.get(key)
    if cached is not None:
        return cached
    try:
        from hermes_cli.config import load_config
        cfg = load_config() or {}
        section = cfg.get("tool_output") if isinstance(cfg, dict) else None
    except Exception:
        section = None
    if not isinstance(section, dict):
        section = {}
    _cached_limits[key] = limits = {
        "max_bytes": _coerce_positive_int(section.get("max_bytes"), DEFAULT_MAX_BYTES),
        "max_lines": _coerce_positive_int(section.get("max_lines"), DEFAULT_MAX_LINES),
        "max_line_length": _coerce_positive_int(
            section.get("max_line_length"), DEFAULT_MAX_LINE_LENGTH)}
    return limits


def _reset_tool_output_limits_cache() -> None:
    """Reset the cached limits — for tests or after config hot-reload."""
    _cached_limits.clear()


def get_max_bytes() -> int: return get_tool_output_limits()["max_bytes"]
def get_max_lines() -> int: return get_tool_output_limits()["max_lines"]
def get_max_line_length() -> int: return get_tool_output_limits()["max_line_length"]


# What an execute_code cell's terminal() may hold; past it the head/tail window and spill file return.
CELL_TERMINAL_MAX_CHARS = 5_000_000


def terminal_output_limit() -> int:
    """Foreground terminal window. An ``execute_code`` cell gets the output whole: code parses it
    (the notice would land inside a JSON string), and the cell's own stdout cap guards the context. A limit
    the user changed applies there too."""
    from tools.builtin.files.tracking import is_programmatic_read  # health: allow PLC0415 -- file tools import this module
    limit = get_max_bytes()
    return CELL_TERMINAL_MAX_CHARS if limit == DEFAULT_MAX_BYTES and is_programmatic_read() else limit


# --- Truncation ---

HEAD_RATIO = 0.4


def truncation_notice(omitted: int, total: int, *, label: str = "OUTPUT", unit: str = "chars") -> str:
    return f"\n\n... [{label} TRUNCATED - {omitted:,} {unit} omitted out of {total:,} total] ...\n\n"


def head_tail_split(budget: int) -> tuple[int, int]:
    """``(head, tail)`` character budgets for ``budget`` total."""
    head = int(budget * HEAD_RATIO)
    return head, budget - head


def truncate_head_tail(text: str, max_chars: int, *, label: str = "OUTPUT") -> str:
    """``text`` unchanged when it fits ``max_chars``; otherwise head + notice + tail (the kept
    text is exactly ``max_chars`` long, the notice rides on top)."""
    if len(text) <= max_chars:
        return text
    # A cut through a registered secret leaves a fragment no later exact-value scrub matches.
    text = redact_exact_values(text)
    if len(text) <= max_chars:
        return text
    head, tail = head_tail_split(max_chars)
    omitted = len(text) - head - tail
    return text[:head] + truncation_notice(omitted, len(text), label=label) + text[-tail:]


# --- Storage ---

PERSISTED_OUTPUT_TAG = "<persisted-output>"
PERSISTED_OUTPUT_CLOSING_TAG = "</persisted-output>"
_LINK_HEAD_BYTES = 16_384
STORAGE_DIR = os.path.join(tempfile.gettempdir(), "hermes-results")
_ARCHIVE_SUBDIRS = (SPILLOVER_SUBDIR, PRUNED_SUBDIR)
# Fallback spillover age only (unreadable config); the real default is the session
# retention window — see _spillover_retention_hours().
SPILLOVER_MAX_AGE_HOURS = 24
_BUDGET_TOOL_NAME = "__budget_enforcement__"
# The exact key set tools/mcp/handlers.py::_render_call_tool_result emits. A JSON object whose
# keys stay inside this set is that handler's own envelope, never an arbitrary tool's JSON payload.
_MCP_ENVELOPE_KEYS = frozenset({"result", "structuredContent", "_meta"})
_ENVELOPE_METADATA_TAG = "<mcp-result-metadata>"
_ENVELOPE_METADATA_CLOSING_TAG = "</mcp-result-metadata>"
_TOOL_METADATA_TAG = "<tool-result-metadata>"
_TOOL_METADATA_CLOSING_TAG = "</tool-result-metadata>"
_UNSAFE_RESULT_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_.-]+")
_MAX_RESULT_FILENAME_STEM = 120

_spillover_prune_lock = threading.Lock()
_spillover_pruned_homes: set = set()  # profile home keys already swept this process


def get_spillover_dir():
    """Return $HERMES_HOME/cache/spillover as a Path (not created)."""
    from hermes_constants import get_hermes_home
    return get_hermes_home() / SPILLOVER_SUBDIR


def _spillover_retention_hours() -> int:
    """Default spillover age = the session retention window (``sessions.retention_days``).
    Spill files are archives the durable transcript points at, not a cache: a session resumed
    days later must still find what the ``<persisted-output>`` pointer promises (#126351).
    Falls back to the legacy 24h cache age when the config is unreadable."""
    try:
        from hermes_cli.config import load_config_readonly
        days = float((load_config_readonly().get("sessions") or {}).get("retention_days", 90))
        if not math.isfinite(days):  # YAML ``.inf`` / ``.nan`` parse as floats; int() would raise
            return SPILLOVER_MAX_AGE_HOURS
    except Exception:  # health: allow BLE001 -- any config read/parse failure means the legacy floor
        return SPILLOVER_MAX_AGE_HOURS
    # ``retention_days: 0`` is legal (ended sessions pruned at once) but session prune never
    # touches OPEN sessions, while a zero-hour spill cutoff deletes the file the first spill
    # just wrote (the pointer then names a missing path). Floor at the legacy cache age.
    return max(SPILLOVER_MAX_AGE_HOURS, int(days * 24))


# How an archive is named inside transcript text, and the set the transcript holds: session_rules.media
# (the store reads the same rules when a delete retires a session's archives).


_ARCHIVE_PATH_RE = re.compile(r"(?:^|[/\\])(spillover|hermes-results|pruned)[/\\]([^/\\]+)$")
_ARCHIVE_KIND_SUBDIRS = {"pruned": PRUNED_SUBDIR, "spillover": SPILLOVER_SUBDIR}
_MAX_ARCHIVE_CANDIDATES = 5
_ARCHIVE_EXT_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,7}$")
_ARCHIVE_DIGEST_RE = re.compile(r"_(?P<digest>[0-9a-f]{16})(?:_[0-9a-f]{32})?$")
_PRUNED_ID_RE = re.compile(
    r"^(?:(?P<session>.+)_)?\d{6,8}T\d{4,6}Z?_(?:.*?_)?(?P<short_id>[0-9a-f]{8})"
    r"(?:_\d{1,3})?(?:_[0-9a-f]{10,32}){0,3}(?:\.[A-Za-z0-9]{1,8})?$"
)
_STRONG_CANDIDATE_RANK = 2


def _archive_candidate_ranker(kind: str, basename: str):
    """Return a scorer ranking sibling archive filenames in *kind* for a miscopied *basename*:
    4 = exact stem, 3 = matching 16-hex digest, 2 = matching digest prefix, 1 = call-ID-only, 0 = no match."""
    req_stem = _ARCHIVE_EXT_RE.sub("", basename)
    if not req_stem:
        return None
    req_dm = _ARCHIVE_DIGEST_RE.search(req_stem)
    req_digest = req_dm.group("digest") if req_dm else ""
    if kind == "pruned":
        m = _PRUNED_ID_RE.match(basename)
        req_key = (m.group("session") or "", m.group("short_id")) if m else None

        def _rank_pruned(name: str) -> int:
            cand_stem = _ARCHIVE_EXT_RE.sub("", name)
            if cand_stem == req_stem:
                return 4
            cand = _PRUNED_ID_RE.match(name) if req_key is not None else None
            if cand is None or (cand.group("session") or "", cand.group("short_id")) != req_key:
                return 0
            cand_dm = _ARCHIVE_DIGEST_RE.search(cand_stem) if req_digest else None
            return 3 if cand_dm is not None and cand_dm.group("digest") == req_digest else 1
        return _rank_pruned

    req_id = req_stem[:req_dm.start()] if req_dm else req_stem

    def _rank_spillover(name: str) -> int:
        cand_stem = _ARCHIVE_EXT_RE.sub("", name)
        if cand_stem == req_stem:
            return 4
        cm = _ARCHIVE_DIGEST_RE.search(cand_stem)
        cand_id = cand_stem[:cm.start()] if cm else cand_stem
        cand_digest = cm.group("digest") if cm else ""
        if cand_id and (cand_id == req_id or cand_id == req_stem):
            return 3 if req_digest and cand_digest == req_digest else 1
        if (cand_id and cand_digest and req_stem.startswith(cand_id + "_")
                and len(tail := req_stem[len(cand_id) + 1:]) >= 6 and cand_digest.startswith(tail)):
            return 2
        return 0
    return _rank_spillover


def _find_archive_candidates(kind: str, basename: str) -> tuple[list[str], bool]:
    """Up to 5 readable sibling archive paths inside this home's archive dir, strongest then newest first,
    along with whether any returned candidate matched the exact stem or content digest."""
    subdir = _ARCHIVE_KIND_SUBDIRS.get(kind)
    backend = _archive_backend() if subdir and basename not in (".", "..") else None
    ranker = _archive_candidate_ranker(kind, basename) if backend is not None else None
    if subdir is None or ranker is None:
        return [], False
    home = hermes_constants.get_hermes_home()
    archive_dir = home / subdir
    scored: list[tuple[int, int, str, str]] = []
    try:
        if not archive_dir.is_dir() or not archive_dir.resolve().is_relative_to(home.resolve()):
            return [], False
        with os.scandir(archive_dir) as entries:
            for entry in entries:
                name = entry.name
                if (name == basename or not name.endswith((".json", ".txt"))
                        or not _ARCHIVE_NAME_RE.fullmatch(name) or not (rank := ranker(name))):
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    scored.append((rank, info.st_mtime_ns, name, str(archive_dir / name)))
    except OSError:
        return [], False
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    picked: list[tuple[int, str]] = []
    for rank, _, _, host_path in scored:
        shown = host_path if backend == "local" else _archive_stub_path(host_path)
        if shown:
            picked.append((rank, shown))
            if len(picked) == _MAX_ARCHIVE_CANDIDATES:
                break
    return [path for _, path in picked], any(rank >= _STRONG_CANDIDATE_RANK for rank, _ in picked)


def expired_archive_fields(path: str) -> dict:
    """Extra read_file not-found fields for a persisted-tool-result path: suggest sibling candidates
    when the archive still exists under a miscopied name, else report it as expired (#126351)."""
    match = _ARCHIVE_PATH_RE.search(path) if isinstance(path, str) else None
    if match is None:
        return {}
    candidates, has_strong_match = _find_archive_candidates(match.group(1), match.group(2))
    if candidates:
        hint = (
            "No archive exists at that exact path; the filename may have been miscopied "
            "(for example, a wrong timestamp or extension). A matching saved result may "
            "still exist at archive_candidates — try read_file on the top candidate before "
            "re-running the original tool."
            if has_strong_match else
            "No archive exists at that exact path; archive_candidates only matched by call ID "
            "(not exact filename stem or content digest). Different sessions or resumed runs "
            "can reuse a call ID with unrelated output, so inspect any candidate with read_file "
            "to verify its content before relying on it."
        )
        return {"archive_candidates": candidates, "hint": hint}
    return {"expired": True, "hint": (
            "This was a persisted tool result archive and it has expired (pruned with its "
            "session or by the cache sweep); the full output is no longer recoverable. Inspect "
            "the current state before re-running the original tool — the call that produced it "
            "may already have taken effect.")}


def referenced_spillover_names(spill_dir) -> set | None:
    """Basenames under *spill_dir* (``cache/spillover`` or ``cache/pruned``) still referenced by any
    message in the home's ``state.db``, or for a spill by a prune original such a message names;
    ``None`` when the reference set is unknown (see :func:`referenced_archive_refs`)."""
    home = spill_dir.parent.parent
    refs = referenced_archive_refs(home)
    prefix = f"cache/{spill_dir.name}/"
    if refs and prefix == SPILLOVER_SUBDIR + "/":
        try:
            for ref in [ref for ref in refs if ref.startswith(PRUNED_SUBDIR + "/")]:
                refs.update(prefix + name for name in spills_linked_from(home / ref))
        except OSError:
            return None  # an unreadable original may link any spill: keep them all
    return None if refs is None else {ref[len(prefix):] for ref in refs if ref.startswith(prefix)}


def spills_linked_from(original) -> set:
    """Spill basenames the prune original at *original* links to. The original of an oversized result is
    only its preview and the path of the full file. That block is small, so a bounded head is read."""
    try:
        with open(original, "rb") as fh:
            head = fh.read(_LINK_HEAD_BYTES).decode("utf-8", errors="replace")
    except FileNotFoundError:
        return set()
    return spillover_names_in_text(head) if PERSISTED_OUTPUT_TAG in head else set()


def referenced_archive_refs(home) -> set | None:
    """``cache/<dir>/<name>`` archive references held by any message in *home*'s ``state.db``.

    ``set()`` when no database exists (no sessions → nothing references anything), ``None``
    when the reference set is UNKNOWN (unreadable database/query) so callers fail closed
    and keep the files; a read-only handle is enough, the write path owns the locks."""
    from persistence.core.errors import STORE_FAILURES
    from persistence_assembly import open_persistence_reader

    db_path = home / "state.db"
    if not db_path.exists():
        return set()
    try:
        refs: set = set()
        with open_persistence_reader(db_path) as store:
            for content, api_content in store.messages.spillover_reference_rows():
                refs.update(archive_refs_in_text(content, api_content))
    except (OSError, *STORE_FAILURES):
        return None
    return refs


def cleanup_spillover_cache(max_age_hours: int | None = None) -> int:
    """Delete archive files (``cache/spillover`` and the prune originals in ``cache/pruned``) older
    than *max_age_hours*; returns count removed (same
    contract as the ``cleanup_*_cache`` helpers the gateway housekeeping loop runs hourly).
    A ``None`` age means the session retention window, not a cache TTL — an explicit
    ``max_age_hours`` (tests, legacy callers) still wins. An expired file is deleted only
    when no message in the home's state.db references it: the transcript's
    ``<persisted-output>`` promise outlives the archive's mtime exactly as long as the
    owning session does (#126351) — referenced archives leave with their session, via the
    unlink SessionDB delete/prune performs, not with the age sweep."""
    age_hours = _spillover_retention_hours() if max_age_hours is None else max_age_hours
    cutoff = time.time() - (age_hours * 3600)
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    return sum(_sweep_archive_dir(home / subdir, cutoff) for subdir in _ARCHIVE_SUBDIRS)


def _sweep_archive_dir(archive_dir, cutoff: float) -> int:
    """Unlink files in *archive_dir* older than *cutoff* that no state.db message references."""
    expired = []
    try:
        entries = list(archive_dir.iterdir())
    except OSError:
        return 0
    for f in entries:
        try:
            if f.is_file() and f.stat().st_mtime < cutoff:
                expired.append(f)
        except OSError:
            pass
    if not expired:
        return 0
    referenced = referenced_spillover_names(archive_dir)
    removed = 0
    for f in expired:
        if referenced is None or f.name in referenced:  # unknown set: fail closed, keep
            continue
        try:
            f.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def _prune_spillover_once() -> None:
    """Best-effort prune, at most once per process PER PROFILE HOME (CLI-only installs never run
    housekeeping; a multiplexed gateway must sweep every profile's ``cache/spillover``, not just the
    first one that spilled)."""
    from hermes_constants import hermes_home_key
    home_key = hermes_home_key()
    with _spillover_prune_lock:
        if home_key in _spillover_pruned_homes:
            return
        _spillover_pruned_homes.add(home_key)
    try:
        if removed := cleanup_spillover_cache():
            logger.debug("Pruned %d expired spillover file(s)", removed)
    except Exception as exc:
        logger.debug("Spillover prune failed: %s", exc)


def _is_host_side_env(env) -> bool:
    """True when this process should write the spill file directly: ``env=None`` (no sandbox
    yet) or a backend whose files are the host's. Others resolve ``read_file`` inside the sandbox."""
    if env is None:
        return True
    from terminal_backends.environment import env_uses_host_filesystem

    return env_uses_host_filesystem(env)


def _write_to_spillover(content: str, filename: str, subdir: str = SPILLOVER_SUBDIR, exclusive: bool = False):
    """Write host-side to $HERMES_HOME/<subdir> (default cache/spillover); returns path str or None.

    The write is read back and compared byte-for-byte before the caller tells the model "Full
    output saved": a partially-flushed or corrupted file (quota, ENOSPC race) fails closed to the
    bounded inline truncation instead of referencing an archive that silently lost bytes.

    The file is owner-only: it holds raw tool output (``env``, a config file, an MCP reply). The folder keeps
    its own mode, because the sandboxes mount it. The Docker backend keeps the umask: an image that runs as
    another non-root user could not open the file through the mount. A prune original has no other copy, and
    a spill's fallback copy is in the container's ``/tmp``, a tmpfs that a restart empties.
    """
    mode = 0o666 if _archive_backend() == "docker" else 0o600

    def create(name, flags):
        return os.open(name, flags, mode)

    data = content.encode("utf-8", errors="replace")
    created = False
    try:
        from hermes_constants import get_hermes_home
        spill_dir = get_hermes_home() / subdir
        spill_dir.mkdir(parents=True, exist_ok=True)
        path = spill_dir / filename
        # Call IDs repeat across sessions. Claim each filename atomically, including
        # the fallback: a prior transcript may still refer to either path.
        while True:
            try:
                stream = open(path, "xb", opener=create)
            except FileExistsError:
                if exclusive:
                    raise
                if path.stat().st_size == len(data) and path.read_bytes() == data:
                    if mode == 0o600 and (current := path.stat().st_mode) & 0o077:
                        # Saved before files were owner-only, or on Docker. Only ever tightened here.
                        try:
                            os.chmod(path, current & mode)
                        except OSError as exc:  # a filesystem without modes: the saved result still counts
                            logger.debug("Could not make %s owner-only: %s", path, exc)
                    # Renew before cleanup: this turn has not recorded its reference yet.
                    os.utime(path, None)
                    _prune_spillover_once()
                    return str(path)
                if path.name == filename:
                    path = path.with_name(f"{path.stem}_{hashlib.sha256(data).hexdigest()[:16]}{path.suffix}")
                else:
                    # An identical retry may reach the fallback while it is still being
                    # written. Save a separate copy rather than waiting or losing the link.
                    path = path.with_name(f"{path.stem}_{uuid4().hex}{path.suffix}")
                    stream = open(path, "xb", opener=create)
                    break
            else:
                break
        with stream as fh:
            created = True
            fh.write(data)
        persisted_size = os.stat(path).st_size
        # Size first (cheap), then the bytes: the content is already in memory.
        exact = persisted_size == len(data) and path.read_bytes() == data
    except OSError as exc:
        if created:
            try:
                path.unlink()
            except OSError as cleanup_error:
                logger.warning("Partial archive cleanup failed for %s: %s", path, cleanup_error)
        logger.warning("Archive write to %s failed for %s: %s", subdir, filename, exc)
        return None
    if not exact:
        logger.warning(
            "Spillover write for %s is not lossless (%d bytes on disk, "
            "expected %d, or the bytes differ) — discarding archive",
            filename, persisted_size, len(data),
        )
        try:
            path.unlink()
        except OSError:
            pass
        return None
    _prune_spillover_once()
    return str(path)


def _sandbox_visible_spillover_path(host_path: str, env) -> str | None:
    """Path where a remote backend can read *host_path*, or None. Translates via the image
    tools' helper, forces a sync for synced backends, then PROBES readability — a persistent
    container created before spillover joined the mount list lacks the bind mount and must
    fall back to the in-sandbox write."""
    try:
        from terminal_backends.credential_files import to_agent_visible_cache_path
        visible = to_agent_visible_cache_path(host_path)
        if visible is None:
            return None
    except Exception as exc:
        logger.debug("Spillover path translation failed: %s", exc)
        return None
    try:
        if (sync_manager := getattr(env, "_sync_manager", None)) is not None:
            sync_manager.sync(force=True)
    except Exception as exc:
        logger.debug("Spillover sync failed: %s", exc)
    try:
        if env.execute(f"test -r {shlex.quote(visible)}", timeout=15).get("returncode", 1) == 0:
            return visible
    except Exception as exc:
        logger.debug("Spillover readability probe failed: %s", exc)
    return None


def _path_before_sandbox_starts(host_path: str) -> str:
    """Where the first ``read_file`` finds *host_path* when no sandbox runs yet: starting one mounts or syncs
    ``cache/spillover``, and the host's own path does not exist there (#154749). Unchanged on the local backend."""
    from terminal_backends.credential_files import to_agent_visible_cache_path  # health: allow PLC0415 -- backends import tools.results
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable  # health: allow PLC0415 -- same cycle
    try:
        return to_agent_visible_cache_path(host_path) or host_path
    except TerminalPolicyUnavailable:
        return host_path


def _resolve_storage_dir(env) -> str:
    """Return the best temp-backed storage dir for this environment."""
    get_temp_dir = getattr(env, "get_temp_dir", None)
    temp_dir = None
    if callable(get_temp_dir):
        try:
            temp_dir = get_temp_dir()
        except Exception as exc:
            logger.debug("Could not resolve env temp dir: %s", exc)
    return f"{temp_dir.rstrip('/') or '/'}/hermes-results" if temp_dir else STORAGE_DIR


def _safe_result_filename(tool_use_id: str, ext: str = "txt") -> str:
    """Return a single safe filename for a tool result id."""
    raw_id = str(tool_use_id or "tool_result")
    safe_stem = _UNSAFE_RESULT_FILENAME_CHARS.sub("_", raw_id).strip("._-")
    changed = safe_stem != raw_id
    safe_stem = safe_stem or "tool_result"
    if changed or len(safe_stem) > _MAX_RESULT_FILENAME_STEM:
        digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:12]
        safe_stem = safe_stem[:_MAX_RESULT_FILENAME_STEM].rstrip("._-") or "tool_result"
        safe_stem = f"{safe_stem}_{digest}"
    return f"{safe_stem}.{ext}"


# Built-in backends that publish ``cache/pruned`` (``terminal_backends.credential_files._CACHE_DIRS``): persistent Docker
# bind-mounts it, modal/ssh/daytona/vercel_sandbox file-sync it, at the path ``to_agent_visible_cache_path`` names.
_ARCHIVE_PUBLISHING_BACKENDS = frozenset({"docker", "modal", "ssh", "daytona", "vercel_sandbox"})


def _archive_backend() -> str | None:
    """The active terminal backend when ``read_file`` there can open a ``cache/pruned`` archive: ``"local"``
    (host paths) or a backend that publishes the folder. None keeps every result whole: a plugin or unknown
    backend (nothing says it mounts the folder), a hosted scope (its own sandbox, no host cache), or an
    unresolvable policy (refusal scope). Decided on the backend: the prune holds no environment to probe."""
    from terminal_backends.hosted_scope import hosted_scope
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable, terminal_env
    from tools.terminal_tool import _docker_session_isolation_enabled  # health: allow PLC0415 -- terminal backends import tools.results

    if hosted_scope() is not None:
        return None
    try:
        if _docker_session_isolation_enabled():
            return None
        backend = terminal_env("TERMINAL_ENV", "local").strip().lower() or "local"
    except TerminalPolicyUnavailable:
        return None
    return backend if backend == "local" or backend in _ARCHIVE_PUBLISHING_BACKENDS else None


def _backend_reads_host_files() -> bool:
    """True only on the ``local`` backend (outside a hosted scope): the one place a host path is the model's."""
    return _archive_backend() == "local"


def _archive_stub_path(host_path: str) -> str | None:
    """Where the model's ``read_file`` finds the archive at *host_path*: the ``~/``-relative display path on
    the local backend, else the mounted/synced path (``/root/.hermes/...`` or ``~/.hermes/...``). Always
    ``/``-separated, so the reference scan finds ``cache/pruned/<name>`` in either form."""
    from pathlib import Path, PurePath

    from hermes_constants import display_hermes_home, get_hermes_home

    if _archive_backend() != "local":
        from terminal_backends.credential_files import to_agent_visible_cache_path

        return to_agent_visible_cache_path(host_path)
    rel = Path(host_path).relative_to(get_hermes_home())
    return f"{PurePath(display_hermes_home()).as_posix()}/{rel.as_posix()}"


# A saved result whose name ends in the digest of its content (a retry suffix may follow).
_CONTENT_NAMED_RE = re.compile(
    r"(?:^|/)(cache/(?:spillover|pruned)/[A-Za-z0-9_.-]*_([0-9a-f]{16})(?:_[0-9a-f]{32})?\.(?:txt|json))\Z")


def _content_named(filename: str, content: str) -> str:
    """*filename* plus a digest of *content*, which is how a moved file proves it is the result a pointer names."""
    stem, ext = os.path.splitext(filename)
    return f"{stem}_{hashlib.sha256(content.encode('utf-8', errors='replace')).hexdigest()[:16]}{ext}"


@lru_cache(maxsize=32)
def _file_digest(path: str, _mtime_ns: int, _size: int) -> str:
    """Digest of the file at *path*, streamed; the stat arguments let every later page of an unchanged file reuse it."""
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()[:16]


def current_archive_path(path: str, resolved):
    """The file to read for *path*: *resolved* while it exists, else this home's copy of the saved result it names
    (a pointer recorded before the home moved), else *resolved*, which reports the miss.

    Session and call ids repeat across homes, so the name alone proves nothing: a copy counts only when its bytes
    match the digest in its name. Results saved before names carried one are readable in place only."""
    match = _CONTENT_NAMED_RE.search(path.replace("\\", "/"))
    if match is None or os.path.exists(resolved):
        return resolved
    candidate = hermes_constants.get_hermes_home() / match[1]
    try:
        if candidate.is_file():
            info = candidate.stat()
            if _file_digest(str(candidate), info.st_mtime_ns, info.st_size) == match[2]:
                return candidate
    except OSError as exc:
        logger.debug("Moved archive %s is unreadable: %s", candidate, exc)
    return resolved


def write_pruned_original(content: str, session_id: str, tool_name: str, tool_call_id: str) -> tuple[str, str] | None:
    """Archive one tool result's full original before the proactive prune shortens it.

    Writes ``$HERMES_HOME/cache/pruned/<session>_<UTC stamp>_<tool>_<short id>_<digest>.<json|txt>`` (``.json``
    when the body parses as JSON), read back and compared byte-for-byte like a spill. Returns
    ``(host path, stub path)``; the stub path is the ``~/``-relative display path, always ``/``-separated so
    the reference scan finds ``cache/pruned/<name>``; on a sandboxed backend it is the path the sandbox reads
    (:func:`_archive_stub_path`). None when the backend cannot open the archive or the write failed: the
    caller then must keep that result unpruned.
    """
    try:
        json.loads(content)
        ext = "json"
    except (ValueError, RecursionError):  # malformed, or nested past the decoder's limit
        ext = "txt"
    if (backend := _archive_backend()) is None:
        return None
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    short_id = hashlib.sha256(str(tool_call_id or "").encode("utf-8")).hexdigest()[:8]
    home = hermes_constants.get_hermes_home()
    archive_dir = home / PRUNED_SUBDIR
    # Resumed histories can repeat a tool_call_id: suffix until the name is free, then create exclusively.
    filename = next(
        name for n in range(1_000)
        if not (archive_dir / (name := _content_named(_safe_result_filename(
            f"{session_id}_{stamp}_{tool_name}_{short_id}" + (f"_{n}" if n else ""), ext), content))).exists())
    host_path = str(archive_dir / filename)
    if (written := _write_to_spillover(content, filename, PRUNED_SUBDIR, exclusive=True)) is None:
        return None
    if backend == "local" and written == host_path:  # saved under this home: its name is already relative to it
        return host_path, f"{PurePath(hermes_constants.display_hermes_home(home)).as_posix()}/{PRUNED_SUBDIR}/{filename}"
    stub = _archive_stub_path(host_path)
    return (host_path, stub) if stub else None


# ── Archive-before-stub: compaction / proactive-prune originals under cache/pruned/ ──
# Every tool result a prune or compaction is about to shorten is first written, byte-verified, to
# ``$HERMES_HOME/cache/pruned/`` and its stub names that file, so ``read_file`` gets the exact output
# back. A result whose write fails keeps its full body; the files share the spillover sweeper above.

ARCHIVE_POINTER_SEP = " — full result: "
# A displayed home may contain spaces. The writer appends the pointer at the end of the stub,
# before any safety suffix. A read_file result can itself quote a stub, so don't search a whole envelope.
_ARCHIVE_POINTER_RE = re.compile(
    r' — full result: (?:\S*|(?:~/|/|[A-Za-z]:/)[^\r\n"]*/)cache/pruned/[A-Za-z0-9_.-]+\Z')
_ARCHIVE_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")  # the names the writer makes and the sweeper finds


def has_archive_pointer(content: str) -> bool:
    """True for a prune stub that names its archived original: already shortened, never re-summarized
    (the pointer is the only way back to the body)."""
    if len(content) >= 2_000 or ARCHIVE_POINTER_SEP not in content:
        return False
    from agent.compaction.attempt import without_skill_safety_rule  # health: allow PLC0415 -- tail imports results
    return _ARCHIVE_POINTER_RE.search(without_skill_safety_rule(content)) is not None


def _with_pointer(content: Any, display_path: str) -> Any:
    """Stub *content* with the archive pointer, kept before an attached Skill Safety Rule."""
    pointer = f"{ARCHIVE_POINTER_SEP}{display_path}"
    if isinstance(content, list):
        return [*content, {"type": "text", "text": pointer.strip(" —")}]
    from agent.compaction.attempt import _SKILL_SAFETY_SUFFIX

    head, sep, rule = str(content).partition(_SKILL_SAFETY_SUFFIX)
    return f"{head}{pointer}{sep}{rule}"


def _readback_archive_path(tool_name: str, tool_args: str) -> str | None:
    """The stub path of the archive a ``read_file`` call read back, or None.

    Only when the call's ``path`` is absolute (after ``~``) and names an existing file directly inside
    this home's ``cache/pruned``, on a backend that reads host files: that result's original is already
    archived, so the prune points at it again instead of writing a copy of the rendering. Anything else
    (a look-alike elsewhere, a missing file, a relative path, a sandboxed backend) takes the usual path."""
    if tool_name != "read_file":
        return None
    from pathlib import Path, PurePath

    from agent.compaction.context_compressor import _json_dict
    from hermes_constants import display_hermes_home, get_hermes_home

    path = _json_dict(tool_args).get("path")
    if not isinstance(path, str) or not path or not _backend_reads_host_files():
        return None
    try:
        candidate = Path(os.path.expanduser(path))
        if not candidate.is_absolute():
            return None
        candidate = candidate.resolve()
        if (candidate.parent != (get_hermes_home() / PRUNED_SUBDIR).resolve() or not candidate.is_file()
                or not _ARCHIVE_NAME_RE.fullmatch(candidate.name)):
            return None
    except (OSError, ValueError, RuntimeError):  # unreadable path, embedded NUL, symlink loop
        return None
    return f"{PurePath(display_hermes_home()).as_posix()}/{PRUNED_SUBDIR}/{candidate.name}"


def archive_pruned_originals(
    messages: list[dict[str, Any]], pruned: list[dict[str, Any]], session_id: str,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Write the original of every tool row *pruned* changed; returns ``(rows, written host paths, reverted)``.

    A changed row whose archive write fails is put back to its original (``reverted`` counts them),
    so the caller re-checks its reclaim gate and never commits a stub without a file behind it. A row
    that already names its archive is left as the prune made it: its original is on disk.
    """
    # One pairing rule with compaction: a repeated id must not hand an older result a later call's arguments
    # (a read-back would then skip saving that result's own original).
    call_at = calls_for_rows(messages)
    rows, written, reverted = list(pruned), [], 0
    for i, (original, replacement) in enumerate(zip(messages, pruned)):
        if (not isinstance(original, dict) or original.get("role") != "tool"
                or not isinstance(replacement, dict) or replacement.get("content") == original.get("content")):
            continue
        body = original.get("content")
        if isinstance(body, str) and has_archive_pointer(body):
            continue
        text = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
        call_id = str(original.get("tool_call_id") or "")
        tool_name, tool_args = call_at[i]
        if (read_back := _readback_archive_path(tool_name, tool_args)) is not None:
            rows[i] = {**replacement, "content": _with_pointer(replacement.get("content"), read_back)}
            continue
        archived = write_pruned_original(text, session_id or "session", tool_name, call_id)
        if archived is None:
            rows[i], reverted = dict(original), reverted + 1
            continue
        written.append(archived[0])
        rows[i] = {**replacement, "content": _with_pointer(replacement.get("content"), archived[1])}
    return rows, written, reverted


def archive_compaction_drops(
    messages: list[dict[str, Any]], dropped: list[dict[str, Any]], session_id: str,
) -> tuple[list[dict[str, Any]], list[str], int]:
    """:func:`archive_pruned_originals` for a compaction's tool-result drops (window prune, lean tail).

    A compaction must still reclaim where ``read_file`` cannot open an archive (plugin backends, a hosted
    scope), so there the plain stubs stand and nothing is written; elsewhere a result whose write fails
    keeps its original, and the compaction proceeds with the rest.
    """
    if _archive_backend() is None:
        return dropped, [], 0
    return archive_pruned_originals(messages, dropped, session_id)


ARCHIVE_LIST_HEADING = "Archived tool output (exact originals; read_file a path to recover one):"
# Hard cap on one appended list (heading and overflow line included). A tool-heavy window can replace
# hundreds of results; listing every path grew committed summaries to 40-75KB of file names.
ARCHIVE_LIST_MAX_CHARS = 4_000
_ARCHIVE_LIST_OVERFLOW = "- ... {count:,} older archived output(s) not listed; their originals stay in session history"
# Exactly what archive_list_for_summary appends: the heading, then only "- <path>/cache/pruned/<name>" lines,
# then at most one overflow line.
_ARCHIVE_LIST_BLOCK_RE = re.compile(
    r"\n*" + re.escape(ARCHIVE_LIST_HEADING) + r"(?:\n- [^\n]*cache/pruned/[A-Za-z0-9_.-]+)+"
    + r"(?:\n" + re.escape(_ARCHIVE_LIST_OVERFLOW.split("{", 1)[0]) + r"\d[\d,]* older archived output\(s\) not listed"
    + r"[^\n]*)?(?=\n|$)")


def strip_archive_list(summary: str) -> str:
    """*summary* without the archive list block(s) a compaction appended (a summary written before lists
    stopped re-stacking can carry several). Only the generated shape matches, so a quoted heading in summary
    text survives. The lists stay on the stored rows the retention sweep reads."""
    return _ARCHIVE_LIST_BLOCK_RE.sub("", summary).rstrip() if ARCHIVE_LIST_HEADING in summary else summary


def _row_text(row: Any) -> str:
    content = row.get("content") if isinstance(row, dict) else None
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)


def pruned_archive_refs(rows: Any) -> set[str]:
    """``cache/pruned/<name>`` archives the message *rows* point at."""
    return {ref for ref in archive_refs_in_text(*map(_row_text, rows)) if ref.startswith(PRUNED_SUBDIR + "/")}


def ordered_pruned_archive_refs(rows: Any) -> list[str]:
    """``pruned_archive_refs`` in transcript order, oldest first, each kept at its LAST mention. Archive names
    carry a one-second timestamp then a tool name and a hash, so a batch archived in one second sorts by tool
    and hash, not age: only the transcript knows which result is newest."""
    last: dict[str, None] = {}
    for text in map(_row_text, rows):
        for name in _ARCHIVE_NAME_RES[PRUNED_SUBDIR].findall(text):  # the one pointer grammar
            ref = f"{PRUNED_SUBDIR}/{name}"
            last.pop(ref, None)
            last[ref] = None
    return list(last)


def _sandbox_archive_paths(home: Any, refs: list[str]) -> list[str]:
    """Where the sandbox reads each archive. One folder holds them all, so the first translation (backend, container
    mounts) answers for every plain name; a name that can lead out of the folder is translated on its own."""
    paths, folder, known = [], None, False
    for ref in refs:
        host_path, name = str(home / ref), ref[len(PRUNED_SUBDIR) + 1:]
        plain = name not in (".", "..") and not os.path.islink(host_path)
        if plain and known:
            path = folder and folder + name
        else:
            path = _archive_stub_path(host_path)
            if plain and (path is None or path.endswith("/" + name)):
                folder, known = path and path[:-len(name)], True
        if path:
            paths.append(path)
    return paths


def bounded_archive_list(paths: list[str], max_chars: int | None = None) -> str:
    """The appended list block for *paths* (oldest first), never longer than *max_chars* (default
    ``ARCHIVE_LIST_MAX_CHARS``): the newest paths that fit, then one line counting the older ones left out.
    An unlisted archive loses only its file pointer (the retention sweep may reclaim it); the row it came
    from stays in session history."""
    if not paths:
        return ""
    max_chars = ARCHIVE_LIST_MAX_CHARS if max_chars is None else max_chars
    lead = "\n\n" + ARCHIVE_LIST_HEADING
    lines = [f"\n- {path}" for path in paths]
    if len(lead) + sum(map(len, lines)) <= max_chars:
        return lead + "".join(lines)
    kept: list[str] = []
    size = len(lead)
    for line in reversed(lines):
        overflow = "\n" + _ARCHIVE_LIST_OVERFLOW.format(count=len(lines) - len(kept) - 1)
        if size + len(line) + len(overflow) > max_chars:
            break
        kept.append(line)
        size += len(line)
    if not kept:  # not even one path fits beside the count: say nothing rather than overrun the cap
        return ""
    return lead + "".join(reversed(kept)) + "\n" + _ARCHIVE_LIST_OVERFLOW.format(count=len(lines) - len(kept))


def archive_list_for_summary(named: Iterable[str], kept: list[dict[str, Any]]) -> str:
    """The *named* archives no row of *kept* (the committed transcript, summary included) points at, as a
    deterministic list to append to the committed summary; ``""`` when none. The generated summary may drop
    a pointer: this list keeps the model's recovery path, and the reference the retention sweep reads,
    whatever the summarizer wrote. Bounded by ``bounded_archive_list``, which keeps the newest: pass *named*
    oldest first (``ordered_pruned_archive_refs``); an unordered set is listed sorted."""

    ordered = sorted(named) if isinstance(named, (set, frozenset)) else list(dict.fromkeys(named))
    present = pruned_archive_refs(kept)
    missing = [ref for ref in ordered if ref not in present]
    if not missing:
        return ""
    home = hermes_constants.get_hermes_home()
    if _backend_reads_host_files():  # refs are already relative to this home: one display prefix serves all
        prefix = PurePath(hermes_constants.display_hermes_home(home)).as_posix()
        paths = [f"{prefix}/{PurePath(ref).as_posix()}" for ref in missing]
    else:
        paths = _sandbox_archive_paths(home, missing)
    return bounded_archive_list(paths)


def discard_archives(paths: list[str]) -> None:
    """Unlink archives written for a prune that did not commit (nothing points at them)."""
    for path in paths:
        try:
            os.unlink(path)
        except OSError:
            pass  # unreferenced: the retention sweep reclaims it


def generate_preview(content: str, max_chars: int = DEFAULT_PREVIEW_SIZE_CHARS) -> tuple[str, bool]:
    """Truncate at last newline within max_chars. Returns (preview, has_more)."""
    if len(content) <= max_chars:
        return content, False
    last_nl = content.rfind("\n", 0, max_chars)
    return content[:last_nl + 1 if last_nl > max_chars // 2 else max_chars], True


class _Pageable(NamedTuple):
    """A spill file laid out as ``lead + text + trail``; only ``text`` is the result's own text."""

    text: str
    lead: str = ""
    trail: str = ""
    command_output: bool = False
    preview_lead: str = ""

    @property
    def content(self) -> str:
        return f"{self.lead}{self.text}{self.trail}"


def _tool_metadata_block(fields: dict) -> str:
    metadata = json.dumps(fields, ensure_ascii=False, indent=1, sort_keys=True, default=str)
    return f"{_TOOL_METADATA_TAG}\n{metadata}\n{_TOOL_METADATA_CLOSING_TAG}"


def _pageable_tool_json(content: str, payload: dict) -> _Pageable:
    strings = [(key, value) for key, value in payload.items() if isinstance(value, str)]
    key, text = strings[0] if strings else ("", "")
    for name, value in strings[1:]:
        if len(value) > len(text):
            key, text = name, value
    if not text or "\n" not in text or "\x00" in text or len(text) < len(content) / 2:
        # No dominant text to unwrap. A clipped search_files array/map hides its
        # pagination flags after the rows: keep them in the preview only, since
        # the saved file must remain loadable as JSON.
        if type(payload.get("total_count")) is int and payload.keys() & {"files", "counts", "matches"}:
            fields = {"total_count": payload["total_count"]}
            for flag in ("total_count_is_lower_bound", "truncated"):
                if isinstance(payload.get(flag), bool):
                    fields[flag] = payload[flag]
            return _Pageable(content, preview_lead=f"{_tool_metadata_block(fields)}\n\n")
        return _Pageable(content)
    header, trailer = {"text_field": key}, {}
    for name, value in payload.items():
        if name != key:
            (trailer if isinstance(value, (dict, list)) else header)[name] = value
    trail = f"\n\n{_tool_metadata_block(trailer)}\n" if trailer else ""
    return _Pageable(text, lead=f"{_tool_metadata_block(header)}\n\n", trail=trail,
                     command_output="exit_code" in payload)


def _quotes_mcp_boundary(text: str, *, archive_width: int = 0) -> bool:
    # Match the archive reader's splitlines semantics without rewriting the file.
    if _ENVELOPE_METADATA_TAG not in text:
        return False
    # A genuine trailer ends on its closing tag. No JSON document ends
    # that way, so even deeply nested or large-number JSON needs no parse.
    lines = text.splitlines()
    if lines[-1] != _ENVELOPE_METADATA_CLOSING_TAG:
        return False
    # Validate a whole field object, not an XML root or a JSON-looking prefix.
    # splitlines() also splits Unicode separators inside quoted field values;
    # allow those projected newlines when recognizing (not consuming) JSON.
    decoder = json.JSONDecoder(strict=False)
    body = "\n".join(lines[:-1])
    marker = f"\n\n{_ENVELOPE_METADATA_TAG}\n"
    pos = body.rfind(marker)
    # Copied display rows can split even a JSON escape. Rejoin possible
    # soft breaks in the suffix only and still require a complete field
    # object. A full-width XML child alone is not evidence of metadata.
    if archive_width and pos >= 0 and body.endswith("}"):
        start = pos + len(marker)
        suffix = body[start:]
        if suffix.startswith("{"):
            body = body[:start] + "".join(
                row.removesuffix("\n") if len(row) == archive_width + 1 else row
                for row in suffix.splitlines(keepends=True)
            )
    while pos >= 0:
        start = pos + len(marker)
        if body.startswith("{", start):
            try:
                fields, end = decoder.raw_decode(body, start)
            except (ValueError, RecursionError):
                pass
            else:
                if end == len(body) and set(fields) <= _MCP_ENVELOPE_KEYS - {"result"}:
                    return True
        pos = body.rfind(marker, 0, start - 1)
    return False


def _pageable_text(content: str, *, archive_width: int = 0) -> _Pageable:
    """Split a JSON tool result into the text it wraps and its metadata, else keep *content* whole.

    Persisting a JSON result verbatim put the whole document on ONE line with escaped newlines,
    so the ``read_file`` offset/limit pagination the ``<persisted-output>`` block recommends could
    not be used (#90426 for MCP envelopes; built-in tools such as terminal, execute_code,
    read_file and skill_view return JSON objects with the same problem).

    Recognized by SHAPE, not by tool name: ``enforce_turn_budget`` persists under
    ``_BUDGET_TOOL_NAME``, so a tool-name test would miss exactly the results it has to fix.
    The MCP envelope (keys a subset of ``{"result", "structuredContent", "_meta"}``) unwraps
    ``result`` and appends its sibling members after the text, because they are the structured
    payloads ``_render_call_tool_result`` deliberately keeps for the model (#115430). Any other
    JSON object unwraps its longest string only when that string is multi-line, NUL-free (a NUL
    makes ``read_file`` treat the file as binary) and at least half the payload, so small or
    opaque JSON stays verbatim. Its scalar keys (``status``, ``exit_code``, ``error``, notes,
    paths) go in a metadata block BEFORE the text, so they stay in the inline preview; its lists
    and dicts go in a second block AFTER it, so they cannot push the text out of the preview (a
    ``skill_view`` result's ``linked_files`` and ``metadata`` filled all of it). Either way
    nothing is dropped: the spill file is the only copy left once the result is replaced by the
    preview.
    """
    try:
        payload = json.loads(content)
    except (TypeError, ValueError, RecursionError):
        return _Pageable(content)
    if not isinstance(payload, dict) or not payload:
        return _Pageable(content)
    if "result" not in payload or not set(payload) <= _MCP_ENVELOPE_KEYS:
        try:
            return _pageable_tool_json(content, payload)
        except RecursionError:  # metadata may decode but be too deep to pretty-print
            return _Pageable(content)
    text = payload.get("result")
    if not isinstance(text, str) or not text:
        return _Pageable(content)
    extras = {key: value for key, value in payload.items() if key != "result"}
    # Text can itself quote a complete trailer. Always terminate such a result
    # with its actual fields (even {}), so the last standalone opening tag
    # identifies the boundary. JSON strings escape embedded line breaks.
    quoted = _quotes_mcp_boundary(text, archive_width=archive_width)
    if not quoted and archive_width and _ENVELOPE_METADATA_TAG in text:
        # A virtual line break can complete the boundary. Test the reader's
        # projection without changing the underlying text or plain spills.
        wrapped, changed = _wrap_archive_lines(text, archive_width)
        quoted = changed and _quotes_mcp_boundary(wrapped, archive_width=archive_width)
    if not extras and not quoted:
        return _Pageable(text)
    try:
        metadata = json.dumps(extras, ensure_ascii=False, indent=1, sort_keys=True, default=str)
    except (TypeError, ValueError, RecursionError):
        return _Pageable(content)
    return _Pageable(
        text, trail=f"\n\n{_ENVELOPE_METADATA_TAG}\n{metadata}\n{_ENVELOPE_METADATA_CLOSING_TAG}\n",
        preview_lead=("Only the final <mcp-result-metadata> block is metadata; earlier tags are result text.\n"
                      if quoted else ""))


_PRUNED_ARCHIVE_RE = re.compile(r"(?:^|[/\\])cache[/\\]pruned[/\\][^/\\]+\.(?:json|txt)$")


def is_pruned_archive(path: str) -> bool:
    """True for a prune archive (``cache/pruned/<name>.json|.txt``): ``read_file`` pages its text."""
    return isinstance(path, str) and _PRUNED_ARCHIVE_RE.search(path) is not None


def _too_deep_to_indent(payload: list) -> bool:
    """Avoid quadratic whitespace growth even on runtimes that decode very deep arrays."""
    stack = [iter(payload)]
    while stack:
        for item in stack[-1]:
            if isinstance(item, (list, dict)):
                if len(stack) >= 128:
                    return True
                stack.append(iter(item.values() if isinstance(item, dict) else item))
                break
        else:
            stack.pop()
    return False


def _json_archive_text(raw: str, width: int) -> str:
    """A JSON archive pages by the text it wraps; a top-level array is printed one item per line."""
    if raw.lstrip().startswith("["):
        try:
            payload = json.loads(raw)
            if isinstance(payload, list):
                return raw if _too_deep_to_indent(payload) else json.dumps(payload, ensure_ascii=False, indent=2)
        except RecursionError:
            return raw
        except (TypeError, ValueError):
            pass
    page = _pageable_text(raw, archive_width=width)
    # Only this virtual view uses splitlines() and wraps expanded rows.
    # Plain spills must not grow past the reader's line cap. JSON already
    # escapes C0 controls; escape the three other separators in fields only.
    if page.trail.startswith(f"\n\n{_ENVELOPE_METADATA_TAG}\n"):
        trail = page.trail.replace("\x85", "\\u0085").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
        return page.preview_lead + page.text + trail
    return page.content


def pageable_archive_text(raw: str, path: str, max_line_length: int) -> tuple[str, bool]:
    """The pageable rendering of a prune archive, nothing dropped, and whether long lines were wrapped.

    A JSON archive pages by the text it wraps (the spill files' own rendering). Any line still longer than
    *max_line_length* is split into consecutive lines of that width, so ``offset``/``limit`` reach every
    character: the per-line cap otherwise cut a one-line 300K-char archive at its first 2,000."""
    width = max(1, max_line_length)
    text = _json_archive_text(raw, width) if path.endswith(".json") else raw
    return _wrap_archive_lines(text, width)


def _wrap_archive_lines(text: str, width: int) -> tuple[str, bool]:
    lines = text.split("\n")
    if all(len(line) <= width for line in lines):
        return text, False
    return "\n".join(
        chunk for line in lines for chunk in ([line[i:i + width] for i in range(0, len(line), width)] or [""])
    ), True


_PREVIEW_TAIL_CHARS = 400
_PREVIEW_MARKER_SLACK = 96


def _head_tail_preview(page: _Pageable, max_chars: int):
    """Lead + head + elision marker + tail preview for command output (a result with ``exit_code``).

    ``generate_preview`` is a head truncation: even with ``exit_code``/``error`` in the lead, a
    failing build's error line sits at the END of a large output and still needed ``read_file``
    (#126444). Compose the preview within *max_chars* so it also carries a tail window of the
    text, never of the metadata block after it; the spillover file keeps the full output -- the
    elision is preview-only. ``None`` when *page* is not command output, fits whole, or has no
    room for a meaningful tail."""
    if not page.command_output:
        return None
    lead, output = page.lead, page.text
    if len(output) <= max_chars - len(lead):
        return None
    tail = output[-min(len(output), max(_PREVIEW_TAIL_CHARS, (max_chars - len(lead)) // 5)):]
    if "\n" in tail[:-1]:
        tail = tail[tail.index("\n") + 1:]
    head_budget = max_chars - len(lead) - len(tail) - _PREVIEW_MARKER_SLACK
    if head_budget <= 0 or len(output) - len(tail) <= head_budget:
        return None
    head = output[:head_budget]
    last_nl = head.rfind("\n")
    if last_nl > head_budget // 2:
        head = head[:last_nl + 1]
    hidden = len(output) - len(head) - len(tail)
    # Neutral on purpose: the inline fallback for a failed save reuses this preview.
    marker = f"\n[... {hidden:,} chars elided ...]\n"
    # The marker covers the missing middle; the trailing "..." stays reserved for a missing tail.
    return f"{lead}{head}{marker}{tail}", False


def result_environment(task: str | None):
    """Select the same environment as read_file without creating a terminal."""
    from terminal_backends.lifecycle import get_active_env  # health: allow PLC0415 -- backends import tools.results
    from tools import terminal_tool  # health: allow PLC0415 -- terminal_tool imports tools.results

    if terminal_tool._docker_session_isolation_enabled():
        return _session_container(task)
    return get_active_env(task) if task is not None else None


def _session_container(task: str | None):
    from tools import terminal_tool  # health: allow PLC0415 -- terminal_tool imports tools.results

    if not task:
        return None
    # The raw task id may belong to a different profile. Never fall back to it on a miss.
    key = terminal_tool._resolve_container_task_id(task)
    backends = terminal_tool._planned_backends(task)
    with terminal_tool._env_lock:
        env = terminal_tool._cached_env_on_backend(key, backends)
    if getattr(env, "env_type", None) != "docker":
        return None
    if getattr(env, "_session_scoped", False):
        return env
    # Batch images have a task-owned container but a different teardown policy.
    has_override = terminal_tool._has_isolation_overrides(task)
    if not has_override:
        owner = terminal_tool._resolve_container_alias(task)
        has_override = terminal_tool._qualify_task_key(owner) == key and terminal_tool._has_isolation_overrides(owner)
    if (has_override
            and getattr(env, "_task_id", None) == key
            and getattr(env, "_persistent", None) is False):
        return env
    return None


def spill_session_text(content: str) -> str | None:
    """Best effort, only to this turn's existing per-session container."""
    from terminal_backends.terminal_scope import bound_terminal_task  # health: allow PLC0415 -- backends import tools.results

    env = _session_container(bound_terminal_task())
    if env is None:
        return None
    path = f"{_resolve_storage_dir(env)}/{uuid4().hex}.txt"
    return path if _write_to_sandbox(content, path, env) else None


def _write_to_sandbox(content: str, remote_path: str, env, run=None) -> bool:
    """Write content into the sandbox via *run* (default ``env.execute``); True on success. Content goes through
    stdin, not the command string: Linux ``MAX_ARG_STRLEN`` caps one argv element at 128 KB,
    so a heredoc-in-command silently failed for exactly the oversized results this handles.

    The write is round-trip verified with ``wc -c`` (one extra exec RTT per oversized result):
    a zero exit from ``cat`` does not prove the bytes landed (quota/ENOSPC races, API-body
    truncation on payload backends). A measured mismatch removes the archive and fails closed;
    an unprobeable backend (no ``wc``, exec error, unparseable output) stays best-effort success.
    With *run* the writing shell removes the file itself when the write fails, times out or is stopped."""
    storage_dir = os.path.dirname(remote_path)
    # Private dir: archived results carry tool output (can hold secrets) under a
    # shared temp root on remote backends. The umask also covers the cat redirect.
    from tools.code_execution_rpc import _private_dirs_cmd
    write = f"cat > {shlex.quote(remote_path)}"
    if run is not None:
        write = f"(trap {shlex.quote('rm -f ' + shlex.quote(remote_path))} EXIT; {write} && trap - EXIT)"
    cmd = f"{_private_dirs_cmd(storage_dir)} && {write}"
    run = run or env.execute
    if run(cmd, timeout=30, stdin_data=content).get("returncode", 1) != 0:
        return False

    expected = len(content.encode("utf-8", errors="replace"))
    try:
        probe = run(f"wc -c < {shlex.quote(remote_path)}", timeout=15)
    except Exception as exc:
        logger.debug("Sandbox size probe failed for %s: %s", remote_path, exc)
        return True
    if probe.get("returncode", 1) != 0:
        return True
    raw = str(probe.get("output", "") or "").strip().split()
    if not raw or not raw[-1].isdigit():
        return True
    persisted_size = int(raw[-1])
    if persisted_size == expected:
        return True
    logger.warning("Sandbox spill for %s is not lossless (%d bytes in sandbox, expected %d) — discarding archive",
                   remote_path, persisted_size, expected)
    try:
        run(f"rm -f {shlex.quote(remote_path)}", timeout=15)
    except Exception:
        pass
    return False


def _build_persisted_message(preview: str, has_more: bool, original_size: int,
                             file_path: str) -> str:
    """Build the <persisted-output> replacement block."""
    size_kb = original_size / 1024
    size_str = f"{size_kb / 1024:.1f} MB" if size_kb >= 1024 else f"{size_kb:.1f} KB"
    return (
        f"{PERSISTED_OUTPUT_TAG}\n"
        f"This tool result was too large ({original_size:,} characters, {size_str}).\n"
        f"Full output saved to: {file_path}\n"
        "Use the read_file tool with offset and limit to access specific sections of this output.\n"
        "Recovery: page through the saved file with read_file (offset/limit) or "
        "process it with execute_code — do NOT re-request the same data from the "
        "remote API; the archive is kept while this session's transcript references "
        "it. If it is missing, inspect the current state before retrying — the call "
        "that produced it may already have taken effect.\n\n"
        f"Preview (first {len(preview)} chars):\n"
        + preview + ("\n..." if has_more else "")
        + f"\n{PERSISTED_OUTPUT_CLOSING_TAG}")


_PERSISTED_PATH_RE = re.compile(r"^Full output saved to: (.+)$", re.MULTILINE)


def extract_persisted_path(content: str) -> str | None:
    """File path from a <persisted-output> block, or None (lets the result-reference stubbing
    guard in agent/tool_guardrails.py carry the spillover path instead of leaving it dangling)."""
    match = (_PERSISTED_PATH_RE.search(content)
             if isinstance(content, str) and PERSISTED_OUTPUT_TAG in content else None)
    return match.group(1).strip() if match else None


def maybe_persist_tool_result(content: str, tool_name: str, tool_use_id: str, env=None,
                              config: BudgetConfig = DEFAULT_BUDGET,
                              threshold: float | None = None) -> str:
    """Layer 2: persist an oversized result, return preview + path. ``threshold`` overrides
    ``config.resolve_threshold(tool_name)``; falls back to inline truncation when no write
    location succeeds."""
    if threshold is None:
        threshold = config.resolve_threshold(tool_name)
    if threshold == float("inf") or len(content) <= threshold:
        return content
    # The size decision above stays on the raw inline result (that is what cost context); the file
    # and the preview carry the pageable text inside an MCP envelope (#90426).
    page = _pageable_text(content)
    persisted_content = page.content
    filename = _content_named(_safe_result_filename(tool_use_id), persisted_content)
    preview, has_more = _head_tail_preview(page, config.preview_size) or generate_preview(
        page.preview_lead + persisted_content, max_chars=config.preview_size)

    def _persisted(path: str, host_suffix: str = "") -> str:
        logger.info("Persisted large tool result: %s (%s, %d chars -> %s%s)",
                    tool_name, tool_use_id, len(persisted_content), path, host_suffix)
        return _build_persisted_message(preview, has_more, len(persisted_content), path)

    if (hosted_path := _persist_hosted(persisted_content, tool_use_id, env)) is not None:
        return _persisted(hosted_path) if hosted_path else _inline_truncated(preview, tool_name, content)
    from tools.terminal_tool import _docker_session_isolation_enabled  # health: allow PLC0415 -- terminal backends import tools.results

    if env is None and _docker_session_isolation_enabled():
        return _inline_truncated(preview, tool_name, content)
    # Always persist host-side first: cache/spillover is the single canonical home.
    host_path = _write_to_spillover(persisted_content, filename)
    host_side = _is_host_side_env(env)
    if host_side and host_path is not None:
        return _persisted(_path_before_sandbox_starts(host_path) if env is None else host_path)
    if not host_side:
        # Remote backend: reference the mounted/synced path when the sandbox can actually read
        # it, else write into the sandbox temp dir (containers without the spillover mount).
        visible = _sandbox_visible_spillover_path(host_path, env) if host_path else None
        if visible is not None:
            return _persisted(visible, f" [host: {host_path}]")
        remote_path = f"{_resolve_storage_dir(env)}/{os.path.basename(host_path or filename)}"
        try:
            if _write_to_sandbox(persisted_content, remote_path, env):
                return _persisted(remote_path)
        except Exception as exc:
            logger.warning("Sandbox write failed for %s: %s", tool_use_id, exc)
    return _inline_truncated(preview, tool_name, content)


def _inline_truncated(preview: str, tool_name: str, content: str) -> str:
    logger.info("Inline-truncating large tool result: %s (%d chars, no sandbox write)",
                tool_name, len(content))
    return (f"{preview}\n\n[Truncated: tool response was {len(content):,} chars. "
            "Full output could not be saved to sandbox.]")


def _persist_hosted(content: str, tool_use_id: str, env) -> str | None:
    """In a hosted scope, write the result straight into the bound agent's own sandbox and return
    its path there (``""`` when that is impossible: no sandbox yet, another agent's environment, or a
    failed write — the caller truncates inline). Nothing is written on this host, and the file name
    carries the sandbox identity, so two agents' equal tool-use ids never share a file. ``None``
    outside a hosted scope: the caller keeps the host spillover."""
    from terminal_backends.hosted_scope import (
        CrossAgentHandleRefused, admit_env, current_sandbox_key)
    sandbox_key = current_sandbox_key()
    if not sandbox_key:
        return None
    try:
        env = admit_env(env)
    except CrossAgentHandleRefused:
        logger.warning("Refused to persist %s into another agent's sandbox", tool_use_id)
        return ""
    if env is None:
        return ""
    stem = hashlib.sha256(sandbox_key.encode("utf-8")).hexdigest()[:16]
    remote_path = f"{_resolve_storage_dir(env)}/{stem}-{_safe_result_filename(tool_use_id)}"
    try:
        return remote_path if _write_to_sandbox(content, remote_path, env) else ""
    except Exception:  # health: allow BLE001 -- a backend's failure falls back to inline truncation, logged with its traceback
        logger.warning("Sandbox write failed for %s", tool_use_id, exc_info=True)
        return ""


def _content_text_size(content) -> int:
    """Characters of TEXT a tool message carries: a string's length, or the summed text parts of a multimodal
    part list (image parts are governed by the vision embed budget, and a list's ``len`` counts parts)."""
    if isinstance(content, list):
        return sum(len(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return len(content or "")


def _spill_largest_text_part(parts: list, tool_use_id: str, env, config: BudgetConfig) -> tuple[list, int]:
    """Persist the largest non-persisted text part of a multimodal list; ``(new parts, chars saved)``."""
    texts = [(i, p["text"]) for i, p in enumerate(parts) if isinstance(p, dict) and p.get("type") == "text"
             and isinstance(p.get("text"), str) and PERSISTED_OUTPUT_TAG not in p["text"]]
    if not texts:
        return parts, 0
    idx, text = max(texts, key=lambda t: len(t[1]))
    replacement = maybe_persist_tool_result(content=text, tool_name=_BUDGET_TOOL_NAME,
                                            tool_use_id=f"{tool_use_id}_part{idx}", env=env, config=config, threshold=0)
    if replacement == text:
        return parts, 0
    return [*parts[:idx], {**parts[idx], "text": replacement}, *parts[idx + 1:]], len(text) - len(replacement)


def enforce_turn_budget(tool_messages: list[dict], env=None,
                        config: BudgetConfig = DEFAULT_BUDGET) -> list[dict]:
    """Layer 3: persist the largest non-persisted results first until the turn's aggregate is
    under budget. Mutates the list in-place and returns it. A multimodal result (part list) counts its
    text characters and spills its largest text part; its images stay inline."""
    # skill_view loads whole (see PINNED_THRESHOLDS) and is outside this budget entirely: counting it
    # would spill every other result in the batch, however small, to make room it can never free.
    sizes = [0 if msg.get("name") == "skill_view" else _content_text_size(msg.get("content", ""))
             for msg in tool_messages]
    total_size = sum(sizes)
    candidates = [(i, size) for i, size in enumerate(sizes)
                  if tool_messages[i].get("name") != "skill_view"
                  and (isinstance(tool_messages[i].get("content"), list)
                       or PERSISTED_OUTPUT_TAG not in tool_messages[i].get("content", ""))]
    if total_size <= config.turn_budget:
        return tool_messages
    for idx, size in sorted(candidates, key=lambda x: x[1], reverse=True):
        if total_size <= config.turn_budget:
            break
        content = tool_messages[idx]["content"]
        tool_use_id = tool_messages[idx].get("tool_call_id", f"budget_{idx}")
        if isinstance(content, list):
            parts, saved = _spill_largest_text_part(content, tool_use_id, env, config)
            if saved:
                total_size -= saved
                tool_messages[idx]["content"] = parts
                logger.info("Budget enforcement: persisted a text part of tool result %s (%d chars)", tool_use_id, saved)
            continue
        replacement = maybe_persist_tool_result(
            content=content, tool_name=_BUDGET_TOOL_NAME, tool_use_id=tool_use_id,
            env=env, config=config, threshold=0)
        if replacement != content:
            total_size += len(replacement) - size
            tool_messages[idx]["content"] = replacement
            logger.info("Budget enforcement: persisted tool result %s (%d chars)",
                        tool_use_id, size)
    return tool_messages


# --- Classification ---

FILE_MUTATING_TOOL_NAMES = frozenset({"write_file", "patch"})


# Set by a tool that REFUSED a call the harness judged redundant (repeated identical
# read/search). The body still carries ``"error"`` so the model reads it as a stop
# signal, but nothing failed: failure classifiers must not count it, or the cheap
# refusal feeds the streak that fires ``repeated_exact_failure_steer``.
GUARDRAIL_REFUSAL_KEY = "guardrail_refusal"


def is_guardrail_refusal(result: Any) -> bool:
    """Return True when ``result`` (JSON string or parsed dict) is a harness refusal."""
    data = result
    if isinstance(result, str):
        try:
            data = json.loads(result.strip())
        except Exception:
            return False
    return isinstance(data, dict) and data.get(GUARDRAIL_REFUSAL_KEY) is True


# Set by a tool whose call the USER declined on an approval card (a schedule card's Deny). The call
# did what it should: it asked and got an answer. Counting it as a failure lets three denied jobs
# trip the loop guardrail's "keep using tools" warning, the opposite of "never retry it".
USER_DECLINED_KEY = "declined"


def is_user_decline(result: Any) -> bool:
    """Return True when ``result`` (JSON string or parsed dict) is a user's declined approval."""
    data = result
    if isinstance(result, str):
        try:
            data = json.loads(result.strip())
        except ValueError:
            return False
    return isinstance(data, dict) and data.get(USER_DECLINED_KEY) is True


# Set on a refusal by an unattended approval policy (``approvals.<ctx>_mode: deny``) once the turn's
# denial breaker has told the model to STOP trying variations (``approval.policy_breaker``). It is
# still a failure; only the loop guardrail's "try a different command" hint must not contradict it.
POLICY_STOP_KEY = "policy_stop"


def policy_stop_fields(verdict: Any) -> dict[str, bool]:
    """The marker to copy from an approval verdict into the tool result built from it, else ``{}``."""
    return {POLICY_STOP_KEY: True} if isinstance(verdict, dict) and verdict.get(POLICY_STOP_KEY) is True else {}


def is_policy_stop(result: Any) -> bool:
    """Return True when ``result`` (JSON string or parsed dict) carries the policy breaker's stop."""
    data = result
    if isinstance(result, str):
        try:
            data = json.loads(result.strip())
        except ValueError:
            return False
    return isinstance(data, dict) and data.get(POLICY_STOP_KEY) is True


# A quoted "error"/"failed" in a result's head marks it failed UNLESS it is a key whose value is
# empty: success payloads routinely carry ``"error": null`` per item (web_extract) or a
# ``"failed": 0`` count, and a bare substring test flagged every one of them.
_FAILURE_MARKER_RE = re.compile(
    r'"(?:error|failed)"(?!\s*:\s*(?:null|false|0|""|\[\]|\{\})\s*(?:[,}\]]|$))', re.IGNORECASE)


def has_failure_marker(result: str) -> bool:
    """Last-resort text test for a failed tool result: a non-empty ``"error"``/``"failed"``
    STARTING in the first 500 chars, or a body starting with ``Error``. The value is read past
    the cut, so an ``"error": null`` straddling char 500 is not mistaken for a truncated one."""
    head = result[:600]
    return any(m.start() < 500 for m in _FAILURE_MARKER_RE.finditer(head)) or result.startswith("Error")


# ``timeout`` is deliberately absent: process(wait) returns it for a still-running job.
_FAILED_STATUSES = frozenset({"failed", "error"})

_RATE_LIMIT_RE = re.compile(r"rate[\s_-]?limit|too many requests|\b429\b", re.IGNORECASE)
_RETRY_AFTER_KEYS = ("retry_after", "retryAfter", "retry_after_seconds", "retry_after_ms")


def is_rate_limited(result: Any) -> bool:
    """True when a FAILED result says the backend throttled the call (a ``retry_after`` field, a 429
    status, or rate-limit wording in its error). Only meaningful for results already judged failed:
    a successful page can mention rate limits in its content."""
    data = result
    if isinstance(result, str):
        try:
            data = json.loads(result.strip())
        except (ValueError, RecursionError):
            return bool(_RATE_LIMIT_RE.search(result[:500]))
    if not isinstance(data, dict):
        return False
    if any(data.get(k) for k in _RETRY_AFTER_KEYS) or 429 in (data.get("status"), data.get("status_code"), data.get("code")):
        return True
    error = data.get("error")
    text = error.get("message") or error.get("code") if isinstance(error, dict) else error
    return isinstance(text, str) and bool(_RATE_LIMIT_RE.search(text))


def shape_failure_error(data: dict) -> str | None:
    """Error text when a JSON-object result failed by SHAPE rather than by its top-level
    ``error``: a ``status`` of failed/error, or a ``results`` batch where EVERY item carries an
    error (delegate_task with all children interrupted, a connector batch with every call
    refused). None for a clean or partial result. Top-level JSON objects skip the substring
    scan, so this is what keeps those failures counted."""
    if str(data.get("status", "")).lower() in _FAILED_STATUSES:
        return str(data.get("status"))
    items = data.get("results")
    if not isinstance(items, list) or not items or not all(isinstance(i, dict) for i in items):
        return None
    errors = [i.get("error") for i in items]
    if not all(errors):
        return None
    first = errors[0]
    return str(first.get("message") or first) if isinstance(first, dict) else str(first)


def file_mutation_result_landed(tool_name: str, result: Any) -> bool:
    """Return True when a file mutation result proves the write landed."""
    if tool_name not in FILE_MUTATING_TOOL_NAMES or not isinstance(result, str):
        return False
    try:
        data = json.loads(result.strip())
    except Exception:
        return False
    if not isinstance(data, dict) or data.get("error"):
        return False
    if tool_name == "write_file":
        return "bytes_written" in data
    if tool_name == "patch":
        return data.get("success") is True
    return False


# --- Tool error text ----------------------------------------------------------------------------

# --- Tool error sanitization --------------------------------------------------
# Defense-in-depth: strip role tags / CDATA / code fences from exception text the
# model will read, and cap length (cap shared with tools/registry.py so text never
# passes two different caps with two different markers).
_TOOL_ERROR_STRIP_RES = (
    re.compile(r'</?(?:tool_call|function_call|result|response|output|input|system|assistant|user)>', re.IGNORECASE),
    re.compile(r'^\s*```(?:json|xml|html|markdown)?\s*', re.MULTILINE),
    re.compile(r'\s*```\s*$', re.MULTILINE),
    re.compile(r'<!\[CDATA\[.*?\]\]>', re.DOTALL),
)


def _sanitize_tool_error(error_msg: str) -> str:
    """Strip structural framing tokens from a tool error before the model sees it."""
    if not error_msg:
        return "[TOOL_ERROR] "
    sanitized = error_msg
    for pattern in _TOOL_ERROR_STRIP_RES:
        sanitized = pattern.sub("", sanitized)
    if len(sanitized) > _TOOL_ERROR_MAX_LEN:
        sanitized = sanitized[:_TOOL_ERROR_MAX_LEN - 3] + "..."
    return f"[TOOL_ERROR] {sanitized}"
