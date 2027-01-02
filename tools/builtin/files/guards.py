"""Write-side safety guards for write_file / patch.

Every guard returns ``None`` when the write may proceed, else an error string
the tool returns verbatim.
Guards, in the order the tools apply them: ``_check_sensitive_path`` (hard
deny; its last check sends a skill or memory file behind a write-approval gate to that store's
own tool), ``_check_binary_document_write``, ``_check_protected_instruction_write``
(ALWAYS ask), ``_approval_required_write_refusal`` (normal gate; returns the refusal's tool-result
fields so the policy breaker's marker reaches the result), ``_check_approval_required_write`` (its message),
``_check_cross_profile_path`` (sandbox-mirror lost-work), ``_is_internal_file_tool_content``.
``_stale_overwrite_blocker`` (write_file only, under the per-path lock) refuses a
whole-file overwrite of content this task never saw or that changed since.
"""

import difflib
import fnmatch
import hashlib
import logging
import os
import re
import unicodedata
from collections.abc import Callable
from functools import partial
from pathlib import Path

from approval import preapproved
from agent.file_safety import (
    deny_key, deny_path_under, get_nt_namespace_error, get_write_denied_error, is_pseudo_filesystem_write_path,
    write_approval_key)
from agent.runtime_cwd import process_cwd
from agent.skill_utils import get_external_skills_dirs, get_skill_create_dir
from approval.write_approval import MEMORY, SKILLS, write_approval_enabled
from agent.redact import redact_approval_display
from hermes_constants import get_hermes_home, get_skills_dir, named_profile_home
from tools.builtin.files import state as file_state
from tools.builtin.files.binary import (
    has_binary_extension,
    has_opaque_document_extension,
    is_pdf_path,
    is_sqlite_sidecar,
)
from terminal_backends.workspace_paths import (
    _authoritative_workspace_root, _configured_terminal_cwd, _expand_tilde, _host_text, _registered_task_cwd_override,
    _resolve_path_for_task, _ssh_path_escapes_home, _terminal_env_type_for_task)
from tools.builtin.files.tracking import _file_version
from utils.text import sanitize_display_text
from tools.results import policy_stop_fields
import itertools

logger = logging.getLogger(__name__)

# Prefixes matched after realpath. macOS: /private/var mirrors /var — block the
# sensitive subtrees only; a blanket "/private/var/" refuses every temp-file
# write because $TMPDIR, /tmp and /var/folders all realpath there.
_SENSITIVE_PATH_PREFIXES = (
    "/etc/", "/boot/", "/usr/lib/systemd/",
    "/private/etc/",
    "/private/var/db/", "/private/var/root/")
_SENSITIVE_EXACT_PATHS = {"/var/run/docker.sock", "/run/docker.sock"}

def _get_hermes_config_resolved() -> str | None:
    """Resolved absolute path of the Hermes config file for the ACTIVE profile.

    Resolved per call, never memoised: a multiplexed gateway serves many profiles
    in one process, and a memo would let a later profile rewrite its own
    ``config.yaml`` (#107327). ``None`` when the home cannot be resolved: no
    unrelated home is ever substituted."""
    try:
        return str((get_hermes_home() / "config.yaml").resolve())
    except Exception:
        return None


def _get_real_hermes_home() -> str | None:
    """Realpath of the authoritative Hermes home for the ACTIVE profile.

    Resolved per call so it tracks the per-turn ``HERMES_HOME`` scope (#107327).
    ``None`` fails closed at the consumer: the ``~/.hermes`` exemption is skipped,
    so the gate runs. Consumers exempting a whole TREE want ``_hermes_exempt_homes()``:
    under a named profile this home is ``<root>/profiles/<name>`` and the root is
    exempt too."""
    try:
        return os.path.realpath(str(get_hermes_home()))
    except Exception:
        return None


def _hermes_exempt_homes() -> tuple[str, ...]:
    """Realpaths of the Hermes home tree(s) the protected-instruction gate must stay out of:
    the ACTIVE profile's home, plus the Hermes ROOT when that home is a named profile
    (``<root>/profiles/<name>``). Exempting only the profile dir left the root's DIRECT files
    (LEDGER.md / MEMORY.md / USER.md ...) to the ``.hermes`` component rule, which
    gated them like a project-local ``<repo>/.hermes/config.yaml`` — fail-closed headless
    (#110630). They are the agent's own store, governed by their own guards, exactly like
    ``~/.hermes`` under the default profile. The root is added only when the shape really is a
    named profile (``named_profile_home``), so a coincidental ``profiles/`` dir elsewhere never
    exempts its parent; the home comes from the ACTIVE scope, never ``HERMES_HOME`` alone.
    The exemption only skips the ``.hermes`` component rule: instruction files (SOUL.md,
    AGENTS.md, ...) and ``extra_patterns`` are still gated inside these homes (#92146)."""
    home = _get_real_hermes_home()
    if not home:
        return ()
    try:
        profile_home = named_profile_home(home)
    except Exception:
        profile_home = None
    if profile_home is None:
        return (home,)
    root = os.path.realpath(str(Path(str(profile_home)).parent.parent))
    return (home, root) if root and root != home else (home,)


def _resolved_or_raw(filepath: str, task_id: str) -> str:
    """Task-resolved path string, falling back to the raw input on resolution failure."""
    try:
        return str(_resolve_path_for_task(filepath, task_id))
    except (OSError, ValueError):
        return filepath


def _writes_host_filesystem(task_id: str) -> bool:
    """Whether this task's writes land on THIS host's disk: only then may a guard stat the target.
    A hosted path names the tenant's sandbox and an SSH/container path the backend's filesystem;
    probing the same string here would judge an unrelated host file."""
    from terminal_backends.hosted_scope import hosted_scope
    return hosted_scope() is None and _terminal_env_type_for_task(task_id) == "local"


def _same_existing_file(path: str, other: str) -> bool:
    """Whether *path* names the existing file *other*: on a case-insensitive filesystem
    ``Config.YAML`` is ``config.yaml`` even though the strings differ."""
    try:
        return os.path.samefile(path, other)
    except (OSError, ValueError):
        return False


# ``skills.write_approval`` / ``memory.write_approval`` hold a change made through that store's own
# tool for the user's review. A direct file edit would land unreviewed, so while the setting is on
# it is refused and the agent is sent to the tool (#60440). Off, the default, nothing changes. The
# terminal is not covered.
_WRITE_APPROVAL_REFUSALS = {
    SKILLS: ("skills.write_approval is on, so write_file and patch cannot change skill files directly. Make the "
             "change with skill_manage instead: it is held for the user's review. Don't work around it; if that "
             "tool cannot make the change, tell the user what you would change."),
    MEMORY: ("memory.write_approval is on, so write_file and patch cannot change MEMORY.md or USER.md directly. "
             "Make the change with the memory tool instead: the user approves it first. Don't work around it; if "
             "that tool cannot make the change, tell the user what you would change."),
}
_MEMORY_FILES = ("MEMORY.md", "USER.md")


def _directories_on_the_way(filepath: str, task_id: str) -> set[str]:
    """Where *filepath* and each directory it is spelled through really are, on this host. The resolved target
    alone forgets an entry that links elsewhere (``skills/foo -> ~/dev/foo``), and so does ``_resolve_base_dir``
    for a task that works inside one: the task's directory is taken as configured, links kept."""
    spelled = process_cwd() or os.path.expanduser("~")
    base = _host_text(_authoritative_workspace_root(task_id) or spelled, False, task_id)
    # A finished terminal command records the directory with its links resolved, also when it never left it.
    configured = _registered_task_cwd_override(task_id) or _configured_terminal_cwd(task_id)
    if configured and os.path.realpath(configured) == base:
        base = configured
    for part in Path(os.path.join(base, _host_text(filepath, False, task_id))).parts:
        if part != "..":
            spelled = os.path.join(spelled, part)
            continue
        # ``..`` leaves the directory a link points to, not the one that holds the link: the spelling is kept
        # only where both are the same.
        parent, real_parent = os.path.dirname(spelled), os.path.dirname(os.path.realpath(spelled))
        spelled = parent if os.path.realpath(parent) == real_parent else real_parent
    return {os.path.realpath(p) for p in (spelled, *Path(spelled).parents)}


def _write_approval_store(filepath: str, candidates: tuple[str, ...], task_id: str) -> str | None:
    """The store (``SKILLS`` / ``MEMORY``) of the ACTIVE profile whose gate is ON and that a write lands
    in, else None: a skills directory (the profile's own and every configured one), also when an entry in it
    links elsewhere, or a built-in memory file. The settings are read first: with one off, its store is never
    looked up."""
    gated = [store for store in (SKILLS, MEMORY) if write_approval_enabled(store)]
    # Links are followed on the target as well as the store: a Windows path is anchored without resolving
    # them. Never on a relative spelling, which realpath would place in the PROCESS directory, not the task's.
    paths = {*candidates, *(os.path.realpath(c) for c in candidates if os.path.isabs(c))}
    on_host = bool(gated) and _writes_host_filesystem(task_id)
    if SKILLS in gated:
        # Also judged on a remote backend: skill files are synced there and changes come back at teardown.
        # A configured directory counts before it exists: the first skill written there creates it.
        roots = [get_skills_dir(), *filter(None, [get_skill_create_dir()]), *get_external_skills_dirs(include_missing=True)]
        reached = paths | _directories_on_the_way(filepath, task_id) if on_host else paths
        if any(deny_path_under(path, os.path.realpath(root)) for root in roots for path in reached):
            return SKILLS
    # Memory files are never synced: the same path on a remote backend is an unrelated file.
    if MEMORY in gated and on_host:
        memory_files = {deny_key(os.path.realpath(get_hermes_home() / "memories" / name)) for name in _MEMORY_FILES}
        if any(deny_key(path) in memory_files for path in paths):
            return MEMORY
    return None


def _check_sensitive_path(filepath: str, task_id: str = "default") -> str | None:
    """Return an error message if the path targets a sensitive system location."""
    # NT/device-namespace guard on the RAW string, BEFORE the task-base join:
    # on POSIX a leading "\??\" reads as a relative segment and gets anchored
    # under the base dir, hiding the prefix from the resolved-path checks,
    # while the same string relayed to a Windows host (remote backend, desktop
    # bridge) triggers the NTLM-leak vector. See agent/file_safety.py.
    nt_err = get_nt_namespace_error(filepath, verb="Write")
    if nt_err:
        return nt_err
    try:
        expanded = _expand_tilde(filepath, task_id)
    except ValueError as exc:  # a hosted ``~`` the sandbox gives no meaning to
        return f"Refusing to write to {filepath}: {exc}"
    candidates = (_resolved_or_raw(filepath, task_id), os.path.normpath(expanded))
    if _ssh_path_escapes_home(candidates[0]) and _terminal_env_type_for_task(task_id) == "ssh":
        return (
            f"Refusing to write to {filepath}: it climbs above the SSH home and the remote "
            "home could not be detected, so its target cannot be checked. Pass an absolute path.")
    if any(is_pseudo_filesystem_write_path(c) for c in candidates):
        return (f"Refusing to write to device or kernel pseudo-filesystem path: {filepath}\n"
                "Use the terminal tool if you need to write to a device or kernel file.")
    keys = [deny_key(c) for c in candidates]
    if any(k.startswith(_SENSITIVE_PATH_PREFIXES) or k in _SENSITIVE_EXACT_PATHS for k in keys):
        return (
            f"Refusing to write to sensitive system path: {filepath}\n"
            "Use the terminal tool with sudo if you need to modify system files.")
    # approvals.mode and other security settings live in config.yaml; a
    # prompt-injected agent could silently disable exec approval by editing it.
    hermes_config = _get_hermes_config_resolved()
    if hermes_config and (deny_key(hermes_config) in keys or (
            _writes_host_filesystem(task_id) and _same_existing_file(candidates[0], hermes_config))):
        return (
            f"Refusing to write to Hermes config file: {filepath}\n"
            "Agent cannot modify security-sensitive configuration with file tools. "
            # The CLI is the sanctioned route (a change to the approval policy through it asks
            # first), not editing this same file, and the profile's path differs per platform
            # (%LOCALAPPDATA%\hermes on Windows), so none is named here (#150443).
            "Change a setting with 'hermes config set <key> <value>' and read it back with "
            "'hermes config get <key>'; 'hermes config path' prints where the file is.")
    # A hosted path names the tenant's sandbox, and its skills are not this host's: resolving it
    # against this profile's locked skills would stat host paths and name host skills.
    from tools.context import host_feature_enabled
    if not host_feature_enabled("skills"):
        return None
    from tools.skill_lock import path_refusal
    if reason := path_refusal(candidates):
        return f"Refusing to write to {filepath}: {reason}"
    if store := _write_approval_store(filepath, candidates, task_id):
        return f"Refusing to write to {filepath}: {_WRITE_APPROVAL_REFUSALS[store]}"
    return None


# ── Protected agent-instruction files (always-ask approval gate) ─────────
# Files that steer FUTURE agent behavior are a prompt-injection persistence
# vector (AGENTS.md / AGENTS.override.md / CLAUDE.md / SOUL.md / .hermes.md /
# HERMES.md / .cursorrules / .cursor/rules/*.mdc / project .hermes config).
# Writes ALWAYS require human approval — even under --yolo — and fail closed
# without a human channel. Basenames match in ANY directory, case-insensitively.
# Ported from: RooCodeInc/Roo-Code RooProtectedController (Apache-2.0). Companion: the terminal-tool vector
# is covered separately (#58631); this gate covers the write_file/patch vector. Symlink lesson from #41351:
# always realpath before matching. Scope decision (documented): basenames match in ANY directory, because
# project-context instruction files are loaded from cwd trees — an AGENTS.md anywhere the agent might later
# run from is a live target. Basenames match case-insensitively so case-variant spellings on
# case-insensitive filesystems (macOS/Windows) cannot slip past; on case-sensitive filesystems most loaders
# probe common case variants too, so the stricter behavior is kept uniform.
_PROTECTED_INSTRUCTION_BASENAMES = frozenset({
    "agents.md", "claude.md", "soul.md", ".cursorrules",
    ".hermes.md", "hermes.md", "agents.override.md"})


def _name_key(name: str) -> str:
    """``name`` as APFS compares it: NFC, then full Unicode case folding. ``.lower()`` keeps ``ſ`` and
    ``ß``, which APFS folds to ``s``/``ss``, so ``AGENTſ.md`` opens ``AGENTS.md`` (CERT/CC VU#604762)."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


def _cursor_rule_name(path: str) -> str | None:
    """The file name of a ``.cursor/rules/*.mdc`` path, else None: only Cursor's instruction directory
    makes .mdc files protected."""
    parts = path.replace("\\", "/").rstrip("/").split("/")[-3:]
    keys = [_name_key(part) for part in parts]
    return parts[-1] if keys[:-1] == [".cursor", "rules"] and keys[-1].endswith(".mdc") else None


def _protected_instruction_config() -> tuple[bool, list[str]]:
    """Return ``(enabled, extra_patterns)`` from ``security.protected_instruction_files`` /
    ``security.protected_instruction_extra_patterns`` (fnmatch on basename). Config read
    failures keep the gate ON — fail-safe for a security boundary."""
    try:
        from hermes_cli.config import load_config, cfg_get
        cfg = load_config()
        enabled = cfg_get(cfg, "security", "protected_instruction_files", default=True)
        extra = cfg_get(cfg, "security", "protected_instruction_extra_patterns", default=[])
    except Exception:
        return True, []
    if not isinstance(enabled, bool):
        enabled = True
    if not isinstance(extra, list):
        extra = []
    return enabled, [str(p) for p in extra if p]


def _protected_instruction_reason(filepath: str, task_id: str = "default",
                                  *, enabled: bool | None = None,
                                  extra_patterns: list[str] | None = None) -> str | None:
    """Return a short label when ``filepath`` targets a protected instruction file, else ``None``.
    Matches BOTH the normalized input and its realpath so no symlink direction escapes.

    Matching runs on BOTH the normalized input path and its realpath so neither a symlink pointing AT a
    protected file (#41351) nor a protected name that is itself a symlink escapes the gate. ``..`` traversal
    is neutralized by normpath/realpath before the basename compare.
    """
    if enabled is None or extra_patterns is None:
        enabled, extra_patterns = _protected_instruction_config()
    if not enabled:
        return None

    from terminal_backends.hosted_scope import hosted_scope, sandbox_lexical_path
    hosted = hosted_scope() is not None
    try:
        normalized = os.path.normpath(_expand_tilde(filepath, task_id))
    except ValueError:
        if not hosted:
            raise
        normalized = os.path.normpath(filepath)  # a hosted ``~`` with no sandbox meaning: judged as written
    try:
        anchored = str(_resolve_path_for_task(filepath, task_id))
        lexical = sandbox_lexical_path(anchored)  # a hosted agent's sandbox path: never resolved here
        resolved = lexical if lexical is not None else os.path.realpath(anchored)
    except (OSError, ValueError, RuntimeError):
        resolved = normalized if hosted else os.path.realpath(normalized)

    # Basenames and operator patterns gate EVERYWHERE, the Hermes home included:
    # the live SOUL.md / AGENTS.md and cron ``scripts/`` there steer the agent and
    # no other file-tool guard covers them (#92146).
    for candidate in (normalized, resolved):
        base = os.path.basename(candidate)
        # Folded keys only ADD matches: the lowercase pair stays, since a glob's ``?`` or ``[ß]`` matches the
        # one-char ``ß`` but not its folded ``ss``.
        keys = (base.lower(), _name_key(base))
        if keys[1] in _PROTECTED_INSTRUCTION_BASENAMES or any(
                fnmatch.fnmatch(key, norm(pattern)) for pattern in extra_patterns
                for key, norm in zip(keys, (str.lower, _name_key))):
            return base
        if rule := _cursor_rule_name(candidate):
            return f".cursor/rules/{rule}"

    # The ``.hermes`` component rule below targets PROJECT-LOCAL config, and the home
    # itself is usually named ``.hermes``; without this every state/cache/session write
    # there would prompt. ``_hermes_exempt_homes`` also covers the ROOT when the active
    # home is a named profile (#110630).
    for real_home in _hermes_exempt_homes():
        if resolved == real_home or resolved.startswith(real_home + os.sep):
            return None

    for candidate in (normalized, resolved):
        # Project-local .hermes config dirs (<repo>/.hermes/config.yaml) steer
        # behavior too. Only the IMMEDIATE parent counts — matching any ancestor
        # would gate every write inside a checkout living under ~/.hermes.
        parts = candidate.replace("\\", "/").rstrip("/").split("/")
        if len(parts) >= 2 and deny_key(parts[-2]) == ".hermes":
            return candidate
    return None


_APPROVAL_UNAVAILABLE = "requires approval but the approval subsystem is unavailable."
_NO_HUMAN = "requires approval but no interactive user or gateway is present to approve it."


_PROTECTED_PREVIEW_MAX_CHARS = 1500
_FILE_DIFF_MAX_CHARS = 40_000  # the scrollable diff a client draws, not the text prompt
# difflib can go quadratic, worst on short repeated lines; past either bound (current + proposed) the
# prompt shows the new content instead, so a huge file cannot stall the approval before the user is asked.
_PROTECTED_DIFF_MAX_CHARS = 400_000
_PROTECTED_DIFF_MAX_LINES = 4_000


def _diff_lines(old: str, new: str, context: int) -> list[str] | None:
    """The unified diff without its ---/+++ header, or None when it is too large to build while the user
    waits. Only the region between the first and last change is compared, so a small edit in a huge file is
    still a diff. Lines go in without their endings: a last line lacking one cannot run into the next."""
    a, b = old.splitlines(), new.splitlines()
    same = len(os.path.commonprefix([a, b]))
    tail = len(os.path.commonprefix([a[same:][::-1], b[same:][::-1]]))
    start = max(0, same - context)
    a, b = (lines[start:len(lines) - max(0, tail - context)] for lines in (a, b))
    if (sum(map(len, a)) + sum(map(len, b)) > _PROTECTED_DIFF_MAX_CHARS
            or len(a) + len(b) > _PROTECTED_DIFF_MAX_LINES):
        return None
    diff = list(difflib.unified_diff(a, b, lineterm="", n=context))[2:]
    return [re.sub(r"(?<=[-+])\d+", lambda n: str(int(n[0]) + start), line) if line.startswith("@@") else line
            for line in diff]


def _head_and_tail(text: str, cap: int, marker: str, joiner: str = "\n") -> str:
    """``text``, or its two ends around ``marker`` (``{hidden}`` = characters left out)."""
    if len(text) <= cap:
        return text
    half = cap // 2
    return f"{text[:half]}\n{marker.format(hidden=len(text) - 2 * half)}{joiner}{text[-half:]}"


# ``KEY="several words"``: the shared redactor masks a value only up to its first space.
_QUOTED_VALUE_RE = re.compile(
    r"""(?<![\w.-])(?P<lead>(?:export[ \t]+)?[\w.-]++["']?[ \t]*[=:][ \t]*)(?P<value>"(?:\\.|[^"\\\n])*+"|'[^'\n]*+')""")


def _mask_quoted_phrase(match: re.Match[str]) -> str:
    """Mask a quoted phrase whole when the redactor would mask the same key holding one word. A value that
    runs a command stays: the person approving must see it."""
    lead, value = match["lead"], match["value"]
    joined = lead + "".join(value.split())
    if len(value.split()) < 2 or "$(" in value or "`" in value or redact_approval_display(joined, force=True) == joined:
        return match[0]
    return f"{lead}*** ({len(value.split())} words hidden)"


def _redact_text(text: str) -> str:
    return redact_approval_display(_QUOTED_VALUE_RE.sub(_mask_quoted_phrase, sanitize_display_text(text)), force=True)


def _redact_diff(diff: str) -> str:
    """``diff`` with secrets masked. Each run of added, removed or context lines is read without its
    markers: ``-password=...`` is not a line that starts with a key, so the redactor would let it through."""
    out: list[str] = []
    for marker, run in itertools.groupby(diff.split("\n"), lambda line: line[:1] if line[:1] in ("+", "-", " ") else ""):
        out += [marker + line for line in _redact_text("\n".join(line[len(marker):] for line in run)).split("\n")]
    return "\n".join(out)


def _file_diff(path: str, diff: str) -> dict:
    """The change as a client draws it (``ApprovalFileDiff``); ``diff`` is already redacted."""
    # A tail that starts inside a line keeps that line's own marker: its first character must not pass for one.
    cut = diff.rfind("\n", 0, len(diff) - _FILE_DIFF_MAX_CHARS // 2) + 1
    return {"path": redact_approval_display(path, force=True), "partial": len(diff) > _FILE_DIFF_MAX_CHARS,
            "diff": _head_and_tail(diff, _FILE_DIFF_MAX_CHARS, f" ⋯\n{diff[cut:cut + 1]}⋯", joiner="")}


def _protected_instruction_preview(op: str, path: str, payload: str, *, old: str | None = None,
                                   new: str | None = None, body: str | None = None, patch: bool = False, context: int = 3,
                                   payload_label: str = "full new content") -> tuple[str, dict | None]:
    """What the approval prompt shows for a protected write (#101655), as ``(text, file_diff)``.

    The text is the operation and path, then a bounded excerpt of what changes; a cut one is led by the
    size and sha256 of the FULL ``payload`` the tool will apply. ``file_diff`` carries the same change for a client that draws diffs; it
    is None when there is no real diff to draw.

    ``old`` (current file text) is diffed against ``new`` (default ``payload``) with ``context``
    unchanged lines around each change; ``body`` is shown
    as-is (``patch``: it is a V4A patch, drawn as a diff too); otherwise ``payload`` is shown as new
    content. A long excerpt keeps its head AND tail, so a payload cannot hide its end past the cut, and
    says it is partial. Terminal escapes and control characters are stripped; gateway renderers size
    their code fence from the text (``code_fence``).
    """
    drawable = patch
    if body is None and old is not None:
        new = payload if new is None else new
        if "PRIVATE KEY-----" in old + new:  # a diff can cut a key block from the markers it is masked by
            body = f"(the file holds a private key, hidden here: showing the new content)\n{new}"
        elif (diff := _diff_lines(old, new, context)) is None:
            body = f"(current file too large to diff: showing the new content)\n{payload}"
        else:
            body = "\n".join(diff)
            drawable = bool(body)
            body = body or ("(no change)" if old == new else "(only line endings change)")
    elif body is None:
        body = payload
    # Redact BEFORE cutting: a secret sliced by the cut loses the prefix or ``KEY=`` that identifies it.
    body = (_redact_diff if drawable else _redact_text)(body).rstrip("\n")
    file_diff = None
    if drawable:
        lines = body.split("\n")
        if patch:
            # Drawn as one hunk; the patch's own header lines become context, so none can pose as a hunk
            # header and hide a change.
            lines = [line if line[:1] in ("+", "-", " ") else f" {line}" for line in lines
                     if line not in ("*** Begin Patch", "*** End Patch")]
            lines.insert(0, f"@@ -1,{len(lines)} +1,{len(lines)} @@")
        file_diff = _file_diff(path, "\n".join(lines))
    excerpt = _head_and_tail(body, _PROTECTED_PREVIEW_MAX_CHARS,
                             "⚠ partial preview: {hidden:,} characters not shown, check the size and hash above")
    if excerpt != body:
        # Size and hash right after the operation: surfaces that shorten a long prompt cut its end.
        raw = payload.encode("utf-8", "surrogatepass")
        excerpt = f"{payload_label}: {len(raw)} bytes, sha256 {hashlib.sha256(raw).hexdigest()}\n{excerpt}"
    return sanitize_display_text(f"{op} {path}\n{excerpt}"), file_diff


def _write_approval_display(preview: Callable[[], tuple[str, dict | None]] | None,
                            label: str) -> tuple[str, dict | None]:
    """``(prompt text, file_diff)``; the bare label when there is no preview or it cannot be built."""
    try:
        text, file_diff = preview() if preview is not None else (label, None)
        return redact_approval_display(text), file_diff
    except Exception:  # a broken preview must never skip the prompt
        logger.warning("write approval preview failed; prompting with the target label", exc_info=True)
        return redact_approval_display(label), None


def _request_protected_instruction_approval(reasons: list[str], task_id: str = "default",
                                            preview=None) -> str | None:
    """Ask the human to approve a write to protected instruction file(s); ``None`` when approved.

    Deliberately NOT routed through ``_run_approval_gate`` (honors --yolo and
    allowlists): this gate is one-operation approval EVERY time, no persisted
    scope, fail-closed without a human channel.

    ``preview`` is a zero-argument callable built by the write tool; it runs only once a protected
    target is found. A failing preview falls back to the target label: the prompt is never skipped.
    """
    targets = ", ".join(dict.fromkeys(reasons))
    description = (
        f"Write to protected agent-instruction file(s): {targets}. "
        "These files steer future agent behavior; approval is always "
        "required (not bypassed by auto-approve).")
    label = f"<write to {targets}>"
    blocked = (
        f"BLOCKED: write to protected agent-instruction file(s) ({targets}) "
        "{why} The user has NOT consented to this write. Do NOT retry it or "
        "attempt the same edit via another path (terminal, execute_code, "
        "etc.).")
    timed_out = blocked.format(why="approval prompt timed out without a user response. Silence is not consent.")
    denied = blocked.format(why="was denied by the user.")

    try:
        import approval.gate as _approval
        from approval.context import _fire_approval_hook, get_current_session_key
        from approval.gateway_wait import _await_gateway_decision
        from approval.prompt import prompt_dangerous_approval
    except Exception:
        return blocked.format(why=_APPROVAL_UNAVAILABLE)

    # Gateway surface: block on the button round-trip when a notify callback
    # is registered for this session, or a background child's lease carries one
    # past its parent turn (#133514). One-operation only — no scope buttons.
    session_key = get_current_session_key()
    if refusal := preapproved.refuse(session_key, kind="write", target=label):
        return refusal
    display, file_diff = _write_approval_display(preview, label)
    notify_cb = _approval._gateway_notify_cb(session_key)

    if notify_cb is not None:
        approval_data = {
            "command": display,
            "pattern_key": "protected_instruction_file",
            "pattern_keys": ["protected_instruction_file"],
            "description": description,
            "allow_permanent": False,
            "allow_session": False,
            **({"file_diff": file_diff} if file_diff else {})}
        decision = _await_gateway_decision(session_key, notify_cb, approval_data, surface="gateway")
        if decision.get("notify_failed"):
            return blocked.format(why="requires approval but the approval request could not be delivered.")
        if decision.get("cancelled"):
            return blocked.format(why=f"approval was withdrawn before the user answered ({decision['cancelled']}).")
        choice, timed = decision.get("choice"), not decision.get("resolved")
    else:
        # CLI surface: per-thread approval callback (prompt_toolkit panel).
        try:
            from tools.terminal_tool import _get_approval_callback
            callback = _get_approval_callback()
        except Exception:
            callback = None
        if callback is None:
            # No human channel (script, cron, background thread): fail closed —
            # auto-approving here would recreate the persistence vector.
            return blocked.format(why=_NO_HUMAN)
        # -q (every kanban worker), cron and unattended platforms can have a callback registered that nobody
        # answers: fail closed now, and never auto-approve, whatever approvals.<context>_mode says.
        from approval.context import _no_user_can_answer
        if _no_user_can_answer():
            return blocked.format(why=_NO_HUMAN)
        # Same observer payload as the gateway branch (#131876), fired like the
        # dangerous-command CLI prompt in approval/gate.py.
        hook_kwargs = dict(command=display, description=description, pattern_key="protected_instruction_file",
                           pattern_keys=["protected_instruction_file"], session_key=session_key, surface="cli")
        _fire_approval_hook("pre_approval_request", **hook_kwargs)
        choice = prompt_dangerous_approval(
            display, description, allow_permanent=False, allow_session=False, approval_callback=callback,
            is_command=False)
        _fire_approval_hook("post_approval_response", **hook_kwargs, choice=choice)
        if choice == "cancelled":
            return blocked.format(why="approval prompt could not be delivered or was not answered "
                                      f"({getattr(choice, 'cause', 'no answer')}).")
        timed = choice == "timeout"
    # Any tapped scope is a one-operation grant; nothing is persisted.
    if not timed and choice in {"once", "session", "always"}:
        return None
    return timed_out if timed else denied


def _check_protected_instruction_write(paths: list[str], task_id: str = "default", preview=None) -> str | None:
    """Gate a write/patch touching protected instruction files. ONE protected file gates
    the ENTIRE multi-file patch (one prompt, all-or-nothing). ``preview``: see
    ``_request_protected_instruction_approval``."""
    enabled, extra = _protected_instruction_config()
    if not enabled:
        return None
    reasons = [r for r in (_protected_instruction_reason(p, task_id, enabled=enabled, extra_patterns=extra)
                           for p in paths) if r]
    if not reasons:
        return None
    return _request_protected_instruction_approval(reasons, task_id, preview)


# Approval key -> (prompt noun, why it is gated). One key per class so an approve-always for one
# class never authorizes the other.
_APPROVAL_WRITE_CLASSES = {
    "ssh_config_write": ("SSH client config file(s)",
                         "The SSH config can carry ProxyCommand / Match exec directives that run commands"),
    "shell_rc_write": ("shell startup file(s)", "Shell startup files run their commands in every new login shell"),
}


def _check_approval_required_write(paths: list[str], task_id: str = "default",
                                   preview: Callable[[], tuple[str, dict | None]] | None = None) -> str | None:
    """The message of :func:`_approval_required_write_refusal`, else ``None``."""
    refusal = _approval_required_write_refusal(paths, task_id, preview)
    return refusal["message"] if refusal else None


def _approval_required_write_refusal(paths: list[str], task_id: str = "default",
                                    preview: Callable[[], tuple[str, dict | None]] | None = None) -> dict | None:
    """Gate a write/patch touching an approval-required path (``~/.ssh/config`` can steer
    execution via ``ProxyCommand``; shell rc files run at login). Routine gate: once/session/always,
    honors --yolo, fail-closed without an interactive/gateway channel. Each class is gated under
    its own key, so a batch spanning both classes must pass both gates.

    Returns ``None`` to proceed, else the refusal's tool-result fields: ``message`` plus the approval
    policy breaker's ``POLICY_STOP_KEY`` when the gate's verdict carried it."""
    # Resolve against the task's cwd, not the process's: a gateway-hosted turn runs in a
    # process whose cwd is not the session workspace, so a relative path would miss the gate.
    resolved_paths = [_resolved_or_raw(p, task_id) for p in paths]
    by_key: dict[str, list[str]] = {}
    for p, resolved in zip(paths, resolved_paths):
        if key := write_approval_key(resolved):
            by_key.setdefault(key, []).append(p)
    # Refuse a denied path before prompting (~/.bashrc -> ~/.ssh/authorized_keys) or fingerprinting a
    # local file. On another backend this host-side resolution is not the writer's spelling (a host
    # path under a Docker mount becomes the container path), so without a prompt the writer decides.
    if by_key or _writes_host_filesystem(task_id):
        for resolved in resolved_paths:
            if denied := get_write_denied_error(resolved):
                return {"message": denied}

    for pattern_key, targets in by_key.items():
        noun, why_gated = _APPROVAL_WRITE_CLASSES[pattern_key]
        display_targets = ", ".join(dict.fromkeys(targets))
        description = f"Write to {noun}: {display_targets}. {why_gated}, so writes require your approval."
        blocked = (
            f"BLOCKED: write to {noun} ({display_targets}) "
            "{why} Do NOT retry it via another path (terminal, execute_code) "
            "without the user's explicit consent.")

        try:
            import approval.gate as _approval  # health: allow PLC0415 -- only a gated write loads the approval gate
        except Exception:  # health: allow BLE001 -- a gate that cannot load refuses the write, whatever the reason
            return {"message": blocked.format(why=_APPROVAL_UNAVAILABLE)}

        result = _approval._run_approval_gate(
            pattern_key=pattern_key,
            description=description,
            display_target=f"<write to {display_targets}>",
            preview=partial(_write_approval_display, preview),
            cron_deny_message=blocked.format(why="requires approval but this cron session denies it."),
            single_query_deny_message=blocked.format(
                why="requires approval but single-query (-q) sessions run "
                    "without a user present to approve it. To allow flagged "
                    "actions in single-query mode, set approvals.single_query_mode: "
                    "approve in config.yaml."),
            # The gate's clause: an unattended platform (named) or a turn Hermes started itself.
            unattended_deny_message=blocked.format(
                why=f"requires approval but {_approval._unattended_clause()}. To allow "
                    "flagged actions when no user is present, set "
                    "approvals.unattended_mode: approve in config.yaml."),
            autoapprove_log_prefix=pattern_key,
            fail_closed_when_no_human=True,
            no_human_block_message=blocked.format(why=_NO_HUMAN))
        if not result.get("approved"):
            return {"message": result.get("message") or blocked.format(why="was denied."), **policy_stop_fields(result)}
    return None


def _get_container_mirror_prefix_for_task(task_id: str = "default") -> str | None:
    """Return the container-side Hermes mirror prefix for persistent Docker file tools."""
    try:
        from tools.terminal_tool import (
            _cached_env_on_backend, _env_lock, _get_env_config, _planned_backends,
            _resolve_container_task_id)
        container_key = _resolve_container_task_id(task_id)
        backends = _planned_backends(task_id)
        with _env_lock:
            env = (_cached_env_on_backend(container_key, backends)
                   or _cached_env_on_backend(task_id, backends))
        if env is not None:
            persistent_docker = (env.__class__.__name__ == "DockerEnvironment"
                                 and bool(getattr(env, "_persistent", False)))
            return "/root/.hermes" if persistent_docker else None
        config = _get_env_config()
    except Exception:
        return None
    if config.get("env_type") == "docker" and config.get("container_persistent", True):
        return "/root/.hermes"
    return None


def _check_cross_profile_path(filepath: str, task_id: str = "default") -> str | None:
    """Soft-guard: warn when ``filepath`` lands on a host-side or Docker sandbox MIRROR of
    Hermes state (a write the host never reads). Not profile isolation — that guard was
    removed; ``cross_profile=True`` keeps bypassing this one for replay compat. Fails open."""
    try:
        from agent.file_safety import get_container_mirror_warning, get_sandbox_mirror_warning
    except Exception:
        return None
    resolved = _resolved_or_raw(filepath, task_id)
    warning = get_sandbox_mirror_warning(resolved)
    if warning is not None:
        return warning
    return get_container_mirror_warning(resolved, mirror_prefix=_get_container_mirror_prefix_for_task(task_id))


def _target_regular_file_state(filepath: str, task_id: str = "default") -> str:
    """Is a REGULAR file at *filepath* present where the write will execute
    (the task's backend, not the controller's disk — #122662)?

    Returns ``"exists"``, ``"absent"`` or ``"unavailable"``. Host-backed envs
    keep ``Path.is_file`` semantics; anything not proven absent is
    ``"unavailable"`` and callers must fail closed.
    """
    from tools.builtin.files.tool import _file_ops_uses_host_paths, _get_file_ops
    try:
        resolved = str(_resolve_path_for_task(filepath, task_id))
    except Exception:
        resolved = None
    try:
        file_ops = _get_file_ops(task_id)
    except Exception:
        return "unavailable"
    if _file_ops_uses_host_paths(file_ops):
        # Host writes land on the resolved path, else today's HOST
        # ``_expand_tilde`` fallback — probe exactly that string.
        probe = _expand_tilde(filepath, task_id) if resolved is None else resolved
        try:
            return "exists" if Path(probe).is_file() else "absent"
        except OSError:
            return "absent"
    try:
        # Backend writes land on ``_expand_path(_resolved or path)``: the
        # backend's own home for a tilde fallback, never the host's.
        _size, status = file_ops._probe_regular_file(file_ops._expand_path(resolved or filepath))
    except Exception:
        return "unavailable"
    if status in ("ok", "bad_size"):
        # bad_size: ``[ -f ]`` succeeded, only ``wc`` was unparseable.
        return "exists"
    if status in ("missing", "not_regular"):
        # not_regular: no REGULAR file at the path (dir/FIFO/dangling link) —
        # the same answer Path.is_file gives on the host.
        return "absent"
    return "unavailable"


def _check_binary_document_write(filepath: str, task_id: str = "default") -> str | None:
    """Reject text-tool writes that would corrupt a binary document (read_file showed
    EXTRACTED text, so the model may write it back). Opaque document formats and
    SQLite sidecars (-wal/-shm/-journal) are always rejected; .pdf and every other
    BINARY_EXTENSIONS suffix only when OVERWRITING an existing file (raw PDF syntax
    is text-authorable and text fixtures named ``*.db`` exist). "Existing" is asked
    of the filesystem the write will hit — the task's backend, via
    ``_target_regular_file_state`` — never the controller's disk alone (#122662).

    ``read_file`` auto-extracts .docx/.xlsx/.pptx (and PDF, via anydoc) to readable text, so the model
    plausibly believes it holds the file's contents and tries to write the edited text back with
    write_file/patch. A plain-text write can never produce a valid OOXML/OLE/ODF container, so that write
    silently destroys the document (port of nearai/ironclaw#7109).
    """
    ext = os.path.splitext(filepath)[1].lower()
    if has_opaque_document_extension(filepath):
        return (
            f"Refusing to write plain text to binary document '{filepath}' ({ext}). "
            "A text write cannot produce a valid document container and would "
            "corrupt the file (read_file showed you EXTRACTED text, not the real "
            "bytes). Use the microsoft-office skill or a library like "
            "python-docx/openpyxl/python-pptx via the terminal to create or edit "
            "this document.")
    # A -wal/-shm/-journal path is never a legitimate text target, even when
    # no sidecar exists yet: a checkpointed db has none on disk, and a garbage
    # WAL dropped next to a live database is picked up on the next open.
    if is_sqlite_sidecar(filepath):
        return (
            f"Refusing to write plain text to binary SQLite sidecar '{filepath}' ({ext}). "
            "A -wal/-shm/-journal file holds raw database pages that SQLite "
            "reads on the next open; text there corrupts the database. Use the "
            "sqlite3 CLI or a SQLite library via the terminal to modify the "
            "database instead.")
    # Overwriting an existing binary (PDF, image, archive, SQLite db, ...)
    # with text destroys it — the model only ever saw extracted or mojibake
    # text. Creating a NEW file with such an extension stays allowed: raw PDF
    # syntax is text-authorable and text fixtures named ``*.db`` exist.
    pdf = is_pdf_path(filepath)
    if pdf or has_binary_extension(filepath):
        state = _target_regular_file_state(filepath, task_id)
        if state == "exists":
            if pdf:
                return (
                    f"Refusing to overwrite existing PDF '{filepath}' with plain text. "
                    "read_file showed you EXTRACTED text, not the real bytes — writing "
                    "text back would destroy the document. Use the pdf skill or a PDF "
                    "library via the terminal to modify it. (Creating a NEW .pdf file "
                    "is allowed.)")
            return (
                f"Refusing to overwrite existing binary file '{filepath}' ({ext}) "
                "with plain text — read_file showed you extracted or mojibake "
                "text, not the real bytes, and writing text back would destroy "
                "the file. Use a binary-aware tool via the terminal to modify it "
                "(for SQLite databases, the sqlite3 CLI or a SQLite library). "
                "(Creating a NEW file with this extension is allowed.)")
        if state == "unavailable":
            # Fail closed: absence not proven on the filesystem the write would
            # hit, so proceeding could destroy a binary the guard never saw.
            return (
                f"Refusing to write to '{filepath}': could not establish whether "
                "the target file already exists where this write would execute "
                "(the terminal environment may be starting, unreachable, or was "
                "removed). The file was NOT modified — retry once the environment "
                "is reachable.")
    return None


# ── Internal display text must never be persisted as file content ────────
_READ_DEDUP_STATUS_MESSAGE = (
    "File unchanged since last read. The content from "
    "the earlier read_file result in this conversation is "
    "still current — refer to that instead of re-reading.")


_UNSET = object()


def _stale_overwrite_blocker(
    filepath: str,
    resolved: str | None,
    task_id: str,
    *,
    current_version: file_state.Version | None | object = _UNSET,
) -> str | None:
    """Reason write_file must NOT replace the existing file, else ``None``.

    Callers pass *current_version* minted by the target backend (``UNKNOWN`` for
    non-host backends, ``None`` when absent). Falls back to host snapshotting
    only when a direct caller omits *current_version*.
    """
    if file_state.guard_disabled() or not resolved:
        return None
    resolved_version: file_state.Version | None
    if current_version is _UNSET:
        snap = _file_version(resolved)
        resolved_version = file_state.version_from_snapshot(snap) if snap is not None else None
    elif current_version is None:
        resolved_version = None
    else:
        assert isinstance(current_version, str)
        resolved_version = file_state.Version(current_version)
    verdict = file_state.get_ledger().decide(task_id, resolved, resolved_version, whole_file=True)
    return verdict[1] if verdict is not None else None


def _stale_write_refusal(filepath: str, reason: str, resolved: str | None = None) -> dict:
    """Model-facing refusal payload for write_file; ``stale_write_blocked`` lets
    callers tell it apart from I/O errors."""
    result = {
        "error": (
            f"Refusing to overwrite {filepath}: {reason} "
            "The file was NOT modified. Reload the current contents with read_file "
            "(every page, for a file that needs offset/limit), merge the requested "
            "change, then call write_file again. For small edits, prefer patch so "
            "existing unrelated changes are preserved."),
        "stale_write_blocked": True,
        "path": filepath,
    }
    if resolved:
        result["resolved_path"] = resolved
    return result


def _is_internal_file_status_text(content: str) -> bool:
    """True when content is the read_file dedup status message, verbatim or lightly framed
    (contains the full message and is <=2x its length — a real file quoting it would be longer)."""
    if not isinstance(content, str):
        return False
    stripped = content.strip()
    return bool(stripped) and _READ_DEDUP_STATUS_MESSAGE in stripped and (
        len(stripped) <= 2 * len(_READ_DEDUP_STATUS_MESSAGE))


def _looks_like_read_file_line_numbered_content(content: str) -> bool:
    """True for content dominated by read_file's ``LINE_NUM|CONTENT`` display (>=60% of
    non-empty lines are consecutive numbered lines; a lone ``1|value`` is allowed)."""
    if not isinstance(content, str):
        return False
    lines = [line for line in content.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    numbered: list[int] = []
    for line in lines:
        prefix, sep, _rest = line.lstrip().partition("|")
        if sep and prefix.isdigit():
            numbered.append(int(prefix))
    if len(numbered) < 2 or len(numbered) / len(lines) < 0.6:
        return False
    consecutive_pairs = sum(1 for prev, current in itertools.pairwise(numbered) if current == prev + 1)
    return consecutive_pairs >= len(numbered) - 1


def _is_internal_file_tool_content(content: str) -> bool:
    """Return True when content is file-tool display text, not intended file bytes."""
    return _is_internal_file_status_text(content) or _looks_like_read_file_line_numbered_content(content)
