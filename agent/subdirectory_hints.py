"""Progressive subdirectory hint discovery: as the agent navigates into
subdirectories via tool calls, load project context files (AGENTS.md, CLAUDE.md,
.cursorrules) from them and append to the tool result — context arrives without
touching the system prompt (prompt caching preserved). Complements the startup
CWD-only loading in ``prompt_builder.py``."""

import hashlib
import json
import logging
import os
import re
import shlex
from pathlib import Path
from typing import Dict, Any, Optional, Set

from agent.cursor_rules import CursorRule, parse_rule
from agent.prompt_builder import _CONTEXT_FILE_CANDIDATES, _read_text_with_timeout, _scan_context_content, _truncate_content
from agent.search_policy import SEARCH_PRUNE_DIR_NAMES

logger = logging.getLogger(__name__)

# Same filenames as prompt_builder.py, in priority order (first match wins per dir).
_HINT_FILENAMES = ["AGENTS.override.md", "AGENTS.md", "agents.md", "CLAUDE.md", "claude.md", ".cursorrules"]
# Per-file ceiling for on-demand subdirectory hints. 32 KiB matches Codex's `project_doc_max_bytes` default
# (Claude Code and Cursor apply none); it is a guard against a stray huge CLAUDE.md in a vendored tree, not a
# target — keep area AGENTS.md files well under it (~8k) because this text lands in a tool result on the first
# touch of that directory. Over the ceiling: head+tail kept, marker with the path so the agent can read_file it,
# and a WARNING in the log (the old 8k silent tail-chop cut apps/desktop/AGENTS.md for months unnoticed).
_MAX_HINT_CHARS = 32_000
_COMMAND_TOOLS = {"terminal"}
_CURSOR_RULE_TOOLS = {"read_file", "write_file", "patch", "search_files"}  # their paths name project files
_MAX_ANCESTOR_WALK = 5  # ancestor levels walked per path — bounds deep-path scans

# Shared with broad recursive search probes so context discovery and search never drift into
# different dependency/cache/build trees (those hold *copies* of context files, never authoritative ones).
_EXCLUDED_DIR_NAMES = SEARCH_PRUNE_DIR_NAMES


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _result_dict(result: Any) -> dict[str, Any]:
    """The JSON object a tool result starts with (a guardrail note may follow it), else {}."""
    try:
        data, _end = json.JSONDecoder().raw_decode(result) if isinstance(result, str) else (None, 0)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _shown_text(result: Any) -> str:
    """The text a tool result shows the model, plain and without ``read_file``'s ``N|`` line numbers:
    ``content`` (``read_file``) or ``output`` (``terminal``) of the JSON a guardrail note may follow."""
    data = _result_dict(result)
    if isinstance(content := data.get("content"), str):
        text = re.sub(r"^\d+\|", "", content, flags=re.MULTILINE)
    else:
        text = data.get("output")
    return text.replace("\r\n", "\n") if isinstance(text, str) else ""


def _containment_root(anchor: Path, directory: Path) -> Path:
    """Directory a context/hint file found in *directory* must resolve inside: *anchor* (the project's git
    root or the session's working dir), unless *anchor* is ``$HOME`` or above. A dotfiles repo at ``$HOME``,
    or a session rooted at ``$HOME`` or ``/``, contains every file below it, including a download the agent
    unpacked, so such a file must stay inside its own *directory*."""
    try:
        wide = Path.home().resolve().is_relative_to(anchor)
    except (OSError, RuntimeError):  # no resolvable home: fail closed
        wide = True
    return directory if wide else anchor


def _resolved_hint_target(hint_path: Path, working_dir: Path) -> Optional[Path]:
    """Resolved hint-file target, or None when the file must not be loaded.

    ``is_file()`` and ``read_text`` follow symlinks, so a checked-in
    ``sub/AGENTS.md -> ~/.aws/credentials`` would inject an out-of-tree file
    into the tool result. The resolved target must stay inside the resolved
    working dir (same containment ``_within_working_dir`` applies to the
    directory itself) and pass the canonical read deny-list
    (``context_references`` applies it to explicit @-references), which also
    catches in-tree targets like a symlink to the project ``.env``.
    """
    try:
        resolved = hint_path.resolve()
    except (OSError, RuntimeError):
        return None
    try:
        inside = resolved.is_relative_to(working_dir)
    except (OSError, ValueError, RuntimeError):
        inside = False
    if not inside:
        return None
    try:
        from agent.file_safety import get_read_block_error
        blocked = get_read_block_error(str(resolved)) is not None
    except Exception:
        # Mirror context_references: a deny-list lookup that fails re-opens the
        # exact hole the check closes, so fail closed.
        return None
    return None if blocked else resolved


def _first_hint_file(directory: Path):
    """``(path, stripped content)`` of the first readable non-empty hint file
    in *directory* (priority order), or None. Unreadable files are skipped."""
    from agent.safe_worker_policy import safe_worker_enabled

    if safe_worker_enabled():
        return None
    for filename in _HINT_FILENAMES:
        candidate = directory / filename
        try:
            if not candidate.is_file() or (target := _resolved_hint_target(candidate, directory)) is None:
                continue
            # Read the resolved target (not the link path) so a symlink swapped
            # between check and read still lands on the vetted file.
            content = target.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeDecodeError):
            continue
        return candidate, content
    return None


_NAV_COMMANDS = frozenset({"cd", "pushd"})
_SHELL_OPERATORS = frozenset({"&&", "||", "|", ";", "&", ";;", "|&", "(", ")"})


def _nav_targets(cmd: str) -> list:
    """Operands of `cd` / `pushd` that begin a shell segment. `cd -` and bare `cd` yield nothing."""
    lexer = shlex.shlex(cmd, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return []
    targets, segment_start = [], True
    for idx, token in enumerate(tokens):
        if token in _SHELL_OPERATORS:
            segment_start = True
            continue
        if segment_start and token in _NAV_COMMANDS:
            operand = next((t for t in tokens[idx + 1:] if t in _SHELL_OPERATORS or not t.startswith("-")), None)
            if operand and operand not in _SHELL_OPERATORS:
                targets.append(operand)
        segment_start = False
    return targets


# A container cwd is not a host path: a docker/local session whose working dir is the backend
# container's default /home (or /root) home must not start hint discovery either — the same
# vacuous-containment hazard as the desktop home pin, just container-shaped (#76902).
_CONTAINER_HOMES = frozenset({Path("/home"), Path("/root"), Path("/workspace")})


def _is_home_like_working_dir(working_dir: Path) -> bool:
    """True when ``working_dir`` is a home the desktop/container fell back to — not a project."""
    home = Path.home()
    if working_dir == home or working_dir in _CONTAINER_HOMES or working_dir.parent in _CONTAINER_HOMES:
        return True
    # Also the local-sandbox home mount: a docker backend binds the host home under a
    # container path whose basename stays the user name (e.g. /mnt/host-home/brooklyn).
    for part in working_dir.parts:
        if part in (".home", "host-home", "host_home"):
            return True
    return False


def _glob_cursor_rules(working_dir: Path) -> list[CursorRule]:
    """The ``.cursor/rules`` of *working_dir* that attach by file, or [] when a higher-priority context type
    (AGENTS.md, ...) is the one startup loaded: it shadows them there, so it does here."""
    if not (working_dir / ".cursor" / "rules").is_dir():
        return []
    for kind, finder in _CONTEXT_FILE_CANDIDATES.items():
        found = [(label, content) for label, _path, content in finder(working_dir) if content]
        if found:
            rules = [parse_rule(label, _scan_context_content(content, label))  # a blocked file's notice has no globs
                     for label, content in found if label.endswith(".mdc")]
            return [r for r in rules if r.globs and not r.always and r.body] if kind == "cursorrules" else []
    return []


class SubdirectoryHintTracker:
    """Track which directories the agent visits and load hints on first access.

    Usage: after each tool call, ``hints = tracker.check_tool_call(name, args)``
    and append the returned text to the tool result.
    """

    def __init__(self, working_dir: Optional[str] = None, *, enabled: bool = True):
        # ``enabled=False`` mirrors ``skip_context_files``: a session that opted out of
        # AGENTS.md/CLAUDE.md injection at startup must not get the same files spliced into
        # tool results later — cron jobs relaying exact stdout leaked them to chat (#9441).
        from tools.context import host_feature_enabled
        if not host_feature_enabled("subdirectory_hints"):
            # Hosted: the working dir names the agent's sandbox. Nothing is resolved or read here.
            self.enabled, self.working_dir, self._home_is_working_dir = False, Path(working_dir or "/"), True
            self._loaded_dirs, self._loaded_digests = {self.working_dir}, set()
            return
        self.enabled = enabled
        self.working_dir = Path(working_dir or os.getcwd()).resolve()
        # $HOME is not a project (#76902): the packaged Desktop app with no default project
        # dir configured resolves its cwd (and TERMINAL_CWD) to home, and the containment
        # check is then vacuously true for the whole home subtree — every AGENTS.md /
        # CLAUDE.md / .cursorrules under ~ would be injected on tool calls. Hint discovery
        # runs only inside a real project workspace; a home cwd only resumes when the
        # session adopts a real project (see ``rebind_working_dir``).
        self._home_is_working_dir = _is_home_like_working_dir(self.working_dir)
        # The working dir is pre-marked loaded (startup context handles it).
        self._loaded_dirs: set[Path] = {self.working_dir}
        # Content digests already injected: the same file reached through
        # symlinks/hardlinks/copies is never re-sent. Seeded with the CWD hint
        # file prompt_builder already loaded.
        self._loaded_digests: set[str] = set()
        self._cursor_rules: Optional[list[CursorRule]] = None  # glob rules not attached yet; read on first use
        found = _first_hint_file(self.working_dir)
        if found and found[1]:
            self._loaded_digests.add(_digest(found[1]))

    def rebind_working_dir(self, working_dir: str) -> None:
        """Re-anchor hint discovery to *working_dir* (a session workspace adoption)."""
        from tools.context import host_feature_enabled
        if not host_feature_enabled("subdirectory_hints"):
            return
        try:
            new_dir = Path(working_dir).expanduser().resolve()
            if not new_dir.is_dir() or _is_home_like_working_dir(new_dir):
                return
        except (OSError, ValueError, RuntimeError):
            return
        if new_dir == self.working_dir:
            self._home_is_working_dir = False
            return
        self.working_dir = new_dir
        self._home_is_working_dir = False
        # Fresh anchor, fresh bookkeeping: the new project's directories get their
        # own first-visit hints (startup never loaded context files for it).
        self._loaded_dirs = {self.working_dir}
        self._loaded_digests = set()
        self._cursor_rules = None
        found = _first_hint_file(self.working_dir)
        if found and found[1]:
            self._loaded_digests.add(_digest(found[1]))

    def check_tool_call(self, tool_name: str, tool_args: dict[str, Any], result: Any = None,
                        task_id: Optional[str] = None) -> Optional[str]:
        """Return formatted hint text for newly visited directories, or None. A hint file whose whole
        text is already in *result* (the row the model gets) is not repeated: reading
        ``apps/desktop/AGENTS.md`` doubled it. Judged by the text, never by the arguments, so a slice,
        a patch, a cut, failed or background call still gets the hint."""
        from agent.safe_worker_policy import safe_worker_enabled
        from tools.context import host_feature_enabled

        if not self.enabled or safe_worker_enabled() or not host_feature_enabled("subdirectory_hints"):
            return None  # hosted: the paths name the agent's sandbox; nothing is resolved here
        if self._home_is_working_dir:
            return None
        directories = self._extract_directories(tool_name, tool_args, result)
        shown = _shown_text(result) if directories else ""
        all_hints = [h for d in directories if (h := self._load_hints_for_directory(d, shown))]
        if tool_name in _CURSOR_RULE_TOOLS:
            all_hints += self._cursor_rule_hints(self._named_files(tool_name, tool_args, result), task_id)
        return "\n\n" + "\n\n".join(all_hints) if all_hints else None

    def _cursor_rule_hints(self, files: list[str], task_id: Optional[str]) -> list[str]:
        """Bodies of the glob-scoped ``.cursor/rules`` covering a file this call named, each once. A relative path is
        resolved like the file tools do it (the session's directory after a ``cd``); patterns start at the project."""
        from terminal_backends.workspace_paths import _resolve_path_for_task

        hints = []
        for raw in files:
            try:
                if self._cursor_rules is None:
                    self._cursor_rules = _glob_cursor_rules(self.working_dir)
                if not self._cursor_rules:
                    break
                path = _resolve_path_for_task(raw, task_id) if task_id else self.working_dir / Path(raw).expanduser()
                path = Path(path).resolve()
                if path.is_dir():
                    continue
                rel = path.relative_to(self.working_dir).as_posix()
            except (OSError, ValueError, RuntimeError):  # unreadable, or outside the project
                continue
            for rule in [r for r in self._cursor_rules if r.matches(rel)]:
                self._cursor_rules.remove(rule)
                body = _truncate_content(rule.body, rule.label, max_chars=_MAX_HINT_CHARS, queue_warning=False)
                hints.append(f"[Cursor rule for {rel}: {rule.label}]\n{body}")
        return hints

    @staticmethod
    def _named_files(tool_name: str, args: dict[str, Any], result: Any) -> list[str]:
        """Files a file tool's call names: its path argument, or a V4A patch's ``*** Update File:`` headers. The result
        lists those resolved (a relative header follows the terminal's ``cd``); a failed patch has only the headers."""
        named = [v for k in ("path", "file_path") if isinstance(v := args.get(k), str) and v.strip()]
        v4a = args.get("patch") if tool_name == "patch" else None
        if isinstance(v4a, str) and v4a.strip():
            from tools.builtin.files.tool import _collect_v4a_header_paths
            collected = _collect_v4a_header_paths(v4a)
            headers = collected[0] if isinstance(collected, tuple) else ()  # a string is a refusal
            named += _result_dict(result).get("files_modified") or headers
        return named

    def _extract_directories(self, tool_name: str, args: dict[str, Any], result: Any = None) -> list:
        """Extract directory paths from tool call arguments."""
        candidates: set[Path] = set()
        workdir = args.get("workdir")
        for val in [*self._named_files(tool_name, args, result), workdir]:
            if isinstance(val, str) and val.strip():
                self._add_path_candidate(val, candidates)
        cmd = args.get("command", "") if tool_name in _COMMAND_TOOLS else None
        if isinstance(cmd, str):
            self._extract_paths_from_command(cmd, candidates)
        return list(candidates)

    def _add_path_candidate(self, raw_path: str, candidates: set[Path]):
        """Add a raw path's directory and its ancestors (up to ``_MAX_ANCESTOR_WALK``
        levels, stopping at the first already-loaded dir) so reading
        ``project/src/main.py`` still discovers ``project/AGENTS.md``."""
        try:
            p = Path(raw_path).expanduser()
            if not p.is_absolute():
                p = self.working_dir / p
            p = p.resolve()
            if p.suffix or (p.exists() and p.is_file()):
                p = p.parent
            for _ in range(_MAX_ANCESTOR_WALK):
                if p in self._loaded_dirs:
                    break
                if self._is_valid_subdir(p):
                    candidates.add(p)
                if p.parent == p:
                    break  # filesystem root
                p = p.parent
        except (OSError, ValueError, RuntimeError):
            pass

    def _extract_paths_from_command(self, cmd: str, candidates: set[Path]):
        """Extract path-like tokens (contain / or .; not flags or URLs) from a shell command."""
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
        # `cd backend && ls`: a bare directory name has no `/` or `.`, so the generic filter below drops
        # it; the operand of a navigation command is a path by construction (#11032). Only a `cd` at the
        # START of a shell segment counts (`echo cd backend` is prose); punctuation-aware tokenizing keeps
        # a quoted `'backend;'` literal while splitting bare `backend;ls` at the operator.
        for target in _nav_targets(cmd):
            self._add_path_candidate(target, candidates)
        for token in tokens:
            if token.startswith(("-", "http://", "https://", "git@")) or ("/" not in token and "." not in token):
                continue
            self._add_path_candidate(token, candidates)

    def _within_working_dir(self, path: Path) -> bool:
        """Reject paths outside the working-dir tree: loading ~/.codex/AGENTS.md
        or ~/.claude/CLAUDE.md would mix another agent's instructions into this
        session. Falls back to an ancestor check when ``is_relative_to`` fails."""
        try:
            return path.is_relative_to(self.working_dir)
        except (OSError, ValueError):
            try:
                path.relative_to(self.working_dir)
                return True
            except ValueError:
                return False

    def _is_valid_subdir(self, path: Path) -> bool:
        """Directory inside the working-dir tree, not yet loaded, not an excluded copy dir."""
        try:
            if not path.is_dir():
                return False
        except OSError:
            return False
        return path not in self._loaded_dirs and self._within_working_dir(path) and not self._is_excluded(path)

    def _is_excluded(self, path: Path) -> bool:
        """True when a segment *below* the working dir is an excluded copy dir
        (a user deliberately working inside ``vendor/`` keeps that segment legitimate)."""
        try:
            rel_parts = path.relative_to(self.working_dir).parts
        except ValueError:
            return True  # outside the tree — already rejected upstream
        return any(part in _EXCLUDED_DIR_NAMES for part in rel_parts)

    def _load_hints_for_directory(self, directory: Path, shown: str = "") -> Optional[str]:
        """Load the first hint file in *directory*; formatted text or None."""
        self._loaded_dirs.add(directory)
        if self._home_is_working_dir or not self._within_working_dir(directory):
            logger.debug("Skipping hint files in %s — outside working_dir %s", directory, self.working_dir)
            return None
        for filename in _HINT_FILENAMES:
            hint_path = directory / filename
            try:
                if not hint_path.is_file():
                    continue
            except OSError:
                continue
            if (target := _resolved_hint_target(hint_path, _containment_root(self.working_dir, directory))) is None:
                continue
            try:
                content = (_read_text_with_timeout(target) or "").strip()
                if not content:
                    continue
                digest = _digest(content)
                if digest in self._loaded_digests:
                    logger.debug("Skipping duplicate hint content at %s (digest %s)", hint_path, digest[:12])
                    return None
                self._loaded_digests.add(digest)  # a later visit stays quiet: the model has the text either way
                if content in shown:
                    logger.debug("Skipping hint %s: the tool result shows the file itself", hint_path)
                    return None
                # Same security scan as startup context loading.
                content = _scan_context_content(content, filename)
                rel_path = self._display_path(hint_path)
                content = _truncate_content(
                    content, filename, max_chars=_MAX_HINT_CHARS, read_path=rel_path, queue_warning=False,
                )
                logger.debug("Loaded subdirectory hints from %s: %s", directory, [rel_path])
                return f"[Subdirectory context discovered: {rel_path}]\n{content}"  # first match wins per directory
            except Exception as exc:
                logger.debug("Could not read %s: %s", hint_path, exc)
        return None

    def _display_path(self, hint_path: Path) -> str:
        """Working-dir-relative, else ``~/``-relative (POSIX rendering so Windows
        never shows ``~/AppData\\Local\\...`` chimeras), else absolute."""
        try:
            return str(hint_path.relative_to(self.working_dir))
        except (ValueError, RuntimeError):
            pass
        try:
            return "~/" + hint_path.relative_to(Path.home()).as_posix()
        except (ValueError, RuntimeError):
            return str(hint_path)
