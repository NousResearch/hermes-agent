"""@-reference expansion (``@file:``, ``@folder:``, ``@diff``, ``@git:``, ``@url:`` + plugin prefixes)."""

from __future__ import annotations

import asyncio
import inspect
import json
import mimetypes
import os
import re
import subprocess
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Awaitable, Callable, Iterator, Mapping, Sequence
from urllib.parse import unquote, urlsplit

from agent.file_safety import HOME_CREDENTIAL_DIRS, deny_key, deny_path_under, is_project_env_basename
from agent.model_metadata import CHARS_PER_TOKEN, estimate_tokens_rough
from utils.path_containment import is_within
from hermes_cli._subprocess_compat import (
    FILTER_DISCOVERY_FAILED,
    IS_WINDOWS,
    harden_git_argv,
    workspace_git,
    windows_hide_flags,
)
from hermes_cli.sqlite_safe_read import LiveConnectionError, offline_file_access
from hermes_cli.sizefmt import format_bytes
from hermes_platform.resolver.git import inspect_git

# ── Plugin context-reference provider API ────────────────────────────────────

# --------------------------------------------------------------------------- Plugin context-reference
# provider API (Issue #26193) ---------------------------------------------------------------------------
BUILTIN_PREFIXES = frozenset({"diff", "staged", "file", "folder", "git", "url"})

_context_reference_providers: dict[str, ContextReferenceProvider] = {}
_context_reference_owners: dict[str, object] = {}  # prefix -> owner given at registration (None: none given)
_context_reference_lock = threading.Lock()


@dataclass(slots=True)
class ContextCompletionItem:
    """A single autocomplete result from a context reference provider (a dataclass, so it crosses
    the plugin-host wire as data)."""

    text: str
    display: str = ""
    meta: str = ""

    def __post_init__(self) -> None:
        self.display = self.display or self.text


class ContextReferenceProvider(ABC):
    """Base class for plugin @-prefix providers, registered via ``PluginContext.register_context_reference()``."""

    prefix: str = ""  # e.g. "issue", "channel", "doc"
    description: str = ""  # shown in autocomplete meta column

    @abstractmethod
    async def autocomplete(self, query: str, *, limit: int = 10) -> list[ContextCompletionItem]:
        """Return autocomplete items for the given query string."""

    @abstractmethod
    async def expand(self, target: str) -> str | None:
        """Expand *target* to prompt content.  Return ``None`` to skip."""


def register_context_reference_provider(
    provider: ContextReferenceProvider, *, owner: object = None, reclaim: bool = False,
) -> Callable[[], bool] | None:
    """Register a plugin context reference provider; a taken prefix is refused. ``owner`` records who holds
    the prefix. With ``reclaim``, a prefix the same ``owner`` holds is not refused but staged: nothing changes
    until the returned callable publishes ``provider`` (a reload that loaded), which it skips if the prefix has
    changed hands meanwhile."""
    if not isinstance(provider, ContextReferenceProvider):
        raise TypeError("provider must be a ContextReferenceProvider instance")
    prefix = provider.prefix.lower().strip()
    if not prefix:
        raise ValueError("prefix must be a non-empty string")
    if prefix in BUILTIN_PREFIXES:
        raise ValueError(f"prefix '{prefix}' is reserved for built-in references")
    with _context_reference_lock:
        held = _context_reference_providers.get(prefix)
        if held is None:
            _context_reference_providers[prefix] = provider
            _context_reference_owners[prefix] = owner
            return None
        if not reclaim or owner is None or _context_reference_owners.get(prefix) != owner:
            raise ValueError(f"prefix '{prefix}' is already registered")

    def publish() -> bool:
        with _context_reference_lock:
            if _context_reference_providers.get(prefix) is not held or _context_reference_owners.get(prefix) != owner:
                return False
            _context_reference_providers[prefix] = provider
            return True

    return publish


def get_context_reference_providers() -> dict[str, ContextReferenceProvider]:
    """Return a snapshot of all registered plugin providers."""
    return dict(_context_reference_providers)


_QUOTED_REFERENCE_VALUE = r'(?:`[^`\n]+`|"[^"\n]+"|\'[^\'\n]+\')'
REFERENCE_PATTERN = re.compile(
    rf"(?<![\w/])@(?:(?P<simple>diff|staged)\b|(?P<kind>file|folder|git|url):(?P<value>{_QUOTED_REFERENCE_VALUE}(?::\d+(?:-\d+)?)?|\S+))"
)
# Plugin fallback: any @<word>:<value> the built-in regex did not claim.
_PLUGIN_REFERENCE_PATTERN = re.compile(
    rf"(?<![\w/])@(?P<kind>[a-zA-Z][a-zA-Z0-9_-]*):(?P<value>{_QUOTED_REFERENCE_VALUE}(?::\d+(?:-\d+)?)?|\S+)"
)
# Where any of the above could start, whichever plugins are loaded: the ``@`` of ``@diff``/``@staged`` or of an
# ``@kind:`` with a value to come (non-space, or the end of a fragment: ``@file:`` ending a name). It matches
# only up to the ``:``, so a reference inside another's value (``@file:@diff``) is found as well and every
# character is scanned once; ``inert_references`` finds where each reference ends.
_REFERENCE_START = re.compile(r"(?<![\w/])@(?:(?:diff|staged)(?![\w-])|[A-Za-z][\w-]*:(?=\S|$)|(?:diff|staged)\b)")
_REFERENCE_QUOTED_VALUE = re.compile(rf"{_QUOTED_REFERENCE_VALUE}(?::\d+(?:-\d+)?)?")
_WHITESPACE = re.compile(r"\s")
# ``@file:`` value: quoted path or bare path, each with an optional ``:start[-end]`` range.
_FILE_VALUE_PATTERN = re.compile(
    r'^(?:(?P<quote>`|"|\')(?P<qpath>.+?)(?P=quote)|(?P<path>.+?))(?::(?P<start>\d+)(?:-(?P<end>\d+))?)?$'
)

TRAILING_PUNCTUATION = ",.;!?"
_OPENERS = {")": "(", "]": "[", "}": "{"}
_NEEDS_QUOTING = re.compile(r"""[\s()\[\]{}<>"'`]""")
_SENSITIVE_HERMES_DIRS = (Path("skills") / ".hub",)
_SENSITIVE_HOME_FILES = tuple(Path(p) for p in (
    ".ssh/authorized_keys", ".ssh/id_rsa", ".ssh/id_ed25519", ".ssh/config", ".bashrc", ".zshrc",
    ".profile", ".bash_profile", ".zprofile", ".netrc", ".pgpass", ".npmrc", ".pypirc",
))
_TEXT_EXTENSIONS = (".py", ".md", ".txt", ".json", ".yaml", ".yml", ".toml", ".js", ".ts")
# Bound the work one message can force: each expanded ref reads at most a bounded prefix /
# window, and at most this many refs are expanded per message.
_MAX_EXPANDED_REFERENCES = 16
# Folder-listing line counts stop paying I/O past this size; bigger files report bytes only.
_LINE_COUNT_MAX_BYTES = 4 * 1024 * 1024
# Per-command stdout/stderr ceiling for the ``git``/``rg`` helpers; past it the child is
# killed and the nonzero returncode routes the caller to its fallback path.
_MAX_QUIET_OUTPUT_BYTES = 4 * 1024 * 1024
_OUTPUT_CAP_EXCEEDED_RETURNCODE = 137  # 128 + SIGKILL, the code a shell reports for a killed child
_MAX_PATHSPEC_CHARS = 15_000  # per git run: half of what a Windows command line holds
_FENCE_LANGUAGES = {
    ".py": "python", ".js": "javascript", ".ts": "typescript", ".tsx": "tsx", ".jsx": "jsx",
    ".json": "json", ".md": "markdown", ".sh": "bash", ".yml": "yaml", ".yaml": "yaml", ".toml": "toml",
}


@dataclass(frozen=True)
class ContextReference:
    raw: str
    kind: str
    target: str
    start: int
    end: int
    line_start: int | None = None
    line_end: int | None = None


@dataclass
class ContextReferenceResult:
    message: str
    original_message: str
    references: list[ContextReference] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    injected_tokens: int = 0
    expanded: bool = False
    blocked: bool = False


_WARNINGS_FOOTER_HEADER = "--- Context Warnings ---"
_ATTACHED_FOOTER_HEADER = "--- Attached Context ---"
_ATTACHED_BLOCK_PREFIXES = ("📄 ", "🧾 ", "📎 ", "📁 ", "🌐 ", "📌 ")
_FENCED_BLOCK_PREFIXES = ("📄 ", "🧾 ")
_TRAILING_IMAGE_REF_RE = re.compile(r'^@image:(?:"[^"\n]+"|\x27[^\x27\n]+\x27|`[^`\n]+`|\S+)$')
_WARNING_LABEL = rf"(?:{_QUOTED_REFERENCE_VALUE}(?::\d+(?:-\d+)?)?|[^\s:]+(?::\d+(?:-\d+)?)?)"
_SHORT_FILE_WARNING_REASONS = (
    r"file not found"
    r"|path is not a file"
    r"|not expanded \(maximum \d+ @-references per message\)"
    r"|path (?:uses a Windows NT/device namespace prefix|is outside the allowed workspace"
    r"|is a sensitive credential|could not be verified against the credential deny-list"
    r"|belongs to another Hermes profile)"
)
_GENERATED_WARNING_LINE_RE = re.compile(
    rf"^- (?:"
    rf"@(?: context injection (?:refused|warning): "
    rf"|(?:diff|staged): "
    rf"|[A-Za-z][A-Za-z0-9_-]*:(?:{_QUOTED_REFERENCE_VALUE}(?::\d+(?:-\d+)?)?|\S+): )"
    rf"|{_WARNING_LABEL}: (?:{_SHORT_FILE_WARNING_REASONS})"
    rf")"
)


def _trailing_image_run_start(lines: list[str]) -> int:
    """Index of the first line in a trailing run of ``@image:<ref>`` lines (and blank lines), or ``len(lines)``."""
    idx = len(lines)
    first_image = idx
    while idx > 0:
        stripped = lines[idx - 1].strip()
        if not stripped:
            idx -= 1
            continue
        if _TRAILING_IMAGE_REF_RE.fullmatch(stripped):
            idx -= 1
            first_image = idx
            continue
        break
    return first_image


def _is_footer_start(lines: list[str], idx: int) -> bool:
    """True when ``lines[idx]`` starts a real expansion footer rather than a literal prose mention."""
    line = lines[idx]
    if line == _WARNINGS_FOOTER_HEADER:
        return idx + 1 < len(lines) and bool(_GENERATED_WARNING_LINE_RE.match(lines[idx + 1]))
    if line == _ATTACHED_FOOTER_HEADER:
        probe = idx + 1
        if probe < len(lines) and not lines[probe]:
            probe += 1
        return probe < len(lines) and lines[probe].startswith(_ATTACHED_BLOCK_PREFIXES)
    return False


def _can_follow_outer_fence(lines: list[str], next_idx: int, trailing_image_start: int) -> bool:
    if next_idx >= trailing_image_start or not lines[next_idx]:
        return True
    return bool(_TRAILING_IMAGE_REF_RE.fullmatch(lines[next_idx].strip()))


def _consume_fenced_block(lines: list[str], start: int, trailing_image_start: int) -> int | None:
    """Advance past a ``📄`` / ``🧾`` header and its fenced code block, or ``None`` if unclosed."""
    if start + 1 >= trailing_image_start or not lines[start + 1].startswith("```"):
        return None
    inner_fences: list[int] = []
    idx = start + 2
    while idx < trailing_image_start:
        line = lines[idx]
        if line.startswith("```"):
            rest = line.lstrip("`")
            ticks = len(line) - len(rest)
            info = rest.strip()
            if inner_fences:
                if not info and ticks >= inner_fences[-1]:
                    inner_fences.pop()
            elif info or ticks > 3:
                inner_fences.append(ticks)
            elif line == "```" and _can_follow_outer_fence(lines, idx + 1, trailing_image_start):
                return idx + 1
            else:
                inner_fences.append(ticks)
        idx += 1
    return None


def _consume_attached_block(
    lines: list[str], start: int, trailing_image_start: int, *, allow_unbounded: bool,
) -> int | None:
    """Advance past one expansion block emitted by ``preprocess_context_references_async``."""
    head = lines[start]
    if head.startswith(_FENCED_BLOCK_PREFIXES):
        return _consume_fenced_block(lines, start, trailing_image_start)
    if head.startswith(("📎 ", "📁 ")):
        idx = start + 1
        while idx < trailing_image_start and lines[idx].strip() and not _TRAILING_IMAGE_REF_RE.fullmatch(lines[idx].strip()):
            idx += 1
        return idx
    if not allow_unbounded:
        return None
    idx = start + 1
    while idx < trailing_image_start and not _is_footer_start(lines, idx):
        idx += 1
    return idx


def _skip_footer_section(
    lines: list[str], idx: int, trailing_image_start: int, *, allow_unbounded: bool,
) -> int | None:
    """Consume one ``--- Context Warnings ---`` or ``--- Attached Context ---`` section starting at *idx*."""
    if lines[idx] == _WARNINGS_FOOTER_HEADER:
        idx += 1
        start = idx
        while idx < trailing_image_start and _GENERATED_WARNING_LINE_RE.match(lines[idx]):
            idx += 1
        return idx if idx > start else None
    idx += 1
    consumed = False
    while idx < trailing_image_start:
        probe = idx
        while probe < trailing_image_start and not lines[probe].strip():
            probe += 1
        if probe >= trailing_image_start or not lines[probe].startswith(_ATTACHED_BLOCK_PREFIXES):
            break
        end = _consume_attached_block(lines, probe, trailing_image_start, allow_unbounded=allow_unbounded)
        if end is None:
            break
        consumed = True
        idx = end
    return idx if consumed else None


def strip_context_footers(text: str, *, allow_unbounded: bool = True) -> str:
    """Return *text* without ``--- Context Warnings ---`` / ``--- Attached Context ---`` footers.

    Only strips blocks matching the producer's structure (leaving literal prose mentions untouched)
    and preserves content that follows a footer, such as ``@image:<path>`` persistence lines or
    consecutive user turns merged into the same row.
    """
    if _WARNINGS_FOOTER_HEADER not in text and _ATTACHED_FOOTER_HEADER not in text:
        return text
    lines = text.split("\n")
    n = len(lines)
    trailing_image_start = _trailing_image_run_start(lines)
    kept: list[str] = []
    idx = 0
    while idx < n:
        if idx > 0 and _is_footer_start(lines, idx):
            end = _skip_footer_section(lines, idx, trailing_image_start, allow_unbounded=allow_unbounded)
            if end is not None:
                while kept and not kept[-1].strip():
                    kept.pop()
                probe = end
                while probe < n and not lines[probe].strip():
                    probe += 1
                if probe >= n:
                    break
                if kept and not _TRAILING_IMAGE_REF_RE.fullmatch(lines[probe].strip()):
                    kept.append("")
                idx = probe
                continue
        kept.append(lines[idx])
        idx += 1
    return "\n".join(kept).rstrip()


def iter_user_turn_parts(content: str, message: Mapping[str, Any] | None) -> list[tuple[str, bool]]:
    """Split *content* into ``(part, allow_unbounded)`` pairs for a possibly merged user row.

    Exact ``MERGED_TURN_SPANS`` constituents and unmerged rows allow stripping unbounded
    ``🌐`` / ``📌`` blocks; a ``MERGED_TURN_PREFIX``-only prefix may hold multiple folded turns,
    so it fails closed (``allow_unbounded=False``) to preserve ambiguous follow-up instructions.
    """
    if message is None:
        return [(content, True)]
    from session_rules.turn_spans import span_texts
    from session_rules.user_provenance import merged_text_constituents

    if (spanned := span_texts(message, content)) is not None:
        return [(part, True) for part in spanned]
    if (parts := merged_text_constituents(message, content)) is not None:
        return [(part, idx > 0) for idx, part in enumerate(parts)]
    return [(content, True)]


UrlFetcher = Callable[[str], str | Awaitable[str]] | None
Expansion = tuple[str | None, str | None]  # (warning, block) — exactly one side is set


def format_reference_value(value: str) -> str:
    """Quote a value so ``REFERENCE_PATTERN`` (bare alternative ``\\S+``) reads it back whole.
    Mirrors ``formatRefValue`` in the desktop's directive-text.tsx."""
    if not _NEEDS_QUOTING.search(value):
        return value
    for quote in ("`", '"', "'"):
        if quote not in value:
            return f"{quote}{value}{quote}"
    return value


def inert_references(text: str, within: Sequence[tuple[int, int]] | None = None) -> str:
    """``text`` with the ``@`` of every context reference made fullwidth (U+FF20): the agent still reads
    the words, nothing expands. For text an adapter adds to the sender's message that the sender did
    not write (a link preview, a contact card, a member's display name). ``within`` limits it to the
    references touching those ``(start, end)`` spans: text spliced into the sender's own words, where
    a reference can start before the splice or end after it.

    Linear in ``len(text)`` plus the spans: adapters run it on the event loop over text that can hold
    an inlined 100 KB file, where a run like ``@a:@a:…`` nests a reference start every few characters."""
    starts = _REFERENCE_START.finditer(text)
    if within is None:
        hits = [match.start() for match in starts]
    else:
        hits = list(_starts_touching(text, starts, within))
    if not hits:
        return text
    chars = list(text)
    for start in hits:
        chars[start] = "\uff20"
    return "".join(chars)


def _starts_touching(text: str, starts, within: Sequence[tuple[int, int]]):
    """The positions of the references in ``starts`` (in text order) that overlap a ``within`` span.
    Spans are merged and walked once; a bare value's end (its run of non-space) is found once per run."""
    spans: list[list[int]] = []
    for span_start, span_end in sorted(span for span in within if span[0] < span[1]):
        if spans and span_start < spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], span_end)
        else:
            spans.append([span_start, span_end])
    index, run_end = 0, -1
    for match in starts:
        start = match.start()
        while index < len(spans) and spans[index][1] <= start:
            index += 1
        if index == len(spans):
            return
        if spans[index][0] <= start:  # starts inside a span
            yield start
            continue
        value = match.end()
        if text[value - 1] != ":" or value == len(text) or text[value].isspace():
            end = value  # @diff/@staged, or a value still to come
        elif quoted := _REFERENCE_QUOTED_VALUE.match(text, value):
            end = quoted.end()
        else:
            if value >= run_end:
                gap = _WHITESPACE.search(text, value)
                run_end = gap.start() if gap else len(text)
            end = run_end
        if spans[index][0] < end:
            yield start


def parse_context_references(message: str, *, plugins: bool = True) -> list[ContextReference]:
    """``plugins=False`` reads built-in kinds only (a safe-mode / config-bypass session loads no plugins)."""
    refs: list[ContextReference] = []
    if not message:
        return refs
    for match in REFERENCE_PATTERN.finditer(message):
        kind = match.group("simple") or match.group("kind")
        value = _strip_trailing_punctuation(match.group("value") or "")
        if match.group("simple"):
            target, line_start, line_end = "", None, None
        elif kind == "file":
            target, line_start, line_end = _parse_file_reference_value(value)
        else:
            target, line_start, line_end = _strip_reference_wrappers(value), None, None
        refs.append(ContextReference(match.group(0), kind, target, match.start(), match.end(), line_start, line_end))

    # Second pass: plugin-registered prefixes the built-in pattern missed.
    for match in _PLUGIN_REFERENCE_PATTERN.finditer(message) if plugins and _context_reference_providers else ():
        kind = match.group("kind")
        if kind in BUILTIN_PREFIXES or kind not in _context_reference_providers:
            continue
        if any(r.kind == kind and r.start == match.start() for r in refs):
            continue
        target = _strip_reference_wrappers(_strip_trailing_punctuation(match.group("value") or ""))
        refs.append(ContextReference(match.group(0), kind, target, match.start(), match.end()))
    return refs


def preprocess_context_references(
    message: str, *, cwd: str | Path, context_length: int, url_fetcher: UrlFetcher = None,
    allowed_root: str | Path | None = None,
) -> ContextReferenceResult:
    """Sync wrapper; safe both without a loop (CLI) and inside a running loop (gateway)."""
    coro = preprocess_context_references_async(
        message, cwd=cwd, context_length=context_length, url_fetcher=url_fetcher, allowed_root=allowed_root
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    import concurrent.futures
    import contextvars
    # The side thread starts with an empty Context: without the caller's copy the served profile's
    # HERMES_HOME override is lost and the credential-path guard checks the launch profile's .env.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(contextvars.copy_context().run, asyncio.run, coro).result()


def _short_file_label(ref: ContextReference) -> str:
    return ref.raw.removeprefix("@file:").replace(ref.target, Path(ref.target).name, 1)


def _chip_label(ref: ContextReference) -> str:
    if ref.kind == "file" and Path(ref.target).is_absolute() and _agent_visible_path(Path(ref.target)) is None:
        return _short_file_label(ref)
    return ref.raw


def render_reference_chips(message: str, refs: list[ContextReference]) -> str:
    """Keep client chip positions but label host-only files by basename for the model."""
    for ref in reversed(refs):
        if (label := _chip_label(ref)) != ref.raw:
            message = message[:ref.start] + label + message[ref.end:]
    return message


async def preprocess_context_references_async(
    message: str, *, cwd: str | Path, context_length: int, url_fetcher: UrlFetcher = None,
    allowed_root: str | Path | None = None, plugins: bool = True, own_home: str | Path | None = None,
) -> ContextReferenceResult:
    """``own_home``: the turn is confined to this profile home; another profile's files are refused."""
    refs = parse_context_references(message, plugins=plugins)
    if not refs:
        return ContextReferenceResult(message=message, original_message=message)
    from tools.context import host_feature_refusal
    if refusal := host_feature_refusal("context_references", "@-references"):
        return ContextReferenceResult(message=message, original_message=message, references=refs,
                                      warnings=[refusal], blocked=True)
    cwd_path = Path(cwd).expanduser().resolve()
    # Default root = cwd so @ references cannot escape the workspace unless a caller widens it.
    allowed_root_path = Path(allowed_root).expanduser().resolve() if allowed_root is not None else cwd_path
    # Expand concurrently (each ref is independent; several @url: refs would otherwise
    # serialize web_extract round-trips). gather preserves order, so warnings/blocks
    # are assembled in ref order; the token-budget check runs once afterwards.
    hard_limit = max(1, int(context_length * 0.50))
    soft_limit = max(1, int(context_length * 0.25))
    tasks = (
        _expand_reference(ref, cwd_path, url_fetcher=url_fetcher, allowed_root=allowed_root_path,
                          max_inline_tokens=hard_limit, own_home=own_home)
        for ref in refs[:_MAX_EXPANDED_REFERENCES]
    )
    expanded = await asyncio.gather(*tasks)
    warnings = [warning.replace(ref.raw, _chip_label(ref)) for ref, (warning, _) in zip(refs, expanded) if warning]
    warnings.extend(
        f"{_chip_label(ref)}: not expanded (maximum {_MAX_EXPANDED_REFERENCES} @-references per message)"
        for ref in refs[_MAX_EXPANDED_REFERENCES:]
    )
    blocks = [block for _, block in expanded if block]
    injected_tokens = sum(estimate_tokens_rough(block) for block in blocks)
    result = ContextReferenceResult(
        message=message, original_message=message, references=refs, warnings=warnings, injected_tokens=injected_tokens
    )

    if injected_tokens > hard_limit:
        warnings.append(f"@ context injection refused: {injected_tokens} tokens exceeds the 50% hard limit ({hard_limit}).")
        result.blocked = True
        return result
    if injected_tokens > soft_limit:
        warnings.append(f"@ context injection warning: {injected_tokens} tokens exceeds the 25% soft limit ({soft_limit}).")

    # The `@file:`/`@folder:` tokens stay where the user typed them: the token IS the
    # reference (clients render it as an inline chip); stripping it left a hole in the
    # sentence and forced the desktop to re-derive refs from the attached block.
    final = render_reference_chips(message, refs)
    if warnings:
        final = f"{final}\n\n--- Context Warnings ---\n" + "\n".join(f"- {warning}" for warning in warnings)
    if blocks:
        final = f"{final}\n\n--- Attached Context ---\n\n" + "\n\n".join(blocks)
    result.message = final.strip()
    result.expanded = bool(blocks or warnings)
    return result


# Git-backed reference kinds -> f(ref) -> git argv (the label is "git " + argv).
_GIT_REFERENCE_ARGS: dict[str, Callable[[ContextReference], list[str]]] = {
    "diff": lambda ref: ["diff"],
    "staged": lambda ref: ["diff", "--staged"],
    "git": lambda ref: ["log", f"-{max(1, min(int(ref.target or '1'), 10))}", "-p"],
}


async def _expand_reference(
    ref: ContextReference, cwd: Path, *, url_fetcher: UrlFetcher = None, allowed_root: Path | None = None,
    max_inline_tokens: int | None = None, own_home: str | Path | None = None,
) -> Expansion:
    try:
        if ref.kind in ("file", "folder"):
            return _expand_path_reference(ref, cwd, allowed_root=allowed_root, max_inline_tokens=max_inline_tokens,
                                          own_home=own_home)
        if ref.kind in _GIT_REFERENCE_ARGS:
            git_args = _GIT_REFERENCE_ARGS[ref.kind](ref)
            return _expand_git_reference(ref, cwd, git_args, "git " + " ".join(git_args), own_home=own_home)
        if ref.kind == "url":
            if _is_binary_download(ref.target):
                return None, _binary_url_block(ref)
            content = await _fetch_url_content(ref.target, url_fetcher=url_fetcher)
            if not content:
                return f"{ref.raw}: no content extracted", None
            return None, f"🌐 {ref.raw} ({estimate_tokens_rough(content)} tokens)\n{content}"
    except Exception as exc:
        return f"{ref.raw}: {exc}", None
    provider = _context_reference_providers.get(ref.kind)
    if provider is not None:
        try:
            plugin_content = await provider.expand(ref.target)
            if plugin_content is not None:
                return None, f"📌 {ref.raw} ({estimate_tokens_rough(plugin_content)} tokens)\n{plugin_content}"
        except Exception as exc:
            return f"{ref.raw}: plugin expansion error: {exc}", None
    return f"{ref.raw}: unsupported reference type", None


def _expand_path_reference(ref: ContextReference, cwd: Path, *, allowed_root: Path | None = None,
                           max_inline_tokens: int | None = None, own_home: str | Path | None = None) -> Expansion:
    """``@file:`` / ``@folder:``: resolve, allow-check, then inline text / binary stub / listing."""
    is_folder = ref.kind == "folder"
    path = _resolve_path(cwd, ref.target, allowed_root=allowed_root)
    _ensure_reference_path_allowed(path)
    if own_home is not None:
        _ensure_own_profile_path(path, Path(own_home))
    if not path.exists():
        return f"{ref.raw}: {ref.kind} not found", None
    if not (path.is_dir() if is_folder else path.is_file()):
        return f"{ref.raw}: path is not a {ref.kind}", None
    if is_folder:
        listing = _build_folder_listing(path, cwd, display_base=allowed_root)
        return None, f"📁 {ref.raw} ({estimate_tokens_rough(listing)} tokens)\n{listing}"
    try:
        # Keep admission through every sniff, stat and text read (a connection can start
        # between a check and a later open otherwise), but release it before token
        # counting/formatting: the registry lock blocks every tracked connect/close.
        with offline_file_access(path, what="preview context reference"):
            early, text = _read_file_reference(ref, path, max_inline_tokens)
    except LiveConnectionError:
        return None, _on_disk_reference_block(
            ref, path, descriptor="live SQLite database file",
            reason="not previewed: raw access would cancel SQLite's POSIX locks.",
            guidance="Do not open this file directly while its database connection is live.",
        )
    return early or _format_file_reference(ref, path, text, max_inline_tokens)


def _read_file_reference(
    ref: ContextReference, path: Path, max_inline_tokens: int | None,
) -> tuple[Expansion | None, str]:
    """Raw file I/O for an @file ref: ``(early, text)`` where ``early`` is a refusal block
    (then ``text`` is empty) or ``None`` with the text to inline."""
    if _is_binary_file(path):
        # A bare "not supported" warning was a dead end (the model gave up); the file IS
        # on disk where the agent's tools run, so hand it an actionable block instead.
        return (None, _binary_reference_block(ref, path)), ""
    line_start, line_end = ref.line_start, ref.line_end
    # A zero or reversed range (a direct ContextReference can bypass the parser) falls
    # back to the full-file path below, including its oversize guard.
    if line_start is not None and line_start >= 1 and (line_end is None or line_end >= line_start):
        # A ranged ref wants a slice, not the file: stream to the window so a GB-scale
        # file serves :1-5 without being materialized. Lines are read in bounded pieces
        # (budget + 1) so even a single-line giant (minified JSON, one-line logs) cannot
        # force an unbounded string into memory; skipped lines are discarded, not kept.
        char_budget = None if max_inline_tokens is None else max_inline_tokens * CHARS_PER_TOKEN
        line_cap = None if char_budget is None else char_budget + 1

        def _next_line(fh, collect: bool, remaining: int | None = None) -> str | None:
            """One line ("" when skipping), None at EOF. While collecting, stop as soon as the
            pieces exceed ``remaining``: the caller returns the oversized block and never needs
            the rest of a giant line, so it is never materialized."""
            pieces, seen, collected = [], False, 0
            while True:
                piece = fh.readline() if line_cap is None else fh.readline(line_cap)
                if not piece:
                    break
                seen = True
                if collect:
                    pieces.append(piece)
                    collected += len(piece)
                    if remaining is not None and collected > remaining:
                        break
                if piece.endswith("\n"):
                    break
            return ("".join(pieces) if collect else "") if seen else None

        parts, total_chars = [], 0
        with path.open(encoding="utf-8") as fh:
            for _ in range(line_start - 1):
                if _next_line(fh, collect=False) is None:
                    break
            for _ in range((line_end or line_start) - line_start + 1):
                line = _next_line(fh, collect=True, remaining=None if char_budget is None else char_budget - total_chars)
                if line is None:
                    break
                total_chars += len(line)
                if char_budget is not None and total_chars > char_budget:
                    return (None, _oversized_text_reference_block(ref, path, total_chars // CHARS_PER_TOKEN)), ""
                parts.append(line)
        text = "".join(parts)
    else:
        # estimate_tokens_rough >= bytes/CHARS_PER_TOKEN for every encoding mix, so a
        # file past that byte ceiling is certainly oversized; refuse without reading it.
        size = path.stat().st_size
        if max_inline_tokens is not None and size > max_inline_tokens * CHARS_PER_TOKEN:
            return (None, _oversized_text_reference_block(ref, path, size // CHARS_PER_TOKEN)), ""
        text = path.read_text(encoding="utf-8-sig")
    return None, text


def _format_file_reference(ref: ContextReference, path: Path, text: str, max_inline_tokens: int | None) -> Expansion:
    lang = _FENCE_LANGUAGES.get(path.suffix.lower(), "")
    text_tokens = estimate_tokens_rough(text)
    # Check BEFORE building the fenced block: an oversized file is not going to be
    # inlined, so don't build a second MB-scale string just to discard it.
    if max_inline_tokens is not None and text_tokens > max_inline_tokens:
        # One oversized file used to poison the aggregate check and refuse the whole
        # turn (#61987); the file stays readable via the agent's tools instead. The
        # block alone carries the message (same shape as the binary path) — a warning
        # would duplicate it in "--- Context Warnings ---".
        return None, _oversized_text_reference_block(ref, path, text_tokens)
    label = ref.raw if _agent_visible_path(path) else _short_file_label(ref)
    return None, f"📄 {label} ({text_tokens} tokens)\n```{lang}\n{text}\n```"


def _run_quiet(cmd: list[str], cwd: Path, timeout: int, env: dict | None = None,
               errors: str = "replace") -> subprocess.CompletedProcess:
    """Captured text output with bounded pipes, no stdin, and no console flash on Windows.
    *errors* decodes stdout: ``surrogateescape`` keeps the bytes of a path that is not UTF-8.

    ``capture_output=True`` buffers the child's entire stdout — an unbounded ``git diff``
    or ``rg --files`` would materialize a hostile-size stream in memory. Each pipe is
    drained up to ``_MAX_QUIET_OUTPUT_BYTES``; past it the child is killed and the result
    carries a nonzero returncode that routes callers to their existing fallback paths. Set
    explicitly: a child that flushed everything and exited 0 before the drain thread crossed
    the cap is not killable and would otherwise report success with truncated output.
    """
    popen_kwargs: dict = {"creationflags": windows_hide_flags()} if IS_WINDOWS else {}
    proc = subprocess.Popen(
        cmd, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        **popen_kwargs, **({} if env is None else {"env": env}))

    truncated = threading.Event()

    def _drain(stream, sink: list[bytes]) -> None:
        total = 0
        while True:
            chunk = stream.read1(1 << 16)
            if not chunk:
                return
            total += len(chunk)
            if total <= _MAX_QUIET_OUTPUT_BYTES:
                sink.append(chunk)
            else:
                truncated.set()
                proc.kill()
                return

    sinks: list[list[bytes]] = [[], []]
    threads = [
        threading.Thread(target=_drain, args=(stream, sink), daemon=True)
        for stream, sink in zip((proc.stdout, proc.stderr), sinks)
    ]
    for thread in threads:
        thread.start()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise subprocess.TimeoutExpired(cmd, timeout)
    for thread in threads:
        thread.join()
    stdout, stderr = (b"".join(sink).decode("utf-8", how) for sink, how in zip(sinks, (errors, "replace")))
    returncode = proc.returncode
    if truncated.is_set() and returncode == 0:
        returncode = _OUTPUT_CAP_EXCEEDED_RETURNCODE
    return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)


def _expand_git_reference(ref: ContextReference, cwd: Path, args: list[str], label: str, *,
                          own_home: str | Path | None = None) -> Expansion:
    if not inspect_git(cwd=cwd).usable:
        return f"{ref.raw}: git is not available", None
    # The repository's named clean/smudge/process filters run during `diff` on a stat-dirty file:
    # their commands are emptied, and git is not spawned when they cannot be discovered.
    guarded = workspace_git(cwd)
    if guarded is None:
        return f"{ref.raw}: {FILTER_DISCOVERY_FAILED}", None
    git, env = guarded
    try:
        if own_home is not None:
            _ensure_git_repo_outside_other_profiles(cwd, git, env, Path(own_home))
        # Repo-supplied config/attributes must never execute code (GHSA-7x36-8jrh-v4pw).
        def run(*argv: str) -> subprocess.CompletedProcess:
            return _run_quiet([git, *harden_git_argv(argv)], cwd, 30, env=env, errors="surrogateescape")

        # Another process may change the repository between two git runs. What the paths are relative to is
        # settled before the patch is read, and the paths come with the patch.
        work_tree = run("rev-parse", "--is-inside-work-tree", "--show-toplevel").stdout
        relative = run("config", "--type=bool", "--get", "diff.relative").stdout.strip() == "true"
        args = ["-c", f"diff.relative={str(relative).lower()}", *args]
        result = run(*args, "-p", "--raw", "-z")
        if result.returncode == 0:  # a patch that failed or outgrew the output cap is not attached: no paths to judge
            result.stdout = _allowed_git_patch(result.stdout, cwd, work_tree, relative, run, args)
    except subprocess.TimeoutExpired:
        return f"{ref.raw}: git command timed out (30s)", None
    if result.returncode != 0:
        return f"{ref.raw}: {(result.stderr or '').strip() or 'git command failed'}", None
    content = result.stdout.strip() or "(no output)"
    return None, f"🧾 {label} ({estimate_tokens_rough(content)} tokens)\n```diff\n{content}\n```"


# A record of git's ``--raw -z`` listing: modes, blobs and status, then the path (old and new for a
# rename or copy). A file with merge conflicts has one more colon, mode and blob. The repeats are bounded:
# open ones take quadratic time on a long line of colons or digits, and git's timeout does not cover the match.
_GIT_RAW_RECORD = r"::?[0-7]{6}(?: [0-7]{6}){1,2}(?: [0-9a-f]+\.*){2,3} (?:[RC]\d+\0([^\0]+)|[A-Z]+\d*)\0([^\0]+)\0"


def _allowed_git_patch(output: str, cwd: Path, work_tree: str, relative: bool,
                       run: Callable[..., subprocess.CompletedProcess], args: list[str]) -> str:
    """The patch in *output*, printed by ``git <args> -p --raw -z``. Refused when it touches a path
    ``@file`` refuses (a staged ``.env``, a credential store in a dotfiles repository): the patch
    carries that file's lines.

    The paths come from the raw records, never from the patch text, whose headers are spelled by
    repository config (``diff.mnemonicPrefix``, ``diff.noprefix``, quoting). *work_tree* is what
    ``git rev-parse --is-inside-work-tree --show-toplevel`` printed, *relative* the ``diff.relative`` in use.
    """
    # The lookahead tries every position: file content that imitates a record cannot swallow a real one.
    records = list(re.finditer(f"(?={_GIT_RAW_RECORD})", output))
    if not records and re.search(r"^diff --", output, re.MULTILINE):
        raise ValueError("the paths of the git patch could not be read")
    # Names are relative to the work tree root, or to *cwd* under ``diff.relative``, which git ignores
    # for a conflicted file. A repository without a work tree has no root: its names are judged below *cwd*.
    inside, _, toplevel = work_tree.partition("\n")
    if not toplevel and inside != "false":  # the lookup failed: *cwd* may not be the root
        raise ValueError("the work tree root of the git patch could not be read")
    top = cwd / toplevel.removesuffix("\n")
    root = cwd if relative else top
    conflicted = sorted({record[2] for record in records if output.startswith("::", record.start())},
                        key=_git_bytes)  # git's order: they may be split over several runs
    listed = {(root, name) for record in records for name in record.groups() if name}
    for base, name in sorted(listed | {(top, name) for name in conflicted}):
        # The name itself too: the deny-list judges a file replaced by a link as the link's target.
        refused = is_project_env_basename(name.rpartition("/")[2])
        if not refused:
            try:
                _ensure_reference_path_allowed(base / name)
            except ValueError:
                refused = True
        if refused:
            raise ValueError(f"git patch touches a sensitive credential path ({_printable(name)}) and cannot be attached")

    # A diff has its records in front, a log has them in every commit.
    is_log = "log" in args
    patch = re.sub(f"(?:{_GIT_RAW_RECORD})+\0?", "", output, count=0 if is_log else 1)
    if is_log:
        patch = patch.replace("\0", "\n")  # ``-z`` also ends each commit with a NUL
    # Next to ``--raw`` git leaves out the patch of a conflicted file: ask for those files alone, all judged above.
    # Only while they are unmerged: a name resolved in the meantime may hold a renamed file nobody judged.
    conflict_patch = ""
    for pathspecs in _conflict_pathspecs(conflicted):
        conflicts = run(*args, "--diff-filter=U", "--", *pathspecs)
        if conflicts.returncode != 0:
            raise ValueError(conflicts.stderr.strip() or "git command failed")
        conflict_patch += conflicts.stdout
        if len(_git_bytes(conflict_patch + patch)) > _MAX_QUIET_OUTPUT_BYTES:  # one cap for all runs together
            raise ValueError("git command failed")
    return _printable(conflict_patch + patch)


def _conflict_pathspecs(names: list[str]) -> Iterator[list[str]]:
    """Pathspecs that match the files *names* and nothing else, split over as many git runs as they need:
    Windows limits a command line to 32,767 characters, and a large merge can leave hundreds of conflicts."""
    batch: list[str] = []
    size = 0
    for name in names:
        # A pathspec also matches what is below a directory of that name, should one have taken the file's place.
        below = re.sub(r"([*?\[\\])", r"\\\1", name) + "/**"
        pair = (f":(top,literal){name}", f":(top,exclude,glob){below}")
        length = sum(len(spec) + 3 for spec in pair)  # a space and two quotes each
        if batch and size + length > _MAX_PATHSPEC_CHARS:
            yield batch
            batch, size = [], 0
        batch += pair
        size += length
    if batch:
        yield batch


def _git_bytes(text: str) -> bytes:
    """*text* as git printed it, before ``surrogateescape`` decoding."""
    return text.encode("utf-8", "surrogateescape")


def _printable(text: str) -> str:
    """*text* without the surrogates that stand for undecodable bytes."""
    return _git_bytes(text).decode("utf-8", "replace")


# Downloads no page extractor can read: model weights, archives, disk images, installers. A web backend
# spends its whole page timeout (60 s) on one while the turn waits (#173175). Documents, images and media are
# not here: some backends do read those. Nor is .so: manual pages (/man/ld.so) and domain lookups end in it.
_BINARY_DOWNLOAD_SUFFIXES = frozenset(
    ".safetensors .gguf .ggml .bin .pt .pth .ckpt .onnx .npz .npy .pkl .h5 .tflite .mlmodel .parquet "
    ".zip .7z .rar .tar .gz .tgz .bz2 .tbz2 .xz .txz .zst .lz4 .iso .img .dmg .pkg .deb .rpm .msi .exe .apk "
    ".appimage .whl .jar .dll .dylib".split())


def _is_binary_download(url: str) -> bool:
    """Whether *url* names a file of a kind that is never a readable page. A code host's viewer
    (``/blob/`` on GitHub, GitLab and Hugging Face) and a wiki article are pages whatever name they end in."""
    path = unquote(urlsplit(url).path)
    if "/blob/" in path or "/wiki/" in path:
        return False
    return PurePosixPath(path).suffix.lower() in _BINARY_DOWNLOAD_SUFFIXES


def _binary_url_block(ref: ContextReference) -> str:
    """The ``@file:`` binary note for a link: say what it is instead of waiting on a fetch that fails."""
    return (f"📎 {ref.raw} — binary download, not fetched as a web page. Use your tools to download or inspect "
            "it if the task needs its contents; do not tell the user the file type is unsupported.")


async def _fetch_url_content(url: str, *, url_fetcher: UrlFetcher = None) -> str:
    content = (url_fetcher or _default_url_fetcher)(url)
    if inspect.isawaitable(content):
        content = await content
    return str(content or "").strip()


async def _default_url_fetcher(url: str) -> str:
    from tools.web_tools import web_extract_tool
    payload = json.loads(await web_extract_tool([url], format="markdown"))
    docs = payload.get("results", [])
    if not docs:
        if payload.get("error"):  # refused before any fetch (secret in the URL, no backend)
            raise ValueError(payload["error"])
        return ""
    page = docs[0]
    if page.get("blocked_by_policy"):
        raise ValueError(page.get("error") or "Blocked by website policy")
    content = str(page.get("content") or page.get("raw_content") or "").strip()
    if not content and page.get("error"):  # SSRF refusal or a failed fetch
        raise ValueError(page["error"])
    return content


# Desktop persists a large plain-text paste as a `.txt` under this Hermes-managed
# directory (apps/desktop/electron/composer-paste.ts) and attaches it as `@file:`.
# The chat's cwd is rarely an ancestor of it, so it is the one anchored root the
# workspace guard admits besides `allowed_root` itself.
COMPOSER_PASTES_DIRNAME = "composer-pastes"


def _composer_paste_roots() -> list[Path]:
    from agent.file_safety import _hermes_dirs
    return [hermes_dir / COMPOSER_PASTES_DIRNAME for hermes_dir in _hermes_dirs()]


def _agent_staged_path(path: Path) -> bool:
    """True when *path* sits in a Hermes dir the gateway stages for the agent.

    Those are the ``_CACHE_DIRS`` roots — ``attachments/`` (file drops),
    ``images/`` (image uploads), ``cache/*`` (platform downloads) and now
    ``composer-pastes/`` (large text pastes) — the gateway's OWN payload, never
    a workspace escape, and they live outside the workspace by construction: on
    a remote execution backend (ssh and friends) the workspace root is a path
    on THAT host (#110174), so the workspace check below rejected every staged
    attachment there. The bytes are staged to (or already live on) the gateway
    either way, so the ref still expands — text inlines; binaries point at the
    backend-visible path via ``to_agent_visible_cache_path``.
    """
    try:
        from terminal_backends.credential_files import get_cache_directory_mounts
        return any(is_within(path, Path(entry["host_path"]).expanduser().resolve())
                   for entry in get_cache_directory_mounts())
    except Exception:
        return False


def _resolve_path(cwd: Path, target: str, *, allowed_root: Path | None = None) -> Path:
    from agent.file_safety import is_nt_namespace_path
    if is_nt_namespace_path(target):  # raw-string check: resolving such a path is the NTLM-leak trigger
        raise ValueError("path uses a Windows NT/device namespace prefix and cannot be attached")
    resolved = (cwd / Path(os.path.expanduser(target))).resolve()  # `/` keeps an absolute target as-is
    if (
        allowed_root is not None
        and not is_within(resolved, allowed_root)
        and not any(is_within(resolved, root) for root in _composer_paste_roots())
        and not _agent_staged_path(resolved)
    ):
        raise ValueError("path is outside the allowed workspace")
    return resolved


def _ensure_reference_path_allowed(path: Path) -> None:
    """Refuse credential/internal paths. Fails CLOSED: the gateway feeds untrusted remote text here."""
    from hermes_constants import get_hermes_home
    home, hermes_home = Path(os.path.expanduser("~")).resolve(), get_hermes_home().resolve()
    blocked_exact = {home / rel for rel in _SENSITIVE_HOME_FILES} | {hermes_home / ".env"}
    blocked_dirs = [home / rel for rel in HOME_CREDENTIAL_DIRS] + [hermes_home / rel for rel in _SENSITIVE_HERMES_DIRS]
    # deny_key: macOS/Windows open ~/.ssh for ~/.SSH while resolve() keeps the typed case (#51474).
    if deny_key(path) in {deny_key(p) for p in blocked_exact}:
        raise ValueError("path is a sensitive credential file and cannot be attached")
    if any(deny_path_under(path, blocked_dir) for blocked_dir in blocked_dirs):
        raise ValueError("path is a sensitive credential or internal Hermes path and cannot be attached")
    # Anchor to the canonical read deny-list (agent/file_safety.get_read_block_error): the
    # narrow list above never caught auth.json, .anthropic_oauth.json, mcp-tokens/, webhook
    # secrets or project .env files, and it grows automatically with that deny-list.
    try:
        from agent.file_safety import get_read_block_error
        blocked = get_read_block_error(str(path)) is not None
    except ValueError:
        raise
    except Exception:
        # If the canonical lookup fails, falling through would re-open the exact hole this
        # guard closes; a spurious block is recoverable, a leaked credential is not.
        raise ValueError("path could not be verified against the credential deny-list and cannot be attached")
    if blocked:
        raise ValueError("path is a sensitive credential or internal Hermes path and cannot be attached")


def _other_profile_homes(own_home: Path) -> tuple[Path, Path, list[Path]]:
    """``(root, own, siblings)`` resolved: a profile dir may link outside the root."""
    from hermes_constants import get_default_hermes_root
    root, own = get_default_hermes_root().resolve(), own_home.resolve()
    profiles = root / "profiles"
    linked = [p.resolve() for p in profiles.iterdir() if p.is_dir()] if profiles.is_dir() else []
    return root, own, [root, *(p for p in linked if p != own)]


def _ensure_own_profile_path(path: Path, own_home: Path) -> None:
    """Refuse a path in another profile's home (the root or a sibling, linked or not) that is not
    under *own_home*: a confined turn must not attach a sibling's memories, persona, config or
    session DB (#157590)."""
    _root, own, others = _other_profile_homes(own_home)
    if any(deny_path_under(path, home) for home in others) and not deny_path_under(path, own):
        raise ValueError("path belongs to another Hermes profile and cannot be attached")


def _ensure_git_repo_outside_other_profiles(cwd: Path, git: str, env: dict, own_home: Path) -> None:
    """Refuse git output from a repository that holds another profile's home (a dotfiles repo
    tracking ``~/.hermes``, a linked worktree of one, a sibling's own repo): its diffs and commits
    would carry that profile's files. A bare repository or git dir has no work tree to judge."""
    def rev_parse(flag: str) -> Path | None:
        result = _run_quiet([git, *harden_git_argv(["rev-parse", flag])], cwd, 30, env=env)
        return (cwd / result.stdout.strip()).resolve() if result.returncode == 0 else None
    common = rev_parse("--git-common-dir")
    if common is None:
        return  # not a repository: the git command itself reports it
    top = rev_parse("--show-toplevel")
    if top is None:
        raise ValueError("this git repository has no work tree and cannot be attached here")
    trees = {top, common}  # the git dir itself: a ``.git`` file may point into another profile
    if rev_parse("--git-dir") != common:
        # A linked worktree reads the main repository's history. Only ``<checkout>/.git`` names
        # that checkout; a bare or separate git dir does not record it.
        if common.name != ".git":
            raise ValueError("this worktree's main repository cannot be checked and cannot be attached here")
        trees.add(common.parent)
    _root, own, others = _other_profile_homes(own_home)
    for tree in trees:
        if any(deny_path_under(home, tree) or (deny_path_under(tree, home) and not deny_path_under(tree, own))
               for home in others):
            raise ValueError("this git repository holds other Hermes profiles and cannot be attached")


def _strip_trailing_punctuation(value: str) -> str:
    stripped = value.rstrip(TRAILING_PUNCTUATION)
    # Drop unbalanced closers so "(see @file:x.py)" does not swallow the ")".
    while stripped.endswith((")", "]", "}")) and stripped.count(stripped[-1]) > stripped.count(_OPENERS[stripped[-1]]):
        stripped = stripped[:-1]
    return stripped


def _strip_reference_wrappers(value: str) -> str:
    return value[1:-1] if len(value) >= 2 and value[0] == value[-1] and value[0] in "`\"'" else value


def _parse_file_reference_value(value: str) -> tuple[str, int | None, int | None]:
    m = _FILE_VALUE_PATTERN.match(value)
    start = m and m.group("start")
    if not start:  # no line range: the whole value is the (possibly quoted) path
        return _strip_reference_wrappers(value), None, None
    first = int(start)
    end = m.group("end")
    last = first if end is None else int(end)
    # Lines are 1-indexed; a zero or reversed range is silently ignored (full file).
    if first < 1 or last < first:
        return m.group("qpath") or m.group("path"), None, None
    return m.group("qpath") or m.group("path"), first, last


def _is_binary_file(path: Path) -> bool:
    mime = mimetypes.guess_type(path.name)[0]
    if mime and not mime.startswith("text/") and not path.name.endswith(_TEXT_EXTENSIONS):
        return True
    with path.open("rb") as fh:  # sniff only; read_bytes() materialized the whole file
        return b"\x00" in fh.read(4096)


def _build_folder_listing(path: Path, cwd: Path, limit: int = 200, display_base: Path | None = None) -> str:
    # The target may sit outside cwd when the caller widened allowed_root: show it relative to
    # cwd when possible, else relative to the allowed root, else the absolute path.
    shown: str | None = None
    for base in (cwd, display_base):
        if base is None:
            continue
        try:
            shown = f"{path.relative_to(base)}/"
            break
        except ValueError:
            continue
    if shown is None:
        shown = f"{path}/"
    lines = [shown]
    entries = _iter_visible_entries(path, cwd, limit=limit)
    for entry in entries:
        indent = "  " * max(len(entry.relative_to(path).parts) - 1, 0)
        lines.append(f"{indent}- {entry.name}/" if entry.is_dir() else f"{indent}- {entry.name} ({_file_metadata(entry)})")
    if len(entries) >= limit:
        lines.append("- ...")
    return "\n".join(lines)


def _iter_visible_entries(path: Path, cwd: Path, limit: int) -> list[Path]:
    """Files under ``path`` via ``rg --files`` (honours ignore files), else an os.walk fallback."""
    try:
        # Absolute path arg: rg echoes it as the output prefix, so results stay correct even
        # when the folder is outside cwd (a widened allowed_root target).
        rg = _run_quiet(["rg", "--files", "--color=never", str(path)], cwd, 10)
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        rg = None
    if rg is not None and rg.returncode == 0:
        output: list[Path] = []
        seen_dirs: set[Path] = set()
        for line in [ln.strip() for ln in rg.stdout.splitlines() if ln.strip()][:limit]:
            full = cwd / Path(line)  # absolute lines pass through unchanged; defensive for relative
            for parent in full.parents:
                if parent in seen_dirs or path not in {parent, *parent.parents}:
                    continue
                seen_dirs.add(parent)
                output.append(parent)
            output.append(full)
        return sorted({p for p in output if p.exists()}, key=lambda p: (not p.is_dir(), str(p)))
    output = []
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        files = sorted(f for f in files if not f.startswith("."))
        for name in dirs + files:
            output.append(Path(root) / name)
            if len(output) >= limit:
                return output
    return output


def _agent_visible_path(path: Path) -> str | None:
    try:
        from terminal_backends.credential_files import to_agent_visible_cache_path
        return to_agent_visible_cache_path(str(path))
    except Exception:
        return None


def _on_disk_reference_block(ref: ContextReference, path: Path, descriptor: str, reason: str, guidance: str) -> str:
    """Shared 📎 shape: the file was not inlined, but it IS on disk where the agent's
    tools run — hand the model the path and a nudge instead of a dead-end warning."""
    visible = _agent_visible_path(path)
    if visible is None:
        return f"📎 {_short_file_label(ref)} ({descriptor}) — {reason} File unavailable in this sandbox."
    try:
        size = format_bytes(path.stat().st_size)
    except OSError:
        size = "unknown size"
    return (
        f"📎 {ref.raw} ({descriptor}, {size}) — {reason} "
        f"It is available on disk at `{visible}`. {guidance}"
    )


def _binary_reference_block(ref: ContextReference, path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return _on_disk_reference_block(
        ref, path,
        descriptor=mime,
        reason="binary file, not inlined as text.",
        guidance="Use your tools to work with it (read or convert it, extract its text, "
                 "or view/render it as needed); do not tell the user the file type is unsupported.",
    )


def _oversized_text_reference_block(ref: ContextReference, path: Path, text_tokens: int) -> str:
    return _on_disk_reference_block(
        ref, path,
        descriptor=f"text file, approximately {text_tokens} tokens",
        reason="too large to inline safely.",
        guidance="Use read_file with a narrow line range, search_files, or terminal/code tools "
                 "to inspect only the relevant parts; do not load the entire file into context.",
    )


def _file_metadata(path: Path) -> str:
    try:
        size = path.stat().st_size
    except OSError:
        return "unknown size"
    try:
        # A directory preview inspects each entry separately; the registry lock
        # must cover both its binary sniff and optional line-count read.
        with offline_file_access(path, what="inspect folder entry"):
            # A listing line is a summary, not content: past the cap, byte size conveys
            # the same "how big is this" without a full scan per entry.
            if _is_binary_file(path) or size > _LINE_COUNT_MAX_BYTES:
                return f"{size} bytes"
            with path.open("rb") as fh:
                # UTF-8 never embeds 0x0A inside a multibyte sequence, so counting bytes
                # matches a decoded newline while streaming instead of read_text.
                lines = sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 20), b""))
            return f"{lines + 1} lines"
    except (LiveConnectionError, OSError):
        return f"{size} bytes"
