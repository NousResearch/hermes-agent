"""Guard helpers for system paths that automation must never touch.

Self-contained module: standard library only.
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)

DEFAULT_PROTECTED_PATH_PATTERNS: list[str] = [
    r"^[a-zA-Z]:[\\/](windows|efi|recovery|\$winreagent|program files|program files \(x86\)|system volume information|winsxs|perflogs)([\\/]|$)",
    r"^[a-zA-Z]:[\\/](hiberfil|pagefile|swapfile)\.sys$",
    r"^/(boot|etc|usr|bin|sbin|lib|lib64|opt|root|sys|proc|dev|var/log|var/lib/docker|swap)(/|$)",
    # macOS system trees. ``/var`` is a symlink to ``/private/var`` there, and only
    # the OS-owned subtrees count: a bare ``/var`` (or /var/data, /var/www) would
    # also cover ordinary application data, which is NOT a system path.
    r"^/(system|library|applications|cores|private/var)(/|$)",
    r"^/var/(db|root|vm|spool|run)(/|$)",
]

_DRIVE_RE = re.compile(r"^[a-zA-Z]:[\\/]")

DESTRUCTIVE_VERB_RE = re.compile(
    r"(?<![\w-])(rm|rmdir|del|erase|rd|format|mkfs\.\w+|mkfs|shred|dd|move|ren|rename|copy|xcopy|robocopy)(?![\w-])",
    re.IGNORECASE,
)

CODE_DESTRUCTIVE_RE = re.compile(
    r"(rmtree|os\.remove|os\.unlink|\.unlink\(|truncate|os\.mkdir|os\.makedirs|os\.rename|os\.replace|"
    r"write_text|write_bytes|open\s*\([^)]*['\"](w|a|x|r\+|w\+|a\+)['\"])",
    re.IGNORECASE,
)

_REDIRECT_RE = re.compile(r">\s*([^\s>]+)")

_CODE_STRING_RE = re.compile(r"""(['"])(.*?)\1""", re.DOTALL)
_CODE_BARE_RE = re.compile(
    r"(?<![\w])([A-Za-z]:[\\/][^\s'\"()]+|/[^\s'\"()]+|\\[^\s'\"()]+)"
)


def normalize_path(p: str) -> str:
    """Expand environment/user references and canonicalize the path."""
    text = os.path.expandvars(os.path.expanduser(str(p)))
    text = os.path.normpath(text)
    if os.name == "nt":
        text = os.path.normcase(text)
    return text


def compile_patterns(raw: list[str]) -> list[re.Pattern]:
    """Compile the given regexes; unusable ones are skipped with a warning."""
    compiled: list[re.Pattern] = []
    for item in raw or []:
        if not isinstance(item, str) or not item.strip():
            continue
        try:
            compiled.append(re.compile(item, re.IGNORECASE))
        except re.error as exc:
            logger.warning("protected_paths: skipping invalid pattern %r (%s)", item, exc)
    return compiled


def _match_candidates(path: str) -> list[str]:
    normalized = normalize_path(path)
    candidates = [normalized]
    alt = normalized.replace("\\", "/")
    if alt != normalized:
        candidates.append(alt)
    return candidates


def is_protected_path(path: str, patterns: list[str] | None = None) -> bool:
    """True when the path lands inside a protected system location."""
    if not isinstance(path, str) or not path.strip():
        return False
    raw = patterns if patterns is not None else DEFAULT_PROTECTED_PATH_PATTERNS
    compiled = compile_patterns(raw)
    if not compiled:
        return False
    candidates = _match_candidates(path)
    for pattern in compiled:
        for candidate in candidates:
            if pattern.search(candidate):
                return True
    return False


def extract_path_tokens(command: str) -> list[str]:
    """Pull path-looking words out of a command line."""
    if not isinstance(command, str) or not command.strip():
        return []
    found: list[str] = []
    for chunk in command.split():
        piece = chunk.strip("'\"")
        if not piece:
            continue
        if "/" in piece or "\\" in piece:
            found.append(piece)
            continue
        if _DRIVE_RE.match(piece) or piece.startswith("~"):
            found.append(piece)
    return found


def find_protected_in_command(command: str, patterns: list[str] | None = None) -> list[str]:
    """Protected paths referenced by a destructive command or a write redirect."""
    if not isinstance(command, str) or not command.strip():
        return []
    destructive = bool(DESTRUCTIVE_VERB_RE.search(command))
    redirect = _REDIRECT_RE.search(command)
    redirect_hit = bool(redirect) and is_protected_path(redirect.group(1), patterns)
    if not destructive and not redirect_hit:
        return []
    hits: list[str] = []
    for piece in extract_path_tokens(command):
        if is_protected_path(piece, patterns):
            hits.append(piece)
    return hits


def _code_path_literals(code: str) -> list[str]:
    literals: list[str] = []
    for match in _CODE_STRING_RE.finditer(code):
        literals.append(match.group(2))
    for match in _CODE_BARE_RE.finditer(code):
        literals.append(match.group(1))
    return literals


def find_protected_in_code(code: str, patterns: list[str] | None = None) -> list[str]:
    """Protected path literals inside code that also performs a write or delete."""
    if not isinstance(code, str) or not code.strip():
        return []
    if not CODE_DESTRUCTIVE_RE.search(code):
        return []
    hits: list[str] = []
    for literal in _code_path_literals(code):
        if not literal or not literal.strip():
            continue
        if is_protected_path(literal, patterns) and literal not in hits:
            hits.append(literal)
    return hits


def _resolve_patterns(raw: list[str], source: str) -> list[str]:
    """Keep usable regexes, skip broken ones, and never lose the safety net."""
    usable: list[str] = []
    broken = 0
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            continue
        try:
            re.compile(item)
        except re.error as exc:
            broken += 1
            logger.warning("protected_paths: skipping invalid pattern %r (%s)", item, exc)
            continue
        usable.append(item)
    if not usable:
        logger.warning(
            "protected_paths: no usable pattern from %s; using defaults", source
        )
        return list(DEFAULT_PROTECTED_PATH_PATTERNS)
    if broken:
        for fallback in DEFAULT_PROTECTED_PATH_PATTERNS:
            if fallback not in usable:
                usable.append(fallback)
    return usable


def load_protected_config(config: dict | None) -> tuple[bool, list[str]]:
    """Resolve the enabled flag and the effective pattern list."""
    enabled = True
    patterns: list[str] = list(DEFAULT_PROTECTED_PATH_PATTERNS)

    if isinstance(config, dict):
        configured = config.get("protected_paths")
        if configured is not None:
            if isinstance(configured, (list, tuple)):
                patterns = _resolve_patterns(list(configured), "config")
            else:
                logger.warning(
                    "protected_paths: config 'protected_paths' must be a list; using defaults"
                )
        flag = config.get("protected_paths_enabled")
        if isinstance(flag, bool):
            enabled = flag
        elif flag is not None:
            logger.warning(
                "protected_paths: config 'protected_paths_enabled' must be boolean; using default"
            )

    env_patterns = os.environ.get("HERMES_PROTECTED_PATHS")
    if env_patterns is not None:
        value = env_patterns.strip()
        lowered = value.lower()
        if lowered == "off":
            enabled = False
        elif lowered == "on" or not value:
            patterns = list(DEFAULT_PROTECTED_PATH_PATTERNS)
        else:
            listed = [item.strip() for item in value.split(",") if item.strip()]
            patterns = _resolve_patterns(listed, "HERMES_PROTECTED_PATHS")

    env_enabled = os.environ.get("HERMES_PROTECTED_PATHS_ENABLED")
    if env_enabled is not None:
        lowered = env_enabled.strip().lower()
        if lowered in ("0", "false", "no", "off"):
            enabled = False
        elif lowered in ("1", "true", "yes", "on"):
            enabled = True
        else:
            logger.warning(
                "protected_paths: HERMES_PROTECTED_PATHS_ENABLED=%r not understood; using default",
                env_enabled,
            )

    return enabled, patterns


def block_message(hits: list[str]) -> str:
    """Reason shown to the operator when a protected path is touched."""
    hit = hits[0] if hits else ""
    return (
        f"BLOCKED: touches protected system path '{hit}' (protected_paths rule). "
        "Disable only explicitly: protected_paths_enabled: false in config.yaml, "
        "or env HERMES_PROTECTED_PATHS=off."
    )
