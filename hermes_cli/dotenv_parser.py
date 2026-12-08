"""Pure, side-effect-free ``.env`` tokenizer and ``${VAR}`` resolver.

This module is the single owner of ``python-dotenv`` parsing in Hermes:

* **Zero ``os.environ`` reads or writes.** Every variable-expansion API takes an explicit
  *lookup_env* mapping so launch-profile secrets can never leak into a routed profile.
* **Raw vs. resolved separation.** Raw parsing returns ``list[tuple[str, str | None]]``
  (never a ``dict``); resolved expansion returns ``dict[str, str]`` so callers cannot
  accidentally compare a runtime value against an unexpanded ``${VAR}`` template.
* **Byte-keyed raw-token cache.** :func:`parse_dotenv_file` reads the file's exact bytes on
  each call (coarse-mtime / NFS safe) and skips decoding + ``DotEnv.parse()`` on a byte match.
  Interpolated dicts are never cached so ``${VAR}`` always resolves against the caller's live
  *lookup_env*.
"""

from __future__ import annotations

import codecs
import io
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

# Raw parsed assignments cached by (path, decode_utf16, strip_nul) -> (exact_bytes, assignments).
# Keying on exact bytes avoids stale reads on coarse-mtime filesystems (CI run 39146191939)
# while skipping UTF-8 decode + DotEnv.parse() on repeated reads (profile list, secret_scope, etc.).
_RAW_CACHE: OrderedDict[tuple[str, bool, bool], tuple[bytes, tuple[tuple[str, str | None], ...]]] = OrderedDict()
_RAW_CACHE_LOCK = threading.RLock()
_RAW_CACHE_MAX = 64
_RAW_CACHE_GENERATION = 0


def dotenv_cache_generation() -> int:
    """How many times a ``.env`` writer invalidated the raw-parse cache."""
    return _RAW_CACHE_GENERATION


def invalidate_dotenv_cache(env_path: Path | None = None) -> None:
    """Drop one path (all decode variants) from the raw-parse cache, or clear it."""
    global _RAW_CACHE_GENERATION
    with _RAW_CACHE_LOCK:
        _RAW_CACHE_GENERATION += 1
        if env_path is None:
            _RAW_CACHE.clear()
        else:
            target = str(env_path)
            for cache_key in [k for k in _RAW_CACHE if k[0] == target]:
                _RAW_CACHE.pop(cache_key, None)


def decode_dotenv_bytes(raw: bytes, *, decode_utf16: bool = False, strip_nul: bool = False) -> str:
    """Decode raw ``.env`` bytes: strip UTF-8 BOM (and optional UTF-16 BOM), fall back to latin-1."""
    if decode_utf16 and (raw.startswith(codecs.BOM_UTF16_LE) or raw.startswith(codecs.BOM_UTF16_BE)):
        try:
            with io.TextIOWrapper(io.BytesIO(raw), encoding="utf-16", newline=None) as f:
                text = f.read()
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    else:
        try:
            # utf-8-sig strips a leading BOM (PowerShell 5.1 / Notepad); plain utf-8 would keep
            # U+FEFF on the first key name and silently drop it under its canonical name.
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.removeprefix(codecs.BOM_UTF8).decode("latin-1")
    if strip_nul:
        text = text.replace("\x00", "")
    return text


def parse_dotenv_text(text: str) -> list[tuple[str, str | None]]:
    """``(name, raw value)`` assignments of one dotenv document, uninterpolated, in file order."""
    # Imported lazily: gateway tests stub ``sys.modules["dotenv"]`` with a bare module exposing
    # only ``load_dotenv``, and ``gateway.run`` imports env_loader at import time.
    from dotenv.main import DotEnv

    return list(DotEnv(dotenv_path=None, stream=io.StringIO(text), interpolate=False).parse())


def parse_dotenv_file(
    path: Path, *, decode_utf16: bool = False, strip_nul: bool = False,
) -> list[tuple[str, str | None]]:
    """``(name, raw value)`` assignments of one dotenv file, uninterpolated, in file order.

    Raises ``OSError`` when *path* is missing or unreadable (dropping any cached entry for it).
    """
    cache_key = (str(path), decode_utf16, strip_nul)
    try:
        with open(path, "rb") as handle:
            raw = handle.read()
    except OSError:
        with _RAW_CACHE_LOCK:
            _RAW_CACHE.pop(cache_key, None)
        raise

    with _RAW_CACHE_LOCK:
        cached = _RAW_CACHE.get(cache_key)
        if cached is not None and cached[0] == raw:
            _RAW_CACHE.move_to_end(cache_key)
            return list(cached[1])

    parsed = tuple(parse_dotenv_text(decode_dotenv_bytes(raw, decode_utf16=decode_utf16, strip_nul=strip_nul)))
    with _RAW_CACHE_LOCK:
        _RAW_CACHE[cache_key] = (raw, parsed)
        _RAW_CACHE.move_to_end(cache_key)
        while len(_RAW_CACHE) > _RAW_CACHE_MAX:
            _RAW_CACHE.popitem(last=False)
    return list(parsed)


def resolve_dotenv_assignments(
    assignments: list[tuple[str, str | None]],
    lookup_env: Mapping[str, str],
    *,
    override: bool = True,
    live_env: dict[str, str] | None = None,
    live_names: Callable[[str], bool] | None = None,
) -> dict[str, str | None]:
    """Expand ``${VAR}`` / ``${VAR:-default}`` against *lookup_env* and earlier lines in the file.

    Under *override*, earlier lines in the file beat *lookup_env*; otherwise *lookup_env* wins.
    Bare key lines (``FOO`` with no ``=``, parsed as ``value=None``) are preserved as ``None`` in
    the returned mapping without masking *lookup_env* during expansion (python-dotenv#728).

    With *live_env* (and *override*), each line is also expanded against *live_env*, a name
    *live_names* marks takes that value (which later lines see), and *live_env* is updated with
    the file's live values.
    """
    from dotenv.variables import parse_variables

    def expand(value: str, lookup: Mapping[str, str | None]) -> str:
        return "".join(atom.resolve(lookup) for atom in parse_variables(value))

    resolved: dict[str, str | None] = {}
    resolved_values: dict[str, str] = {}
    live: dict[str, str | None] = {}
    live_values: dict[str, str] = {}
    for name, value in assignments:
        if value is None:  # bare key (no '='): keep None in output, never mask lookup_env
            live[name] = resolved[name] = None
            continue
        if live_env is not None:
            live_val = expand(value, {**live_env, **live_values})
            live[name] = live_values[name] = live_val
        if live_env is not None and live_names is not None and live_names(name):
            val = live[name]
            resolved[name] = val
            if val is not None:
                resolved_values[name] = val
        else:
            overlay = {**lookup_env, **resolved_values} if override else {**resolved_values, **lookup_env}
            val = expand(value, overlay)
            resolved[name] = resolved_values[name] = val
    if live_env is not None:
        live_env.update(live_values)
    return resolved


def load_dotenv_dict(
    path: Path, *, lookup_env: Mapping[str, str], override: bool = True,
) -> dict[str, str]:
    """Read *path* and resolve ``${VAR}`` / ``${VAR:-default}`` against *lookup_env*.

    Returns ``{}`` when *path* is missing or unreadable. Keys without values (bare ``FOO``) are
    omitted from the returned ``dict[str, str]``.
    """
    try:
        assignments = parse_dotenv_file(path)
    except OSError:
        return {}
    resolved = resolve_dotenv_assignments(assignments, lookup_env, override=override)
    return {k: v for k, v in resolved.items() if v is not None}


def outside_env_reads(assignments: list[tuple[str, str | None]]) -> dict[str, set[str]]:
    """For each name *assignments* sets, the external env vars its final value reads under override."""
    from dotenv.variables import Variable, parse_variables

    outside: dict[str, set[str]] = {}
    for name, value in assignments:
        if value is None:  # bare key (no '='): skipped by resolve_dotenv_assignments, never shadows env
            continue
        reads: set[str] = set()
        for atom in parse_variables(value):
            if isinstance(atom, Variable):
                reads |= outside.get(atom.name, {atom.name})
        outside[name] = reads
    return outside


def parse_dotenv_bindings_text(text: str) -> list[Any]:
    """Parse *text* into raw ``python-dotenv`` ``Binding`` records (preserving spans/comments)."""
    from dotenv.parser import parse_stream

    return list(parse_stream(io.StringIO(text)))


def dotenv_bindings(raw: bytes) -> list[Any]:
    """*raw*'s assignments, comments and errors in file order (latin-1 decoded, UTF-8 BOM stripped)."""
    return parse_dotenv_bindings_text(raw.decode("latin-1").removeprefix("\u00ef\u00bb\u00bf"))


def dotenv_multiline(raw: bytes) -> bool:
    """Whether *raw* holds a quoted value spanning multiple lines."""
    return any(b.key is not None and not b.error and "\n" in b.original.string.strip() for b in dotenv_bindings(raw))


def dotenv_assigned(raw: bytes) -> list[str]:
    """Names python-dotenv reads as assignments in *raw*."""
    return [b.key for b in dotenv_bindings(raw) if b.key is not None and not b.error]


def dotenv_has_quoted_name(raw: bytes, key: str) -> bool:
    """Whether *raw* assigns *key* under a single-quoted name (``'KEY'=value``)."""
    return any(
        b.key == key and not b.error and b.original.string.strip().removeprefix("export").lstrip()[:1] == "'"
        for b in dotenv_bindings(raw)
    )
