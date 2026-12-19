"""The ratchet's base side, measured once per base commit and reused by every later run.

A base commit never changes, so what the engine measures there (each file's ``FileMeasure``, the
tree's ``HERMES_*`` names) depends only on the commit, the engine and the context the head adds.
The cache lives in the clone's git directory (``hermes-check-cache/<base sha>/``), shared by every
worktree and removed with the clone; ``HERMES_CHECK_CACHE_DIR`` moves it (to a
``hermes-check-cache/`` directory inside it). The newest few base commits are kept. Anything unreadable is a miss: the cache can make a run faster, never different.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from scripts.code_health import gitio
from scripts.code_health.model import FileMeasure, Hit, Unit

_SCHEMA = 1
_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_KEEP_BASES = 8
_ENGINE_DIR = Path(__file__).resolve().parent
# Inputs besides the engine's own code that change what it measures in a file.
_POLICY_FILES = ("scripts/ci/profile_scope_patterns.json", "ruff.toml", "package.json", "pyproject.toml")


def cache_dir(repo: Path, base_sha: str) -> Path | None:
    """``<root>/<base sha>``, or None when there is no git directory to keep it in."""
    root_env = os.environ.get("HERMES_CHECK_CACHE_DIR")
    if root_env:
        root = Path(root_env) / "hermes-check-cache"
    else:
        common = gitio.git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir", check=False).strip()
        if not common:
            return None
        root = Path(common) / "hermes-check-cache"
    return root / base_sha


def _digest(parts: Iterable[str | bytes]) -> str:
    h = hashlib.sha256()
    for part in parts:
        data = part.encode("utf-8") if isinstance(part, str) else part
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)
    return h.hexdigest()


def engine_digest(repo: Path, extra: Iterable[str] = ()) -> str:
    """Everything that decides a measurement besides the file: engine code, policy, tool pins."""
    # The interpreter too: Python's AST dump, which body hashes are taken from, differs by version.
    parts: list[str | bytes] = [str(_SCHEMA), sys.implementation.name, sys.version, *extra]
    for path in sorted((*_ENGINE_DIR.glob("*.py"), *_ENGINE_DIR.glob("*.mjs"),
                        *(repo / "hermes_agent/compat").glob("*.py"))):
        parts += [path.name, path.read_bytes()]
    for rel in _POLICY_FILES:
        path = repo / rel
        parts += [rel, path.read_bytes() if path.is_file() else b"<absent>"]
    return _digest(parts)


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _read_json(path: Path) -> object | None:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _prune(base_dir: Path) -> None:
    """Keep the newest ``_KEEP_BASES`` base commits (by last use)."""
    try:
        os.utime(base_dir)
        siblings = sorted((d for d in base_dir.parent.iterdir() if d.is_dir() and _SHA.fullmatch(d.name)),
                          key=lambda d: d.stat().st_mtime, reverse=True)
    except OSError:
        return
    for stale in siblings[_KEEP_BASES:]:
        shutil.rmtree(stale, ignore_errors=True)


def _to_json(fm: FileMeasure) -> dict:
    return {
        "path": fm.path, "metrics": fm.metrics, "lines": fm.lines, "error": fm.error,
        "comments": [[line, text] for line, text in fm.comments.items()],
        "units": [[u.qualname, u.line, u.metrics, u.body_hash, u.parent, u.end_line] for u in fm.units.values()],
        "hits": [[h.rule, h.scope, h.text, n, fm.hit_lines.get(h, [])] for h, n in fm.hits.items()],
    }


def _from_json(data: dict) -> FileMeasure:
    fm = FileMeasure(data["path"], metrics=dict(data["metrics"]), lines=list(data["lines"]), error=data["error"],
                     comments={int(line): text for line, text in data["comments"]})
    for qualname, line, metrics, body_hash, parent, end_line in data["units"]:
        fm.units[qualname] = Unit(qualname, line, dict(metrics), body_hash, parent, end_line)
    hits: Counter[Hit] = Counter()
    for rule, scope, text, count, lines in data["hits"]:
        hit = Hit(rule, scope, text)
        hits[hit] = count
        fm.hit_lines[hit] = list(lines)
    fm.hits = hits
    return fm


def known_env_names(repo: Path, base_sha: str) -> set[str]:
    """``gitio.known_env_names`` of the base commit, read from the cache when present."""
    base_dir = cache_dir(repo, base_sha)
    path = base_dir / "known_env.json" if base_dir else None
    cached = _read_json(path) if path else None
    if isinstance(cached, list):
        return set(cached)
    names = gitio.known_env_names(repo, base_sha)
    if path:
        try:
            _write_atomic(path, json.dumps(sorted(names)))
        except OSError:
            pass
    return names


def load_base(
    repo: Path, base_sha: str, paths: list[str], key: str
) -> tuple[Path | None, dict[str, FileMeasure], list[str]]:
    """Read cached base measurements under ``key``; returns ``(base_dir, found, missing)``."""
    base_dir = cache_dir(repo, base_sha)
    if base_dir is None:
        return None, {}, list(paths)
    found: dict[str, FileMeasure] = {}
    for rel in paths:
        data = _read_json(base_dir / "health" / f"{_digest([key, rel])}.json")
        if isinstance(data, dict) and data.get("path") == rel:
            try:
                found[rel] = _from_json(data)
            except (KeyError, TypeError, ValueError):
                pass
    missing = [rel for rel in paths if rel not in found]
    return base_dir, found, missing


def store_base(base_dir: Path | None, key: str, measured: dict[str, FileMeasure]) -> None:
    """Persist error-free base measurements under ``key`` and prune old base commits."""
    if base_dir is None:
        return
    for rel, fm in measured.items():
        if fm.error is None:  # a measurement gap is never remembered
            try:
                _write_atomic(base_dir / "health" / f"{_digest([key, rel])}.json", json.dumps(_to_json(fm)))
            except OSError:
                break
    _prune(base_dir)


def measure_base(repo: Path, base_sha: str, paths: list[str], key: str,
                 measure: Callable[[list[str]], dict[str, FileMeasure]]) -> dict[str, FileMeasure]:
    """``measure(paths)`` for the base side, measuring only the files not cached under ``key``."""
    base_dir, found, missing = load_base(repo, base_sha, paths, key)
    if base_dir is None:
        return measure(paths)
    if missing:
        measured = measure(missing)
        store_base(base_dir, key, measured)
        found.update(measured)
    else:
        _prune(base_dir)
    return {rel: found[rel] for rel in paths if rel in found}
