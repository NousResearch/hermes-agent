"""_common.py — self-contained helper module for journal-append-only.

Helpers provided:
- atomic no-clobber file writing (write_new_text / write_new_bytes)
- portable no-clobber copy and prefix comparison (copy_new_file / files_equal / prefix_equal)
- pre-open denylist checking (denylist_matches / load_denylist)
- streaming SHA-256 hashing (sha256_file / sha256_bytes)
- portable UTC ISO-8601 timestamps (now_utc / fmt_utc), no time zone database needed
- unified JSON receipt emission including skill and stage (emit_json / make_receipt)

Python 3.11+ standard library only. Bytecode writing must be disabled
(PYTHONDONTWRITEBYTECODE=1 and python3 -B).
"""

from __future__ import annotations

import datetime as _dt
import fnmatch
import hashlib
import json
import os
import shutil
import sys

SCHEMA_VERSION = "1.0"
_READ_CHUNK = 1 << 20
_COPY_CHUNK = 1 << 20


class SkillError(Exception):
    """Base error carrying the documented exit code."""

    exit_code = 1

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InternalError(SkillError):
    exit_code = 1


class UsageError(SkillError):
    exit_code = 2


class NoClobberError(SkillError):
    exit_code = 4


class DenylistedError(SkillError):
    exit_code = 6


class DenylistError(UsageError):
    """Raised when references/denylist.json is missing, unreadable, or malformed."""

    exit_code = 2


def now_utc() -> _dt.datetime:
    return _dt.datetime.now(_dt.UTC)


def fmt_utc(dt: _dt.datetime | None = None) -> str:
    """ISO-8601 UTC timestamp with a trailing Z, for example 2026-12-22T16:20:00Z."""
    dt = dt or now_utc()
    if dt.tzinfo is None:
        raise InternalError("naive datetime passed to fmt_utc")
    return dt.astimezone(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str, chunk: int = _READ_CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_new_bytes(path: str, data: bytes) -> None:
    """Write data to a brand-new path using .tmp + fsync + atomic link/rename."""
    if os.path.exists(path):
        raise NoClobberError(f"refusing to overwrite existing file: {path}")
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        raise UsageError(f"parent directory does not exist: {parent}")
    tmp = f"{path}.tmp.{os.getpid()}"
    if os.path.exists(tmp):
        raise NoClobberError(f"temporary path already exists: {tmp}")
    try:
        with open(tmp, "xb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp, path)
            os.unlink(tmp)
        except OSError:
            if os.path.exists(path):
                raise NoClobberError(f"refusing to overwrite existing file: {path}")
            with open(path, "xb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.unlink(tmp)
    except Exception:
        if os.path.exists(tmp):
            try:
                os.unlink(tmp)
            except OSError:
                pass
        raise


def write_new_text(path: str, text: str) -> None:
    write_new_bytes(path, text.encode("utf-8"))


def copy_new_file(src: str, dst: str) -> None:
    """Copy src to a brand-new dst using O_CREAT | O_EXCL."""
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(dst, flags, 0o644)
    except FileExistsError:
        raise NoClobberError(f"refusing to overwrite existing file: {dst}") from None
    with open(src, "rb") as fin, os.fdopen(fd, "wb") as fout:
        while True:
            block = fin.read(_COPY_CHUNK)
            if not block:
                break
            fout.write(block)
        fout.flush()
        os.fsync(fout.fileno())
    shutil.copystat(src, dst)


def files_equal(a: str, b: str) -> bool:
    """True when a and b have the same size and identical bytes (chunked)."""
    if os.path.getsize(a) != os.path.getsize(b):
        return False
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            xa, xb = fa.read(_COPY_CHUNK), fb.read(_COPY_CHUNK)
            if xa != xb:
                return False
            if not xa:
                return True


def prefix_equal(reference: str, candidate: str, n: int) -> bool:
    """True when the first n bytes of candidate equal the first n bytes of reference."""
    if n < 0:
        raise UsageError("prefix length must not be negative")
    if os.path.getsize(candidate) < n or os.path.getsize(reference) < n:
        return False
    remaining = n
    with open(reference, "rb") as fr, open(candidate, "rb") as fc:
        while remaining > 0:
            want = min(_COPY_CHUNK, remaining)
            xr, xc = fr.read(want), fc.read(want)
            if len(xr) < want or xr != xc:
                return False
            remaining -= want
    return True


def denylist_matches(path: str, patterns: list[str]) -> str | None:
    """Return the matching denylist pattern for path, or None.

    Matches the path as given, the path with backslashes written as forward
    slashes, the normalized path, the basename, the normalized path with a
    leading './', and each path component. Patterns are shell-style globs
    (fnmatch) such as '*.env' or '/etc/nut/*', and a trailing '/' on a pattern
    is ignored. Checked BEFORE any bytes are read.
    """
    slashed = path.replace("\\", "/")
    norm = os.path.normpath(path)
    norm_slashed = os.path.normpath(slashed)
    candidates = {
        path, slashed, norm, norm_slashed,
        os.path.basename(norm), os.path.basename(norm_slashed),
        "./" + norm, "./" + norm_slashed,
    }
    parts = [p for p in slashed.split("/") if p and p != "."]
    for pat in patterns:
        stripped = pat.rstrip("/")
        for cand in candidates:
            if fnmatch.fnmatch(cand, pat) or fnmatch.fnmatch(cand, stripped):
                return pat
        if any(fnmatch.fnmatch(part, pat) or fnmatch.fnmatch(part, stripped) for part in parts):
            return pat
    return None


def load_denylist(path: str) -> list[str]:
    """Load denylist patterns fail-closed."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        raise DenylistError(f"cannot read denylist {path}: {exc}") from exc
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise DenylistError(f"invalid JSON in denylist {path}: {exc}") from exc
    if not isinstance(doc, dict) or "patterns" not in doc:
        raise DenylistError(f"denylist {path} missing required 'patterns' key")
    patterns = doc["patterns"]
    if (
        not isinstance(patterns, list)
        or not patterns
        or not all(isinstance(p, str) and p.strip() for p in patterns)
    ):
        raise DenylistError(f"denylist {path} 'patterns' must be a non-empty list of strings")
    return list(patterns)


def make_receipt(skill: str, stage: str, **fields) -> dict:
    rec = {
        "schema_version": SCHEMA_VERSION,
        "skill": skill,
        "stage": stage,
        "started_utc": now_utc().isoformat(timespec="seconds"),
        "finished_utc": now_utc().isoformat(timespec="seconds"),
        "finished_utc_iso": fmt_utc(),
    }
    rec.update(fields)
    return rec


def emit_json(obj: dict, stream=None) -> None:
    stream = stream or sys.stdout
    stream.write(json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    stream.flush()
