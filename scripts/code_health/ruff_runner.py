"""Run the pinned ruff and split its output into per-function CC and pattern hits.

The pin lives in pyproject's ``dev`` dependency group (the version CI installs); a different
local ruff is never used silently, because rule behaviour and CC counts drift between releases.

``python -m scripts.code_health.ruff_runner ARGS...`` runs that pinned ruff with ARGS from the
current directory (the ``just fix`` and pre-commit recipes).
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from scripts.code_health.config import RUFF_CODES

_CC_MESSAGE = re.compile(r"is too complex \((\d+) >")
_CHUNK = 400


@dataclass
class RuffFile:
    cc_by_line: dict[int, int] = field(default_factory=dict)
    hits: list[tuple[str, int]] = field(default_factory=list)
    # Ruff could not parse the file (code-less diagnostics): its CC and hits are missing.
    errors: list[str] = field(default_factory=list)


def pinned_version(repo: Path) -> str:
    data = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8-sig"))
    for spec in data.get("dependency-groups", {}).get("dev", []):
        if isinstance(spec, str) and spec.startswith("ruff=="):
            return spec.split("==", 1)[1].strip()
    raise RuntimeError("pyproject.toml [dependency-groups].dev has no ruff==<version> pin")


def _version_of(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(
            [*cmd, "--version"], capture_output=True, text=True, timeout=60,
            stdin=subprocess.DEVNULL, check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    parts = out.split()
    return parts[1] if len(parts) >= 2 and parts[0] == "ruff" else None


def resolve_ruff(repo: Path) -> list[str]:
    """Command prefix for the pinned ruff: a matching install, else ``uvx ruff@<pin>``."""
    pin = pinned_version(repo)
    candidates = [Path(sys.prefix) / "bin" / "ruff", Path(sys.prefix) / "Scripts" / "ruff.exe"]
    on_path = shutil.which("ruff")
    if on_path:
        candidates.insert(0, Path(on_path))
    for cand in candidates:
        if cand.exists() and _version_of([str(cand)]) == pin:
            return [str(cand)]
    uvx = shutil.which("uvx")
    if uvx and _version_of([uvx, f"ruff@{pin}"]) == pin:
        return [uvx, f"ruff@{pin}"]
    found = _version_of(["ruff"]) if on_path else None
    raise RuntimeError(
        f"code health needs ruff {pin} (pyproject dev group); found {found or 'none'}. "
        f"Install it (`uv tool install ruff=={pin}`) or put uv on PATH so `uvx ruff@{pin}` works."
    )


def _run_ruff_chunk(
    ruff: list[str],
    root: Path,
    resolved_root: Path,
    select: str,
    chunk: list[str],
) -> list[tuple[str, str | None, int, str]]:
    proc = subprocess.run(
        [*ruff, "check", "--isolated", "--ignore-noqa", "--no-cache", "--preview",
         "--target-version", "py311", "--select", select,
         "--config", "lint.mccabe.max-complexity=0",
         "--output-format", "json", "--exit-zero", *chunk],
        cwd=root, capture_output=True, text=True, encoding="utf-8", timeout=600,
        stdin=subprocess.DEVNULL, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ruff failed: {proc.stderr.strip()[:2000]}")
    rel_cache: dict[str, str] = {}
    parsed: list[tuple[str, str | None, int, str]] = []
    for diag in json.loads(proc.stdout or "[]"):
        filename = diag["filename"]
        rel = rel_cache.get(filename)
        if rel is None:
            rel = rel_cache[filename] = Path(filename).resolve().relative_to(resolved_root).as_posix()
        parsed.append((rel, diag.get("code"), diag["location"]["row"], diag.get("message", "")))
    return parsed


def run_ruff(ruff: list[str], root: Path, paths: list[str]) -> dict[str, RuffFile]:
    """Ruff over ``paths`` (relative to ``root``), keyed by the same relative path.

    ``--isolated`` on purpose: the one place ruff does not read ``ruff.toml``. The ratchet must not
    be waivable from the branch it judges, and a config edit (``ignore``, ``per-file-ignores``, a
    wider ``dummy-variable-rgx``) would switch its rules off the same way ``# noqa`` would."""
    results: dict[str, RuffFile] = {p: RuffFile() for p in paths}
    if not paths:
        return results
    select = ",".join(("C901", *RUFF_CODES))
    resolved_root = root.resolve()
    chunks = [paths[start : start + _CHUNK] for start in range(0, len(paths), _CHUNK)]
    if len(chunks) == 1:
        batches = [_run_ruff_chunk(ruff, root, resolved_root, select, chunks[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(len(chunks), 4)) as pool:
            batches = list(pool.map(
                lambda c: _run_ruff_chunk(ruff, root, resolved_root, select, c), chunks
            ))
    for batch in batches:
        for rel, code, row, message in batch:
            _record(results, rel, code, row, message)
    return results


def _record(results: dict[str, RuffFile], rel: str, code: str | None, row: int, message: str) -> None:
    entry = results.setdefault(rel, RuffFile())
    if code == "C901":
        match = _CC_MESSAGE.search(message)
        if match:
            entry.cc_by_line[row] = int(match.group(1))
    elif code:
        entry.hits.append((code, row))
    else:
        entry.errors.append(f"line {row}: {message or 'syntax error'}")


def main(argv: list[str]) -> int:
    repo = Path(__file__).resolve().parents[2]
    return subprocess.run([*resolve_ruff(repo), *argv], timeout=600, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
