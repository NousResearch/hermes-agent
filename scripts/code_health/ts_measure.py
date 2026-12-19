"""TypeScript measurement: runs ``ts_units.mjs`` under node with the lockfile's typescript."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.code_health.gitio import git

_SCRIPT = Path(__file__).with_name("ts_units.mjs")
_SHARD_MIN_FILES = 48
_SHARD_TARGET_FILES = 24
_MAX_TS_WORKERS = 8


def pinned_typescript(repo: Path) -> str:
    # The root manifest pins typescript exactly; pnpm-lock.yaml records the same version.
    manifest = json.loads((repo / "package.json").read_text(encoding="utf-8-sig"))
    return manifest["devDependencies"]["typescript"]


def _version_at(pkg_dir: Path) -> str | None:
    try:
        return json.loads((pkg_dir / "package.json").read_text(encoding="utf-8-sig"))["version"]
    except (OSError, ValueError, KeyError):
        return None


def _cache_root() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "hermes-code-health"


def _install(repo: Path, prefix: Path, pin: str) -> None:
    npm = shutil.which("npm")
    if not npm:
        raise RuntimeError("code health needs node + npm to measure TypeScript files")
    prefix.mkdir(parents=True, exist_ok=True)
    # With --prefix, npm reads <prefix>/.npmrc as the project config and never the repo's, so a
    # repo .npmrc (registry, auth) is copied in to apply here too. The pin itself already cleared
    # pnpm's release-age gate when the lockfile took it.
    npmrc = repo / ".npmrc"
    if npmrc.is_file():
        shutil.copyfile(npmrc, prefix / ".npmrc")
    else:
        (prefix / ".npmrc").unlink(missing_ok=True)
    what = f"npm install typescript@{pin} into {prefix}"
    try:
        subprocess.run(
            [npm, "install", "--no-save", "--no-package-lock", "--no-audit", "--no-fund",
             "--prefix", str(prefix), f"typescript@{pin}"],
            check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=300, stdin=subprocess.DEVNULL,
        )
    # cli.main reports a RuntimeError as a tool failure (exit 2), never as a finding.
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{what} failed: {(exc.stderr or '').strip()[-2000:]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"{what} timed out after {exc.timeout:.0f}s") from exc


def resolve_typescript(repo: Path) -> Path:
    """Directory of the pinned ``typescript`` package, installing it into a cache if absent."""
    pin = pinned_typescript(repo)
    common = Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir").strip())
    for root in (repo, common.parent):
        cand = root / "node_modules" / "typescript"
        if _version_at(cand) == pin:
            return cand
    prefix = _cache_root() / f"typescript-{pin}"
    cand = prefix / "node_modules" / "typescript"
    if _version_at(cand) != pin:
        _install(repo, prefix, pin)
    return cand


def _available_cpus() -> int:
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    return os.cpu_count() or 1


def _run_ts_batch(node: str, ts_dir: Path, root: Path, paths: list[str]) -> dict[str, dict]:
    proc = subprocess.run(
        [node, str(_SCRIPT), str(ts_dir), str(root)],
        input=json.dumps(paths), capture_output=True, text=True, encoding="utf-8",
        timeout=600, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ts_units.mjs failed: {proc.stderr.strip()[:2000]}")
    return json.loads(proc.stdout)


def _size_balanced_shards(root: Path, paths: list[str], workers: int) -> list[list[str]]:
    """Assign largest files first to the lightest bucket so one huge file never stalls a shard."""
    sized: list[tuple[int, str]] = []
    for path in paths:
        try:
            size = (root / path).stat().st_size
        except OSError:
            size = 0
        sized.append((size, path))
    sized.sort(key=lambda item: (-item[0], item[1]))
    buckets: list[list[str]] = [[] for _ in range(workers)]
    loads = [0] * workers
    for size, path in sized:
        idx = min(range(workers), key=loads.__getitem__)
        buckets[idx].append(path)
        loads[idx] += size
    return [bucket for bucket in buckets if bucket]


def measure_ts(
    repo: Path,
    root: Path,
    paths: list[str],
    *,
    ts_dir: Path | None = None,
) -> dict[str, dict]:
    if not paths:
        return {}
    node = shutil.which("node")
    if not node:
        raise RuntimeError("code health needs node to measure TypeScript files")
    resolved_ts = ts_dir or resolve_typescript(repo)
    cpus = _available_cpus()
    if len(paths) < _SHARD_MIN_FILES or cpus <= 1:
        return _run_ts_batch(node, resolved_ts, root, paths)
    workers = min(cpus, _MAX_TS_WORKERS, max(2, len(paths) // _SHARD_TARGET_FILES))
    shards = _size_balanced_shards(root, paths, workers)
    if len(shards) <= 1:
        return _run_ts_batch(node, resolved_ts, root, paths)
    out: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        for batch in pool.map(lambda shard: _run_ts_batch(node, resolved_ts, root, shard), shards):
            out.update(batch)
    return out
