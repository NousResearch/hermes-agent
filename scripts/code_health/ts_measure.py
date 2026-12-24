"""TypeScript measurement: runs ``ts_units.mjs`` under node with the lockfile's typescript."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.code_health.gitio import git
from scripts.code_health.guard_runner import available_cpus

_SCRIPT = Path(__file__).with_name("ts_units.mjs")
_SHARD_MIN_BYTES = 1_500_000
_SHARD_TARGET_BYTES = 2_000_000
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


def _run_ts_batch(node: str, ts_dir: Path, root: Path, paths: list[str]) -> dict[str, dict]:
    env = None
    if "NODE_COMPILE_CACHE" not in os.environ:
        try:
            cache_dir = _cache_root() / "node-compile-cache"
        except RuntimeError:
            cache_dir = None
        if cache_dir is not None:
            env = {**os.environ, "NODE_COMPILE_CACHE": str(cache_dir)}
    proc = subprocess.run(
        [node, str(_SCRIPT), str(ts_dir), str(root)],
        input=json.dumps(paths), capture_output=True, text=True, encoding="utf-8",
        timeout=600, check=False, env=env,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ts_units.mjs failed: {proc.stderr.strip()[:2000]}")
    return json.loads(proc.stdout)


def _size_balanced_shards(sized: list[tuple[int, str]], workers: int) -> list[list[str]]:
    """Assign largest files first to the lightest bucket so one huge file never stalls a shard."""
    ordered = sorted(sized, key=lambda item: (-item[0], item[1]))
    buckets: list[list[str]] = [[] for _ in range(workers)]
    loads = [0] * workers
    for size, path in ordered:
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
    ts_sides: int = 1,
) -> dict[str, dict]:
    if not paths:
        return {}
    node = shutil.which("node")
    if not node:
        raise RuntimeError("code health needs node to measure TypeScript files")
    resolved_ts = ts_dir or resolve_typescript(repo)
    cpus = available_cpus()
    # Budget Node workers across all concurrent TS sides so small runners (e.g. 4 vCPU) run 1
    # process per side instead of spawning 8 Node+TypeScript startups at once.
    sides = max(1, ts_sides)
    total_budget = max(sides, min(_MAX_TS_WORKERS, cpus // 2))
    per_side_cap = max(1, total_budget // sides)
    if len(paths) < 2 or per_side_cap <= 1:
        return _run_ts_batch(node, resolved_ts, root, paths)
    sized: list[tuple[int, str]] = []
    total_bytes = 0
    for path in paths:
        try:
            size = (root / path).stat().st_size
        except OSError:
            size = 0
        sized.append((size, path))
        total_bytes += size
    if total_bytes < _SHARD_MIN_BYTES:
        return _run_ts_batch(node, resolved_ts, root, paths)
    workers = min(per_side_cap, len(paths), max(2, (total_bytes + _SHARD_TARGET_BYTES - 1) // _SHARD_TARGET_BYTES))
    shards = _size_balanced_shards(sized, workers)
    if len(shards) <= 1:
        return _run_ts_batch(node, resolved_ts, root, paths)
    out: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=len(shards)) as pool:
        for batch in pool.map(lambda shard: _run_ts_batch(node, resolved_ts, root, shard), shards):
            out.update(batch)
    return out
