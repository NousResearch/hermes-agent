#!/usr/bin/env python3
"""Generate, key, and diff cached ``main`` ruff + ty lint baselines.

On ``push`` to ``main``, ``generate`` computes full-repo ``ruff.json`` and ``ty.json``
once so pull requests can restore the exact baseline for ``HEAD^1`` from cache instead
of checking out a full ``git worktree`` and re-running both linters on the base commit.
On a cache miss, ``diff`` falls back to materializing only the PR-touched Python files
from the base commit into a temporary directory and running ``ruff`` + ``ty`` over that
narrow file set on both sides.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.code_health.ruff_runner import pinned_version

KEY_SCHEMA_VERSION = "v1"


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=False,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc


def _resolve_sha(repo: Path, rev: str) -> str:
    return _git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}").stdout.strip()


def _config_hash(repo: Path) -> str:
    h = hashlib.sha256()
    for rel in ("ruff.toml",):
        path = repo / rel
        if path.is_file():
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
    pyproject = repo / "pyproject.toml"
    if pyproject.is_file():
        # Include [tool.ty] settings if present so ty config edits invalidate the baseline.
        text = pyproject.read_text(encoding="utf-8-sig", errors="replace")
        if "[tool.ty" in text:
            h.update(b"pyproject.toml\0")
            h.update(text.encode("utf-8"))
    return h.hexdigest()[:12]


def _detect_ty_version(ty_cmd: list[str]) -> str:
    proc = subprocess.run(
        [*ty_cmd, "--version"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=30,
        check=False,
    )
    parts = proc.stdout.strip().split()
    return parts[1] if len(parts) >= 2 else "unknown"


def compute_key(repo: Path, base_sha: str, ty_version: str) -> dict[str, str]:
    sha = _resolve_sha(repo, base_sha)
    ruff_ver = pinned_version(repo)
    cfg_hash = _config_hash(repo)
    prefix = f"lint-baseline-{KEY_SCHEMA_VERSION}-ruff{ruff_ver}-ty{ty_version}-{cfg_hash}-"
    return {
        "sha": sha,
        "ruff_version": ruff_ver,
        "ty_version": ty_version,
        "config_hash": cfg_hash,
        "prefix": prefix,
        "key": f"{prefix}{sha}",
    }


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def _normalize_ruff_json(raw: str, scan_root: Path) -> str:
    """Rewrite ruff's absolute ``filename`` paths to POSIX paths relative to ``scan_root``."""
    try:
        entries = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return "[]"
    if not isinstance(entries, list):
        return "[]"
    root_resolved = scan_root.resolve()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fname = entry.get("filename")
        if not isinstance(fname, str) or not fname:
            continue
        try:
            rel = Path(fname).resolve().relative_to(root_resolved).as_posix()
            entry["filename"] = rel
        except ValueError:
            pass
    return json.dumps(entries)


def _run_ruff(cwd: Path, files: list[str] | None, ruff_bin: str) -> str:
    cmd = [ruff_bin, "check", "--output-format", "json", "--exit-zero"]
    if files is not None:
        if not files:
            return "[]"
        cmd.extend(["--", *files])
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=300,
        check=False,
    )
    return _normalize_ruff_json(proc.stdout, cwd)


def _run_ty(cwd: Path, files: list[str] | None, ty_bin: str, *, extra_search_path: Path | None = None) -> str:
    cmd = [ty_bin, "check", "--output-format", "gitlab", "--exit-zero"]
    if extra_search_path is not None:
        cmd.extend(["--extra-search-path", str(extra_search_path)])
    if files is not None:
        if not files:
            return "[]"
        cmd.extend(["--", *files])
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdin=subprocess.DEVNULL,
        timeout=300,
        check=False,
    )
    raw = proc.stdout.strip()
    try:
        data = json.loads(raw or "[]")
        return json.dumps(data if isinstance(data, list) else [])
    except json.JSONDecodeError:
        return "[]"


def _run_pair_parallel(
    cwd: Path,
    files: list[str] | None,
    ruff_bin: str,
    ty_bin: str,
    *,
    extra_search_path: Path | None = None,
) -> tuple[str, str]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_ruff = pool.submit(_run_ruff, cwd, files, ruff_bin)
        f_ty = pool.submit(_run_ty, cwd, files, ty_bin, extra_search_path=extra_search_path)
        return f_ruff.result(), f_ty.result()


def _changed_python_files(repo: Path, base_sha: str, head_rev: str = "HEAD") -> tuple[list[str], list[str]]:
    """Return ``(base_py, head_py)`` for Python files changed between ``base_sha`` and ``head_rev``."""
    out = _git(repo, "diff", "--name-status", "-M", "-z", "--no-color", base_sha, head_rev).stdout
    fields = out.split("\0")
    base_py: set[str] = set()
    head_py: set[str] = set()
    i = 0
    while i < len(fields) and fields[i]:
        code = fields[i][0]
        if code in "RC":
            old, new = fields[i + 1], fields[i + 2]
            if code == "R" and old.endswith(".py"):
                base_py.add(old)
            if new.endswith(".py"):
                head_py.add(new)
            i += 3
            continue
        path = fields[i + 1]
        if path.endswith(".py"):
            if code == "D":
                base_py.add(path)
            elif code == "A":
                head_py.add(path)
            else:
                base_py.add(path)
                head_py.add(path)
        i += 2
    existing_head = sorted(p for p in head_py if (repo / p).is_file())
    return sorted(base_py), existing_head


def _materialize_sparse_base(repo: Path, base_sha: str, base_py: list[str], dest: Path) -> list[str]:
    """Write ``ruff.toml``, ``pyproject.toml``, and ``base_py`` from ``base_sha`` into ``dest``."""
    for cfg in ("ruff.toml", "pyproject.toml"):
        proc = _git(repo, "show", f"{base_sha}:{cfg}", check=False)
        if proc.returncode == 0:
            target = dest / cfg
            target.write_text(proc.stdout, encoding="utf-8", newline="")
    present: list[str] = []
    for rel in base_py:
        proc = _git(repo, "show", f"{base_sha}:{rel}", check=False)
        if proc.returncode != 0:
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(proc.stdout, encoding="utf-8", newline="")
        present.append(rel)
    return present


def _baseline_matches(baseline_dir: Path | None, expected_sha: str, expected_cfg_hash: str) -> bool:
    if baseline_dir is None:
        return False
    meta_path = baseline_dir / "meta.json"
    ruff_path = baseline_dir / "ruff.json"
    ty_path = baseline_dir / "ty.json"
    if not (meta_path.is_file() and ruff_path.is_file() and ty_path.is_file()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(meta, dict)
        and meta.get("sha") == expected_sha
        and meta.get("config_hash") == expected_cfg_hash
    )


def cmd_key(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    ty_ver = args.ty_version or _detect_ty_version([args.ty_bin])
    info = compute_key(repo, args.base_sha, ty_ver)
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.writelines(
                f"{k}={info[k]}\n" for k in ("sha", "key", "prefix", "ruff_version", "ty_version", "config_hash")
            )
    print(f"sha={info['sha']}")
    print(f"key={info['key']}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    sha = _resolve_sha(repo, "HEAD")
    ty_ver = args.ty_version or _detect_ty_version([args.ty_bin])
    info = compute_key(repo, sha, ty_ver)
    ruff_json, ty_json = _run_pair_parallel(repo, None, args.ruff_bin, args.ty_bin)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(out_dir / "ruff.json", ruff_json)
    _atomic_write_text(out_dir / "ty.json", ty_json)
    _atomic_write_text(out_dir / "meta.json", json.dumps(info, indent=2) + "\n")
    print(
        f"lint baseline generated for {sha[:12]}: "
        f"ruff={len(ruff_json)} bytes, ty={len(ty_json)} bytes"
    )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    base_sha = _resolve_sha(repo, args.base_sha)
    head_sha = _resolve_sha(repo, "HEAD")
    out_dir = args.out_dir.resolve()
    head_dir = out_dir / "head"
    base_dir = out_dir / "base"
    head_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = _config_hash(repo)

    if base_sha == head_sha:
        _atomic_write_text(head_dir / "ruff.json", "[]")
        _atomic_write_text(head_dir / "ty.json", "[]")
        _atomic_write_text(base_dir / "ruff.json", "[]")
        _atomic_write_text(base_dir / "ty.json", "[]")
        note = f"Base SHA equals HEAD ({head_sha[:12]}); skipped scan."
    elif _baseline_matches(args.baseline_dir, base_sha, cfg_hash):
        head_ruff, head_ty = _run_pair_parallel(repo, None, args.ruff_bin, args.ty_bin)
        _atomic_write_text(head_dir / "ruff.json", head_ruff)
        _atomic_write_text(head_dir / "ty.json", head_ty)
        shutil.copy2(args.baseline_dir / "ruff.json", base_dir / "ruff.json")
        shutil.copy2(args.baseline_dir / "ty.json", base_dir / "ty.json")
        note = f"Comparison mode: cached main baseline ({base_sha[:12]})."
    else:
        base_py, head_py = _changed_python_files(repo, base_sha, "HEAD")
        if not base_py and not head_py:
            _atomic_write_text(head_dir / "ruff.json", "[]")
            _atomic_write_text(head_dir / "ty.json", "[]")
            _atomic_write_text(base_dir / "ruff.json", "[]")
            _atomic_write_text(base_dir / "ty.json", "[]")
            note = f"Comparison mode: sparse fallback (0 Python files changed vs {base_sha[:12]})."
        else:
            with tempfile.TemporaryDirectory(prefix="hermes-lint-base-sparse-") as tmp:
                sparse_root = Path(tmp)
                present_base = _materialize_sparse_base(repo, base_sha, base_py, sparse_root)
                with ThreadPoolExecutor(max_workers=4) as pool:
                    f_hr = pool.submit(_run_ruff, repo, head_py, args.ruff_bin)
                    f_ht = pool.submit(_run_ty, repo, head_py, args.ty_bin)
                    f_br = pool.submit(_run_ruff, sparse_root, present_base, args.ruff_bin)
                    f_bt = pool.submit(
                        _run_ty, sparse_root, present_base, args.ty_bin, extra_search_path=repo
                    )
                    _atomic_write_text(head_dir / "ruff.json", f_hr.result())
                    _atomic_write_text(head_dir / "ty.json", f_ht.result())
                    _atomic_write_text(base_dir / "ruff.json", f_br.result())
                    _atomic_write_text(base_dir / "ty.json", f_bt.result())
            note = (
                f"Comparison mode: sparse touched-files fallback "
                f"(baseline cache miss for {base_sha[:12]}; {len(head_py)} head / {len(base_py)} base files)."
            )

    summary_path = out_dir / "summary.md"
    diff_cmd = [
        sys.executable,
        str(repo / "scripts" / "lint_diff.py"),
        "--base-ruff", str(base_dir / "ruff.json"),
        "--head-ruff", str(head_dir / "ruff.json"),
        "--base-ty", str(base_dir / "ty.json"),
        "--head-ty", str(head_dir / "ty.json"),
        "--base-ref", args.base_ref,
        "--head-ref", args.head_ref,
        "--note", note,
        "--output", str(summary_path),
    ]
    if args.fail_on_new:
        diff_cmd.append("--fail-on-new")
    proc = subprocess.run(diff_cmd, cwd=repo, check=False, timeout=120)
    print(note)
    print(f"HEAD ruff: {(head_dir / 'ruff.json').stat().st_size} bytes")
    print(f"HEAD ty:   {(head_dir / 'ty.json').stat().st_size} bytes")
    print(f"base ruff: {(base_dir / 'ruff.json').stat().st_size} bytes")
    print(f"base ty:   {(base_dir / 'ty.json').stat().st_size} bytes")
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--ruff-bin", default="ruff")
    parser.add_argument("--ty-bin", default="ty")
    sub = parser.add_subparsers(dest="command", required=True)

    p_key = sub.add_parser("key", help="compute the cache key for a base commit")
    p_key.add_argument("--base-sha", required=True)
    p_key.add_argument("--ty-version", default="")
    p_key.set_defaults(func=cmd_key)

    p_gen = sub.add_parser("generate", help="generate full-repo ruff + ty baseline JSON")
    p_gen.add_argument("--out-dir", type=Path, required=True)
    p_gen.add_argument("--ty-version", default="")
    p_gen.set_defaults(func=cmd_generate)

    p_diff = sub.add_parser("diff", help="diff HEAD against cached baseline or sparse base fallback")
    p_diff.add_argument("--base-sha", required=True)
    p_diff.add_argument("--base-ref", default="HEAD^1")
    p_diff.add_argument("--head-ref", default="HEAD")
    p_diff.add_argument("--baseline-dir", type=Path, default=None)
    p_diff.add_argument("--out-dir", type=Path, required=True)
    p_diff.add_argument("--fail-on-new", action="store_true")
    p_diff.set_defaults(func=cmd_diff)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
