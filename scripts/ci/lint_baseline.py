#!/usr/bin/env python3
"""Generate, key, and diff cached ``main`` ruff + ty lint baselines.

On ``push`` to ``main``, ``generate`` computes full-repo ``ruff.json`` and ``ty.json``
once so pull requests can restore the exact baseline for ``HEAD^1`` from cache instead
of checking out a full ``git worktree`` and re-running both linters on the base commit.
On a cache miss, ``diff`` checks out the base commit in a temporary worktree and runs
``ruff`` + ``ty`` over only the PR-touched Python files on both sides, so base files still
resolve imports and configs from the base tree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.code_health.ruff_runner import pinned_version

KEY_SCHEMA_VERSION = "v1"
_SAFE_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9A-Za-z_-]+)*$")
_SAFE_OUTPUT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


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


# Every file name ruff or ty reads settings from, at any depth: ruff merges a hierarchy of
# pyproject.toml / ruff.toml / .ruff.toml per directory, ty reads ty.toml or pyproject.toml, and
# both take requires-python from pyproject.toml even when it has no [tool.*] table.
_LINT_CONFIG_NAMES = frozenset({"pyproject.toml", "ruff.toml", ".ruff.toml", "ty.toml"})


def _is_lint_config(rel: str) -> bool:
    return rel.rsplit("/", 1)[-1] in _LINT_CONFIG_NAMES


def _hash_configs(entries: list[tuple[str, bytes]]) -> str:
    h = hashlib.sha256()
    for rel, data in sorted(entries):
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(hashlib.sha256(data).digest())
    return h.hexdigest()[:12]


def _git_bytes(repo: Path, *args: str) -> bytes:
    # Bytes, not text: universal-newline decoding would turn a CR in a path into LF.
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=120,
        check=True,
    ).stdout


def _config_paths(listing: bytes) -> list[str]:
    rels = (os.fsdecode(raw) for raw in listing.split(b"\0") if raw)
    return sorted({rel for rel in rels if _is_lint_config(rel)})


def _config_hash(repo: Path) -> str:
    """Hash every lint config in the working tree (tracked or untracked, not ignored)."""
    rels = _config_paths(_git_bytes(repo, "ls-files", "-z", "--cached", "--others", "--exclude-standard"))
    return _hash_configs([(rel, (repo / rel).read_bytes()) for rel in rels if (repo / rel).is_file()])


def _config_hash_at(repo: Path, rev: str) -> str:
    """Hash every lint config committed at ``rev``; equals ``_config_hash`` of a clean checkout."""
    rels = _config_paths(_git_bytes(repo, "ls-tree", "-r", "-z", "--name-only", rev))
    return _hash_configs([(rel, _git_bytes(repo, "cat-file", "blob", f"{rev}:{rel}")) for rel in rels])


def _validate_version(tool: str, version: str) -> str:
    if not _SAFE_VERSION_RE.fullmatch(version):
        raise ValueError(f"invalid {tool} version pin: {version!r}")
    return version


def pinned_ty_version(repo: Path) -> str:
    data = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8-sig"))
    for spec in data.get("dependency-groups", {}).get("dev", []):
        if isinstance(spec, str) and spec.startswith("ty=="):
            return _validate_version("ty", spec.split("==", 1)[1].strip())
    raise RuntimeError("pyproject.toml [dependency-groups].dev has no ty==<version> pin")


def compute_key(repo: Path, base_sha: str, ty_version: str | None = None) -> dict[str, str]:
    sha = _resolve_sha(repo, base_sha)
    ruff_ver = _validate_version("ruff", pinned_version(repo))
    ty_ver = _validate_version("ty", ty_version) if ty_version else pinned_ty_version(repo)
    cfg_hash = _config_hash(repo)
    key = f"lint-baseline-{KEY_SCHEMA_VERSION}-ruff{ruff_ver}-ty{ty_ver}-{cfg_hash}-{sha}"
    return {
        "sha": sha,
        "ruff_version": ruff_ver,
        "ty_version": ty_ver,
        "config_hash": cfg_hash,
        "key": key,
    }


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def _normalize_ruff_json(raw: str, scan_root: Path) -> str:
    """Rewrite ruff's absolute ``filename`` paths to POSIX paths relative to ``scan_root``."""
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ruff emitted invalid JSON: {exc}") from exc
    if not isinstance(entries, list):
        raise RuntimeError("ruff JSON output was not a list")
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
    if proc.returncode != 0:
        raise RuntimeError(f"ruff failed (exit {proc.returncode}): {proc.stderr.strip()[:400]}")
    if not proc.stdout.strip():
        raise RuntimeError(f"ruff emitted empty stdout: {proc.stderr.strip()[:400]}")
    return _normalize_ruff_json(proc.stdout, cwd)


def _run_ty(cwd: Path, files: list[str] | None, ty_bin: str) -> str:
    cmd = [ty_bin, "check", "--output-format", "gitlab", "--exit-zero"]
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
    if proc.returncode != 0:
        raise RuntimeError(f"ty failed (exit {proc.returncode}): {proc.stderr.strip()[:400]}")
    raw = proc.stdout.strip()
    if not raw:
        raise RuntimeError(f"ty emitted empty stdout: {proc.stderr.strip()[:400]}")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ty emitted invalid JSON: {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError("ty JSON output was not a list")
    return json.dumps(data)


def _run_pair_parallel(cwd: Path, files: list[str] | None, ruff_bin: str, ty_bin: str) -> tuple[str, str]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_ruff = pool.submit(_run_ruff, cwd, files, ruff_bin)
        f_ty = pool.submit(_run_ty, cwd, files, ty_bin)
        return f_ruff.result(), f_ty.result()


def _diff_python_changes(
    repo: Path, base_sha: str, head_rev: str = "HEAD"
) -> tuple[list[str], list[str], dict[str, str]]:
    """Return ``(base_py, head_py, renames)`` for Python files changed between ``base_sha`` and ``head_rev``."""
    out = _git(repo, "diff", "--name-status", "-M", "-z", "--no-color", base_sha, head_rev).stdout
    fields = out.split("\0")
    base_py: set[str] = set()
    head_py: set[str] = set()
    renames: dict[str, str] = {}
    i = 0
    while i < len(fields) and fields[i]:
        code = fields[i][0]
        if code in "RC":
            old, new = fields[i + 1], fields[i + 2]
            if code == "R" and old.endswith(".py"):
                base_py.add(old)
                if new.endswith(".py"):
                    renames[old] = new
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
    return sorted(base_py), existing_head, renames


@contextmanager
def _base_worktree(repo: Path, base_sha: str) -> Generator[Path]:
    """Check out ``base_sha`` in a detached temporary worktree, removed on exit.

    The base side must see only base files: ty resolves imports from the checkout it runs in
    and ruff merges the configs above each file, so a sparse copy beside the HEAD tree would
    type-check base code against HEAD modules.
    """
    with tempfile.TemporaryDirectory(prefix="hermes-lint-base-") as tmp:
        wt = Path(tmp) / "base"
        _git(repo, "worktree", "add", "--detach", str(wt), base_sha)
        try:
            yield wt
        finally:
            _git(repo, "worktree", "remove", "--force", str(wt), check=False)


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
        ruff_data = json.loads(ruff_path.read_text(encoding="utf-8-sig"))
        ty_data = json.loads(ty_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(meta, dict)
        and isinstance(ruff_data, list)
        and isinstance(ty_data, list)
        and meta.get("sha") == expected_sha
        and meta.get("config_hash") == expected_cfg_hash
    )


def cmd_ty_pin(args: argparse.Namespace) -> int:
    print(f"ty=={pinned_ty_version(args.repo.resolve())}")
    return 0


def cmd_key(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    info = compute_key(repo, args.base_sha, args.ty_version or None)
    output_fields = ("sha", "key", "ruff_version", "ty_version", "config_hash")
    for k in output_fields:
        if not _SAFE_OUTPUT_RE.fullmatch(info[k]):
            raise ValueError(f"unsafe GITHUB_OUTPUT value for {k}: {info[k]!r}")
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.writelines(f"{k}={info[k]}\n" for k in output_fields)
    print(f"sha={info['sha']}")
    print(f"key={info['key']}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    sha = _resolve_sha(repo, "HEAD")
    info = compute_key(repo, sha, args.ty_version or None)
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


def _collect_diff_reports(
    repo: Path,
    base_sha: str,
    head_sha: str,
    baseline_dir: Path | None,
    ruff_bin: str,
    ty_bin: str,
) -> tuple[str, str, str, str, dict[str, str], str]:
    """Return ``(head_ruff, head_ty, base_ruff, base_ty, renames, note)`` via cache hit, config diff, or sparse fallback."""
    if base_sha == head_sha:
        return "[]", "[]", "[]", "[]", {}, f"Base SHA equals HEAD ({head_sha[:12]}); skipped scan."
    base_py, head_py, renames = _diff_python_changes(repo, base_sha, "HEAD")
    cfg_hash = _config_hash(repo)
    if _baseline_matches(baseline_dir, base_sha, cfg_hash):
        assert baseline_dir is not None
        head_ruff, head_ty = _run_pair_parallel(repo, None, ruff_bin, ty_bin)
        base_ruff = (baseline_dir / "ruff.json").read_text(encoding="utf-8-sig")
        base_ty = (baseline_dir / "ty.json").read_text(encoding="utf-8-sig")
        return head_ruff, head_ty, base_ruff, base_ty, renames, f"Comparison mode: cached main baseline ({base_sha[:12]})."
    # Config changes affect untouched files too, so fall back to a full comparison.
    if _config_hash_at(repo, base_sha) != cfg_hash:
        with _base_worktree(repo, base_sha) as wt:
            head_ruff, head_ty = _run_pair_parallel(repo, None, ruff_bin, ty_bin)
            base_ruff, base_ty = _run_pair_parallel(wt, None, ruff_bin, ty_bin)
        return head_ruff, head_ty, base_ruff, base_ty, renames, f"Comparison mode: full diff (lint config changed vs {base_sha[:12]})."
    if not base_py and not head_py:
        return "[]", "[]", "[]", "[]", renames, f"Comparison mode: sparse fallback (0 Python files changed vs {base_sha[:12]})."
    with _base_worktree(repo, base_sha) as wt, ThreadPoolExecutor(max_workers=4) as pool:
        present_base = [rel for rel in base_py if (wt / rel).is_file()]
        f_hr = pool.submit(_run_ruff, repo, head_py, ruff_bin)
        f_ht = pool.submit(_run_ty, repo, head_py, ty_bin)
        f_br = pool.submit(_run_ruff, wt, present_base, ruff_bin)
        f_bt = pool.submit(_run_ty, wt, present_base, ty_bin)
        head_ruff, head_ty, base_ruff, base_ty = f_hr.result(), f_ht.result(), f_br.result(), f_bt.result()
    note = (
        f"Comparison mode: sparse touched-files fallback "
        f"(baseline cache miss for {base_sha[:12]}; scoped to {len(head_py)} head / {len(base_py)} base "
        f"changed Python files — totals are not repository-wide and cross-file diagnostics in untouched files are omitted)."
    )
    return head_ruff, head_ty, base_ruff, base_ty, renames, note


def cmd_diff(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    base_sha = _resolve_sha(repo, args.base_sha)
    head_sha = _resolve_sha(repo, "HEAD")
    out_dir = args.out_dir.resolve()
    head_dir = out_dir / "head"
    base_dir = out_dir / "base"
    head_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.md"

    try:
        head_ruff, head_ty, base_ruff, base_ty, renames, note = _collect_diff_reports(
            repo, base_sha, head_sha, args.baseline_dir, args.ruff_bin, args.ty_bin
        )
    except RuntimeError as exc:
        _atomic_write_text(
            summary_path,
            f"# 🔎 Lint report: `{args.head_ref}` vs `{args.base_ref}`\n\n"
            f"_Lint report unavailable: {exc}_\n",
        )
        print(f"lint_baseline diff failed: {exc}", file=sys.stderr)
        return 2

    _atomic_write_text(head_dir / "ruff.json", head_ruff)
    _atomic_write_text(head_dir / "ty.json", head_ty)
    _atomic_write_text(base_dir / "ruff.json", base_ruff)
    _atomic_write_text(base_dir / "ty.json", base_ty)
    renames_path = out_dir / "renames.json"
    _atomic_write_text(renames_path, json.dumps(renames))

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
        "--rename-map", str(renames_path),
        "--output", str(summary_path),
    ]
    if args.fail_on_new_ty:
        diff_cmd.append("--fail-on-new-ty")
    for rule in args.ty_ignore_rule:
        diff_cmd.extend(["--ty-ignore-rule", rule])
    for prefix in args.ty_exclude_prefix:
        diff_cmd.extend(["--ty-exclude-prefix", prefix])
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

    p_pin = sub.add_parser("ty-pin", help="print the pinned ty==<version> spec from pyproject.toml")
    p_pin.set_defaults(func=cmd_ty_pin)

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
    p_diff.add_argument("--fail-on-new-ty", action="store_true")
    p_diff.add_argument("--ty-ignore-rule", action="append", default=[])
    p_diff.add_argument("--ty-exclude-prefix", action="append", default=[])
    p_diff.set_defaults(func=cmd_diff)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
