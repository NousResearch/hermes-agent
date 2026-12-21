#!/usr/bin/env python3
"""Generate, key, and diff cached ``main`` ruff + ty lint baselines.

On ``push`` to ``main``, ``generate`` computes full-repo ``ruff.json`` and ``ty.json``
once so pull requests can restore the exact baseline for ``HEAD^1`` from cache instead
of checking out a full ``git worktree`` and re-running both linters on the base commit.
On a cache miss, ``diff`` checks out the base commit in a temporary worktree. The blocking
gate checks unchanged callers too. Local ``ty-gate`` keeps a full isolated base report per base
commit in the shared Git directory, including advisory test diagnostics; with ``--changed`` it
scans only the changed files and the files that import them on the head side.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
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

from scripts.ci.lint_diff_context import (
    build_diff_context as _build_diff_context,
    referenced_lines as _referenced_lines,
    slice_line_tokens as _slice_line_tokens,
)
from scripts.code_health import gitio
from scripts.code_health.ruff_runner import pinned_version

KEY_SCHEMA_VERSION = "v2"
# Shared ty gate policy used by both .github/workflows/lint.yml and scripts/check so they cannot drift.
# Both CI and local runs pin an explicit isolated stdlib+first-party analysis environment by default
# (no third-party site-packages on either base or head), so `import-not-found` stays advisory and
# ambient `.venv` / `VIRTUAL_ENV` / `PYTHONPATH` state cannot cause base/head or local/CI drift.
# Pass `--ty-python <env>` to check both trees against a specific Python environment explicitly.
# `tests/` stays advisory so test doubles do not block PRs.
DEFAULT_TY_IGNORE_RULES: tuple[str, ...] = ("import-not-found",)
DEFAULT_TY_EXCLUDE_PREFIXES: tuple[str, ...] = ("tests",)
_TY_ENV_STRIP = frozenset({"VIRTUAL_ENV", "PYTHONPATH", "CONDA_PREFIX", "PYTHONHOME"})
_SAFE_VERSION_RE = re.compile(r"^[0-9]+(?:\.[0-9A-Za-z_-]+)*$")
_SAFE_OUTPUT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
# Local base reports kept (one per base commit), and the most head files a narrowed scan takes
# before the whole-tree scan is as cheap (and the argv stays under Windows' limit).
_BASE_SLOTS = 8
_CHANGED_SCAN_LIMIT = 500


def _git(
    repo: Path, *args: str, check: bool = True, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        env=env,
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


def _ty_version_of(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(
            [*cmd, "--version"],
            capture_output=True,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    parts = out.split()
    return parts[1] if len(parts) >= 2 and parts[0] == "ty" else None


def resolve_ty(pin: str) -> list[str]:
    """Command prefix for the pinned ty: a matching install, else ``uvx ty@<pin>``."""
    candidates = [Path(sys.prefix) / "bin" / "ty", Path(sys.prefix) / "Scripts" / "ty.exe"]
    on_path = shutil.which("ty")
    if on_path:
        candidates.insert(0, Path(on_path))
    for cand in candidates:
        if cand.exists() and _ty_version_of([str(cand)]) == pin:
            return [str(cand)]
    uvx = shutil.which("uvx")
    if uvx and _ty_version_of([uvx, f"ty@{pin}"]) == pin:
        return [uvx, f"ty@{pin}"]
    found = _ty_version_of(["ty"]) if on_path else None
    raise RuntimeError(
        f"ty gate needs ty {pin} (pyproject dev group); found {found or 'none'}. "
        f"Install it (`uv tool install ty=={pin}`) or put uv on PATH so `uvx ty@{pin}` works."
    )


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
    try:
        tmp.write_text(content, encoding="utf-8", newline="\n")
        tmp.replace(path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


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
    cmd = [ruff_bin, "check", "--config", str(cwd / "ruff.toml"), "--output-format", "json", "--exit-zero"]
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


@contextmanager
def _ty_analysis_python(ty_python: Path | None) -> Generator[Path]:
    """Yield a pinned ``--python`` environment shared identically by base and head ty scans.

    When ``ty_python`` is None, creates an empty isolated venv (``include-system-site-packages = false``)
    so ty sees only stdlib + first-party modules across CI, local checkouts with a ``.venv``, and
    temporary base worktrees.
    """
    if ty_python is not None:
        resolved = ty_python.resolve()
        if not resolved.exists():
            raise RuntimeError(f"--ty-python path does not exist: {resolved}")
        yield resolved
        return
    with tempfile.TemporaryDirectory(prefix="hermes-ty-env-") as tmp:
        env_dir = Path(tmp) / "empty-venv"
        for sp in ("lib/python3.13/site-packages", "lib/python3.14/site-packages", "Lib/site-packages"):
            (env_dir / sp).mkdir(parents=True, exist_ok=True)
        (env_dir / "pyvenv.cfg").write_text(
            f"home = {Path(sys.executable).resolve().parent}\ninclude-system-site-packages = false\n",
            encoding="utf-8",
            newline="\n",
        )
        yield env_dir


def _run_ty(
    cwd: Path,
    files: list[str] | None,
    ty_bin: str | list[str],
    *,
    ty_python: Path | None = None,
) -> str:
    prefix = [ty_bin] if isinstance(ty_bin, str) else list(ty_bin)
    cmd = [*prefix, "check", "--output-format", "gitlab", "--exit-zero"]
    if ty_python is not None:
        cmd.extend(["--python", str(ty_python)])
    if files is not None:
        if not files:
            return "[]"
        cmd.extend(["--", *files])
    ty_env = {k: v for k, v in os.environ.items() if k not in _TY_ENV_STRIP}
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=ty_env,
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


def _run_pair_parallel(
    cwd: Path,
    files: list[str] | None,
    ruff_bin: str,
    ty_bin: str | list[str],
    *,
    ty_python: Path | None = None,
) -> tuple[str, str]:
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_ruff = pool.submit(_run_ruff, cwd, files, ruff_bin)
        f_ty = pool.submit(_run_ty, cwd, files, ty_bin, ty_python=ty_python)
        return f_ruff.result(), f_ty.result()


def _diff_python_changes(
    repo: Path, base_sha: str, head_rev: str | None = "HEAD"
) -> tuple[list[str], list[str], dict[str, str], list[gitio.Change]]:
    """Return ``(base_py, head_py, renames, changes)`` using code-health's move/shim pairing."""
    changes = gitio.changed_files(repo, base_sha, head_rev)
    base_py: set[str] = set()
    head_py: set[str] = set()
    renames: dict[str, str] = {}
    for c in changes:
        if c.status == "R":
            if c.old and c.old.endswith(".py"):
                base_py.add(c.old)
            if c.new and c.new.endswith(".py"):
                head_py.add(c.new)
            if c.old and c.new and c.old.endswith((".py", ".pyi")) and c.new.endswith((".py", ".pyi")):
                renames[c.old] = c.new
        elif c.status == "D":
            if c.old and c.old.endswith(".py"):
                base_py.add(c.old)
        elif c.status == "A":
            if c.new and c.new.endswith(".py"):
                head_py.add(c.new)
        elif c.old and c.old.endswith(".py"):
            base_py.add(c.old)
            head_py.add(c.old)
    existing_head = sorted(p for p in head_py if (repo / p).is_file())
    return sorted(base_py), existing_head, renames, changes


@contextmanager
def _base_worktree(repo: Path, base_sha: str) -> Generator[Path]:
    """Check out ``base_sha`` in a detached temporary worktree, removed on exit.

    The base side must see only base files: ty resolves imports from the checkout it runs in
    and ruff merges the configs above each file, so a sparse copy beside the HEAD tree would
    type-check base code against HEAD modules.
    """
    # Strip snapshot GIT_WORK_TREE/GIT_INDEX_FILE (set by scripts/check --staged/--commit) so
    # `git worktree add` operates on the temporary worktree instead of refusing GIT_WORK_TREE.
    wt_env = {k: v for k, v in os.environ.items() if k not in ("GIT_WORK_TREE", "GIT_INDEX_FILE")}
    with tempfile.TemporaryDirectory(prefix="hermes-lint-base-") as tmp:
        wt = Path(tmp) / "base"
        _git(repo, "worktree", "add", "--detach", str(wt), base_sha, env=wt_env)
        try:
            yield wt
        finally:
            _git(repo, "worktree", "remove", "--force", str(wt), check=False, env=wt_env)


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
    with _ty_analysis_python(args.ty_python) as ty_python:
        ruff_json, ty_json = _run_pair_parallel(repo, None, args.ruff_bin, args.ty_bin, ty_python=ty_python)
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
    ty_bin: str | list[str],
    *,
    ty_python: Path,
    allow_cache: bool = True,
    full_ty_on_miss: bool = False,
) -> tuple[
    str,
    str,
    str,
    str,
    dict[str, str],
    dict[str, list[list[int]]],
    dict[str, list[dict[str, object]]],
    dict[str, list[dict[str, object]]],
    str,
]:
    """Return ``(head_ruff, head_ty, base_ruff, base_ty, renames, line_map, base_sigs, head_sigs, note)``."""
    if base_sha == head_sha:
        return "[]", "[]", "[]", "[]", {}, {}, {}, {}, f"Base SHA equals HEAD ({head_sha[:12]}); skipped scan."
    base_py, head_py, renames, changes = _diff_python_changes(repo, base_sha, "HEAD")
    line_map, base_sigs, head_sigs = _build_diff_context(repo, base_sha, "HEAD", changes, renames)
    cfg_hash = _config_hash(repo)
    if allow_cache and _baseline_matches(baseline_dir, base_sha, cfg_hash):
        assert baseline_dir is not None
        head_ruff, head_ty = _run_pair_parallel(repo, None, ruff_bin, ty_bin, ty_python=ty_python)
        base_ruff = (baseline_dir / "ruff.json").read_text(encoding="utf-8-sig")
        base_ty = (baseline_dir / "ty.json").read_text(encoding="utf-8-sig")
        return (
            head_ruff,
            head_ty,
            base_ruff,
            base_ty,
            renames,
            line_map,
            base_sigs,
            head_sigs,
            f"Comparison mode: cached main baseline ({base_sha[:12]}).",
        )
    # Config changes affect untouched files too, so fall back to a full comparison.
    if _config_hash_at(repo, base_sha) != cfg_hash:
        with _base_worktree(repo, base_sha) as wt:
            head_ruff, head_ty = _run_pair_parallel(repo, None, ruff_bin, ty_bin, ty_python=ty_python)
            base_ruff, base_ty = _run_pair_parallel(wt, None, ruff_bin, ty_bin, ty_python=ty_python)
        return (
            head_ruff,
            head_ty,
            base_ruff,
            base_ty,
            renames,
            line_map,
            base_sigs,
            head_sigs,
            f"Comparison mode: full diff (lint config changed vs {base_sha[:12]}).",
        )
    # Never let Ruff's sparse .py file list skip a blocking ty comparison: .pyi stubs,
    # .gitignore edits exposing tracked files, and package metadata all affect ty.
    if not base_py and not head_py and not full_ty_on_miss:
        return (
            "[]",
            "[]",
            "[]",
            "[]",
            renames,
            line_map,
            base_sigs,
            head_sigs,
            f"Comparison mode: sparse fallback (0 Python files changed vs {base_sha[:12]}).",
        )
    with _base_worktree(repo, base_sha) as wt, ThreadPoolExecutor(max_workers=4) as pool:
        present_base = [rel for rel in base_py if (wt / rel).is_file()]
        f_hr = pool.submit(_run_ruff, repo, head_py, ruff_bin)
        f_br = pool.submit(_run_ruff, wt, present_base, ruff_bin)
        f_ht = pool.submit(_run_ty, repo, None if full_ty_on_miss else head_py, ty_bin, ty_python=ty_python)
        # Defer the second full type graph until the first scan and both Ruff jobs succeed.
        f_bt = None if full_ty_on_miss else pool.submit(_run_ty, wt, present_base, ty_bin, ty_python=ty_python)
        head_ruff, base_ruff = f_hr.result(), f_br.result()
        head_ty = f_ht.result()
        base_ty = f_bt.result() if f_bt is not None else _run_ty(wt, None, ty_bin, ty_python=ty_python)
    if full_ty_on_miss:
        note = (
            f"Comparison mode: full ty diff + sparse ruff fallback "
            f"(baseline cache miss for {base_sha[:12]}; full-repo ty comparison catches cross-module regressions)."
        )
    else:
        note = (
            f"Comparison mode: sparse touched-files fallback "
            f"(baseline cache miss for {base_sha[:12]}; scoped to {len(head_py)} head / {len(base_py)} base "
            f"changed Python files — totals are not repository-wide and cross-file diagnostics in untouched files are omitted)."
        )
    return head_ruff, head_ty, base_ruff, base_ty, renames, line_map, base_sigs, head_sigs, note


def _lint_diff_script(repo: Path) -> Path:
    candidate = repo / "scripts" / "lint_diff.py"
    return candidate if candidate.is_file() else Path(__file__).resolve().parents[1] / "lint_diff.py"


def _effective_gate_options(
    *, ty_gate: bool, fail_on_new_ty: bool, ignore_rules: list[str], exclude_prefixes: list[str]
) -> tuple[bool, list[str], list[str]]:
    if not ty_gate:
        return fail_on_new_ty, list(ignore_rules), list(exclude_prefixes)
    rules = list(dict.fromkeys([*DEFAULT_TY_IGNORE_RULES, *ignore_rules]))
    prefixes = list(dict.fromkeys([*DEFAULT_TY_EXCLUDE_PREFIXES, *exclude_prefixes]))
    return True, rules, prefixes


def _write_and_run_diff(
    repo: Path,
    out_dir: Path,
    *,
    head_ruff: str,
    head_ty: str,
    base_ruff: str,
    base_ty: str,
    renames: dict[str, str],
    line_map: dict[str, list[list[int]]],
    base_sigs: dict[str, list[dict[str, object]]] | None = None,
    head_sigs: dict[str, list[dict[str, object]]] | None = None,
    base_ref: str,
    head_ref: str,
    note: str = "",
    fail_on_new_ty: bool = False,
    ignore_rules: list[str] | tuple[str, ...] = (),
    exclude_prefixes: list[str] | tuple[str, ...] = (),
) -> tuple[int, Path, Path]:
    """Write base/head report JSON + rename/line/token maps under ``out_dir`` and invoke ``scripts/lint_diff.py``."""
    head_dir = out_dir / "head"
    base_dir = out_dir / "base"
    head_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.md"

    _atomic_write_text(head_dir / "ruff.json", head_ruff)
    _atomic_write_text(head_dir / "ty.json", head_ty)
    _atomic_write_text(base_dir / "ruff.json", base_ruff)
    _atomic_write_text(base_dir / "ty.json", base_ty)
    renames_path = out_dir / "renames.json"
    _atomic_write_text(renames_path, json.dumps(renames))
    line_map_path = out_dir / "line_map.json"
    _atomic_write_text(line_map_path, json.dumps(line_map))
    line_tokens_payload = {
        "base": _slice_line_tokens(base_sigs or {}, _referenced_lines(base_ruff, base_ty, renames)),
        "head": _slice_line_tokens(head_sigs or {}, _referenced_lines(head_ruff, head_ty)),
    }
    line_tokens_path = out_dir / "line_tokens.json"
    _atomic_write_text(line_tokens_path, json.dumps(line_tokens_payload))

    diff_cmd = [
        sys.executable,
        str(_lint_diff_script(repo)),
        "--base-ruff", str(base_dir / "ruff.json"),
        "--head-ruff", str(head_dir / "ruff.json"),
        "--base-ty", str(base_dir / "ty.json"),
        "--head-ty", str(head_dir / "ty.json"),
        "--base-ref", base_ref,
        "--head-ref", head_ref,
        "--rename-map", str(renames_path),
        "--line-map", str(line_map_path),
        "--line-tokens", str(line_tokens_path),
        "--output", str(summary_path),
    ]
    if note:
        diff_cmd.extend(["--note", note])
    if fail_on_new_ty:
        diff_cmd.append("--fail-on-new-ty")
    for rule in ignore_rules:
        diff_cmd.extend(["--ty-ignore-rule", rule])
    for prefix in exclude_prefixes:
        diff_cmd.extend(["--ty-exclude-prefix", prefix])
    proc = subprocess.run(diff_cmd, cwd=repo, check=False, timeout=120)
    return proc.returncode, head_dir, base_dir


def cmd_diff(args: argparse.Namespace) -> int:
    repo = args.repo.resolve()
    base_sha = _resolve_sha(repo, args.base_sha)
    head_sha = _resolve_sha(repo, "HEAD")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.md"

    fail_ty, ignore_rules, exclude_prefixes = _effective_gate_options(
        ty_gate=args.ty_gate,
        fail_on_new_ty=args.fail_on_new_ty,
        ignore_rules=args.ty_ignore_rule,
        exclude_prefixes=args.ty_exclude_prefix,
    )

    try:
        with _ty_analysis_python(args.ty_python) as ty_python:
            head_ruff, head_ty, base_ruff, base_ty, renames, line_map, base_sigs, head_sigs, note = _collect_diff_reports(
                repo,
                base_sha,
                head_sha,
                args.baseline_dir,
                args.ruff_bin,
                args.ty_bin,
                ty_python=ty_python,
                allow_cache=args.ty_python is None,
                full_ty_on_miss=fail_ty,
            )
    except RuntimeError as exc:
        _atomic_write_text(
            summary_path,
            f"# 🔎 Lint report: `{args.head_ref}` vs `{args.base_ref}`\n\n"
            f"_Lint report unavailable: {exc}_\n",
        )
        print(f"lint_baseline diff failed: {exc}", file=sys.stderr)
        return 2

    rc, head_dir, base_dir = _write_and_run_diff(
        repo,
        out_dir,
        head_ruff=head_ruff,
        head_ty=head_ty,
        base_ruff=base_ruff,
        base_ty=base_ty,
        renames=renames,
        line_map=line_map,
        base_sigs=base_sigs,
        head_sigs=head_sigs,
        base_ref=args.base_ref,
        head_ref=args.head_ref,
        note=note,
        fail_on_new_ty=fail_ty,
        ignore_rules=ignore_rules,
        exclude_prefixes=exclude_prefixes,
    )
    print(note)
    print(f"HEAD ruff: {(head_dir / 'ruff.json').stat().st_size} bytes")
    print(f"HEAD ty:   {(head_dir / 'ty.json').stat().st_size} bytes")
    print(f"base ruff: {(base_dir / 'ruff.json').stat().st_size} bytes")
    print(f"base ty:   {(base_dir / 'ty.json').stat().st_size} bytes")
    return rc


def _has_external_ty_config() -> bool:
    """User settings can change the base diagnostics independently of Git."""
    if os.environ.get("TY_CONFIG_FILE") or os.environ.get("TY_UV"):
        return True
    config_home = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    appdata = os.environ.get("APPDATA")
    return any((Path(root) / "ty/ty.toml").is_file() for root in (config_home, appdata) if root)


def _full_checkout(repo: Path) -> bool:
    sparse = _git(repo, "config", "--bool", "--default=false", "core.sparseCheckout", check=False)
    return sparse.returncode == 0 and sparse.stdout.strip() == "false"


def _ignore_state(repo: Path, common: Path) -> list[str] | None:
    """Fingerprint untracked Git exclusion inputs; uncertain resolution means no reuse."""
    setting = _git(repo, "config", "--path", "--get", "core.excludesFile", check=False)
    if setting.returncode not in (0, 1):
        return None
    paths = [common / "info/exclude", Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "git/ignore"]
    if setting.returncode == 0:
        configured = Path(setting.stdout.rstrip("\n"))
        if not configured.is_absolute():
            return None
        paths.append(configured)
    state = []
    for path in paths:
        try:
            state.extend((str(path), hashlib.sha256(path.read_bytes()).hexdigest()))
        except FileNotFoundError:
            state.extend((str(path), "absent"))
        except OSError:
            return None
    return state


def _local_base_ty(
    repo: Path, base_sha: str, ty_cmd: str | list[str], ty_python: Path, *, cache_pin: str | None,
) -> str:
    """One isolated base report per clone, shared by its linked worktrees. Never cache HEAD."""
    def scan() -> tuple[str, bool]:
        with _base_worktree(repo, base_sha) as wt:
            return _run_ty(wt, None, ty_cmd, ty_python=ty_python), _full_checkout(wt)

    if cache_pin is None or not _full_checkout(repo):
        return scan()[0]
    common = _git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    # Atomic replacement keeps readers consistent. Concurrent misses may duplicate
    # a scan, but cannot queue unrelated worktrees behind a slow checker.
    ignores = _ignore_state(repo, Path(common))
    if ignores is None:
        return scan()[0]
    key = json.dumps(["local-full", KEY_SCHEMA_VERSION, base_sha, cache_pin, sys.platform,
                      sys.version_info[:3], str(Path(sys.executable).resolve()), ignores])
    # One report per base commit, so worktrees on different merge-bases stop evicting each other.
    # (Not the single-report `hermes-ty-base` file older checkouts of this script still use.)
    slots = Path(common) / "hermes-ty-bases"
    cache = slots / hashlib.sha256(key.encode()).hexdigest()[:32]
    try:
        digest, _, report = cache.read_text(encoding="utf-8-sig").partition("\n")
        if report and digest == hashlib.sha256((key + report).encode()).hexdigest():
            with contextlib.suppress(OSError):
                os.utime(cache)  # most recently used: the last slot pruned
            return report
    except (OSError, UnicodeError):
        pass
    report, complete = scan()
    if not complete or ignores != _ignore_state(repo, Path(common)):
        return report
    digest = hashlib.sha256((key + report).encode()).hexdigest()
    try:
        slots.mkdir(exist_ok=True)
        _atomic_write_text(cache, f"{digest}\n{report}")
        for stale in sorted(slots.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[_BASE_SLOTS:]:
            stale.unlink(missing_ok=True)
    except OSError as exc:
        print(f"ty gate: could not cache base report: {exc}", file=sys.stderr)
    return report


def _changed_ty_targets(repo: Path, changes: list[gitio.Change], head: str | None) -> list[str] | None:
    """Head files a narrowed ty scan must check, or None when only the whole-tree scan is sound.

    A new error in the head lands in a changed file or in a file that imports a changed module
    (its callers see the changed signatures). An import statement always spells the module's last
    component (``import a.b``, ``from a import b``, ``from .b import x``), so every importer is
    among the files whose import statements name it. Lint config, ``.pyi`` stubs and ignore files
    reach every file and keep the whole scan, as does a diff too large for one argv. ``tests/`` is advisory in
    the gate and never needs a scan. A type inferred through an importer and used a further hop
    away is past this scope: CI's gate (``diff --ty-gate``) scans the whole tree.
    """
    paths = {p for c in changes for p in (c.old, c.new) if p}
    if any(_is_lint_config(p) or p.endswith(".pyi") or Path(p).name in (".gitignore", ".ignore") for p in paths):
        return None
    py = {p for p in paths if p.endswith(".py")}
    if not py:
        return []
    # A package's own modules reach its __init__ as `from . import X` / `from .. import X`, which
    # never spell the package name the grep below keys on: judge the whole tree instead.
    if any(Path(p).name == "__init__.py" and not p.startswith("tests/") for p in py):
        return None
    users: set[str] = set()
    modules = py
    # A package's __init__ that imports a changed module usually re-exports from it, so its own
    # importers are reached too (a few rounds: packages nest).
    for _ in range(4):
        leaves = {Path(p).parent.name if Path(p).name == "__init__.py" else Path(p).stem for p in modules} - {""}
        if not leaves:
            break
        grep = ["grep", "-l", "-z", "-I", "-w", "-E", "|".join(re.escape(leaf) for leaf in sorted(leaves))]
        if head is None:
            grep.insert(1, "--untracked")
        found = {os.fsdecode(raw) for raw in _git_bytes_ok(repo, *grep, "--", "*.py").split(b"\0") if raw}
        found = {rel for rel in found - users if not rel.startswith("tests/") and _imports_any(repo / rel, leaves)}
        users |= found
        modules = {rel for rel in found if Path(rel).name == "__init__.py"} - py
        if len(users) > _CHANGED_SCAN_LIMIT:
            return None
    targets = sorted(rel for rel in py | users if not rel.startswith("tests/") and (repo / rel).is_file())
    return None if len(targets) > _CHANGED_SCAN_LIMIT else targets


# An import statement, at a line start or after `:`/`;` (`if TYPE_CHECKING: from .b import X`):
# `from MOD import NAMES` (NAMES parenthesized over lines or not) or `import MODS`.
_IMPORT_STMT = re.compile(
    r"(?:^|[:;])[ \t]*(?:from[ \t]+([\w.]+)[ \t]+import[ \t]*(\([^)]*\)|[^\n]*)|import[ \t]+([^\n]*))", re.MULTILINE
)
_COMMENT = re.compile(r"#[^\n]*")


def _imports_any(path: Path, leaves: set[str]) -> bool:
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace").replace("\\\n", " ")
    except OSError:
        return True  # unreadable: keep it, a needless scan is the safe side
    # Matched with and without comments: a `)` in a comment ends a parenthesized name list early,
    # and stripping from a `#` inside a string would cut an import that follows it on the line.
    return any(leaves.intersection(re.findall(r"\w+", " ".join(filter(None, m.groups()))))
               for source in (text, _COMMENT.sub("", text)) for m in _IMPORT_STMT.finditer(source))


def _git_bytes_ok(repo: Path, *args: str) -> bytes:
    """``git`` stdout; exit 1 with no output (``git grep`` found nothing) is an empty result."""
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, stdin=subprocess.DEVNULL,
                          timeout=120, check=False)
    if proc.returncode not in (0, 1) or (proc.returncode == 1 and proc.stderr.strip()):
        raise RuntimeError(f"git {args[0]} failed: {os.fsdecode(proc.stderr).strip()[:400]}")
    return proc.stdout


def _only_paths(report: str, keep: set[str]) -> str:
    return json.dumps([d for d in json.loads(report) if Path(d["location"]["path"]).as_posix() in keep])


def cmd_ty_gate(args: argparse.Namespace) -> int:
    """Local blocking ty gate matching CI's ``--ty-gate`` policy (used by ``scripts/check``)."""
    repo = args.repo.resolve()
    head_commit = gitio.commit_or_none(repo, args.head) if args.head else None
    base_tip = head_commit or "HEAD"
    base_sha = _resolve_sha(repo, args.base) if args.base else gitio.default_base(repo, base_tip)
    if head_commit is not None and head_commit == base_sha:
        print(f"ty gate: 0 changes vs {base_sha[:12]} (ok)")
        return 0
    _, _, renames, changes = _diff_python_changes(repo, base_sha, args.head)
    # Run ty independently of Ruff's .py-only file list: .pyi stubs, .gitignore changes, and
    # config edits all affect ty diagnostics, so skip only when nothing changed at all.
    if not changes:
        print(f"ty gate: 0 files changed vs {base_sha[:12]} (ok)")
        return 0
    try:
        pin = pinned_ty_version(repo) if args.ty_bin == "ty" else None
        ty_cmd: str | list[str] = resolve_ty(pin) if pin is not None else args.ty_bin
        # Overlap tokenization with ty, but never hold two full type graphs in memory.
        targets = _changed_ty_targets(repo, changes, args.head) if args.changed else None
        if targets == []:  # nothing ty judges changed: no base scan to compare against either
            print(f"ty gate: 0 new blocking type errors vs {base_sha[:12]} (0 changed files and their importers) (ok)")
            return 0
        with _ty_analysis_python(args.ty_python) as ty_python, ThreadPoolExecutor(max_workers=1) as pool:
            context = pool.submit(_build_diff_context, repo, base_sha, args.head, changes, renames)
            head_ty = _run_ty(repo, targets, ty_cmd, ty_python=ty_python)
            base_ty = _local_base_ty(
                repo, base_sha, ty_cmd, ty_python,
                cache_pin=pin if args.ty_python is None and not _has_external_ty_config() else None,
            )
            line_map, base_sigs, head_sigs = context.result()
    except RuntimeError as exc:
        print(f"ty gate failed: {exc}", file=sys.stderr)
        return 2
    if targets is not None:  # the base side of the same files, so nothing else reads as fixed
        base_ty = _only_paths(base_ty, set(targets) | {old for old, new in renames.items() if new in targets})
    with tempfile.TemporaryDirectory(prefix="hermes-ty-gate-") as tmp:
        rc, _, _ = _write_and_run_diff(
            repo,
            Path(tmp),
            head_ruff="[]",
            head_ty=head_ty,
            base_ruff="[]",
            base_ty=base_ty,
            renames=renames,
            line_map=line_map,
            base_sigs=base_sigs,
            head_sigs=head_sigs,
            base_ref=base_sha[:12],
            head_ref=args.head or "working-tree",
            fail_on_new_ty=True,
            ignore_rules=DEFAULT_TY_IGNORE_RULES,
            exclude_prefixes=DEFAULT_TY_EXCLUDE_PREFIXES,
        )
        if rc == 0:
            scope = (
                "custom --ty-python env"
                if args.ty_python
                else "first-party/stdlib only; third-party SDK imports not typechecked"
            )
            if targets is not None:
                scope += f"; {len(targets)} changed files and their importers"
            print(f"ty gate: 0 new blocking type errors vs {base_sha[:12]} ({scope}) (ok)")
        return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--ruff-bin", default="ruff")
    parser.add_argument("--ty-bin", default="ty")
    parser.add_argument(
        "--ty-python", type=Path, default=None,
        help="Explicit Python environment passed to ty --python for both base and head "
             "(default: isolated empty stdlib+first-party environment)",
    )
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

    p_diff = sub.add_parser("diff", help="diff HEAD against cached baseline or base worktree")
    p_diff.add_argument("--base-sha", required=True)
    p_diff.add_argument("--base-ref", default="HEAD^1")
    p_diff.add_argument("--head-ref", default="HEAD")
    p_diff.add_argument("--baseline-dir", type=Path, default=None)
    p_diff.add_argument("--out-dir", type=Path, required=True)
    p_diff.add_argument("--ty-gate", action="store_true", help="enable blocking ty gate with shared repo defaults")
    p_diff.add_argument("--fail-on-new-ty", action="store_true")
    p_diff.add_argument("--ty-ignore-rule", action="append", default=[])
    p_diff.add_argument("--ty-exclude-prefix", action="append", default=[])
    p_diff.set_defaults(func=cmd_diff)

    p_gate = sub.add_parser("ty-gate", help="run the blocking ty new-error gate locally (used by scripts/check)")
    p_gate.add_argument("--base", default=None)
    p_gate.add_argument("--head", default=None)
    p_gate.add_argument("--changed", action="store_true",
                        help="check only the changed files and the files that import them (scripts/check)")
    p_gate.set_defaults(func=cmd_ty_gate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())