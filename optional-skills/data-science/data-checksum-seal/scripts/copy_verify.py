#!/usr/bin/env python3
"""copy_verify.py — prove a destination copy is identical to a sealed source.

For every listed file: source and destination byte sizes must be equal, both
source and destination SHA-256 digests must match SHA256SUMS, no unlisted files
or symbolic links may exist in the destination, and the destination is
re-checked independently (pure-Python re-hash of every listed destination file,
plus GNU `sha256sum -c` when it is installed). The copy is declared verified
only when every check passes.

Exit codes: 0 copy verified | 1 internal | 2 usage/unusable denylist |
3 verification failure | 6 refused (missing dir, missing sums, or denylisted file).

Invoke: PYTHONDONTWRITEBYTECODE=1 python3 -B copy_verify.py --source <dir>
        --destination <dir> [--sums-name SHA256SUMS] [--receipt-dir <dir>]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

SKILL = "data-checksum-seal"
STAGE = "copy-verify"
HERE = os.path.dirname(os.path.abspath(__file__))
DENYLIST = os.path.join(HERE, "..", "references", "denylist.json")
SUBPROCESS_TIMEOUT_S = 300


def _verify_one_entry(
    src: str, dst: str, sha: str, rel: str, deny_patterns: list[str]
) -> tuple[dict[str, Any], bool, bool]:
    s_full, d_full = os.path.join(src, rel), os.path.join(dst, rel)
    if any(C.denylist_matches(p, deny_patterns) for p in (rel, s_full, d_full)):
        return {
            "path": rel, "source_bytes": None, "destination_bytes": None,
            "bytes_equal": False, "source_sha256_matches": False,
            "destination_sha256_matches": False, "denylisted_not_opened": True,
        }, False, True
    if C.has_symlink_in_relpath(src, rel) or C.has_symlink_in_relpath(dst, rel):
        return {
            "path": rel, "source_bytes": None, "destination_bytes": None,
            "bytes_equal": False, "source_sha256_matches": False,
            "destination_sha256_matches": False, "symlink_refused": True,
        }, False, False
    s_is_file = os.path.isfile(s_full)
    d_is_file = os.path.isfile(d_full)
    s_bytes = os.path.getsize(s_full) if s_is_file else None
    d_bytes = os.path.getsize(d_full) if d_is_file else None
    bytes_equal = s_bytes is not None and s_bytes == d_bytes
    src_sha_ok = (C.sha256_file(s_full) == sha) if s_is_file else False
    dst_sha_ok = (C.sha256_file(d_full) == sha) if d_is_file else False
    ok = bytes_equal and src_sha_ok and dst_sha_ok
    return {
        "path": rel, "source_bytes": s_bytes, "destination_bytes": d_bytes,
        "bytes_equal": bytes_equal, "source_sha256_matches": src_sha_ok,
        "destination_sha256_matches": dst_sha_ok,
    }, ok, False


def _find_dst_unlisted_and_symlinks(dst: str, sums_name: str, listed: set[str]) -> tuple[list[str], list[str]]:
    unlisted: list[str] = []
    symlinks: list[str] = []
    for root, dirs, files in os.walk(dst):
        dirs.sort()
        for dname in dirs:
            dfull = os.path.join(root, dname)
            if os.path.islink(dfull):
                symlinks.append(os.path.relpath(dfull, dst).replace("\\", "/"))
        for name in files:
            full = os.path.join(root, name)
            rel = os.path.relpath(full, dst).replace("\\", "/")
            if os.path.islink(full):
                symlinks.append(rel)
            if rel != sums_name and rel not in listed:
                unlisted.append(rel)
    return unlisted, symlinks


def _rehash_destination(dst: str, expected: list[tuple[str, str]], deny_patterns: list[str]) -> dict[str, Any]:
    recheck_failed: list[str] = []
    for sha, rel in expected:
        d_full = os.path.join(dst, rel)
        if C.denylist_matches(rel, deny_patterns) or C.denylist_matches(d_full, deny_patterns):
            recheck_failed.append(rel)
            continue
        if C.has_symlink_in_relpath(dst, rel) or not os.path.isfile(d_full):
            recheck_failed.append(rel)
            continue
        if C.sha256_file(d_full) != sha:
            recheck_failed.append(rel)
    return {
        "tool": "python-hashlib",
        "checked": len(expected),
        "failed": recheck_failed,
        "ok": not recheck_failed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--destination", required=True)
    ap.add_argument("--sums-name", default="SHA256SUMS")
    ap.add_argument("--receipt-dir", default=None)
    args = ap.parse_args(argv)

    src, dst = os.path.abspath(args.source), os.path.abspath(args.destination)
    sums_path = os.path.join(src, args.sums_name)
    dst_sums_path = os.path.join(dst, args.sums_name)
    if not os.path.isdir(src) or not os.path.isfile(sums_path) or not os.path.isdir(dst):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="source, sums, or destination missing", exit_code=6))
        return 6

    try:
        deny_patterns = C.load_denylist(DENYLIST)
    except C.DenylistError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"denylist unavailable, refusing to continue: {exc.message}",
                                   exit_code=2))
        return 2

    if any(C.denylist_matches(p, deny_patterns) for p in (args.sums_name, sums_path, dst_sums_path)):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="sums file is denylisted", exit_code=6))
        return 6
    if os.path.islink(sums_path) or os.path.islink(dst_sums_path):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="sums file is a symbolic link", exit_code=3))
        return 3

    with open(sums_path, "rb") as fh:
        sums_lines = [ln for ln in fh.read().decode("utf-8").splitlines() if ln.strip()]

    files: list[dict[str, Any]] = []
    expected: list[tuple[str, str]] = []
    listed: set[str] = set()
    all_ok = True
    saw_denylisted = False
    for line in sums_lines:
        sha, _, rel = line.partition("  ")
        expected.append((sha, rel))
        listed.add(rel)
        rec_f, ok, denied = _verify_one_entry(src, dst, sha, rel, deny_patterns)
        files.append(rec_f)
        if denied:
            saw_denylisted = True
        if not ok:
            all_ok = False

    unlisted_dst, dst_symlinks = _find_dst_unlisted_and_symlinks(dst, args.sums_name, listed)
    if unlisted_dst or dst_symlinks:
        all_ok = False

    python_recheck = _rehash_destination(dst, expected, deny_patterns)
    if not python_recheck["ok"]:
        all_ok = False

    gnu_summary = None
    if shutil.which("sha256sum") and not saw_denylisted and not dst_symlinks:
        try:
            proc = subprocess.run(
                ["sha256sum", "-c", args.sums_name],
                cwd=dst,
                capture_output=True,
                text=True,
                check=False,
                timeout=SUBPROCESS_TIMEOUT_S,
            )
            gnu_summary = {"returncode": proc.returncode, "lines": proc.stdout.count("OK")}
            if proc.returncode != 0:
                all_ok = False
        except subprocess.TimeoutExpired:
            gnu_summary = {"returncode": None, "lines": 0, "timed_out": True}
            all_ok = False

    exit_code = 6 if saw_denylisted else (0 if all_ok else 3)
    receipt = C.make_receipt(
        SKILL, STAGE, files=files, unlisted_destination=unlisted_dst,
        destination_symlinks=dst_symlinks, python_recheck=python_recheck, gnu=gnu_summary,
        copy_verified=all_ok and not saw_denylisted, exit_code=exit_code,
        status="verified" if exit_code == 0 else ("error" if exit_code == 6 else "fail"))
    C.emit_json(receipt)
    if args.receipt_dir:
        stamp = C.now_utc().strftime("%Y%m%dT%H%M%SZ")
        if os.path.exists(args.receipt_dir) and not os.path.isdir(args.receipt_dir):
            sys.stderr.write(f"usage error: --receipt-dir is not a directory: {args.receipt_dir}\n")
            return 2
        os.makedirs(args.receipt_dir, exist_ok=True)
        C.write_new_text(
            os.path.join(args.receipt_dir, f"{SKILL}_{stamp}_copy-verify.receipt.json"),
            json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
        )
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except C.NoClobberError as exc:
        sys.stderr.write(f"no-clobber refusal: {exc.message}\n")
        sys.exit(C.NoClobberError.exit_code)
