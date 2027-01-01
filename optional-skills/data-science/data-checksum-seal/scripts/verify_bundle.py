#!/usr/bin/env python3
"""verify_bundle.py — verify a sealed bundle: hashes, byte counts, line counts.

Equivalent of `cd <bundle> && sha256sum -c SHA256SUMS` plus companion-manifest
byte and line count checks, unlisted-file detection, and optional
--expect-sums-sha256 pinning. Reports `N/N OK`.

Exit codes: 0 verified | 1 internal | 2 usage/malformed manifest/unusable denylist |
3 verification failure | 4 no-clobber | 6 refused (missing bundle or denylisted file).

Invoke: PYTHONDONTWRITEBYTECODE=1 python3 -B verify_bundle.py --bundle <dir>
        [--sums-name SHA256SUMS] [--manifest MANIFEST_bytes_lines.json]
        [--expect-sums-sha256 <hex>] [--allow-unlisted] [--receipt-dir <dir>]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

SKILL = "data-checksum-seal"
STAGE = "verify"
HERE = os.path.dirname(os.path.abspath(__file__))
DENYLIST = os.path.join(HERE, "..", "references", "denylist.json")


def _load_manifest(manifest_path: str, explicit: bool, deny_patterns: list[str]) -> tuple[dict | None, int | None]:
    if C.denylist_matches(manifest_path, deny_patterns) or C.denylist_matches(os.path.abspath(manifest_path), deny_patterns):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="manifest file is denylisted", exit_code=6))
        return None, 6
    if os.path.islink(manifest_path):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="manifest file is a symbolic link", exit_code=2))
        return None, 2
    if not os.path.isfile(manifest_path):
        if explicit:
            C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="manifest file missing", exit_code=2))
            return None, 2
        return None, None
    try:
        with open(manifest_path, "rb") as fh:
            doc = json.loads(fh.read().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=f"malformed manifest JSON: {exc}", exit_code=2))
        return None, 2
    if not isinstance(doc, dict):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="manifest JSON must be an object", exit_code=2))
        return None, 2
    return doc, None


def _check_manifest_counts(rel: str, full: str, manifest_by_path: dict[str, dict]) -> list[dict]:
    entry = manifest_by_path.get(rel)
    if not entry:
        return []
    errs: list[dict] = []
    if os.path.getsize(full) != entry.get("bytes"):
        errs.append({"path": rel, "reason": "BYTE_COUNT_MISMATCH"})
    if entry.get("lines") is not None:
        with open(full, "rb") as fh:
            nlines = sum(1 for _ in fh)
        if nlines != entry["lines"]:
            errs.append({"path": rel, "reason": "LINE_COUNT_MISMATCH"})
    return errs


def _verify_listed(
    bundle: str,
    sums_lines: list[str],
    deny_patterns: list[str],
    manifest_by_path: dict[str, dict],
) -> tuple[int, list[dict], set[str], bool]:
    failed: list[dict] = []
    listed: set[str] = set()
    checked = 0
    saw_denylisted = False
    for line in sums_lines:
        if not line.strip():
            continue
        sha, _, rel = line.partition("  ")
        listed.add(rel)
        full = os.path.join(bundle, rel)
        checked += 1
        if C.denylist_matches(rel, deny_patterns) or C.denylist_matches(full, deny_patterns):
            saw_denylisted = True
            failed.append({"path": rel, "reason": "DENYLISTED_NOT_OPENED"})
            continue
        if C.has_symlink_in_relpath(bundle, rel):
            failed.append({"path": rel, "reason": "SYMLINK_REFUSED"})
            continue
        if not os.path.isfile(full):
            failed.append({"path": rel, "reason": "MISSING"})
            continue
        if C.sha256_file(full) != sha:
            failed.append({"path": rel, "reason": "HASH_MISMATCH"})
            continue
        failed.extend(_check_manifest_counts(rel, full, manifest_by_path))
    return checked, failed, listed, saw_denylisted


def _find_unlisted_and_symlinks(bundle: str, sums_name: str, listed: set[str]) -> tuple[list[str], list[str]]:
    unlisted: list[str] = []
    symlinks: list[str] = []
    for root, dirs, files in os.walk(bundle):
        dirs.sort()
        for dname in dirs:
            dfull = os.path.join(root, dname)
            if os.path.islink(dfull):
                symlinks.append(os.path.relpath(dfull, bundle).replace("\\", "/"))
        for name in files:
            full = os.path.join(root, name)
            rel = os.path.relpath(full, bundle).replace("\\", "/")
            if os.path.islink(full) and rel not in listed:
                symlinks.append(rel)
            if rel != sums_name and rel not in listed:
                unlisted.append(rel)
    return unlisted, symlinks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--sums-name", default="SHA256SUMS")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--expect-sums-sha256", default=None)
    ap.add_argument("--allow-unlisted", action="store_true")
    ap.add_argument("--receipt-dir", default=None)
    args = ap.parse_args(argv)

    bundle = os.path.abspath(args.bundle)
    sums_path = os.path.join(bundle, args.sums_name)
    if not os.path.isdir(bundle) or not os.path.isfile(sums_path):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="bundle or sums missing", exit_code=6))
        return 6

    try:
        deny_patterns = C.load_denylist(DENYLIST)
    except C.DenylistError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"denylist unavailable, refusing to continue: {exc.message}",
                                   exit_code=2))
        return 2
    if C.denylist_matches(args.sums_name, deny_patterns) or C.denylist_matches(sums_path, deny_patterns):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="sums file is denylisted", exit_code=6))
        return 6
    if os.path.islink(sums_path):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="sums file is a symbolic link", exit_code=3))
        return 3

    manifest_path = args.manifest or os.path.join(bundle, "MANIFEST_bytes_lines.json")
    manifest, m_rc = _load_manifest(manifest_path, explicit=args.manifest is not None, deny_patterns=deny_patterns)
    if m_rc is not None:
        return m_rc
    manifest_by_path = {e["path"]: e for e in (manifest.get("files", []) if manifest else []) if "path" in e}

    try:
        with open(sums_path, "rb") as fh:
            sums_lines = fh.read().decode("utf-8").splitlines()
        checked, failed, listed, saw_denylisted = _verify_listed(bundle, sums_lines, deny_patterns, manifest_by_path)
        unlisted, extra_symlinks = _find_unlisted_and_symlinks(bundle, args.sums_name, listed)
        for srel in extra_symlinks:
            failed.append({"path": srel, "reason": "SYMLINK_REFUSED"})

        sums_sha = C.sha256_file(sums_path)
        sums_expected_ok = (sums_sha == args.expect_sums_sha256) if args.expect_sums_sha256 else None
        if saw_denylisted:
            exit_code = 6
        elif failed or (unlisted and not args.allow_unlisted) or sums_expected_ok is False:
            exit_code = 3
        else:
            exit_code = 0

        ok_count = max(0, checked - len([f for f in failed if f["path"] in listed]))
        receipt = C.make_receipt(
            SKILL, STAGE, checked=checked, ok=ok_count, failed=failed,
            unlisted=unlisted, sums_sha256=sums_sha,
            sums_sha256_matches_expected=sums_expected_ok,
            summary=f"{ok_count}/{checked} OK", exit_code=exit_code,
            status="verified" if exit_code == 0 else ("error" if exit_code == 6 else "fail"))
        C.emit_json(receipt)
        return exit_code
    except C.SkillError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=exc.message, exit_code=exc.exit_code))
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
