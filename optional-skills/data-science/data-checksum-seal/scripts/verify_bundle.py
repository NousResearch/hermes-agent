#!/usr/bin/env python3
"""verify_bundle.py — verify a sealed bundle: hashes, byte counts, line counts.

Equivalent of `cd <bundle> && sha256sum -c SHA256SUMS` plus companion-manifest
byte and line count checks, unlisted-file detection, and optional
--expect-sums-sha256 pinning. Reports `N/N OK`.

Exit codes: 0 verified | 1 internal | 2 usage | 3 verification failure |
4 no-clobber | 6 refused (missing bundle or sums).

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
import _common as C  # noqa: E402

SKILL = "data-checksum-seal"
STAGE = "verify"
HERE = os.path.dirname(os.path.abspath(__file__))
DENYLIST = os.path.join(HERE, "..", "references", "denylist.json")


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
        C.emit_json(C.make_receipt("data-checksum-seal", "verify", status="error",
                                   error=f"denylist unavailable, refusing to continue: {exc.message}",
                                   exit_code=2))
        return 2
    if C.denylist_matches(sums_path, deny_patterns):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="sums file is denylisted", exit_code=6))
        return 6


    try:
        manifest = None
        manifest_path = args.manifest or os.path.join(bundle, "MANIFEST_bytes_lines.json")
        if os.path.isfile(manifest_path):
            manifest = json.loads(open(manifest_path, "rb").read().decode("utf-8"))

        failed: list[dict] = []
        checked = 0
        for line in open(sums_path, "rb").read().decode("utf-8").splitlines():
            if not line.strip():
                continue
            sha, _, rel = line.partition("  ")
            full = os.path.join(bundle, rel)
            checked += 1
            if C.denylist_matches(rel, deny_patterns) or C.denylist_matches(full, deny_patterns):
                failed.append({"path": rel, "reason": "DENYLISTED_NOT_OPENED"})
                continue
            if not os.path.isfile(full):
                failed.append({"path": rel, "reason": "MISSING"})
                continue
            actual = C.sha256_file(full)
            if actual != sha:
                failed.append({"path": rel, "reason": "HASH_MISMATCH"})
                continue
            if manifest:
                for entry in manifest.get("files", []):
                    if entry["path"] == rel:
                        size = os.path.getsize(full)
                        if size != entry["bytes"]:
                            failed.append({"path": rel, "reason": "BYTE_COUNT_MISMATCH"})
                        if entry["lines"] is not None:
                            with open(full, "rb") as fh:
                                nlines = sum(1 for _ in fh)
                            if nlines != entry["lines"]:
                                failed.append({"path": rel, "reason": "LINE_COUNT_MISMATCH"})
                        break

        listed = set()
        for line in open(sums_path, "rb").read().decode("utf-8").splitlines():
            if line.strip():
                listed.add(line.partition("  ")[2])
        unlisted = []
        for root, dirs, files in os.walk(bundle):
            dirs.sort()
            for name in files:
                rel = os.path.relpath(os.path.join(root, name), bundle)
                if rel != args.sums_name and rel not in listed:
                    unlisted.append(rel)

        sums_sha = C.sha256_file(sums_path)
        sums_match = (sums_sha == args.expect_sums_sha256) if args.expect_sums_sha256 else None
        exit_code = 0
        if failed or (unlisted and not args.allow_unlisted) or (
                args.expect_sums_sha256 and sums_sha != args.expect_sums_sha256):
            exit_code = 3
        receipt = C.make_receipt(
            SKILL, STAGE, checked=checked, ok=checked - len(failed), failed=failed,
            unlisted=unlisted, sums_sha256=sums_sha,
            sums_sha256_matches_expected=(sums_sha == args.expect_sums_sha256) if args.expect_sums_sha256 else None,
            summary=f"{checked - len(failed)}/{checked} OK", exit_code=exit_code,
            status="verified" if exit_code == 0 else "fail")
        C.emit_json(receipt)
        return exit_code
    except C.SkillError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=exc.message, exit_code=exc.exit_code))
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())