#!/usr/bin/env python3
"""journal_append.py — append a dated entry to an append-only journal.

Procedure: scan the entry with the bundled secret-scan rules, choose the
next backup number, back up with a pure-Python exclusive-create copy,
record the original size, add a newline if the log lacks one, append strictly
with >> semantics, then prove prefix preservation with a chunked byte compare. On mismatch: stop, keep backups, create a
forensic copy, never retry.

Exit codes: 0 appended | 1 internal | 2 usage/undated/scan-skip | 3 prefix
mismatch | 4 backup exists | 5 log did not grow | 6 refused | scanner codes
2/3 on entry-scan hits (stage entry_scan disambiguates).

Invoke: PYTHONDONTWRITEBYTECODE=1 python3 -B journal_append.py --log <path>
        --entry-file <path> [--backup-dir <dir>]
        [--profile internal-backup|public-publish] [--skip-scan
        --scan-receipt <path>] [--receipt-dir <dir>] [--dry-run]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

SKILL = "journal-append-only"
STAGE = "append"
HERE = os.path.dirname(os.path.abspath(__file__))
DENYLIST = os.path.join(HERE, "..", "references", "denylist.json")
SCANNER = os.path.join(HERE, "preflight_scan.py")
DATE_HEADER = re.compile(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])")


def next_backup_n(log_path: str, backup_dir: str) -> int:
    pat = re.compile(re.escape(os.path.basename(log_path)) + r"\.pre-append(\d+)$")
    highest = 0
    for name in (os.listdir(backup_dir) if os.path.isdir(backup_dir) else []):
        m = pat.match(name)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", required=True)
    ap.add_argument("--entry-file", required=True)
    ap.add_argument("--backup-dir", default=None)
    ap.add_argument("--profile", choices=["internal-backup", "public-publish"], default="internal-backup")
    ap.add_argument("--skip-scan", action="store_true")
    ap.add_argument("--scan-receipt", default=None)
    ap.add_argument("--receipt-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    log, entry = os.path.abspath(args.log), os.path.abspath(args.entry_file)
    backup_dir = args.backup_dir or os.path.dirname(log)
    try:
        deny_patterns = C.load_denylist(DENYLIST)
    except C.DenylistError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"denylist unavailable, refusing to continue: {exc.message}",
                                   exit_code=2))
        return 2

    if C.denylist_matches(log, deny_patterns) or not os.path.isfile(log):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="log refused", exit_code=6))
        return 6
    if not os.path.isfile(entry):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="entry file missing", exit_code=2))
        return 2

    # Sealed-folder refusal: a SHA256SUMS in the log's folder listing the log.
    sums = os.path.join(os.path.dirname(log), "SHA256SUMS")
    if os.path.isfile(sums):
        for line in open(sums, "rb").read().decode("utf-8").splitlines():
            if line.strip() and line.partition("  ")[2] == os.path.basename(log):
                C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                           error="log is sealed by SHA256SUMS", exit_code=6))
                return 6

    entry_text = open(entry, "rb").read().decode("utf-8")
    if not DATE_HEADER.match(entry_text.splitlines()[0] if entry_text else ""):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error="entry first line lacks an ISO-8601 date (YYYY-MM-DD)", exit_code=2))
        return 2

    # Entry scan with the shared scanner rule set.
    if args.skip_scan:
        if not args.scan_receipt:
            C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                       error="scan skipped without a matching receipt", exit_code=2))
            return 2
        receipt = json.loads(open(args.scan_receipt, "rb").read().decode("utf-8"))
        if receipt.get("entry_sha256") != C.sha256_file(entry):
            C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                       error="scan receipt does not match entry", exit_code=2))
            return 2
    else:
        proc = subprocess.run([sys.executable, "-B", SCANNER, entry, "--profile", args.profile],
                              capture_output=True, text=True)
        if proc.returncode in (2, 3):
            C.emit_json(C.make_receipt(SKILL, STAGE, stage_note="entry_scan", status="error",
                                       error="entry scan hit", exit_code=proc.returncode))
            return proc.returncode
        if proc.returncode != 0:
            C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                       error=f"scanner error {proc.returncode}", exit_code=1))
            return 1

    n = next_backup_n(log, backup_dir)
    backup = os.path.join(backup_dir, f"{os.path.basename(log)}.pre-append{n}")
    if os.path.exists(backup):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"backup exists: {backup}", exit_code=4))
        return 4

    if args.dry_run:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="dry-run", backup_planned=backup,
                                   backup_n=n, exit_code=0))
        return 0

    if os.path.exists(backup_dir) and not os.path.isdir(backup_dir):
        sys.stderr.write(f"usage error: --backup-dir is not a directory: {backup_dir}\n")
        return 2
    os.makedirs(backup_dir, exist_ok=True)
    try:
        C.copy_new_file(log, backup)
    except C.NoClobberError:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"backup exists: {backup}", exit_code=4))
        return 4
    if not os.path.isfile(backup) or not C.files_equal(backup, log):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error="backup not byte-identical to log", exit_code=1))
        return 1

    orig_bytes = os.path.getsize(backup)
    with open(log, "rb") as fh:
        fh.seek(-1, os.SEEK_END)
        tail = fh.read(1)
    needs_newline = tail not in (b"\n", b"")
    payload = (("\n" if needs_newline else "") + entry_text).encode("utf-8")
    with open(log, "ab") as fh:
        fh.write(payload)

    prefix_ok = C.prefix_equal(backup, log, orig_bytes)
    new_bytes = os.path.getsize(log)
    if not prefix_ok:
        stamp = C.now_utc().strftime("%Y%m%dT%H%M%SZ")
        forensic = os.path.join(backup_dir, f"{os.path.basename(log)}.mismatch.{stamp}")
        try:
            C.copy_new_file(log, forensic)
        except C.NoClobberError:
            pass
        C.emit_json(C.make_receipt(SKILL, STAGE, log=log, backup=backup, backup_n=n,
                                   orig_bytes=orig_bytes, new_bytes=new_bytes,
                                   prefix_check="MISMATCH", forensic_copy=forensic,
                                   exit_code=3, status="mismatch"))
        return 3
    if new_bytes <= orig_bytes:
        C.emit_json(C.make_receipt(SKILL, STAGE, log=log, backup=backup, backup_n=n,
                                   orig_bytes=orig_bytes, new_bytes=new_bytes,
                                   prefix_check="OK", exit_code=5, status="no-growth"))
        return 5

    with open(log, "rb") as fh:
        new_lines = sum(1 for _ in fh)
    receipt = C.make_receipt(
        SKILL, STAGE, log=log, backup=backup, backup_n=n, orig_bytes=orig_bytes,
        new_bytes=new_bytes, new_lines=new_lines, new_sha256=C.sha256_file(log),
        entry_sha256=C.sha256_file(entry), prefix_check="OK", forensic_copy=None,
        exit_code=0, status="appended")
    C.emit_json(receipt)
    if args.receipt_dir:
        stamp = C.now_utc().strftime("%Y%m%dT%H%M%SZ")
        if os.path.exists(args.receipt_dir) and not os.path.isdir(args.receipt_dir):
            sys.stderr.write(f"usage error: --receipt-dir is not a directory: {args.receipt_dir}\n")
            return 2
        os.makedirs(args.receipt_dir, exist_ok=True)
        C.write_new_text(os.path.join(args.receipt_dir, f"{SKILL}_{stamp}_append.receipt.json"),
                         json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except C.NoClobberError as exc:
        sys.stderr.write(f"no-clobber refusal: {exc.message}\n")
        sys.exit(C.NoClobberError.exit_code)