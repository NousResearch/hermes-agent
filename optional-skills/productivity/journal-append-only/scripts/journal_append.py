#!/usr/bin/env python3
"""journal_append.py — append a dated entry to an append-only journal.

Procedure: check log and entry against the denylist before opening, read the
entry once into an immutable byte snapshot, scan that snapshot with the bundled
secret-scan rules, validate and reserve any receipt destination, choose the
next backup number, back up with a pure-Python exclusive-create copy, record
the original size, add a newline if a non-empty log lacks one, append strictly
with >> semantics, then prove prefix preservation with a chunked byte compare.
On mismatch: stop, keep backups, create a forensic copy, never retry.

Exit codes: 0 appended | 1 internal | 2 usage/undated/unusable denylist |
3 prefix mismatch | 4 backup or receipt exists | 5 log did not grow |
6 refused (missing/denylisted log, denylisted entry, or sealed log) |
scanner codes 2/3 on entry-scan hits (stage_note entry_scan disambiguates).

Invoke: PYTHONDONTWRITEBYTECODE=1 python3 -B journal_append.py --log <path>
        --entry-file <path> [--backup-dir <dir>]
        [--profile internal-backup|public-publish] [--receipt-dir <dir>]
        [--dry-run]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

SKILL = "journal-append-only"
STAGE = "append"
HERE = os.path.dirname(os.path.abspath(__file__))
DENYLIST = os.path.join(HERE, "..", "references", "denylist.json")
SCANNER = os.path.join(HERE, "preflight_scan.py")
DATE_HEADER = re.compile(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])")
SUMS_LINE_RE = re.compile(r"^[0-9a-fA-F]{64} [ *](.+)$")
SCANNER_TIMEOUT_S = 120


def next_backup_n(log_path: str, backup_dir: str) -> int:
    pat = re.compile(re.escape(os.path.basename(log_path)) + r"\.pre-append(\d+)$")
    highest = 0
    for name in (os.listdir(backup_dir) if os.path.isdir(backup_dir) else []):
        m = pat.match(name)
        if m:
            highest = max(highest, int(m.group(1)))
    return highest + 1


def _is_sealed_by_sums(log: str) -> bool:
    log_dir = os.path.dirname(log)
    sums = os.path.join(log_dir, "SHA256SUMS")
    if not os.path.isfile(sums):
        return False
    log_base = os.path.basename(log)
    with open(sums, "rb") as fh:
        lines = fh.read().decode("utf-8", errors="replace").splitlines()
    for line in lines:
        m = SUMS_LINE_RE.match(line)
        if not m:
            continue
        raw_name = m.group(1).strip().replace("\\", "/")
        norm_rel = os.path.normpath(raw_name).replace("\\", "/")
        if norm_rel == log_base or os.path.abspath(os.path.join(log_dir, norm_rel)) == log:
            return True
    return False


def _read_and_validate_entry(entry: str, entry_arg: str, deny_patterns: list[str]) -> tuple[bytes | None, int | None]:
    resolved = os.path.realpath(entry)
    if any(C.denylist_matches(candidate, deny_patterns) for candidate in (entry_arg, entry, resolved)):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="entry file is denylisted", exit_code=6))
        return None, 6
    if not os.path.isfile(entry):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="entry file missing", exit_code=2))
        return None, 2
    try:
        with open(entry, "rb") as fh:
            entry_bytes = fh.read()
        entry_text = entry_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=f"entry unreadable: {exc}", exit_code=2))
        return None, 2
    first_line = entry_text.splitlines()[0] if entry_text else ""
    if not DATE_HEADER.match(first_line):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error="entry first line lacks an ISO-8601 date (YYYY-MM-DD)", exit_code=2))
        return None, 2
    return entry_bytes, None


def _scan_entry_snapshot(entry_bytes: bytes, profile: str) -> int | None:
    try:
        proc = subprocess.run(
            [sys.executable, "-B", SCANNER, "--stdin", "--profile", profile],
            input=entry_bytes,
            capture_output=True,
            check=False,
            timeout=SCANNER_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"entry scanner timed out after {SCANNER_TIMEOUT_S} seconds",
                                   journal_modified=False, exit_code=1))
        return 1
    if proc.returncode in (2, 3):
        C.emit_json(C.make_receipt(SKILL, STAGE, stage_note="entry_scan", status="error",
                                   error="entry scan hit", exit_code=proc.returncode))
        return proc.returncode
    if proc.returncode != 0:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"scanner error {proc.returncode}", exit_code=1))
        return 1
    return None


def _reserve_receipt_path(receipt_dir: str | None) -> tuple[str | None, int | None]:
    if not receipt_dir:
        return None, None
    if os.path.exists(receipt_dir) and not os.path.isdir(receipt_dir):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"--receipt-dir is not a directory: {receipt_dir}",
                                   journal_modified=False, exit_code=2))
        return None, 2
    os.makedirs(receipt_dir, exist_ok=True)
    stamp = C.now_utc().strftime("%Y%m%dT%H%M%SZ")
    receipt_path = os.path.join(receipt_dir, f"{SKILL}_{stamp}_append.receipt.json")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(receipt_path, flags, 0o644)
    except FileExistsError:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"receipt already exists: {receipt_path}",
                                   journal_modified=False, exit_code=4))
        return None, 4
    except OSError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"cannot reserve receipt file: {exc.__class__.__name__}",
                                   journal_modified=False, exit_code=2))
        return None, 2
    os.close(fd)
    return receipt_path, None


def _cleanup_reserved(receipt_path: str | None) -> None:
    if receipt_path and os.path.exists(receipt_path):
        try:
            os.unlink(receipt_path)
        except OSError:
            pass


def _finalize_reserved_receipt(receipt_path: str | None, receipt: dict) -> bool:
    """Write the receipt into the reserved file. Return False if it could not be written."""
    if not receipt_path:
        return True
    data = (json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        with open(receipt_path, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except OSError:
        return False
    return True


def _finish_with_receipt(receipt_path: str | None, receipt: dict, exit_code: int) -> int:
    """Write the reserved receipt, print the receipt, and return the exit code.

    The journal has already been written when this runs. If the receipt file
    cannot be written, print a JSON error receipt that says journal_modified
    true and receipt_written false, and exit 1, so a caller does not mistake
    the failure for an append that never happened. An empty reserved receipt
    file is removed so it is not mistaken for a finished receipt.
    """
    if _finalize_reserved_receipt(receipt_path, receipt):
        C.emit_json(receipt)
        return exit_code
    if receipt_path and os.path.exists(receipt_path):
        try:
            if os.path.getsize(receipt_path) == 0:
                os.unlink(receipt_path)
        except OSError:
            pass
    failure = dict(receipt)
    failure.update({
        "status": "error",
        "error": "journal was written but the receipt file could not be written; do not retry blindly",
        "journal_modified": True,
        "receipt_written": False,
        "append_exit_code": exit_code,
        "exit_code": 1,
    })
    C.emit_json(failure)
    return 1


def _backup_and_append(
    log: str, backup_dir: str, backup: str, n: int, entry_bytes: bytes, entry_sha: str, receipt_path: str | None
) -> int:
    try:
        C.copy_new_file(log, backup)
    except C.NoClobberError:
        _cleanup_reserved(receipt_path)
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=f"backup exists: {backup}",
                                   journal_modified=False, exit_code=4))
        return 4
    if not os.path.isfile(backup) or not C.files_equal(backup, log):
        _cleanup_reserved(receipt_path)
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="backup not byte-identical to log",
                                   journal_modified=False, exit_code=1))
        return 1

    orig_bytes = os.path.getsize(backup)
    if orig_bytes > 0:
        with open(log, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            tail = fh.read(1)
    else:
        tail = b""
    needs_newline = tail not in (b"\n", b"")
    payload = (b"\n" if needs_newline else b"") + entry_bytes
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
        receipt = C.make_receipt(SKILL, STAGE, log=log, backup=backup, backup_n=n,
                                 orig_bytes=orig_bytes, new_bytes=new_bytes,
                                 prefix_check="MISMATCH", forensic_copy=forensic,
                                 exit_code=3, status="mismatch")
        return _finish_with_receipt(receipt_path, receipt, 3)
    if new_bytes <= orig_bytes:
        receipt = C.make_receipt(SKILL, STAGE, log=log, backup=backup, backup_n=n,
                                 orig_bytes=orig_bytes, new_bytes=new_bytes,
                                 prefix_check="OK", exit_code=5, status="no-growth")
        return _finish_with_receipt(receipt_path, receipt, 5)

    with open(log, "rb") as fh:
        new_lines = sum(1 for _ in fh)
    receipt = C.make_receipt(
        SKILL, STAGE, log=log, backup=backup, backup_n=n, orig_bytes=orig_bytes,
        new_bytes=new_bytes, new_lines=new_lines, new_sha256=C.sha256_file(log),
        entry_sha256=entry_sha, prefix_check="OK", forensic_copy=None,
        exit_code=0, status="appended")
    return _finish_with_receipt(receipt_path, receipt, 0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--log", required=True)
    ap.add_argument("--entry-file", required=True)
    ap.add_argument("--backup-dir", default=None)
    ap.add_argument("--profile", choices=["internal-backup", "public-publish"], default="internal-backup")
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

    if C.denylist_matches(args.log, deny_patterns) or C.denylist_matches(log, deny_patterns) or not os.path.isfile(log):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="log refused", exit_code=6))
        return 6
    if _is_sealed_by_sums(log):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="log is sealed by SHA256SUMS", exit_code=6))
        return 6

    entry_bytes, entry_rc = _read_and_validate_entry(entry, args.entry_file, deny_patterns)
    if entry_rc is not None or entry_bytes is None:
        return entry_rc if entry_rc is not None else 2
    entry_sha = C.sha256_bytes(entry_bytes)

    scan_rc = _scan_entry_snapshot(entry_bytes, args.profile)
    if scan_rc is not None:
        return scan_rc

    n = next_backup_n(log, backup_dir)
    backup = os.path.join(backup_dir, f"{os.path.basename(log)}.pre-append{n}")
    if os.path.exists(backup):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=f"backup exists: {backup}", exit_code=4))
        return 4

    if args.dry_run:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="dry-run", backup_planned=backup,
                                   backup_n=n, exit_code=0))
        return 0

    if os.path.exists(backup_dir) and not os.path.isdir(backup_dir):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"--backup-dir is not a directory: {backup_dir}",
                                   journal_modified=False, exit_code=2))
        return 2
    receipt_path, rec_rc = _reserve_receipt_path(args.receipt_dir)
    if rec_rc is not None:
        return rec_rc

    try:
        os.makedirs(backup_dir, exist_ok=True)
    except OSError as exc:
        _cleanup_reserved(receipt_path)
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"cannot create --backup-dir: {exc.__class__.__name__}",
                                   journal_modified=False, exit_code=2))
        return 2
    return _backup_and_append(log, backup_dir, backup, n, entry_bytes, entry_sha, receipt_path)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except C.NoClobberError as exc:
        sys.stderr.write(f"no-clobber refusal: {exc.message}\n")
        sys.exit(C.NoClobberError.exit_code)
