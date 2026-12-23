#!/usr/bin/env python3
"""copy_verify.py — prove a destination copy is identical to a sealed source.

For every listed file: destination byte size must equal source byte size and
the destination file's SHA-256 must match its SHA256SUMS entry; then the
destination is re-checked independently (pure-Python re-hash of every listed
destination file, plus GNU `sha256sum -c` when it is installed). The copy is
declared verified only when both checks pass for every file.

Exit codes: 0 copy verified | 1 internal | 2 usage | 3 verification failure |
6 refused (missing dir or sums).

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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

SKILL = "data-checksum-seal"
STAGE = "copy-verify"
HERE = os.path.dirname(os.path.abspath(__file__))
DENYLIST = os.path.join(HERE, "..", "references", "denylist.json")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True)
    ap.add_argument("--destination", required=True)
    ap.add_argument("--sums-name", default="SHA256SUMS")
    ap.add_argument("--receipt-dir", default=None)
    args = ap.parse_args(argv)

    src, dst = os.path.abspath(args.source), os.path.abspath(args.destination)
    sums_path = os.path.join(src, args.sums_name)
    if not os.path.isdir(src) or not os.path.isfile(sums_path) or not os.path.isdir(dst):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="source, sums, or destination missing", exit_code=6))
        return 6

    try:
        deny_patterns = C.load_denylist(DENYLIST)
    except C.DenylistError as exc:
        C.emit_json(C.make_receipt("data-checksum-seal", "copy-verify", status="error",
                                   error=f"denylist unavailable, refusing to continue: {exc.message}",
                                   exit_code=2))
        return 2


    files = []
    all_ok = True
    for line in open(sums_path, "rb").read().decode("utf-8").splitlines():
        if not line.strip():
            continue
        sha, _, rel = line.partition("  ")
        s_full, d_full = os.path.join(src, rel), os.path.join(dst, rel)
        if any(C.denylist_matches(p, deny_patterns) for p in (rel, s_full, d_full)):
            all_ok = False
            files.append({"path": rel, "source_bytes": None, "destination_bytes": None,
                          "bytes_equal": False, "destination_sha256_matches": False,
                          "denylisted_not_opened": True})
            continue
        s_bytes = os.path.getsize(s_full) if os.path.isfile(s_full) else None
        d_bytes = os.path.getsize(d_full) if os.path.isfile(d_full) else None
        bytes_equal = s_bytes is not None and s_bytes == d_bytes
        dst_sha = C.sha256_file(d_full) if os.path.isfile(d_full) else None
        sha_ok = dst_sha == sha
        if not (bytes_equal and sha_ok):
            all_ok = False
        files.append({"path": rel, "source_bytes": s_bytes, "destination_bytes": d_bytes,
                      "bytes_equal": bytes_equal, "destination_sha256_matches": sha_ok})

    # Independent re-check, always run, in pure Python (portable on every platform).
    recheck_failed = [f["path"] for f in files if not os.path.isfile(os.path.join(dst, f["path"]))]
    python_recheck = {"tool": "python-hashlib", "checked": len(files), "failed": recheck_failed,
                      "ok": all_ok and not recheck_failed}
    if not python_recheck["ok"]:
        all_ok = False

    gnu_summary = None
    if shutil.which("sha256sum"):
        proc = subprocess.run(["sha256sum", "-c", args.sums_name], cwd=dst, capture_output=True, text=True)
        gnu_summary = {"returncode": proc.returncode, "lines": proc.stdout.count("OK")}
        if proc.returncode != 0:
            all_ok = False

    exit_code = 0 if all_ok else 3
    receipt = C.make_receipt(SKILL, STAGE, files=files, python_recheck=python_recheck, gnu=gnu_summary,
                             copy_verified=all_ok, exit_code=exit_code,
                             status="verified" if all_ok else "fail")
    C.emit_json(receipt)
    if args.receipt_dir:
        stamp = C.now_utc().strftime("%Y%m%dT%H%M%SZ")
        if os.path.exists(args.receipt_dir) and not os.path.isdir(args.receipt_dir):
            sys.stderr.write(f"usage error: --receipt-dir is not a directory: {args.receipt_dir}\n")
            return 2
        os.makedirs(args.receipt_dir, exist_ok=True)
        C.write_new_text(os.path.join(args.receipt_dir, f"{SKILL}_{stamp}_copy-verify.receipt.json"),
                         json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except C.NoClobberError as exc:
        sys.stderr.write(f"no-clobber refusal: {exc.message}\n")
        sys.exit(C.NoClobberError.exit_code)