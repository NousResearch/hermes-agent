#!/usr/bin/env python3
"""seal_bundle.py — seal a folder with a SHA256SUMS manifest plus byte/line companion.

Writes MANIFEST_bytes_lines.json and MANIFEST_bytes_lines.md first, then
SHA256SUMS over every file including the manifests. SHA256SUMS never lists
itself. Paths are always relative to the bundle root. LC_ALL=C byte order.
Refuses to clobber. Denylisted files are never opened (exit 6 unless excluded).

Exit codes: 0 sealed | 1 internal | 2 usage | 3 verification failure |
4 no-clobber | 6 refused (missing dir or denylisted file).

Invoke: PYTHONDONTWRITEBYTECODE=1 python3 -B seal_bundle.py --bundle <dir>
        [--sums-name SHA256SUMS] [--exclude <glob>]... [--exclude-file <path>]
        [--line-count-ext .md,.txt,...] [--cross-check] [--receipt-dir <dir>]
        [--dry-run]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C

SKILL = "data-checksum-seal"
STAGE = "seal"
HERE = os.path.dirname(os.path.abspath(__file__))
DENYLIST = os.path.join(HERE, "..", "references", "denylist.json")
DEFAULT_LINE_EXT = ".md,.txt,.jsonl,.csv,.tsv,.json,.log"
SUBPROCESS_TIMEOUT_S = 300


def walk_bundle(bundle: str) -> list[str]:
    rels: list[str] = []
    for root, dirs, files in os.walk(bundle):
        dirs.sort()
        for dname in dirs:
            dfull = os.path.join(root, dname)
            if os.path.islink(dfull):
                drel = os.path.relpath(dfull, bundle).replace("\\", "/")
                raise C.UsageError(f"symbolic link directory inside bundle: {drel}")
        for name in files:
            full = os.path.join(root, name)
            rel = os.path.relpath(full, bundle)
            if "\n" in rel or "\r" in rel or "\\" in rel:
                raise C.UsageError(f"file name contains newline, carriage return, or backslash: {rel!r}")
            rels.append(rel)
    return sorted(rels, key=lambda r: r.encode("utf-8", "surrogateescape"))


def _load_extra_excludes(exclude_file: str | None, deny_patterns: list[str]) -> tuple[list[str], int | None]:
    if not exclude_file:
        return [], None
    abs_exc = os.path.abspath(exclude_file)
    if C.denylist_matches(exclude_file, deny_patterns) or C.denylist_matches(abs_exc, deny_patterns):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="exclude file is denylisted", exit_code=6))
        return [], 6
    try:
        with open(abs_exc, "rb") as fh:
            raw = fh.read().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=f"cannot read exclude file: {exc}", exit_code=2))
        return [], 2
    return [ln.strip() for ln in raw.splitlines() if ln.strip()], None


def _collect_entries(
    bundle: str,
    rels: list[str],
    sums_name: str,
    excludes: list[str],
    deny_patterns: list[str],
    line_exts: tuple[str, ...],
) -> tuple[list[dict], list[str], list[str]]:
    entries: list[dict] = []
    excluded: list[str] = []
    denied: list[str] = []
    for rel in rels:
        if rel == sums_name:
            continue
        if any(fnmatch.fnmatch(rel, g) for g in excludes):
            excluded.append(rel)
            continue
        if C.denylist_matches(rel, deny_patterns):
            denied.append(rel)
            continue
        full = os.path.join(bundle, rel)
        if os.path.islink(full):
            raise C.UsageError(f"symbolic link inside bundle: {rel}")
        size = os.path.getsize(full)
        sha = C.sha256_file(full)
        lines = None
        if rel.endswith(line_exts):
            with open(full, "rb") as fh:
                lines = sum(1 for _ in fh)
        entries.append({"path": rel, "bytes": size, "lines": lines, "sha256": sha})
    return entries, excluded, denied


def _cross_check(bundle: str, sums_name: str, sums_text: str) -> tuple[bool, str]:
    gnu_ok = True
    for ln in sums_text.splitlines():
        want, _, rel = ln.partition("  ")
        if C.sha256_file(os.path.join(bundle, rel)) != want:
            gnu_ok = False
    tool = "python-hashlib"
    if shutil.which("sha256sum"):
        try:
            proc = subprocess.run(
                ["sha256sum", "-c", sums_name],
                cwd=bundle,
                capture_output=True,
                text=True,
                check=False,
                timeout=SUBPROCESS_TIMEOUT_S,
            )
            gnu_ok = gnu_ok and proc.returncode == 0
        except subprocess.TimeoutExpired:
            gnu_ok = False
        tool = "python-hashlib+sha256sum"
    return gnu_ok, tool


def _write_receipt_if_requested(receipt_dir: str | None, receipt: dict) -> int:
    if not receipt_dir:
        return 0
    stamp = C.now_utc().strftime("%Y%m%dT%H%M%SZ")
    os.makedirs(receipt_dir, exist_ok=True)
    C.write_new_text(
        os.path.join(receipt_dir, f"{SKILL}_{stamp}_seal.receipt.json"),
        json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n",
    )
    return 0


def _build_manifests(entries: list[dict], excluded: list[str]) -> tuple[dict, str, str]:
    manifest = {
        "schema_version": C.SCHEMA_VERSION,
        "skill": SKILL,
        "stage": STAGE,
        "file_count": len(entries),
        "total_bytes": sum(e["bytes"] for e in entries),
        "exclusions": excluded,
        "files": entries,
    }
    manifest_json = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    md_rows = ["# Byte and line manifest", ""]
    for e in entries:
        lstr = e["lines"] if e["lines"] is not None else "n/a"
        md_rows.append(f"- {e['path']}: bytes={e['bytes']} lines={lstr} sha256={e['sha256']}")
    md_rows += ["", f"exclusions: {excluded}", f"file_count: {len(entries)}", f"total_bytes: {manifest['total_bytes']}"]
    return manifest, manifest_json, "\n".join(md_rows) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--sums-name", default="SHA256SUMS")
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--exclude-file", default=None)
    ap.add_argument("--line-count-ext", default=DEFAULT_LINE_EXT)
    ap.add_argument("--cross-check", action="store_true")
    ap.add_argument("--receipt-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    bundle = os.path.abspath(args.bundle)
    if not os.path.isdir(bundle):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="bundle missing or not a directory", exit_code=6))
        return 6

    try:
        deny_patterns = C.load_denylist(DENYLIST)
    except C.DenylistError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"denylist unavailable, refusing to continue: {exc.message}",
                                   exit_code=2))
        return 2

    sums_path = os.path.join(bundle, args.sums_name)
    if C.denylist_matches(args.sums_name, deny_patterns) or C.denylist_matches(sums_path, deny_patterns):
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="sums file is denylisted", exit_code=6))
        return 6

    extra_excludes, err_rc = _load_extra_excludes(args.exclude_file, deny_patterns)
    if err_rc is not None:
        return err_rc

    if args.receipt_dir and not args.dry_run and os.path.exists(args.receipt_dir) and not os.path.isdir(args.receipt_dir):
        sys.stderr.write(f"usage error: --receipt-dir is not a directory: {args.receipt_dir}\n")
        return 2

    line_exts = tuple(e.strip() for e in args.line_count_ext.split(",") if e.strip())
    manifest_json_path = os.path.join(bundle, "MANIFEST_bytes_lines.json")
    manifest_md_path = os.path.join(bundle, "MANIFEST_bytes_lines.md")

    try:
        rels = walk_bundle(bundle)
        entries, excluded, denied = _collect_entries(
            bundle, rels, args.sums_name, args.exclude + extra_excludes, deny_patterns, line_exts
        )
        if denied:
            C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                       error="denylisted files present, not hashed", denied=denied, exit_code=6))
            return 6

        sums_lines = [f"{e['sha256']}  {e['path']}" for e in entries]
        manifest, manifest_json, manifest_md = _build_manifests(entries, excluded)

        if args.dry_run:
            C.emit_json(C.make_receipt(
                SKILL, STAGE, status="dry-run", dry_run=True,
                sums_preview=sums_lines, manifest_files=[manifest_json_path, manifest_md_path],
                file_count=len(entries), exit_code=0))
            return 0

        if os.path.exists(sums_path) or os.path.exists(manifest_json_path) or os.path.exists(manifest_md_path):
            C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error="output already exists", exit_code=4))
            return 4

        C.write_new_text(manifest_json_path, manifest_json)
        C.write_new_text(manifest_md_path, manifest_md)
        sums_lines += [
            f"{C.sha256_file(manifest_json_path)}  MANIFEST_bytes_lines.json",
            f"{C.sha256_file(manifest_md_path)}  MANIFEST_bytes_lines.md",
        ]
        sums_lines.sort(key=lambda ln: ln.split("  ", 1)[1].encode("utf-8", "surrogateescape"))
        sums_text = "\n".join(sums_lines) + "\n"
        C.write_new_text(sums_path, sums_text)

        gnu_ok, cross_check_tool = _cross_check(bundle, args.sums_name, sums_text) if args.cross_check else (None, None)

        receipt = C.make_receipt(
            SKILL, STAGE, status="sealed", sums_path=sums_path,
            sums_sha256=C.sha256_file(sums_path), file_count=len(entries),
            total_bytes=manifest["total_bytes"], exclusions=excluded, gnu_cross_check=gnu_ok,
            cross_check_tool=cross_check_tool, exit_code=0)
        C.emit_json(receipt)
        return _write_receipt_if_requested(args.receipt_dir, receipt)
    except C.SkillError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=exc.message, exit_code=exc.exit_code))
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
