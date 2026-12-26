#!/usr/bin/env python3
"""preflight_scan.py — secret and public-safety pre-flight scanner.

Shared secret rule set. Never opens a denylisted file. Never echoes a matched secret value:
each hit is emitted only as path:line, rule_id, and hit_count.

Profiles:
  internal-backup  — always-enforced secret rules.
  public-publish   — strict superset adding public-safety rules.

Exit codes:
  0 clean | 1 scanner error | 2 secret/credential hit | 3 public-safety hit on
  public-publish | 4 denylisted file skipped (warning). Precedence 1,2,3,4,0.

Invoke: PYTHONDONTWRITEBYTECODE=1 python3 -B preflight_scan.py <path>...
        --profile internal-backup|public-publish [--denylist F] [--rules F]
        [--allowlist F] [--receipt-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C  # noqa: E402

SKILL = "journal-append-only"
STAGE = "scan"
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DENYLIST = os.path.join(HERE, "..", "references", "denylist.json")
DEFAULT_RULES = {
    "internal-backup": os.path.join(HERE, "..", "references", "rules_internal_backup.json"),
    "public-publish": os.path.join(HERE, "..", "references", "rules_public_publish.json"),
}


def load_json(path: str) -> dict:
    with open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def shannon_entropy(run: str) -> float:
    if not run:
        return 0.0
    counts: dict[str, int] = {}
    for ch in run:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(run)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def scan_line(line: str, rules: list[dict], terms: dict) -> list[dict]:
    """Return hit dicts {rule_id, hit_count}; never the matched value."""
    hits = []
    for rule in rules:
        count = 0
        if rule["type"] == "regex":
            count = len(re.findall(rule["pattern"], line))
        elif rule["type"] == "entropy":
            token_re = re.compile("[" + rule["token_chars"] + "]{%d,}" % rule["min_len"])
            for run in token_re.findall(line):
                if shannon_entropy(run) >= rule["min_entropy"]:
                    count += 1
        elif rule["type"] == "terms":
            for term in terms.get(rule["terms_key"], []):
                if term and term in line:
                    count += 1
        if count:
            hits.append({"rule_id": rule["id"], "hit_count": count})
    return hits


def iter_targets(paths: list[str]) -> list[str]:
    """Expand targets to regular files in LC_ALL=C order; skip symlink escapes."""
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs.sort()
                for name in sorted(files):
                    full = os.path.join(root, name)
                    if os.path.islink(full):
                        real = os.path.realpath(full)
                        if not real.startswith(os.path.realpath(p) + os.sep):
                            continue
                    out.append(full)
        else:
            out.append(p)
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--profile", required=True, choices=["internal-backup", "public-publish"])
    ap.add_argument("--denylist", default=None)
    ap.add_argument("--rules", default=None)
    ap.add_argument("--allowlist", default=None)
    ap.add_argument("--receipt-dir", default=None)
    args = ap.parse_args(argv)

    try:
        deny_patterns = C.load_denylist(args.denylist or DEFAULT_DENYLIST)
    except C.DenylistError as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error",
                                   error=f"denylist unavailable, refusing to continue: {exc.message}",
                                   exit_code=2))
        return 2
    try:
        rules_path = args.rules or DEFAULT_RULES[args.profile]
        rules_doc = load_json(rules_path)
        rules = rules_doc["rules"]
        terms: dict = {}
        if rules_doc.get("terms_file"):
            terms = load_json(os.path.join(os.path.dirname(rules_path), rules_doc["terms_file"]))
        allowlist: dict = {}
        if args.allowlist:
            allowlist = load_json(args.allowlist)
    except (OSError, ValueError, KeyError) as exc:
        C.emit_json(C.make_receipt(SKILL, STAGE, status="error", error=str(exc), exit_code=1))
        return 1

    hits: list[dict] = []
    allowlisted: list[dict] = []
    denylisted_skipped: list[str] = []
    binary_not_scanned: list[str] = []
    files_scanned = 0
    scanner_error = None

    for path in iter_targets(args.paths):
        pat = C.denylist_matches(path, deny_patterns)
        if pat:
            denylisted_skipped.append(path)
            continue
        try:
            with open(path, "rb") as fh:
                raw = fh.read()
        except OSError as exc:
            scanner_error = f"unreadable: {path}: {exc}"
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            binary_not_scanned.append(path)
            continue
        files_scanned += 1
        file_sha = C.sha256_bytes(raw)
        for lineno, line in enumerate(text.splitlines(), start=1):
            for hit in scan_line(line, rules, terms):
                entry = {"path": path, "line": lineno, "rule_id": hit["rule_id"],
                         "hit_count": hit["hit_count"]}
                entry_key = (path, lineno, hit["rule_id"])
                allowed = any(
                    a.get("path") == path and a.get("line_number") == lineno
                    and a.get("rule_id") == hit["rule_id"]
                    and a.get("file_sha256") == file_sha
                    for a in allowlist.get("entries", [])
                )
                if allowed:
                    allowlisted.append(entry)
                else:
                    hits.append(entry)

    secret_hits = [h for h in hits if next(r for r in rules if r["id"] == h["rule_id"])["class"] == "secret"]
    public_hits = [h for h in hits if next(r for r in rules if r["id"] == h["rule_id"])["class"] == "public"]

    if scanner_error is not None:
        exit_code = 1
    elif secret_hits:
        exit_code = 2
    elif public_hits and args.profile == "public-publish":
        exit_code = 3
    elif denylisted_skipped:
        exit_code = 4
    else:
        exit_code = 0

    hit_counts_by_rule: dict[str, int] = {}
    for h in hits:
        hit_counts_by_rule[h["rule_id"]] = hit_counts_by_rule.get(h["rule_id"], 0) + h["hit_count"]

    receipt = C.make_receipt(
        SKILL, STAGE,
        scanner_version="0.1.0",
        profile=args.profile,
        target_root=args.paths[0] if len(args.paths) == 1 else args.paths,
        files_scanned=files_scanned,
        denylisted_skipped=denylisted_skipped,
        binary_not_scanned=binary_not_scanned,
        hits=hits,
        allowlisted=allowlisted,
        hit_counts_by_rule=hit_counts_by_rule,
        exit_code=exit_code,
        status="error" if scanner_error else ("hit" if hits else "clean"),
        error=scanner_error,
        denylist_sha256=C.sha256_file(args.denylist or DEFAULT_DENYLIST),
        rules_sha256=C.sha256_file(rules_path),
        allowlist_sha256=C.sha256_file(args.allowlist) if args.allowlist else None,
    )
    C.emit_json(receipt)

    if args.receipt_dir:
        try:
            stamp = C.now_utc().strftime("%Y%m%dT%H%M%SZ")
            if os.path.exists(args.receipt_dir) and not os.path.isdir(args.receipt_dir):
                sys.stderr.write(f"usage error: --receipt-dir is not a directory: {args.receipt_dir}\n")
                return 2
            os.makedirs(args.receipt_dir, exist_ok=True)
            C.write_new_text(os.path.join(args.receipt_dir, f"{SKILL}_{stamp}_scan.receipt.json"),
                             json.dumps(receipt, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
        except C.NoClobberError:
            raise
        except C.SkillError as exc:
            sys.stderr.write(f"receipt not written: {exc.message}\n")
    return exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except C.NoClobberError as exc:
        sys.stderr.write(f"no-clobber refusal: {exc.message}\n")
        sys.exit(C.NoClobberError.exit_code)