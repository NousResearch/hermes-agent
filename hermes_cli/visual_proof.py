"""Before-and-after visual proof bound to the revision it was captured on.

Visual comparison plugins (Visual Oracle, Visual Gate, ...) write a ``report.json`` per check:
a verdict, changed regions, masks and the viewport that produced the render. This module reads
those reports as plain JSON (it never imports plugin code), and ``attach`` stamps one with the
checkout's HEAD SHA, a fingerprint of the uncommitted tree and the test step it proves. The
receipt lives inside the repository's git dir, so attaching proof never dirties the tree it
fingerprints. ``read`` recomputes the SHA and fingerprint and marks each receipt current or
stale, so a later code change invalidates the proof instead of leaving an old PASS on screen.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from hermes_cli.web_git import _git, _git_line

_STORE_DIR = "hermes-visual-proof"
_REPORT_MAX_BYTES = 4 * 1024 * 1024
_UNTRACKED_MAX_FILES = 500
_UNTRACKED_MAX_BYTES = 8 * 1024 * 1024
_REGION_CAP = 50

# A plugin verdict mapped onto what Review shows. Anything unknown is inconclusive: an
# unreadable verdict must never render as a match.
_OUTCOMES = {
    "pass": "match",
    "passed": "match",
    "ok": "match",
    "fail": "changed",
    "failed": "changed",
    "review": "inconclusive",
}


def _git_dir(cwd: str) -> Path | None:
    out = _git_line(cwd, ["rev-parse", "--absolute-git-dir"])
    return Path(out) if out else None


def _head(cwd: str) -> str | None:
    return _git_line(cwd, ["rev-parse", "--verify", "HEAD"]) or None


def tree_fingerprint(cwd: str) -> str:
    """Hash of every uncommitted change (staged, unstaged and untracked content) against HEAD.

    A clean checkout always has the same fingerprint; editing, staging or adding any file
    changes it.
    """
    digest = hashlib.sha256()
    _, diff, _ = _git(cwd, ["diff", "HEAD", "--binary", "--no-color", "--no-ext-diff", "--no-renames"])
    digest.update(diff.encode("utf-8", "replace"))
    _, raw, _ = _git(cwd, ["ls-files", "--others", "--exclude-standard", "-z"])
    root = Path(_git_line(cwd, ["rev-parse", "--show-toplevel"]) or cwd)
    for rel in sorted(p for p in raw.split("\0") if p)[:_UNTRACKED_MAX_FILES]:
        digest.update(b"\0untracked\0" + rel.encode("utf-8", "replace") + b"\0")
        try:
            with open(root / rel, "rb") as fh:
                digest.update(fh.read(_UNTRACKED_MAX_BYTES))
        except OSError:
            digest.update(b"<unreadable>")
    return digest.hexdigest()


def _rect(value: Any) -> list[float] | None:
    """``[x, y, w, h]`` from a bbox list or an ``{x, y, w|width, h|height}`` / ``{bbox}`` object."""
    if isinstance(value, dict):
        if "bbox" in value:
            return _rect(value["bbox"])
        try:
            return [float(value["x"]), float(value["y"]),
                    float(value.get("w", value.get("width"))), float(value.get("h", value.get("height")))]
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(value, (list, tuple)) and len(value) == 4:
        try:
            return [float(v) for v in value]
        except (TypeError, ValueError):
            return None
    return None


def _viewport(report: dict) -> dict | None:
    for holder in (report, report.get("capture"), report.get("current"), report.get("meta")):
        if not isinstance(holder, dict):
            continue
        vp = holder.get("viewport")
        if isinstance(vp, dict) and vp.get("width") and vp.get("height"):
            return {"width": int(vp["width"]), "height": int(vp["height"])}
        if isinstance(vp, (list, tuple)) and len(vp) == 2:
            return {"width": int(vp[0]), "height": int(vp[1])}
        if isinstance(vp, str) and (m := re.fullmatch(r"(\d+)\s*[x×]\s*(\d+)", vp.strip())):
            return {"width": int(m[1]), "height": int(m[2])}
    return None


def _masks(report: dict) -> list[dict]:
    raw = report.get("masks")
    if raw is None and isinstance(report.get("capture"), dict):
        raw = report["capture"].get("masks") or report["capture"].get("mask_report")
    out: list[dict] = []
    for item in raw if isinstance(raw, list) else []:
        rect = _rect(item)
        selector = item.get("selector") if isinstance(item, dict) else item if isinstance(item, str) else None
        if rect or selector:
            out.append({"rect": rect, "selector": selector})
    return out


def normalize_report(report: dict) -> dict:
    """The fields Review shows, read from a plugin's report without knowing which plugin wrote it."""
    verdict = str(report.get("status") or report.get("verdict") or "").strip()
    outcome = _OUTCOMES.get(verdict.lower(), "inconclusive")
    if report.get("error"):
        outcome = "inconclusive"
    regions = [r for r in (_rect(x) for x in report.get("regions") or []) if r][:_REGION_CAP]
    reasons = [str(r) for r in report.get("reasons") or [] if r]
    if report.get("error"):
        reasons.insert(0, str(report["error"]))
    artifacts = report.get("artifacts")
    if not isinstance(artifacts, dict):
        artifacts = {}
    return {
        "baseline": str(report.get("name") or report.get("baseline") or ""),
        "verdict": verdict.upper() or "UNKNOWN",
        "outcome": outcome,
        "changed_pct": report.get("changed_pct"),
        "regions": regions,
        "masks": _masks(report),
        "viewport": _viewport(report),
        "reasons": reasons[:10],
        "diff_image": str(artifacts.get("diff") or "") or None,
    }


def _receipt_id(baseline: str, step: str, viewport: dict | None) -> str:
    vp = f"{viewport['width']}x{viewport['height']}" if viewport else ""
    return hashlib.sha256(f"{baseline}\0{step}\0{vp}".encode()).hexdigest()[:12]


def attach(cwd: str, report_path: str, *, step: str, baseline: str | None = None,
           viewport: str | None = None) -> dict:
    """Bind a comparison report to the current checkout and store it as a receipt.

    Re-attaching the same baseline, step and viewport replaces the earlier receipt.
    """
    git_dir = _git_dir(cwd)
    head = _head(cwd)
    if git_dir is None or head is None:
        raise ValueError("visual proof needs a git checkout with at least one commit")
    path = Path(report_path).expanduser()
    if path.stat().st_size > _REPORT_MAX_BYTES:
        raise ValueError(f"report is larger than {_REPORT_MAX_BYTES} bytes")
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(report, dict):
        raise ValueError("report must be a JSON object")
    receipt = normalize_report(report)
    if baseline:
        receipt["baseline"] = baseline
    if viewport:
        receipt["viewport"] = _viewport({"viewport": viewport})
    receipt.update(
        id=_receipt_id(receipt["baseline"], step, receipt["viewport"]),
        step=step,
        sha=head,
        fingerprint=tree_fingerprint(cwd),
        attached_at=time.time(),
        report=str(path.resolve()),
    )
    store = git_dir / _STORE_DIR
    store.mkdir(parents=True, exist_ok=True)
    (store / f"{receipt['id']}.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt


def read(cwd: str) -> dict:
    """Every receipt for this checkout, each marked current or stale against HEAD + the tree."""
    git_dir = _git_dir(cwd)
    store = git_dir / _STORE_DIR if git_dir else None
    if store is None or not store.is_dir():
        return {"receipts": [], "summary": _summary([])}
    head = _head(cwd)
    fingerprint = tree_fingerprint(cwd)
    receipts = []
    for file in sorted(store.glob("*.json")):
        try:
            receipt = json.loads(file.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(receipt, dict):
            continue
        if receipt.get("sha") != head:
            receipt["stale"] = "commit"
        elif receipt.get("fingerprint") != fingerprint:
            receipt["stale"] = "worktree"
        else:
            receipt["stale"] = None
        receipts.append(receipt)
    receipts.sort(key=lambda r: (str(r.get("step")), str(r.get("baseline"))))
    return {"receipts": receipts, "summary": _summary(receipts)}


def _summary(receipts: list[dict]) -> dict:
    current = [r for r in receipts if not r.get("stale")]
    counts = {k: sum(1 for r in current if r.get("outcome") == k) for k in ("match", "changed", "inconclusive")}
    return {**counts, "stale": len(receipts) - len(current), "total": len(receipts)}


def clear(cwd: str) -> int:
    git_dir = _git_dir(cwd)
    store = git_dir / _STORE_DIR if git_dir else None
    removed = 0
    for file in store.glob("*.json") if store and store.is_dir() else []:
        file.unlink(missing_ok=True)
        removed += 1
    return removed


# ── CLI ────────────────────────────────────────────────────────────────────────


def _print_receipt(r: dict) -> None:
    vp = r.get("viewport")
    vp_text = f"{vp['width']}x{vp['height']}" if vp else "viewport unknown"
    state = {"commit": "STALE (new commit)", "worktree": "STALE (files changed)"}.get(r.get("stale") or "", "current")
    print(f"  {r.get('outcome', '?'):<12} {r.get('step')} · {r.get('baseline') or '-'} · {vp_text} · "
          f"{len(r.get('regions') or [])} region(s) · {state}")


def _cmd_attach(args) -> int:
    try:
        receipt = attach(args.cwd, args.report, step=args.step, baseline=args.baseline, viewport=args.viewport)
    except (OSError, ValueError) as exc:
        print(f"visual proof not attached: {exc}")
        return 1
    if args.json:
        print(json.dumps(receipt, indent=2))
    else:
        print(f"Attached to {receipt['sha'][:12]}:")
        _print_receipt({**receipt, "stale": None})
    return 0


def _cmd_list(args) -> int:
    data = read(args.cwd)
    if args.json:
        print(json.dumps(data, indent=2))
        return 0
    if not data["receipts"]:
        print("No visual proof attached to this checkout.")
        return 0
    for receipt in data["receipts"]:
        _print_receipt(receipt)
    return 0


def _cmd_clear(args) -> int:
    print(f"Removed {clear(args.cwd)} receipt(s).")
    return 0


def register_cli(parser) -> None:
    parser.add_argument("--cwd", default=".", help="Checkout the proof belongs to (default: current directory)")
    parser.set_defaults(func=_cmd_list, json=False)
    sub = parser.add_subparsers(dest="visual_proof_action")
    p_attach = sub.add_parser("attach", help="Bind a comparison report.json to the current checkout")
    p_attach.add_argument("report", help="Path to a visual comparison report.json")
    p_attach.add_argument("--step", required=True, help="Test step this capture proves (e.g. 'checkout page')")
    p_attach.add_argument("--baseline", default=None, help="Approved baseline name (default: from the report)")
    p_attach.add_argument("--viewport", default=None, help="WIDTHxHEIGHT when the report does not record it")
    p_attach.add_argument("--json", action="store_true")
    p_attach.set_defaults(func=_cmd_attach)
    p_list = sub.add_parser("list", help="Show attached proof and whether it is still current")
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=_cmd_list)
    p_clear = sub.add_parser("clear", help="Remove every receipt for this checkout")
    p_clear.set_defaults(func=_cmd_clear)
