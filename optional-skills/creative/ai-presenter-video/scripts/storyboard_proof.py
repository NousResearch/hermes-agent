#!/usr/bin/env python3
"""Proof a narrated recap storyboard against its source report before generation.

Deterministic and offline: no network, no credentials, no paid calls.

Source report: a Markdown/text file whose fact lines look like
``- [hotel] Hotel Arts Barcelona, nights 2-4``. Each ``[id]`` is a source fact.

Storyboard (``storyboard.json`` next to ``job.json``)::

    {"source": "source.md",
     "words_per_second": 2.5,
     "scenes": [{"id": "s2", "facts": ["hotel"], "duration_s": 6,
                 "caption": "Nights 2-4: Hotel Arts",
                 "narration": "We checked in to Hotel Arts for three nights.",
                 "visual": {"path": "media/hotel.jpg", "rights_confirmed": true,
                            "depicts": "Hotel Arts Barcelona"}}]}

Commands (all take the storyboard path):

    check   validate, write qa/reports/storyboard_proof.{json,md}; exit 1 on errors
    approve record review approval pinned to the current source fact hashes
    reject  record a rejection (generation stays blocked; nothing is spent)
    gate    exit 0 only when approved, error-free and not stale
    static  write outputs/recap_static.html (no-generation alternative)
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

FACT_LINE = re.compile(r"^\s*[-*]\s*\[([A-Za-z0-9_.-]+)\]\s*(.+?)\s*$")
DEFAULT_WPS = 2.5
NARRATION_SLACK = 1.10


def parse_facts(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in text.splitlines():
        match = FACT_LINE.match(line)
        if match:
            facts[match.group(1)] = match.group(2)
    return facts


def fact_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def load_board(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_facts(board: dict[str, Any], base: Path) -> dict[str, str]:
    source = base / str(board.get("source", ""))
    if not board.get("source") or not source.is_file():
        raise SystemExit(f"ERROR: source report not found: {source}")
    return parse_facts(source.read_text(encoding="utf-8-sig"))


def visual_status(visual: dict[str, Any], base: Path) -> dict[str, Any]:
    """A visual is real only when the file exists AND its rights are cleared."""
    raw = str(visual.get("path") or "")
    exists = bool(raw) and (base / raw).is_file()
    cleared = visual.get("rights_confirmed") is True
    depicts = str(visual.get("depicts") or "the subject")
    placeholder = not (exists and cleared)
    reason = "" if not placeholder else ("missing file" if not exists else "rights not confirmed")
    label = f"PLACEHOLDER - not a real image of {depicts} ({reason})" if placeholder else ""
    digest = None
    if not placeholder:
        with (base / raw).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": raw, "placeholder": placeholder, "reason": reason, "sha256": digest,
            "depicts": depicts, "label": label}


def positive_number(value: Any) -> float:
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return 0.0
    return number if math.isfinite(number) and number > 0 and not isinstance(value, bool) else 0.0


def scene_report(scene: dict[str, Any], facts: dict[str, str], approved: dict[str, Any],
                 wps: float, base: Path) -> dict[str, Any]:
    sid = str(scene.get("id") or "?")
    errors: list[str] = []
    cited = [str(f) for f in scene.get("facts") or []]
    if not cited:
        errors.append("cites no source fact (generic scene)")
    missing = [f for f in cited if f not in facts]
    errors += [f"cites unknown fact [{f}]" for f in missing]
    caption = str(scene.get("caption") or "").strip()
    if not caption:
        errors.append("caption text is empty")
    narration = str(scene.get("narration") or "").strip()
    words = len(narration.split())
    est = round(words / wps, 2) if wps > 0 else 0.0
    duration = positive_number(scene.get("duration_s"))
    if not narration:
        errors.append("narration is empty")
    elif duration <= 0:
        errors.append("duration_s must be positive")
    elif est > duration * NARRATION_SLACK:
        errors.append(f"narration needs ~{est}s but scene is {duration}s")
    hashes = {f: fact_hash(facts[f]) for f in cited if f in facts}
    pinned = approved.get(sid) or {}
    changed = sorted(f for f in cited if pinned and pinned.get(f) != hashes.get(f))
    return {"id": sid, "facts": {f: facts.get(f) for f in cited}, "fact_hashes": hashes,
            "caption": caption, "narration": narration, "narration_words": words,
            "narration_est_s": est, "duration_s": duration,
            "visual": visual_status(scene.get("visual") or {}, base),
            "stale": bool(changed), "stale_facts": changed, "errors": errors}


def build_report(board_path: Path) -> dict[str, Any]:
    board = load_board(board_path)
    base = board_path.parent
    facts = load_facts(board, base)
    review = board.get("review") or {}
    approved = review.get("fact_hashes") or {} if review.get("status") == "approved" else {}
    wps = positive_number(board.get("words_per_second", DEFAULT_WPS))
    scenes = [scene_report(s, facts, approved, wps, base) for s in board.get("scenes") or []]
    errors = [f"{s['id']}: {e}" for s in scenes for e in s["errors"]]
    if not wps:
        errors.append("words_per_second must be finite and positive")
    if not scenes:
        errors.append("storyboard has no scenes")
    ids = [s["id"] for s in scenes]
    if "?" in ids or len(set(ids)) != len(ids):
        errors.append("each scene requires a unique id")
    inputs = {k: v for k, v in board.items() if k != "review"}
    snapshot = [inputs, [s["visual"] for s in scenes]]
    digest = hashlib.sha256(json.dumps(snapshot, sort_keys=True).encode()).hexdigest()
    stale = [s["id"] for s in scenes if s["stale"]]
    if review.get("status") == "approved" and review.get("board_sha256") != digest:
        stale.append("storyboard or media")
    status = review.get("status") or "pending"
    return {"storyboard": board_path.name, "source": board.get("source"), "board_sha256": digest,
            "review_status": "stale" if status == "approved" and stale else status,
            "ok": not errors, "errors": errors, "stale_scenes": stale,
            "placeholders": [s["id"] for s in scenes if s["visual"]["placeholder"]],
            "narration_total_s": round(sum(s["narration_est_s"] for s in scenes), 2),
            "generation_allowed": status == "approved" and not errors and not stale,
            "scenes": scenes}


def render_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Recap storyboard proof - {report['review_status'].upper()}", "",
             f"Source: `{report['source']}`  |  narration ~{report['narration_total_s']}s  |  "
             f"generation allowed: **{report['generation_allowed']}**", ""]
    lines += [f"- ERROR {e}" for e in report["errors"]]
    lines += [f"- STALE {sid}: source changed since approval" for sid in report["stale_scenes"]]
    for scene in report["scenes"]:
        visual = scene["visual"]
        shown = visual["label"] or f"`{visual['path']}` (rights cleared)"
        lines += ["", f"## {scene['id']}{' (STALE)' if scene['stale'] else ''}",
                  "- Facts: " + "; ".join(f"[{k}] {v}" for k, v in scene["facts"].items()),
                  f"- Caption: {scene['caption']}",
                  f"- Narration ({scene['narration_words']} words, ~{scene['narration_est_s']}s"
                  f" of {scene['duration_s']}s): {scene['narration']}",
                  f"- Visual: {shown}"]
    return "\n".join(lines) + "\n"


def write_reports(board_path: Path, report: dict[str, Any]) -> None:
    reports = board_path.parent / "qa" / "reports"
    write_atomic(reports / "storyboard_proof.json", json.dumps(report, indent=2) + "\n")
    write_atomic(reports / "storyboard_proof.md", render_markdown(report))


def checked_path(board_path: Path) -> Path:
    return board_path.parent / "qa" / "reports" / "storyboard_checked.sha256"


def proof_digest(report: dict[str, Any]) -> str:
    inputs = [report["board_sha256"], [s["fact_hashes"] for s in report["scenes"]]]
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()


def cmd_check(board_path: Path) -> int:
    report = build_report(board_path)
    write_reports(board_path, report)
    write_atomic(checked_path(board_path), proof_digest(report) if report["ok"] else "")
    print(json.dumps({k: v for k, v in report.items() if k != "scenes"}, indent=2))
    return 0 if report["ok"] else 1


def set_review(board_path: Path, review: dict[str, Any]) -> None:
    board = load_board(board_path)
    review["at"] = datetime.now(UTC).isoformat(timespec="seconds")
    board["review"] = review
    write_atomic(board_path, json.dumps(board, indent=2, ensure_ascii=False) + "\n")


def cmd_approve(board_path: Path, note: str) -> int:
    report = build_report(board_path)
    if not report["ok"]:
        print("REFUSED: fix proof errors before approval:\n- " + "\n- ".join(report["errors"]),
              file=sys.stderr)
        return 1
    checked = checked_path(board_path)
    if not checked.is_file() or checked.read_text(encoding="utf-8") != proof_digest(report):
        print("REFUSED: run check and review the current proof before approval", file=sys.stderr)
        return 1
    pins = {s["id"]: s["fact_hashes"] for s in report["scenes"]}
    set_review(board_path, {"status": "approved", "note": note, "fact_hashes": pins,
                            "board_sha256": report["board_sha256"],
                            "placeholders_acknowledged": report["placeholders"]})
    return cmd_check(board_path)


def cmd_reject(board_path: Path, note: str) -> int:
    set_review(board_path, {"status": "rejected", "note": note})
    write_reports(board_path, build_report(board_path))
    checked_path(board_path).unlink(missing_ok=True)
    print("Rejected: no generation was requested; revise the storyboard and re-run check.")
    return 0


def cmd_gate(board_path: Path) -> int:
    report = build_report(board_path)
    write_reports(board_path, report)
    if report["generation_allowed"]:
        print("GATE OPEN: storyboard approved against the current source.")
        return 0
    reasons = report["errors"] + [f"{s}: stale" for s in report["stale_scenes"]]
    if report["review_status"] != "approved":
        reasons.append(f"review status is {report['review_status']}")
    print("GATE CLOSED - do not spend on generation:\n- " + "\n- ".join(reasons), file=sys.stderr)
    return 3


def scene_html(scene: dict[str, Any], base: Path) -> str:
    visual = scene["visual"]
    if visual["placeholder"]:
        media = f'<div class="ph">{html.escape(visual["label"])}</div>'
    else:
        src = (base / visual["path"]).resolve().as_uri()
        media = f'<img src="{html.escape(src)}" alt="{html.escape(visual["depicts"])}">'
    facts = "".join(f"<li>{html.escape(v or '')}</li>" for v in scene["facts"].values())
    return (f'<section>{media}<h2>{html.escape(scene["caption"])}</h2>'
            f'<p>{html.escape(scene["narration"])}</p><ul>{facts}</ul></section>')


def cmd_static(board_path: Path) -> int:
    report = build_report(board_path)
    base = board_path.parent
    body = "".join(scene_html(s, base) for s in report["scenes"])
    page = ("<!doctype html><meta charset='utf-8'><title>Recap</title><style>"
            "body{font-family:sans-serif;max-width:760px;margin:auto}section{margin:2em 0}"
            "img{max-width:100%}.ph{background:#ddd;border:3px dashed #900;padding:3em 1em;"
            "color:#900;font-weight:bold;text-align:center}</style>" + body)
    out = base / "outputs" / "recap_static.html"
    write_atomic(out, page)
    print(out)
    return 0 if report["ok"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["check", "approve", "reject", "gate", "static"])
    parser.add_argument("storyboard", type=Path)
    parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    board_path = args.storyboard.expanduser().resolve()
    if not board_path.is_file():
        print(f"ERROR: storyboard not found: {board_path}", file=sys.stderr)
        return 2
    handlers = {"check": lambda: cmd_check(board_path), "gate": lambda: cmd_gate(board_path),
                "static": lambda: cmd_static(board_path),
                "approve": lambda: cmd_approve(board_path, args.note),
                "reject": lambda: cmd_reject(board_path, args.note)}
    return handlers[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())
