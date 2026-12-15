#!/usr/bin/env python3
"""Meeting-local speaker names: rename an anonymous speaker once per recording.

Works inside a meeting workspace made by minutes.py and owns one extra file:

  speakers.json  transcript spans per recording (speaker and time kept when
                 the transcript has them) and the user's aliases, keyed by
                 recording, so "Speaker 2" in one recording never renames
                 "Speaker 2" in another.

minutes.json, share.json and notes.md are only read. `proposals` shows the
generated minutes with aliases applied and can write a corrected generated
JSON for `minutes.py refresh`, which keeps its own conflict checks. Names come
only from an explicit `rename`; nothing here reads audio or guesses who spoke.

Commands: ingest, rename, spans, proposals. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import sys
from pathlib import Path

MINUTES, SHARE, SPEAKERS = "minutes.json", "share.json", "speakers.json"
UNRESOLVED = ("", "unresolved")
_TS = r"\[?(\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)\]?"
# "[00:01:02] Speaker 2: text"; the time and the label are each optional.
_LINE = re.compile(rf"^\s*(?:{_TS}(?:\s*-->?\s*{_TS})?\s+)?"
                   r"(?:((?i:speaker|spk)[ _-]?\d+|[A-Z][\w.'-]*(?: [A-Z][\w.'-]*){0,2}):\s+)?(.+)$")


class Refused(Exception):
    """A user-visible refusal; exits 2 without changing state."""


def _read_json(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def label_key(label: str) -> str:
    """'SPEAKER_02', 'speaker 2' and 'Speaker 2' are the same diarization label."""
    text = re.sub(r"[\s_-]+", " ", str(label)).strip().lower()
    return re.sub(r"\d+", lambda m: str(int(m.group())), text)


def _seconds(value):
    if value is None or isinstance(value, (int, float)):
        return value
    parts = [float(p) for p in str(value).split(":")]
    return sum(p * 60 ** i for i, p in enumerate(reversed(parts)))


def _clock(value) -> str:
    if value is None:
        return "--:--:--"
    whole = int(value)
    return f"{whole // 3600:02d}:{whole % 3600 // 60:02d}:{whole % 60:02d}"


def _workspace(path: str) -> tuple[Path, dict]:
    ws = Path(path)
    cur = _read_json(ws / MINUTES, None)
    if cur is None:
        raise Refused(f"{ws} is not a meeting workspace (run minutes.py init)")
    return ws, cur


def _state(ws: Path) -> dict:
    state = _read_json(ws / SPEAKERS, {})
    state.setdefault("recordings", {})
    state.setdefault("aliases", {})
    return state


# --- ingest -----------------------------------------------------------------

def parse_transcript(path: Path) -> list[dict]:
    """Return spans {speaker, start, end, text}; speaker and times stay None when absent."""
    raw = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        data = json.loads(raw)
        segments = data.get("segments", []) if isinstance(data, dict) else data
        return [{"speaker": seg.get("speaker") or None, "start": _seconds(seg.get("start")),
                 "end": _seconds(seg.get("end")), "text": str(seg["text"]).strip()}
                for seg in segments if str(seg.get("text", "")).strip()]
    spans = []
    for line in raw.splitlines():
        match = _LINE.match(line)
        if not line.strip() or not match:
            continue
        start, end, speaker, text = match.groups()
        spans.append({"speaker": speaker, "start": _seconds(start), "end": _seconds(end), "text": text.strip()})
    return spans


def cmd_ingest(args) -> None:
    ws, _ = _workspace(args.workspace)
    state = _state(ws)
    if args.recording in state["recordings"] and not args.replace:
        raise Refused(f"recording {args.recording} is already ingested; pass --replace to re-read it")
    spans = parse_transcript(Path(args.transcript))
    if not spans:
        raise Refused(f"no transcript text found in {args.transcript}")
    # New diarization can assign the same numbers to different people.
    if args.replace and state["aliases"].pop(args.recording, None):
        print("Replacement clears prior speaker names for this recording; confirm them again.")
    state["recordings"][args.recording] = {"spans": spans, "revision": secrets.token_hex(8)}
    _write_json(ws / SPEAKERS, state)
    labels = sorted({s["speaker"] for s in spans if s["speaker"]}, key=label_key)
    print(f"ingested {len(spans)} span(s) for recording {args.recording}; "
          f"speakers: {', '.join(labels) or 'none labelled'}")
    for what, missing in (("speaker", "speaker"), ("time", "start")):
        count = sum(1 for s in spans if s[missing] is None)
        if count:
            print(f"  {count} span(s) have no {what} label (kept as-is, never guessed)")


# --- rename -----------------------------------------------------------------

def _labels(state: dict, recording: str) -> dict[str, str]:
    spans = state["recordings"].get(recording, {}).get("spans", [])
    return {label_key(s["speaker"]): s["speaker"] for s in spans if s["speaker"]}


def cmd_rename(args) -> None:
    ws, _ = _workspace(args.workspace)
    state = _state(ws)
    if args.recording not in state["recordings"]:
        raise Refused(f"no recording {args.recording}; ingested: {', '.join(state['recordings']) or 'none'}")
    labels = _labels(state, args.recording)
    aliases = state["aliases"].setdefault(args.recording, {})
    key = label_key(args.label)
    if key not in labels:  # also accept the current alias as the handle
        key = next((k for k, name in aliases.items() if name.lower() == args.label.lower()), key)
    if key not in labels:
        raise Refused(f"recording {args.recording} has no speaker {args.label!r}; "
                      f"labels there: {', '.join(labels.values()) or 'none'}")
    name = " ".join(args.name.split())
    if not name:
        raise Refused("the new name is empty")
    clash = [labels[k] for k, alias in aliases.items() if k != key and alias.lower() == name.lower()]
    if clash:
        raise Refused(f"{clash[0]} in {args.recording} is already named {name}; rename that one first")
    if label_key(name) == key:
        aliases.pop(key, None)
    else:
        aliases[key] = name
    _write_json(ws / SPEAKERS, state)
    count = sum(1 for s in state["recordings"][args.recording]["spans"] if s["speaker"] and label_key(s["speaker"]) == key)
    print(f"{args.recording}: {labels[key]} -> {name} ({count} span(s)); other recordings unchanged; "
          "minutes.json untouched (run proposals)")


# --- views ------------------------------------------------------------------

def _name(state: dict, recording: str, label: str) -> str:
    return state["aliases"].get(recording, {}).get(label_key(label), label)


def cmd_spans(args) -> None:
    ws, _ = _workspace(args.workspace)
    state = _state(ws)
    for recording, rec in state["recordings"].items():
        if args.recording and recording != args.recording:
            continue
        print(f"## {recording}")
        for span in rec["spans"]:
            who = "(no speaker)"
            if span["speaker"]:
                name = _name(state, recording, span["speaker"])
                who = name if name == span["speaker"] else f"{name} ({span['speaker']})"
            when = _clock(span["start"]) + ("" if span["end"] is None else f"-{_clock(span['end'])}")
            print(f"  [{when}] {who}: {span['text']}")


def _recording_for(item: dict, label: str, state: dict) -> tuple[str | None, str]:
    """Pick the recording a speaker label belongs to, or explain why none can be picked."""
    if item.get("recording"):
        rec = item["recording"]
        return (rec, "") if label_key(label) in _labels(state, rec) else (None, f"not a speaker in {rec}")
    hits = [r for r in state["recordings"] if label_key(label) in _labels(state, r)]
    if len(hits) == 1:
        return hits[0], ""
    if hits:
        return None, f"ambiguous: {label} is in {', '.join(hits)}; add \"recording\" to the item"
    return None, ""


def _sub_label(text: str, label: str, name: str) -> str:
    # A real name may also be an ordinary word (Will will ...). Only anonymous
    # diarization labels allow case, separator and zero-padding differences.
    match = re.fullmatch(r"(speaker|spk) ?(\d+)", label_key(label))
    token = (rf"(?i:{match[1]}[ _-]*0*{match[2]})" if match else re.escape(label))
    return re.sub(rf"(?<!\w){token}(?!\w)", lambda _: name, text)


def _binding(row: dict, field: str, state: dict) -> tuple[str | None, str, str]:
    display = row[field]
    saved = row.get(f"_{field}_binding")
    if isinstance(saved, dict) and saved.get("display") == display:
        rec = saved.get("recording")
        recording = state["recordings"].get(rec) if isinstance(rec, str) else None
        if (not recording or recording.get("revision") != saved.get("revision")
                or row.get("recording", rec) != rec):
            return None, display, "recording changed; review attribution"
        return rec, str(saved.get("label")), ""
    rec, why = _recording_for(row, display, state)
    return rec, display, why


def _correct_field(row: dict, field: str, text_field: str, state: dict, held: set[str]) -> str:
    display = row[field]
    rec, label, why = _binding(row, field, state)
    if not rec:
        return why
    name = _name(state, rec, label)
    if name == display:
        return ""
    if row.get("record"):
        return f"HELD: linked record keeps {field} {display}; review the external record separately"
    if row["id"] in held:
        return f"HELD: approved record keeps {field} {display}; proposed {name} (use --include-approved)"
    row[f"_{field}_binding"] = {"label": label, "display": name, "recording": rec,
                              "revision": state["recordings"][rec].get("revision")}
    row[field] = name
    for key in (text_field, "source"):
        if isinstance(row.get(key), str):
            row[key] = _sub_label(row[key], display, name)
    return f"{field} {display} -> {name} ({rec})"


def _correct_item(item: dict, kind: str, state: dict, held: set[str]) -> tuple[dict, str]:
    row = dict(item)
    action = kind == "actions"
    owner = str(row.get("owner") or "").strip()
    if row.get("owner_uncertain") or owner.endswith("?"):
        return row, f"uncertain owner left unresolved as {owner!r}; only an explicit owner edit assigns it"
    if action and owner.lower() in UNRESOLVED:
        return row, "owner unresolved (never filled from a rename)"
    notes = []
    for field in (("owner",) if action else ("speaker", "owner")):
        value = row.get(field)
        if not isinstance(value, str) or value.strip().lower() in UNRESOLVED:
            continue
        note = _correct_field(row, field, "outcome" if action else "text", state, held)
        if note:
            notes.append(note)
    return row, "; ".join(notes)


def build_proposals(ws: Path, cur: dict, include_approved: bool) -> tuple[dict, dict]:
    state = _state(ws)
    approved = set(_read_json(ws / SHARE, {}).get("approved_actions", {}))
    out, notes = {}, {}
    for kind in ("decisions", "questions", "actions"):
        held = approved if kind == "actions" and not include_approved else set()
        out[kind] = []
        for item in cur["generated"][kind]:
            row, note = _correct_item(item, kind, state, held)
            out[kind].append(row)
            notes[kind, item["id"]] = note
    return out, notes


def cmd_proposals(args) -> None:
    ws, cur = _workspace(args.workspace)
    proposed, notes = build_proposals(ws, cur, args.include_approved)
    print(f"# {cur['title']} ({cur['date']}) - proposals from minutes rev {cur['rev']} with speaker names applied")
    for d in proposed["decisions"]:
        who = f" ({d['speaker']})" if d.get("speaker") else ""
        print(f"  {d['id']} decision: {d['text']}{who}  <- {d.get('source', '')}")
        if note := notes["decisions", d["id"]]:
            print(f"      {note}")
    for action in proposed["actions"]:
        note = notes["actions", action["id"]]
        print(f"  {action['id']} action: {action['outcome']} | owner {action.get('owner') or 'unresolved'} "
              f"| due {action.get('due') or 'unresolved'}"
              f"  <- {action.get('source', '')}")
        if note:
            print(f"      {note}")
    for q in proposed["questions"]:
        print(f"  {q['id']} open: {q['text']}")
        if note := notes["questions", q["id"]]:
            print(f"      {note}")
    if args.out:
        try:
            with open(args.out, "x", encoding="utf-8") as fh:
                json.dump(proposed, fh, indent=2, ensure_ascii=False)
        except FileExistsError:
            raise Refused(f"{args.out} already exists") from None
        print(f"wrote proposed minutes to {args.out}; apply with: minutes.py refresh {ws} "
              f"--generated {args.out} --expect-rev {cur['rev']}")
    print("minutes.json, share.json and notes.md were not modified")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="speakers.py", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("ingest"); s.add_argument("workspace"); s.add_argument("--recording", required=True)
    s.add_argument("--transcript", required=True); s.add_argument("--replace", action="store_true")
    s.set_defaults(fn=cmd_ingest)
    s = sub.add_parser("rename"); s.add_argument("workspace"); s.add_argument("--recording", required=True)
    s.add_argument("label"); s.add_argument("name"); s.set_defaults(fn=cmd_rename)
    s = sub.add_parser("spans"); s.add_argument("workspace"); s.add_argument("--recording")
    s.set_defaults(fn=cmd_spans)
    s = sub.add_parser("proposals"); s.add_argument("workspace"); s.add_argument("--out")
    s.add_argument("--include-approved", action="store_true"); s.set_defaults(fn=cmd_proposals)
    args = p.parse_args(argv)
    try:
        # The interpreter's isolated mode omits the sibling script directory.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import minutes

        ws = Path(args.workspace)
        if not ws.is_dir():
            raise Refused("not a meeting workspace (run init)")
        fd = minutes._acquire(ws)
        try:
            args.fn(args)
        finally:
            os.close(fd)
    except (Refused, minutes.Refused) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
