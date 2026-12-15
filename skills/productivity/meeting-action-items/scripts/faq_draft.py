#!/usr/bin/env python3
"""Draft an FAQ from questions that recur across several authorized call transcripts.

Input: a JSON list of calls (see ``references/faq-draft.md``). Output: a review draft in
Markdown (default) or JSON. Nothing is published.

What the script decides, so the model never has to:

* a question is a speaker turn sentence ending in ``?``; a statement is never mined;
* questions cluster by word overlap, and only clusters asked in at least ``--min-calls``
  distinct calls become entries;
* each answer is a separate span (call, speaker, start) linked to its question span;
* hedged replies are ``tentative``; answers that disagree (different numbers, or yes vs no)
  are all kept, the newest marked ``latest`` and older ones ``superseded?``, with a review flag;
* a recording reference is printed only when the call has a recording and the span has a real
  timestamp; otherwise the span says "no timestamp". No link is ever constructed.

Stdlib only; reads one file and prints.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_STOP = frozenset(
    "a an the is are was were be do does did can could will would should we you i our your "
    "it its of to for in on at as by with and or this that there their they them my me "
    "how what when where which who why".split()
)
_HEDGES = (
    "i think", "i believe", "probably", "maybe", "might", "not sure", "i guess",
    "possibly", "should be", "i'm not certain", "let me check", "i'd have to check",
)
_YES = frozenset({"yes", "yeah", "yep", "sure", "correct"})
_NO = frozenset({"no", "not", "cannot", "can't", "don't", "doesn't", "won't", "nope"})
_ANSWER_WINDOW = 3


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in _WORD.findall(text.lower()) if w not in _STOP}


def _questions_in(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?!])\s+", text.strip())
    return [p for p in parts if p.endswith("?") and len(_WORD.findall(p)) >= 3]


def _answer_for(segments: list[dict[str, Any]], index: int) -> dict[str, Any] | None:
    asker = segments[index].get("speaker")
    for seg in segments[index + 1:index + 1 + _ANSWER_WINDOW]:
        text = str(seg.get("text") or "").strip()
        if "?" in text:
            return None
        if seg.get("speaker") != asker and text:
            return seg
    return None


def _recording(call: dict[str, Any], start: str | None) -> str | None:
    url = call.get("recording_url")
    return f"{url} at {start}" if url and start else None


def _collect(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = []
    for call in calls:
        segments = call.get("segments") or []
        for index, seg in enumerate(segments):
            for question in _questions_in(str(seg.get("text") or "")):
                answer = _answer_for(segments, index)
                pairs.append({"call": call, "question": question, "q_start": seg.get("start"),
                              "words": _words(question), "answer": answer})
    return pairs


def _cluster(pairs: list[dict[str, Any]], threshold: float) -> list[list[dict[str, Any]]]:
    clusters: list[list[dict[str, Any]]] = []
    for pair in pairs:
        for cluster in clusters:
            seed = cluster[0]["words"]
            union = seed | pair["words"]
            if union and len(seed & pair["words"]) / len(union) >= threshold:
                cluster.append(pair)
                break
        else:
            clusters.append([pair])
    return clusters


def _stance(text: str) -> tuple[frozenset[str], str]:
    words = set(re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'")))
    polarity = "no" if words & _NO else ("yes" if words & _YES else "")
    return frozenset(_NUMBER.findall(text)), polarity


def _conflicts(answers: list[dict[str, Any]]) -> bool:
    stances = {_stance(a["text"]) for a in answers}
    numbers = {nums for nums, _ in stances if nums}
    polarities = {pol for _, pol in stances if pol}
    return len(numbers) > 1 or len(polarities) > 1


def _entry(cluster: list[dict[str, Any]]) -> dict[str, Any]:
    answers = []
    for pair in sorted(cluster, key=lambda p: str(p["call"].get("date") or "")):
        seg, call = pair["answer"], pair["call"]
        if seg is None:
            continue
        text = str(seg.get("text") or "").strip()
        start = seg.get("start")
        answers.append({
            "call": call.get("id"), "title": call.get("title"), "date": call.get("date"),
            "speaker": seg.get("speaker"), "start": start, "text": text,
            "question_start": pair["q_start"], "recording": _recording(call, start),
            "status": "tentative" if any(h in text.lower() for h in _HEDGES) else "answer",
        })
    definite = [a for a in answers if a["status"] == "answer"]
    review = None
    if len(definite) > 1 and _conflicts(definite):
        review = "conflict"
        for answer in definite[:-1]:
            answer["status"] = "superseded?"
        definite[-1]["status"] = "latest"
    elif not definite:
        review = "no confirmed answer" if not answers else "tentative answer"
    elif any(a["status"] == "tentative" for a in answers):
        review = "tentative answer"
    return {
        "question": cluster[0]["question"],
        "asked_as": sorted({p["question"] for p in cluster}),
        "calls": len({p["call"].get("id") for p in cluster}),
        "answers": answers, "review": review,
    }


def build_draft(calls: list[dict[str, Any]], min_calls: int = 2,
                threshold: float = 0.5) -> dict[str, Any]:
    entries = [_entry(c) for c in _cluster(_collect(calls), threshold)]
    entries = [e for e in entries if e["calls"] >= min_calls]
    entries.sort(key=lambda e: (-e["calls"], e["question"]))
    return {"status": "draft: review before publishing", "calls_read": len(calls),
            "entries": entries}


def _span(answer: dict[str, Any]) -> str:
    where = f"{answer['title'] or answer['call']} ({answer['date'] or 'undated'})"
    when = f"at {answer['start']}" if answer["start"] else "no timestamp"
    ref = f"; recording: {answer['recording']}" if answer["recording"] else ""
    return f"{where}, {answer['speaker'] or 'unknown speaker'}, {when}{ref}"


def render_markdown(draft: dict[str, Any]) -> str:
    lines = [f"# FAQ draft ({draft['status']})",
             f"From {draft['calls_read']} call(s). Questions asked in 2+ calls only.", ""]
    if not draft["entries"]:
        lines.append("No question recurred across calls.")
    for number, entry in enumerate(draft["entries"], start=1):
        flag = f"  [REVIEW: {entry['review']}]" if entry["review"] else ""
        lines.append(f"## {number}. {entry['question']}{flag}")
        lines.append(f"Asked in {entry['calls']} calls.")
        for answer in entry["answers"]:
            lines.append(f"- {answer['status']}: \"{answer['text']}\" ({_span(answer)})")
        if not entry["answers"]:
            lines.append("- No answer found in the transcripts.")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("calls", type=Path, help="JSON list of calls")
    parser.add_argument("--min-calls", type=int, default=2)
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)
    draft = build_draft(json.loads(args.calls.read_text(encoding="utf-8")), args.min_calls)
    out = json.dumps(draft, indent=2) + "\n" if args.format == "json" else render_markdown(draft)
    sys.stdout.write(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
