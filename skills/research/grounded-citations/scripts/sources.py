#!/usr/bin/env python3
"""Citation ledger for grounded answers and documents.

Owns the ``url -> [n]`` mapping used by the ``grounded-citations`` skill.
Ids are assigned at retrieval time and never change, so a draft's ``[3]``
always resolves to the same page.  The model only ever emits integers the
ledger handed it, which is what makes the citations verifiable.

Subcommands
-----------
  reset                            start a clean ledger
  add URL [URL ...]                register source(s), print their ids
  ingest FILE|-                    register every url found in JSON tool output
  quote ID --text T --from FILE|-  attach verbatim supporting evidence to a source
  list                             show the ledger
  render                           render a Sources block
  verify DRAFT                     check a draft's citations against the ledger
  brief / resume                   (--report) amend the research brief mid-run

Fact-checking is evidence-backed citation: ``quote`` only accepts text that
literally appears in the fetched page text you point it at, ``verify
--evidence`` requires every cited source to carry at least one such quote, and
``render --style evidence`` prints the quotes under each source so the reader
can check the chain themselves.  Claims from model knowledge are declared with
an ``[unverified]`` marker rather than silently blended in.

Provenance (optional, see ``citation_provenance.py``): ``read`` / ``input`` record what
was actually read, ``classify`` / ``origin`` / ``claim`` / ``resolve`` record
evidence classes, shared origins and open disputes, and ``limitations`` /
``receipt`` render reader-safe appendices from them.

Report scope: ``--report DIR`` keeps a report's ledger and private manifest in
``DIR/.citations/``; ``--report DIR --worker NAME`` gives a parallel writer its
own fragment, ``merge`` folds fragments into the report ledger by normalized
source and rewrites worker drafts to the merged ids, and ``publish`` writes one
shareable document.

This file is the CLI: parsing, dispatch and tool-output ingestion.  Ledger
storage, rendering and verification live in ``citation_ledger.py``; report
scope (fragments, merge, rewrite, publish) in ``citation_reports.py``.

Ledger path resolution (first wins):
  --ledger PATH
  --report DIR [--worker NAME]
  $HERMES_CITATION_LEDGER
  $HERMES_HOME/cache/citations/ledger.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import citation_brief as brief_scope
import citation_provenance as provenance
from _hermes_home import get_hermes_home
from citation_ledger import (
    SCHEMA_VERSION,
    LedgerLock,
    add_sources,
    cited_ids,
    entry_by_id,
    load_ledger,
    match_key,
    normalize_url,
    normalize_ws,
    record_reads,
    render_sources,
    save_ledger,
    strip_sources_block,
    update_entries,
    verify_draft,
)
from citation_reports import (
    ensure_report,
    merge_fragments,
    publish,
    report_ledger_path,
    report_lock,
    report_store,
    reset_report,
    rewrite_worker_draft,
)


# ---------------------------------------------------------------------------
# Ledger path and ingestion
# ---------------------------------------------------------------------------


def resolve_ledger_path(
    explicit: str | None = None, report: str | None = None, worker: str | None = None
) -> Path:
    if explicit:
        return Path(explicit).expanduser()
    if worker and not report:
        raise SystemExit("error: --worker needs --report DIR")
    if report:
        return report_ledger_path(report, worker)
    env = os.environ.get("HERMES_CITATION_LEDGER", "").strip()
    if env:
        return Path(env).expanduser()
    return get_hermes_home() / "cache" / "citations" / "ledger.json"


def urls_from_json(payload: Any) -> list[tuple[str, str]]:
    """Walk arbitrary JSON tool output collecting (url, title) pairs.

    Handles web_search (``data.web[]``), web_extract (``results[]``) and any
    other nesting, in document order, deduped.
    """
    found: list[tuple[str, str]] = []
    seen: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            url = node.get("url") or node.get("link") or node.get("source_url")
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                key = normalize_url(url)
                if key not in seen:
                    seen.add(key)
                    raw_title = node.get("title") or node.get("name") or ""
                    found.append((url, raw_title if isinstance(raw_title, str) else ""))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return found


def read_events_from_json(payload: Any) -> list[tuple[str, str, str]]:
    """(url, state, note) for each result entry whose shape says what was read.

    A ``web_extract`` entry carries ``content`` or ``error``; a ``web_search``
    entry carries a ``description`` snippet.  Other JSON yields no events, so
    ingesting unknown tool output never claims a read.
    """
    events: list[tuple[str, str, str]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            url = node.get("url") or node.get("link") or node.get("source_url")
            if isinstance(url, str) and url.startswith(("http://", "https://")):
                if any(k in node for k in ("content", "error", "description", "snippet")):
                    state, note = provenance.classify_tool_entry(node)
                    events.append((url, state, note))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    return events


def add_private_input(path: Path, file_path: str, alias: str, state: str, via: str) -> dict[str, Any]:
    """Register a local input under a reader-facing alias; the path stays in the ledger only."""
    alias = " ".join((alias or "").split())
    if not alias:
        raise SystemExit("error: a private input needs --alias, the name readers will see")
    key = provenance.private_key(file_path)
    entry = add_sources(path, [key], title=alias)[0]

    def mutate(data: dict[str, Any]) -> dict[str, Any]:
        stored = entry_by_id(data, entry["id"])
        stored.update(kind="private", alias=alias, path=str(Path(file_path).expanduser().resolve()))
        provenance.record_read(stored, state, via=via)
        return stored

    return update_entries(path, mutate)


# ---------------------------------------------------------------------------
# Evidence quotes (fact-checking)
# ---------------------------------------------------------------------------


def quote_in_evidence(quote: str, evidence: str) -> bool:
    """True when ``quote`` appears verbatim in the fetched ``evidence`` text,
    ignoring whitespace, case, and markdown markup on either side."""
    q = match_key(quote)
    return bool(q) and q in match_key(evidence)


def attach_quote(path: Path, source_id: int, quote: str, evidence: str) -> dict[str, Any]:
    """Attach a verbatim quote to a ledger entry after checking it against
    the evidence text.  Raises SystemExit on unknown id or non-verbatim text —
    a quote the page does not contain is exactly the fabrication this guards
    against."""
    quote = (quote or "").strip()
    if len(normalize_ws(quote).split()) < 3:
        raise SystemExit("error: quote too short — use at least 3 words of verbatim text")
    if not quote_in_evidence(quote, evidence):
        raise SystemExit(
            "error: quote not found verbatim in the evidence text — "
            "copy the exact wording from the fetched page, do not paraphrase"
        )
    with LedgerLock(path):
        data = load_ledger(path)
        entry = next((s for s in data["sources"] if s["id"] == source_id), None)
        if entry is None:
            raise SystemExit(f"error: no source [{source_id}] in the ledger")
        quotes = entry.setdefault("quotes", [])
        norm = match_key(quote)
        if not any(match_key(q.get("text", "")) == norm for q in quotes):
            quotes.append({"text": quote, "added": time.strftime("%Y-%m-%d")})
            save_ledger(path, data)
    return entry


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_only(spec: str | None) -> set[int] | None:
    if not spec:
        return None
    out: set[int] = set()
    for chunk in spec.replace(" ", "").split(","):
        if not chunk:
            continue
        if "-" in chunk:
            lo, _, hi = chunk.partition("-")
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(chunk))
    return out


def _add_provenance_parsers(sub: Any) -> None:
    p_read = sub.add_parser("read", help="record what retrieval actually returned for a source")
    p_read.add_argument("id", type=int)
    p_read.add_argument("--state", required=True, choices=provenance.READ_STATES)
    p_read.add_argument("--via", default="", help="tool or route that produced it, e.g. browser_exec")
    p_read.add_argument("--note", default="", help="short detail, e.g. 'HTTP 403 after redirect'")

    p_in = sub.add_parser("input", help="register a local file under the name readers will see")
    p_in.add_argument("path")
    p_in.add_argument("--alias", required=True, help="reader-facing name; the path is never rendered")
    p_in.add_argument(
        "--state", required=True, choices=("discovered", "partial", "retrieved"),
        help="discovered = only listed/enumerated, partial = read in part, retrieved = read in full",
    )
    p_in.add_argument("--via", default="read_file")

    p_cls = sub.add_parser("classify", help="set the evidence class of source(s), with a reason")
    p_cls.add_argument("ids", type=int, nargs="+")
    p_cls.add_argument("--class", dest="name", required=True, choices=provenance.EVIDENCE_CLASSES)
    p_cls.add_argument("--reason", required=True)

    p_org = sub.add_parser("origin", help="group copies (syndication, reposts) under one origin")
    p_org.add_argument("ids", type=int, nargs="+", help="the copies")
    p_org.add_argument("--same-as", dest="root", type=int, required=True, help="the original")
    p_org.add_argument("--reason", required=True)

    p_claim = sub.add_parser("claim", help="record a disputed claim linked to every account of it")
    p_claim.add_argument("text")
    p_claim.add_argument("--accounts", required=True, help="source ids, e.g. 2,5")
    p_claim.add_argument("--reason", required=True)

    p_res = sub.add_parser("resolve", help="resolve an open claim in favour of one account")
    p_res.add_argument("claim_id")
    p_res.add_argument("--by", type=int, required=True)
    p_res.add_argument("--reason", required=True)

    for name, help_text in (
        ("limitations", "render the source-limitations appendix"),
        ("receipt", "render the inputs-used page"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--cited-in", help="restrict to (limitations) or mark (receipt) ids cited in this draft")


def _add_report_parsers(sub: Any) -> None:
    p_merge = sub.add_parser("merge", help="fold --report worker fragments into the report ledger")
    p_merge.add_argument(
        "--rewrite", action="append", default=[], metavar="WORKER=DRAFT",
        help="also rewrite that worker's draft citations to report ids",
    )
    p_pub = sub.add_parser("publish", help="write one shareable document from a draft")
    p_pub.add_argument("draft")
    p_pub.add_argument("--out", required=True)
    p_pub.add_argument("--style", default="markdown", choices=["markdown", "plain", "evidence"])
    p_pub.add_argument("--limitations", action="store_true", help="append the source-limitations appendix")
    p_pub.add_argument("--receipt", action="store_true", help="append the inputs-used page")
    p_brief = sub.add_parser("brief", help="show or amend the report's research brief")
    p_brief.add_argument("--exclude", action="append", default=[], metavar="SITE",
                         help="remove a site (example.com) or a path (example.com/blog) from scope")
    p_brief.add_argument("--only", action="append", metavar="SITE", help="restrict scope to these sites")
    p_brief.add_argument("--reason", default="", help="why the brief changed (required to amend)")
    p_brief.add_argument("--draft", action="append", default=[], help="report draft whose sections to requeue")
    p_brief.add_argument("--session", metavar="ID",
                         help="follow this chat session's approved /research brief (its avoid and only domains)")
    sub.add_parser("resume", help="lift a brief amendment's pause once no queued section cites a retired source")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sources.py", description="Citation ledger for grounded answers and documents."
    )
    parser.add_argument("--ledger", help="ledger file path (overrides env / default)")
    parser.add_argument("--report", help="report directory; its private ledger lives in DIR/.citations/")
    parser.add_argument("--worker", help="with --report: this parallel writer's own fragment ledger")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("reset", help="start a clean ledger")

    p_add = sub.add_parser("add", help="register source url(s), print their ids")
    p_add.add_argument("urls", nargs="+")
    p_add.add_argument("--title", help="title for the source (single-url calls)")
    p_add.add_argument("--accessed", help="access date (default: today)")
    p_add.add_argument("--json", action="store_true", help="emit JSON instead of ids")
    p_add.add_argument("--state", choices=provenance.READ_STATES, help="also record what was read")
    p_add.add_argument("--via", default="", help="with --state: the tool or route")

    p_ing = sub.add_parser("ingest", help="register every url in JSON tool output")
    p_ing.add_argument("file", help="JSON file, or - for stdin")
    p_ing.add_argument("--via", default="tool output", help="tool that produced it, e.g. web_extract")

    p_q = sub.add_parser("quote", help="attach verbatim supporting evidence to a source")
    p_q.add_argument("id", type=int, help="ledger id of the source the quote supports")
    p_q.add_argument("--text", required=True, help="the exact quote, copied from the page")
    p_q.add_argument(
        "--from",
        dest="evidence",
        required=True,
        help="file with the fetched page text (or - for stdin) the quote must appear in",
    )

    p_list = sub.add_parser("list", help="show the ledger")
    p_list.add_argument("--json", action="store_true")

    p_render = sub.add_parser("render", help="render a Sources block")
    p_render.add_argument(
        "--style", default="markdown", choices=["markdown", "plain", "footnotes", "bibtex", "evidence"]
    )
    p_render.add_argument("--only", help="ids to include, e.g. 1,3,5-7")
    p_render.add_argument("--cited-in", help="include only ids cited in this draft file")
    p_render.add_argument(
        "--replace-in",
        help="rewrite this draft's Sources block in place (implies --cited-in on it)",
    )

    p_ver = sub.add_parser("verify", help="check a draft's citations against the ledger")
    p_ver.add_argument("draft")
    p_ver.add_argument("--strict", action="store_true", help="treat warnings as failures")
    p_ver.add_argument("--min-coverage", type=float, help="required cited-sentence share, e.g. 0.5")
    p_ver.add_argument(
        "--evidence",
        action="store_true",
        help="require every cited source to carry at least one verbatim quote",
    )

    _add_provenance_parsers(sub)
    _add_report_parsers(sub)
    return parser


def _cited_ids(draft_path: str | None) -> set[int] | None:
    if not draft_path:
        return None
    return cited_ids(Path(draft_path).read_text(encoding="utf-8"))


def _sorted_sources(path: Path) -> list[dict[str, Any]]:
    return sorted(load_ledger(path)["sources"], key=lambda s: s["id"])


def _cmd_reset(args: argparse.Namespace, path: Path) -> int:
    if args.report and not args.ledger:
        reset_report(args.report, args.worker)
    else:
        with LedgerLock(path):
            save_ledger(path, {"version": SCHEMA_VERSION, "sources": []})
    print(f"ledger reset: {path}")
    return 0


def _cmd_add(args: argparse.Namespace, path: Path) -> int:
    title = args.title if len(args.urls) == 1 else None
    entries = add_sources(path, args.urls, title=title, accessed=args.accessed)
    if args.state:
        record_reads(path, [(e["url"], args.state, "") for e in entries], via=args.via)
    if args.json:
        print(json.dumps(entries, indent=2, ensure_ascii=False))
    else:
        for e in entries:
            print(f"[{e['id']}] {e['url']}")
    return 0


def _cmd_ingest(args: argparse.Namespace, path: Path) -> int:
    raw = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"error: input is not valid JSON ({exc})", file=sys.stderr)
        return 2
    pairs = urls_from_json(payload)
    if not pairs:
        print("no urls found in input", file=sys.stderr)
        return 1
    for url, title in pairs:
        entry = add_sources(path, [url], title=title or None)[0]
        print(f"[{entry['id']}] {entry['url']}")
    record_reads(path, read_events_from_json(payload), via=args.via)
    return 0


def _cmd_quote(args: argparse.Namespace, path: Path) -> int:
    raw = sys.stdin.read() if args.evidence == "-" else Path(args.evidence).read_text(encoding="utf-8")
    entry = attach_quote(path, args.id, args.text, raw)
    print(f"[{entry['id']}] evidence attached ({len(entry.get('quotes', []))} quote(s))")
    return 0


def _provenance_mark(s: dict[str, Any]) -> str:
    """List suffix for provenance fields; empty for entries that carry none."""
    bits = []
    if s.get("reads"):
        bits.append(provenance.read_badge(s))
    if s.get("class"):
        bits.append(s["class"]["name"])
    if s.get("origin") not in (None, s["id"]):
        bits.append(f"copy of [{s['origin']}]")
    if s.get("retired"):
        bits.append(f"retired by brief revision {s['retired']['revision']} ({s['retired']['rule']})")
    return f"  {{{'; '.join(bits)}}}" if bits else ""


def _cmd_list(args: argparse.Namespace, path: Path) -> int:
    sources = _sorted_sources(path)
    if args.json:
        print(json.dumps(sources, indent=2, ensure_ascii=False))
    elif not sources:
        print(f"ledger is empty: {path}")
    else:
        for s in sources:
            title = f"  {s['title']}" if s.get("title") else ""
            nq = len(s.get("quotes", []))
            mark = f"  ({nq} quote{'s' if nq != 1 else ''})" if nq else ""
            print(f"[{s['id']}] {s['url']}{title}{mark}{_provenance_mark(s)}")
    return 0


def _cmd_render(args: argparse.Namespace, path: Path) -> int:
    only = _parse_only(args.only)
    cited = _cited_ids(args.replace_in or args.cited_in)
    if cited is not None:
        only = cited if only is None else (only & cited)
    block = render_sources(_sorted_sources(path), style=args.style, only=only)
    if not block:
        print("no sources to render", file=sys.stderr)
        return 1
    if args.replace_in:
        target = Path(args.replace_in)
        body = strip_sources_block(target.read_text(encoding="utf-8"))
        target.write_text(body.rstrip("\n") + "\n\n" + block + "\n", encoding="utf-8")
        print(f"Sources block rewritten in {target}")
        return 0
    print(block)
    return 0


def _cmd_verify(args: argparse.Namespace, path: Path) -> int:
    draft_path = Path(args.draft)
    if not draft_path.is_file():
        print(f"error: no such draft: {draft_path}", file=sys.stderr)
        return 2
    code, errors, warnings = verify_draft(
        draft_path,
        _sorted_sources(path),
        strict=args.strict,
        min_coverage=args.min_coverage,
        require_evidence=args.evidence,
    )
    for w in warnings:
        prefix = "info" if w.startswith("stats: ") else "warn"
        print(f"{prefix}: {w}")
    for e in errors:
        print(f"FAIL: {e}", file=sys.stderr)
    print("citations OK" if code == 0 else "verification failed")
    return code


def _cmd_read(args: argparse.Namespace, path: Path) -> int:
    def mutate(data: dict[str, Any]) -> dict[str, Any]:
        entry = entry_by_id(data, args.id)
        provenance.record_read(entry, args.state, via=args.via, note=args.note)
        return entry

    entry = update_entries(path, mutate)
    print(f"[{entry['id']}] {provenance.read_badge(entry)}")
    return 0


def _cmd_input(args: argparse.Namespace, path: Path) -> int:
    entry = add_private_input(path, args.path, args.alias, args.state, args.via)
    print(f"[{entry['id']}] {entry['alias']} (private input): {provenance.read_badge(entry)}")
    return 0


def _cmd_classify(args: argparse.Namespace, path: Path) -> int:
    def mutate(data: dict[str, Any]) -> None:
        for sid in args.ids:
            provenance.set_class(entry_by_id(data, sid), args.name, args.reason)

    update_entries(path, mutate)
    print(", ".join(f"[{i}]" for i in args.ids) + f" classified as {args.name}")
    return 0


def _cmd_origin(args: argparse.Namespace, path: Path) -> int:
    def mutate(data: dict[str, Any]) -> int:
        by_id = {s["id"]: s for s in data["sources"]}
        provenance.set_origin(by_id, args.ids, args.root, args.reason)
        return provenance.origin_root(by_id, args.root)

    root = update_entries(path, mutate)
    print(", ".join(f"[{i}]" for i in args.ids) + f" grouped under origin [{root}]")
    return 0


def _cmd_claim(args: argparse.Namespace, path: Path) -> int:
    accounts = sorted(_parse_only(args.accounts) or ())
    claim = update_entries(path, lambda data: provenance.add_claim(data, args.text, accounts, args.reason))
    print(f"{claim['id']} unresolved: " + " vs ".join(f"[{a}]" for a in claim["accounts"]))
    return 0


def _cmd_resolve(args: argparse.Namespace, path: Path) -> int:
    claim = update_entries(path, lambda data: provenance.resolve_claim(data, args.claim_id, args.by, args.reason))
    print(f"{claim['id']} resolved by [{claim['resolved_by']}]")
    return 0


def _print_or_empty(text: str, what: str) -> int:
    if not text:
        print(f"nothing to render for {what}", file=sys.stderr)
        return 1
    print(text)
    return 0


def _cmd_limitations(args: argparse.Namespace, path: Path) -> int:
    return _print_or_empty(provenance.render_limitations(load_ledger(path), only=_cited_ids(args.cited_in)), "limitations")


def _cmd_receipt(args: argparse.Namespace, path: Path) -> int:
    return _print_or_empty(provenance.render_receipt(load_ledger(path), cited=_cited_ids(args.cited_in)), "the receipt")


def _cmd_merge(args: argparse.Namespace, path: Path) -> int:
    if not args.report or args.worker:
        print("error: merge needs --report DIR (and no --worker)", file=sys.stderr)
        return 2
    mapping = merge_fragments(args.report)
    for worker, local_map in mapping.items():
        pairs = ", ".join(f"[{k}]->[{v}]" for k, v in sorted(local_map.items()))
        print(f"{worker}: {pairs or 'no sources'}")
    for spec in args.rewrite:
        worker, sep, draft = spec.partition("=")
        if not sep or worker not in mapping:
            print(f"error: --rewrite {spec!r} names no merged worker", file=sys.stderr)
            return 2
        print(rewrite_worker_draft(args.report, worker, Path(draft), mapping[worker]))
    return 0


def _cmd_publish(args: argparse.Namespace, path: Path) -> int:
    text = Path(args.draft).read_text(encoding="utf-8")
    errors = publish(load_ledger(path), text, Path(args.out), args.style, args.limitations, args.receipt)
    for e in errors:
        print(f"FAIL: {e}", file=sys.stderr)
    if errors:
        print(f"not published: fix the draft's citations first ({args.out} left unchanged)")
        return 1
    print(f"published {args.out} (ledger and manifest stay private)")
    return 0


def _queue_lines(queue: list[dict[str, Any]]) -> list[str]:
    return [f"  {Path(q['draft']).name} § {q['section']}: cites " + ", ".join(f"[{i}]" for i in q["ids"]) for q in queue]


def _print_amendment(
    current: dict[str, Any] | None, retired: list[tuple[str, dict[str, Any]]], show_queue: bool = True
) -> None:
    if current is None:
        return
    print(f"brief revision {current['revision']}: new retrieval paused ({current['reason']})")
    for name, entry in retired:
        where = "" if name == "report" else f" in {name}"
        print(f"retired [{entry['id']}]{where} {entry['url']} ({entry['retired']['rule']})")
    if show_queue and current.get("queue"):
        print("sections to recompute (no other section changes):")
        print("\n".join(_queue_lines(current["queue"])))


def _cmd_brief(args: argparse.Namespace, path: Path) -> int:
    if not args.report or args.worker:
        print("error: brief needs --report DIR (and no --worker)", file=sys.stderr)
        return 2
    manifest = ensure_report(args.report)
    store = report_store(args.report)
    if args.session:
        brief_scope.bind_session(store, manifest, args.session)
        print(f"following the research brief of chat session {args.session}")
        if args.draft:
            manifest["brief"]["drafts"] = sorted({str(Path(d).resolve()) for d in args.draft})
            save_ledger(store / "manifest.json", manifest)
        _print_amendment(*brief_scope.sync_session(store, manifest), show_queue=False)
    if args.exclude or args.only is not None:
        _print_amendment(*brief_scope.amend(store, manifest, args.exclude, args.only, args.reason, args.draft), False)
    current = brief_scope.current_brief(manifest)
    print(f"brief revision {current['revision']}" + (" (retrieval paused)" if current.get("paused") else ""))
    if current.get("session"):
        print(f"chat session {current['session']['id']}: research brief revision {current['session']['revision']} applied")
    for key in ("exclude", "only"):
        if current.get(key):
            print(f"{key}: " + ", ".join(current[key]))
    if current.get("queue"):
        print("sections to recompute (no other section changes):")
        print("\n".join(_queue_lines(current["queue"])))
    return 0


def _cmd_resume(args: argparse.Namespace, path: Path) -> int:
    if not args.report or args.worker:
        print("error: resume needs --report DIR (and no --worker)", file=sys.stderr)
        return 2
    manifest = ensure_report(args.report)
    queue = brief_scope.resume(report_store(args.report), manifest)
    if queue:
        print("still paused: these sections cite retired sources")
        print("\n".join(_queue_lines(queue)))
        return 1
    print(f"resumed under brief revision {brief_scope.current_brief(manifest)['revision']}")
    return 0


_COMMANDS: dict[str, Callable[[argparse.Namespace, Path], int]] = {
    "reset": _cmd_reset, "add": _cmd_add, "ingest": _cmd_ingest, "quote": _cmd_quote,
    "list": _cmd_list, "render": _cmd_render, "verify": _cmd_verify,
    "read": _cmd_read, "input": _cmd_input, "classify": _cmd_classify, "origin": _cmd_origin,
    "claim": _cmd_claim, "resolve": _cmd_resolve, "limitations": _cmd_limitations,
    "receipt": _cmd_receipt, "merge": _cmd_merge, "publish": _cmd_publish,
    "brief": _cmd_brief, "resume": _cmd_resume,
}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    path = resolve_ledger_path(args.ledger, args.report, args.worker)
    if args.report:
        with report_lock(args.report):
            manifest = ensure_report(args.report)
            # An approved /research amendment in the chat lands before this command runs.
            _print_amendment(*brief_scope.sync_session(report_store(args.report), manifest))
            brief_scope.check_retrieval(manifest, args.cmd)
            code = _COMMANDS[args.cmd](args, path)
            # Late results from sources the brief excludes never become citable.
            for name, entry in brief_scope.enforce(report_store(args.report), ensure_report(args.report)):
                print(f"quarantined [{entry['id']}] in {name}: {entry['url']} ({entry['retired']['rule']})")
            return code
    return _COMMANDS[args.cmd](args, path)


if __name__ == "__main__":
    sys.exit(main())
