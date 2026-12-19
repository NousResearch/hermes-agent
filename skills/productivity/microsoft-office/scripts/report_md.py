#!/usr/bin/env python3
# MIT License. Part of the Hermes microsoft-office skill.
"""Parse a cited Markdown report into blocks the Office writers share.

Understands the subset research reports use: ATX headings, paragraphs,
bullet and numbered lists, thematic breaks, pipe tables, **bold**, *italic*, [text](url)
links, ![alt](path) images, numeric citations ``[n]`` (or footnote references ``[^n]``), and the
Sources block the grounded-citations ledger renders (``[n] URL — title``)
or footnote definitions (``[^n]: URL — title``), with the line-counted evidence
lines ``sources.py render --style evidence`` prints under a source kept as
that source's supporting quotes. Stdlib only.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
_BULLET = re.compile(r"^\s*[-*+]\s+(.*)$")
_NUMBERED = re.compile(r"^\s*\d+[.)]\s+(.*)$")
_THEMATIC_BREAK = re.compile(r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")
_SOURCES_HEAD = re.compile(r"^(?:#{1,6}\s+)?(sources|references)\s*:?\s*$", re.IGNORECASE)
_SOURCE_LINE = re.compile(
    r"^\s*(?:\[\^?(\d+)\]:?|(\d+)[.)])\s+<?(https?://[^\s>]+)>?\s*(?:[—–-]\s*(.*))?$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_INLINE = re.compile(
    r"(?P<ticks>`+)(?P<code>.+?)(?P=ticks)"
    r"|(?P<image>!)?\[(?P<label>[^\[\]]*)\]\(\s*"
    r"(?:<(?P<angle>[^<>]+)>|(?P<target>(?:[^()<>\s]|\([^()\s]*\))+))"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s*\)"
    r"|(?P<unsupported>!\[|<(?i:img|a)\s|\[[^\[\]]+\](?=\(|\[(?!\^?\d+\])|:\s*https?://))"
    # Statistical significance markers after a number are literal suffixes.
    r"|(?P<significance>(?<=\d)\*+(?![\w*]))"
    r"|\*\*(?P<bold>.+?)\*\*"
    r"|(?<![\w*])\*(?P<ital>[^*\s][^*]*?)\*(?![\w*])"
    r"|(?<![\w_])_(?P<ital2>[^_\s][^_]*?)_(?![\w_])"
    r"|<(?P<auto>https?://[^<>\s]+)>|(?P<bare>https?://[^\s<>\[\]*\"]+)"
    r"|\[\^?(?P<cite>\d+)\](?!\()")


@dataclass
class Run:
    text: str
    bold: bool = False
    italic: bool = False
    link: str | None = None
    cite: int | None = None
    problem: str | None = None
    image: str | None = None  # ![alt](target): text is the alt text


@dataclass
class Block:
    kind: str  # heading | paragraph | bullet | numbered | table | source | quote | rule
    runs: list = field(default_factory=list)
    level: int = 0
    rows: list = field(default_factory=list)  # table: list of rows of run-lists
    source_id: int | None = None


@dataclass
class Report:
    blocks: list
    sources: dict  # id -> {"url": str, "title": str, "quotes": list}

    problems: list = field(default_factory=list)

    def cited_ids(self) -> list:
        seen = []
        for block in self.blocks:
            for run in _block_runs(block):
                if run.cite is not None and run.cite not in seen:
                    seen.append(run.cite)
        return seen

    def citation_count(self) -> int:
        return sum(1 for b in self.blocks for r in _block_runs(b) if r.cite is not None)

    def all_runs(self):
        for block in self.blocks:
            yield from _block_runs(block)

    def images(self) -> list:
        return [r.image for r in self.all_runs() if r.image]

    def link_urls(self) -> list:
        return list(dict.fromkeys(r.link for r in self.all_runs() if r.link))


def _block_runs(block):
    yield from block.runs
    for row in block.rows:
        for cell in row:
            yield from cell


def parse_inline(text: str, *, citations=True) -> list:
    runs, pos = [], 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            runs.append(Run(text[pos:m.start()]))
        if m.group("code") is not None:
            runs.append(Run(m.group("code")))
        elif m.group("label") is not None:
            target = m.group("angle") or m.group("target")
            if m.group("image"):
                runs.append(Run(m.group("label"), image=target))
            else:
                runs.append(Run(m.group("label"), link=target))
        elif m.group("unsupported"):
            runs.append(Run(m.group(), problem="unsupported Markdown image or link; use an inline image or web link"))
        elif m.group("auto") or m.group("bare"):
            url = m.group("auto") or m.group("bare").rstrip(".,;:!?'”")
            if m.group("bare"):
                if url.endswith(")") and url.count(")") > url.count("("):
                    url = url[:-1]
                runs.append(Run(url, link=url))
                if len(url) < len(m.group()):
                    runs.append(Run(m.group()[len(url):]))
            else:
                runs.append(Run(url, link=url))
        elif m.group("significance") is not None:
            runs.append(Run(m.group("significance")))
        elif m.group("bold") is not None:
            runs += [replace(r, bold=True) for r in parse_inline(m.group("bold"), citations=citations)]
        elif m.group("ital") is not None or m.group("ital2") is not None:
            runs += [replace(r, italic=True) for r in parse_inline(m.group("ital") or m.group("ital2"), citations=citations)]
        elif not citations:
            runs.append(Run(m.group(0)))
        else:
            cid = int(m.group("cite"))
            runs.append(Run(f"[{cid}]", cite=cid))
        pos = m.end()
    if pos < len(text):
        runs.append(Run(text[pos:]))
    return runs


_CELL_SEP = re.compile(r"(?<!\\)\|")


def _cells(line: str) -> list:
    row = line.strip().removeprefix("|")
    row = row[:-1] if row.endswith("|") and not row.endswith("\\|") else row
    return _CELL_SEP.split(row)


def _split_row(line: str) -> list:
    return [parse_inline(c.strip().replace("\\|", "|")) for c in _cells(line)]


def _source_entry(line: str):
    m = _SOURCE_LINE.match(line)
    if not m:
        return None
    sid = int(m.group(1) or m.group(2))
    return sid, {"url": m.group(3), "title": (m.group(4) or "").strip(), "quotes": []}


def _flush(blocks, para):
    if para:
        blocks.append(Block("paragraph", parse_inline(" ".join(para))))
        para.clear()


def _table_candidate(line):
    # Markdown block openers take precedence over table syntax, both when
    # looking for a header and when deciding where an existing table ends.
    if not _CELL_SEP.search(line) or line.lstrip().startswith((">", *_EVIDENCE_MARKERS)):
        return False
    return not any(pattern.match(line) for pattern in (_HEADING, _BULLET, _NUMBERED, _FENCE, _SOURCE_LINE))


def _starts_table(lines, i):
    if i + 1 == len(lines) or not _table_candidate(lines[i]):
        return False
    rule = lines[i + 1]
    return _TABLE_RULE.match(rule) is not None and len(_cells(lines[i])) == len(_cells(rule))


def _take_table(lines, i, blocks):
    rows = [_split_row(lines[i])]
    i += 2  # header + rule
    while i < len(lines) and _table_candidate(lines[i]):
        rows.append(_split_row(lines[i]))
        i += 1
    blocks.append(Block("table", rows=rows))
    return i


def _list_or_heading(line):
    m = _HEADING.match(line)
    if m:
        return Block("heading", parse_inline(m.group(2)), level=len(m.group(1)))
    m = _BULLET.match(line)
    if m:
        return Block("bullet", parse_inline(m.group(1)))
    m = _NUMBERED.match(line)
    if m:
        return Block("numbered", parse_inline(m.group(1)))
    return None


def _take_code(lines, i, marker, blocks):
    closing = re.compile(r"^ {0,3}" + marker[0] + "{" + str(len(marker)) + r",}\s*$")
    i += 1
    while i < len(lines) and not closing.match(lines[i]):
        blocks.append(Block("paragraph", [Run(lines[i])]))
        i += 1
    return i + 1


def raw_link_targets(text):
    """Inspect destinations independently of inline rendering, excluding literal examples."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        fence = _FENCE.match(lines[i])
        if fence:
            i = _take_code(lines, i, fence.group(1), [])
            continue
        line = re.sub(r"(`+).+?\1", "", lines[i])
        yield from re.findall(r"\]\(\s*<?(https?://(?:[^()<>\s]|\([^()\s]*\))+)(?=>|\s|\))", line)
        i += 1


def _source_block(sid, source):
    url = source["url"]
    runs = [Run(f"[{sid}] "), Run(url, link=url)]
    if source["title"]:
        runs.append(Run(" — "))
        runs.extend(parse_inline(source["title"], citations=False))
    return Block("source", runs, source_id=sid)


_LEGACY_PREFIX = '    > "'
# Never infer an ending for the former count-only format. Its pipe marker
# overlaps ordinary pipe quotes ("> | text"); those remain live caveats.
_COUNT_ONLY = re.compile(r"    > (?:\[evidence:|\|(?! ))")
_EVIDENCE_PREFIX = "    <!--hermes-evidence:"
_EVIDENCE_FRAME = re.compile(r'    <!--hermes-evidence:([1-9][0-9]{0,8})--> > (?=")')
_EVIDENCE_CONTINUATION = "    <!--hermes-evidence-line-->"
_EVIDENCE_END = "    <!--/hermes-evidence-->"
_EVIDENCE_MARKERS = ("<!--hermes-evidence", "<!--/hermes-evidence")


def _take_evidence(lines, i, source, blocks, problems):
    # Read only the approved snapshot. Count the marked lines independently
    # and require a separate closing delimiter before accepting the excerpt.
    end = i
    error = None
    if lines[i].startswith(_EVIDENCE_PREFIX):
        frame = _EVIDENCE_FRAME.match(lines[i])
        end = i + 1
        while end < len(lines) and lines[end].startswith(_EVIDENCE_CONTINUATION):
            end += 1
        if (frame is None or end - i != int(frame[1]) or end == len(lines)
                or lines[end].rstrip() != _EVIDENCE_END):
            problems.append(f"invalid evidence frame at line {i + 1}; re-render with sources.py render --style evidence")
            return i
        parts = [lines[i][frame.end():]]
        parts.extend(line.removeprefix(_EVIDENCE_CONTINUATION) for line in lines[i + 1:end])
        quote = "\n".join(parts).rstrip()
    else:
        # Old renderers wrote raw newlines. A trailing quote can be an inch
        # mark or embedded speech, so only accept a complete single line with
        # no competing delimiter. Never consume an unmarked caveat.
        quote = lines[i].removeprefix("    > ").rstrip()
        for n in range(i + 1, len(lines)):
            line = lines[n].rstrip()
            if _HEADING.match(line) or _source_entry(line) or line.startswith((_LEGACY_PREFIX, _EVIDENCE_PREFIX)):
                break
            if line.endswith('"'):
                error = "ambiguous"
                break
    if len(quote) < 2 or not quote.endswith('"'):
        error = error or "unterminated"
    if error:
        problems.append(f"{error} evidence quote at line {i + 1}; re-render with sources.py render --style evidence")
        return i
    source["quotes"].append(quote)
    blocks.append(Block("quote", parse_inline(quote, citations=False)))
    return end


def _starts_sources(lines, i):
    if not _SOURCES_HEAD.match(lines[i].strip()):
        return False
    i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    return i < len(lines) and _source_entry(lines[i]) is not None


def parse_report(text: str) -> Report:
    """Split a Markdown report into blocks plus its Sources mapping."""
    lines = text.splitlines()
    blocks, sources, para, problems = [], {}, [], []
    in_sources, evidence_source, i = False, None, 0
    while i < len(lines):
        line = lines[i]
        entry = _source_entry(line)
        fence = _FENCE.match(line)
        if fence:
            _flush(blocks, para)
            i = _take_code(lines, i, fence.group(1), blocks)
            continue
        if entry and (in_sources or line.lstrip().startswith("[^")):
            _flush(blocks, para)
            if entry[0] in sources:
                problems.append(f"duplicate source ID [{entry[0]}]")
            sid, source = entry
            sources[sid] = source
            blocks.append(_source_block(sid, source))
            # Only the ledger's Sources section owns evidence. Standalone
            # footnote definitions register a destination, not a quote scope.
            evidence_source = source if in_sources else None
        elif evidence_source is not None and line.startswith((_LEGACY_PREFIX, _EVIDENCE_PREFIX)):
            _flush(blocks, para)
            i = _take_evidence(lines, i, evidence_source, blocks, problems)
        elif line.lstrip().startswith(_EVIDENCE_MARKERS) or (in_sources and _COUNT_ONLY.match(line)):
            problems.append(f"unmatched evidence marker at line {i + 1}; re-render with sources.py render --style evidence")
        elif line.lstrip().startswith(">"):
            _flush(blocks, para)
            blocks.append(Block("quote", parse_inline(line.strip()[1:].strip())))
        elif _starts_sources(lines, i):
            _flush(blocks, para)
            blocks.append(_list_or_heading(line) or Block("heading", parse_inline(line.strip()), level=2))
            in_sources, evidence_source = True, None
        elif not line.strip():
            _flush(blocks, para)
        elif _THEMATIC_BREAK.match(line):
            _flush(blocks, para)
            blocks.append(Block("rule"))
        elif _starts_table(lines, i):
            _flush(blocks, para)
            i = _take_table(lines, i, blocks)
            continue
        else:
            block = _list_or_heading(line)
            if block is None:
                para.append(line.strip())
            else:
                _flush(blocks, para)
                if block.kind == "heading":
                    in_sources, evidence_source = False, None
                blocks.append(block)
        i += 1
    _flush(blocks, para)
    report = Report(blocks, sources, problems)
    for run in report.all_runs():
        if run.problem:
            problems.append(run.problem)
        if run.link and (not run.text or not re.match(r"(?i)https?://[^/\s]+", run.link)):
            problems.append("only labelled HTTP(S) links can be exported; use an absolute web address")
    return report


def missing_sources(report: Report) -> list:
    """Citation ids used in the prose that the Sources block never defines."""
    return [cid for cid in report.cited_ids() if cid not in report.sources]
