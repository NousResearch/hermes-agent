#!/usr/bin/env python
"""Validate (and optionally render) Mermaid diagrams inside a Markdown file.

Usage:
    python mermaid_check.py <file.md> [--render outdir]

Checks every ```mermaid fenced block for the mistakes that actually break
Mermaid rendering:

  - missing or unknown diagram type on the first line
  - a flowchart with no direction (TD/TB/LR/RL/BT)
  - unbalanced brackets / braces / quotes
  - a node label containing ( ) { } [ ] | without quotes  <- real parse error
  - a Mermaid keyword used as a node id (end, graph, subgraph, class, ...)

With --render, each diagram is written to its own .mmd file and rendered
with the local Mermaid renderer (scripts/mermaid_render.js), which is the
authoritative check -- the parser error message is reported verbatim.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NODE_RENDERER = os.path.join(HERE, "mermaid_render.js")

FENCE = re.compile(r"^```mermaid\s*$")
CLOSED = re.compile(r"^```\s*$")

DIAGRAM_TYPES = {
    "flowchart", "graph", "sequenceDiagram", "classDiagram", "stateDiagram",
    "stateDiagram-v2", "erDiagram", "journey", "gantt", "pie", "gitGraph",
    "mindmap", "timeline", "quadrantChart", "requirementDiagram",
    "C4Context", "sankey-beta", "block-beta", "architecture-beta",
    "packet-beta", "kanban", "radar-beta", "treemap-beta",
}

RESERVED = {
    "end", "graph", "subgraph", "class", "click", "style", "linkStyle",
    "classDef", "direction", "flowchart", "state", "note", "loop", "alt",
    "else", "opt", "par", "and", "rect", "activate", "deactivate",
}

# node id followed by a shape:  A[Text]  A(Text)  A((Text))  A{Text}  A[[Text]]
NODE_RE = re.compile(
    r"([A-Za-z0-9_]+)\s*(\[\[[^\]]*\]\]|\[[^\]]*\]|\(\([^)]*\)\)|\([^)]*\)|\{[^}]*\})"
)
EDGE_CLEAN = re.compile(
    r"([A-Za-z0-9_]+)\s*(?:--\s*[-.=]*>\s*|==\s*>\s*|-\.->|-->|---)\s*([A-Za-z0-9_]+)"
)
SHAPE_STRIP = re.compile(r"(\[\[[^\]]*\]\]|\[[^\]]*\]|\(\([^)]*\)\)|\([^)]*\)|\{[^}]*\})")
# Characters that actually break an UNQUOTED Mermaid node label.
# Verified against mermaid 11.17.2 by rendering each case:
#   , ; : #  -> render fine unquoted
#   ( ) { } [ ] |  -> Parse error, label must be quoted
NEEDS_QUOTE = set("(){}[]|")


def _strip_shapes(line):
    return SHAPE_STRIP.sub(" ", line)


def split_blocks(lines):
    """Return list of (start_line_index, [diagram_source_lines])."""
    blocks = []
    i = 0
    while i < len(lines):
        if FENCE.match(lines[i]):
            start = i
            body = []
            i += 1
            while i < len(lines) and not CLOSED.match(lines[i]):
                body.append(lines[i])
                i += 1
            blocks.append((start + 1, body))
        i += 1
    return blocks


def check_block(body, report, idx, start_line):
    src = "\n".join(body)
    stripped = [l for l in body if l.strip()]
    if not stripped:
        report.append(f"block#{idx} (line {start_line}): EMPTY")
        return

    first = stripped[0].strip()
    head = re.match(r"^([A-Za-z0-9_-]+)", first)
    if not head:
        report.append(f"block#{idx} (line {start_line}): no diagram type on first line")
    else:
        dtype = head.group(1)
        if dtype not in DIAGRAM_TYPES:
            report.append(f"block#{idx} (line {start_line}): unknown diagram type '{dtype}'")
        if dtype in ("flowchart", "graph") and not re.search(r"\b(TD|TB|LR|RL|BT)\b", first):
            report.append(f"block#{idx} (line {start_line}): flowchart without direction (TD/TB/LR/...)")

    # bracket balance (ignoring text inside quotes)
    cleaned = re.sub(r'"[^"]*"', "", src)
    for open_c, close_c in (("(", ")"), ("[", "]"), ("{", "}")):
        if cleaned.count(open_c) != cleaned.count(close_c):
            report.append(
                f"block#{idx} (line {start_line}): unbalanced '{open_c}{close_c}' "
                f"({cleaned.count(open_c)} vs {cleaned.count(close_c)})"
            )
    if src.count('"') % 2:
        report.append(f"block#{idx} (line {start_line}): odd number of double quotes")

    # node/edge scan for flowchart-family diagrams
    if head and head.group(1) in ("flowchart", "graph"):
        declared = {}
        for ln in body:
            s = ln.strip()
            if not s or s.startswith("%%"):
                continue
            if re.match(r"^(subgraph|end|classDef|class|style|linkStyle|click|direction)\b", s) \
                    and not re.search(r"(-{2,}>|={2,}>|-\.->|--x|--o)", s):
                continue

            # labels declared on this line
            for m in NODE_RE.finditer(s):
                nid = m.group(1)
                shape = m.group(2)
                inner = shape
                for o, c in (("[[", "]]"), ("((", "))"), ("[", "]"), ("(", ")"), ("{", "}")):
                    if inner.startswith(o) and inner.endswith(c):
                        inner = inner[len(o):len(inner) - len(c)]
                        break
                if nid.lower() in RESERVED:
                    report.append(
                        f"block#{idx} (line {start_line}): reserved word used as node id '{nid}'")
                if nid in declared and declared[nid] != shape:
                    report.append(
                        f"block#{idx} (line {start_line}): duplicate node id '{nid}'")
                declared.setdefault(nid, shape)
                if inner and inner != shape:
                    quoted = inner.strip().startswith('"') and inner.strip().endswith('"')
                    if not quoted and any(ch in NEEDS_QUOTE for ch in inner):
                        report.append(
                            f"block#{idx} (line {start_line}): node '{nid}' label needs quotes "
                            f"(contains ( ) {{ }} [ ] |) -> \"{inner.strip()}\"")

            # edges, with shapes stripped so `A[x] --> B[y]` is still an edge
            bare = _strip_shapes(s)
            for m in EDGE_CLEAN.finditer(bare):
                for nid in (m.group(1), m.group(2)):
                    if nid.lower() in RESERVED:
                        report.append(
                            f"block#{idx} (line {start_line}): reserved word used as node id '{nid}'")
                    declared.setdefault(nid, None)
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("markdown")
    ap.add_argument("--render", help="directory for .mmd/.svg/.png output")
    args = ap.parse_args()

    with open(args.markdown, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    blocks = split_blocks(lines)
    if not blocks:
        print("NO_MERMAID_BLOCKS")
        return

    report = []
    sources = []
    for n, (start, body) in enumerate(blocks, 1):
        sources.append((n, start, check_block(body, report, n, start)))

    print(f"BLOCKS={len(blocks)}")
    if report:
        print(f"ISSUES={len(report)}")
        for r in report:
            print("  - " + r)
    else:
        print("ISSUES=0")

    if args.render:
        os.makedirs(args.render, exist_ok=True)
        mmd_dir = os.path.join(args.render, "mmd")
        out_dir = os.path.join(args.render, "img")
        os.makedirs(mmd_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        for n, start, src in sources:
            with open(os.path.join(mmd_dir, f"diagram_{n:02d}_line{start}.mmd"), "w",
                      encoding="utf-8") as fh:
                fh.write(src + "\n")
        node = shutil.which("node")
        if node and os.path.exists(NODE_RENDERER):
            proc = subprocess.run(
                [node, NODE_RENDERER, "--batch", mmd_dir, out_dir, "--png"],
                capture_output=True, timeout=900, check=False)
            out = (proc.stdout or b"").decode("utf-8", "replace")
            err = (proc.stderr or b"").decode("utf-8", "replace")
            for line in out.splitlines():
                if line.startswith(("SVG=", "PNG=")):
                    print(line)
            if err.strip():
                print(err.strip())
                report.append("render errors: see above (mermaid parse failed)")
        else:
            print(f"NO_NODE (written only) {mmd_dir}")


if __name__ == "__main__":
    main()