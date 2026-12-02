"""Merge per-page Markdown files into one integrated document.

Usage:
    python assemble_final.py <pages_dir> <output.md> [--title T] [--source S]
                             [--range "42-120"] [--toc]

Reads page_*.md files, sorts by the numeric page id, strips the per-page
H1 marker (kept as an HTML comment), and writes a single document with
front matter and a table of contents.

Every page block is kept verbatim -- the script never rewrites prose, so
whatever you transcribed stays exactly as written.
"""
import argparse
import os
import re
import sys

PAGE_RE = re.compile(r"^page_(\d+)\.md$", re.IGNORECASE)
GLOB_RE = re.compile(r"^(.*?)(\d+)\.md$", re.IGNORECASE)
H1_RE = re.compile(r"^#\s+(.*)$")
TYPE_MARK = re.compile(r"^<!--\s*type:\s*(\w+)\s*-->\s*$")


def page_files(pages_dir, pattern="page_*.md"):
    """Return (number, path) pairs, sorted by number.

    `pattern` selects the files; the trailing digits become the number.
    Default picks page_NNNN.md. The rewritten deliverable sections use a
    different prefix (e.g. section_001.md) so they never mix with the
    raw capture files.
    """
    import fnmatch
    found = []
    for name in os.listdir(pages_dir):
        if not fnmatch.fnmatch(name, pattern):
            continue
        m = GLOB_RE.match(name)
        if m:
            found.append((int(m.group(2)), os.path.join(pages_dir, name)))
    found.sort()
    return found


def read_page(path):
    """Return (title, body).

    The per-page file may carry `<!-- type: text|table|figure|... -->`
    markers (see templates/page-template.md). They are working notes for
    the capture step, not part of the deliverable, so they are stripped
    here -- but they are counted so the caller can report what the page
    contained.
    """
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    lines = raw.splitlines()
    title = ""
    if lines and H1_RE.match(lines[0]):
        title = H1_RE.match(lines[0]).group(1).strip()
        lines = lines[1:]
    types = []
    kept = []
    for ln in lines:
        m = TYPE_MARK.match(ln)
        if m:
            types.append(m.group(1))
            continue
        kept.append(ln)
    lines = kept
    while lines and not lines[0].strip():
        lines = lines[1:]
    return title, "\n".join(lines).rstrip(), types


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pages_dir")
    ap.add_argument("output")
    ap.add_argument("--title", default="")
    ap.add_argument("--note", default="", help="one-line note under the title")
    ap.add_argument("--show-source-meta", action="store_true",
                    help="include source / 원서 / 변형 방식 lines in the front matter "
                         "(internal copies only - off by default)")
    ap.add_argument("--source", default="")
    ap.add_argument("--range", dest="rng", default="")
    ap.add_argument("--toc", action="store_true")
    ap.add_argument("--glob", default="page_*.md",
                    help="file pattern of the sections to merge (default page_*.md)")
    ap.add_argument("--source-book", default="", help="source book title + author")
    ap.add_argument("--derived-note", default="", help="how this document was derived")
    ap.add_argument("--use-note", default="", help="intended use of this document")
    ap.add_argument("--license", default="", help="license of this derivative")
    ap.add_argument("--marker", default="page",
                    help="marker word for the per-section comment (page / section)")
    ap.add_argument("--toc-suffix", default="",
                    help="TOC suffix template for each entry")
    args = ap.parse_args()

    pages = page_files(args.pages_dir, args.glob)
    if not pages:
        raise SystemExit(f"no page_*.md files in {args.pages_dir}")

    body = []
    headings = []
    all_types = []
    for num, path in pages:
        title, text, types = read_page(path)
        all_types.extend(types)
        if args.toc and title:
            slug = re.sub(r"[^\w가-힣]+", "-", title).strip("-")
            headings.append((num, title, slug))
        # the page title IS the section heading of the integrated document
        if title:
            body.append(f"## {title}\n")
        body.append(f"<!-- {args.marker} {num} -->\n\n{text}\n")

    out = []
    if args.title:
        out.append(f"# {args.title}\n")
    meta = []
    # The shipped document does NOT cite the source book. It is the
    # user's own writing about the subject, not a reproduction of the
    # book - naming the book would misrepresent it as a derivative of
    # that work. Source metadata is opt-in for internal copies.
    if args.note:
        meta.append(f"- {args.note}")
    if args.use_note:
        meta.append(f"- **사용 범위**: {args.use_note}")
    if args.license:
        meta.append(f"- **이 산출물의 라이선스**: {args.license}")
    if args.show_source_meta:
        if args.source:
            meta.append(f"- **출처**: {args.source}")
        if args.rng:
            meta.append(f"- **수집 범위**: {args.rng}")
        if args.source_book:
            meta.append(f"- **원서**: {args.source_book}")
        if args.derived_note:
            meta.append(f"- **변형 방식**: {args.derived_note}")
    meta.append(f"- **섹션 수**: {len(pages)}")
    if meta:
        out.append("\n".join(meta) + "\n")

    if args.toc and headings:
        out.append("## 목차\n")
        for num, title, slug in headings:
            suffix = f" ({args.toc_suffix.format(n=num)})" if args.toc_suffix else ""
            out.append(f"- [{title}](#{slug}){suffix}")
        out.append("")

    out.append("\n".join(body))

    with open(args.output, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))

    print(f"PAGES={len(pages)}")
    print("BLOCKTYPES=" + ",".join(sorted(set(all_types))))
    print(f"FIRST={pages[0][0]} LAST={pages[-1][0]}")
    print(f"BYTES={os.path.getsize(args.output)}")
    print(f"OUT={args.output}")


if __name__ == "__main__":
    main()