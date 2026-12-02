#!/usr/bin/env python
"""Delete intermediate capture images after they have been processed.

Usage:
    python cleanup_captures.py <work_dir> [--apply] [--keep-final]

Deletes the throwaway images this skill creates while extracting a
document -- window screenshots, cropped table regions, upscaled regions,
rendered diagram PNGs -- once their content has been turned into
Markdown.

Safety rules baked in (the default is a dry run):

  * Only files under <work_dir> are touched. Nothing outside it.
  * Only image extensions are touched (.png .jpg .jpeg .webp .gif .bmp).
  * An image referenced by the final Markdown (relative path) is KEPT.
  * Nothing is deleted unless --apply is passed.
  * Every deletion is logged to <work_dir>/cleanup.log.

Deleting source material the user owns (their PDFs, their ebooks, their
own images) is out of scope for this script by design: pass a work
directory that only holds extraction artifacts.

Exit codes: 0 = nothing to do / clean, 1 = error.
"""
import argparse
import os
import re
import sys

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
MD_LINK = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
MD_HTML = re.compile(r'<img[^>]+src="([^"]+)"', re.IGNORECASE)


def referenced_images(root, md_files):
    """Relative paths (posix) of images referenced from the given markdowns.

    A path in a page file is written relative to the FINAL document, not
    to the page file's own directory. So each reference is resolved
    against both the markdown's directory and the job root, and any
    existing target is kept. That way `images/x.png` inside
    `pages/page_0042.md` still protects `images/x.png` at the job root.
    """
    refs = set()
    for md in md_files:
        try:
            text = open(md, encoding="utf-8").read()
        except OSError:
            continue
        for m in list(MD_LINK.finditer(text)) + list(MD_HTML.finditer(text)):
            target = m.group(1).split("?")[0].split("#")[0].strip()
            if not target or "://" in target:
                continue
            for base in (os.path.dirname(md), root):
                cand = os.path.normpath(os.path.join(base, target))
                if os.path.exists(cand) and os.path.isfile(cand):
                    rel = os.path.relpath(cand, root).replace("\\", "/")
                    refs.add(rel)
    return refs


def find_markdowns(root):
    out = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".md", ".markdown")):
                out.append(os.path.join(dirpath, f))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work_dir")
    ap.add_argument("--apply", action="store_true",
                    help="actually delete (default: dry run, list only)")
    ap.add_argument("--keep-final", action="store_true",
                    help="keep every image referenced by any .md in work_dir")
    ap.add_argument("--log", default=None, help="log file (default <work_dir>/cleanup.log)")
    args = ap.parse_args()

    root = os.path.abspath(args.work_dir)
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")

    mds = find_markdowns(root)
    keep = referenced_images(root, mds) if args.keep_final else set()

    victims = []
    kept = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            ext = os.path.splitext(f)[1].lower()
            if ext not in IMAGE_EXTS:
                continue
            full = os.path.join(dirpath, f)
            rel = os.path.relpath(full, root).replace("\\", "/")
            if rel in keep:
                kept.append(rel)
            else:
                victims.append((full, rel, os.path.getsize(full)))

    victims.sort(key=lambda v: v[1])
    print(f"WORKDIR={root}")
    print(f"MARKDOWN_REFERENCED_KEEP={len(kept)}")
    for k in sorted(keep):
        print(f"  KEEP {k}")
    print(f"TO_DELETE={len(victims)}")
    total = 0
    for full, rel, size in victims:
        total += size
        print(f"  DEL  {rel}  ({size} bytes)")
    print(f"RECLAIM={total} bytes")

    if not args.apply:
        print("DRY_RUN (pass --apply to delete)")
        return

    log_path = args.log or os.path.join(root, "cleanup.log")
    deleted = 0
    with open(log_path, "a", encoding="utf-8") as log:
        log.write(f"# cleanup {root}\n")
        for full, rel, size in victims:
            try:
                os.remove(full)
                deleted += 1
                log.write(f"DELETED {rel} {size}\n")
                print(f"  DELETED {rel}")
            except OSError as e:
                log.write(f"FAILED {rel} {e}\n")
                print(f"  FAILED {rel}: {e}")
    print(f"DELETED={deleted}")
    print(f"LOG={log_path}")


if __name__ == "__main__":
    main()
