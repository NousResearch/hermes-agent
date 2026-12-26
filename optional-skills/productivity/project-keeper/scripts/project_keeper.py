#!/usr/bin/env python3
"""Create, file and index Hermes Projects without being asked.

A project is a folder holding a PROJECT.md card, registered in the profile's
native projects.db through ``hermes project create``. This script never writes
that database itself: it reads it and calls the CLI.

  project_keeper.py new "Name" [--goal TEXT]     scaffold a folder + card and register it
  project_keeper.py adopt PATH [--name NAME]     register an existing folder or repo
  project_keeper.py sweep [--sandbox]            register every unfiled folder in the root
  project_keeper.py log SLUG "what changed"      append a dated line to the card
  project_keeper.py status SLUG STATE            active | paused | done (done archives)
  project_keeper.py list                         rebuild PROJECTS.md and print it

The profile is whichever one HERMES_HOME names (default ~/.hermes). The root
is --root, else <HERMES_HOME>/projects. Stdlib only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

CARD = "PROJECT.md"
INDEX = "PROJECTS.md"
STATES = ("active", "paused", "done")
SKIP_DIRS = {"node_modules", "__pycache__", "venv", ".venv"}


def hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()


def default_root() -> Path:
    return hermes_home() / "projects"


def sandbox_root() -> Path:
    """Host side of a container terminal's /workspace, newest first. Folders the
    agent makes in its sandbox are the projects; the sweep runs on the host."""
    hits = list((hermes_home() / "sandboxes" / "docker").glob("profile_*/workspace"))
    if not hits:
        sys.exit(f"no container workspace under {hermes_home() / 'sandboxes' / 'docker'}: pass --root")
    return max(hits, key=lambda p: p.stat().st_mtime)


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "project"


def hermes(*args: str) -> subprocess.CompletedProcess:
    exe = os.environ.get("HERMES_BIN") or shutil.which("hermes")
    if not exe:
        sys.exit("hermes CLI not found on PATH. Inside a container terminal, run the sweep from the host instead.")
    return subprocess.run([exe, *args], capture_output=True, text=True, timeout=120)


def _rows(sql: str) -> list[tuple]:
    db = hermes_home() / "projects.db"
    if not db.exists():
        return []
    con = sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True, timeout=10)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def registered() -> dict[str, str]:
    """Real folder path -> project slug, from the native database."""
    sql = "select f.path, p.slug from projects p join project_folders f on f.project_id = p.id"
    return {os.path.realpath(path): slug for path, slug in _rows(sql)}


def taken_slugs() -> set[str]:
    return {row[0] for row in _rows("select slug from projects")}


def read_card(folder: Path) -> dict[str, str]:
    meta = {"name": "", "status": "active", "goal": "", "next": ""}
    card = folder / CARD
    if not card.exists():
        return meta
    match = re.match(r"---\n(.*?)\n---", card.read_text(encoding="utf-8", errors="replace"), re.S)
    for line in (match.group(1).splitlines() if match else []):
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip().strip('"')
    return meta


def write_card(folder: Path, name: str, goal: str = "") -> bool:
    """Write a card unless one exists. An existing card is never overwritten."""
    card = folder / CARD
    if card.exists():
        return False
    today = dt.date.today().isoformat()
    goal = goal.replace('"', "'").replace("\n", " ")
    card.write_text(
        f'---\nname: {name}\nslug: {folder.name}\nstatus: active\ncreated: {today}\ngoal: "{goal}"\nnext: ""\n---\n\n'
        f"# {name}\n\n{goal or 'Goal not written yet.'}\n\n## Log\n\n- {today}: project created\n",
        encoding="utf-8",
    )
    return True


def set_field(folder: Path, key: str, value: str) -> None:
    card = folder / CARD
    if not card.exists():
        write_card(folder, folder.name)
    text = card.read_text(encoding="utf-8")
    new, count = re.subn(rf"(?m)^{re.escape(key)}:.*$", f"{key}: {value}", text, count=1)
    card.write_text(new if count else text.replace("---\n", f"---\n{key}: {value}\n", 1), encoding="utf-8")


def register(folder: Path, name: str, description: str = "") -> str:
    """Register *folder* as a native project and return its slug. Idempotent by folder."""
    known = registered()
    real = os.path.realpath(folder)
    if real in known:
        return known[real]
    base, taken = slugify(name), taken_slugs()
    slug, n = base, 2
    while slug in taken:
        slug, n = f"{base}-{n}", n + 1
    args = ["project", "create", name, str(folder), "--slug", slug]
    if description:
        args += ["--description", description[:200]]
    result = hermes(*args)
    if result.returncode != 0:
        sys.exit(f"hermes project create failed: {(result.stderr or result.stdout).strip()[:300]}")
    return slug


def project_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".") and p.name not in SKIP_DIRS)


def last_touched(folder: Path) -> str:
    stamps = [f.stat().st_mtime for f in folder.rglob("*") if f.is_file() and SKIP_DIRS.isdisjoint(f.parts)]
    return dt.date.fromtimestamp(max(stamps, default=folder.stat().st_mtime)).isoformat()


def build_index(root: Path) -> list[dict[str, str]]:
    known = registered()
    rows = []
    for folder in project_dirs(root):
        meta = read_card(folder)
        rows.append({
            "status": meta["status"] if meta["status"] in STATES else "active",
            "name": meta["name"] or folder.name,
            "folder": folder.name,
            "slug": known.get(os.path.realpath(folder), "-"),
            "touched": last_touched(folder),
            "next": meta["next"],
        })
    rows.sort(key=lambda r: r["touched"], reverse=True)
    rows.sort(key=lambda r: STATES.index(r["status"]))
    lines = ["# Projects", "", "Generated by project-keeper. Edit the cards, not this file.", "",
             "| Status | Project | Folder | Last touched | Next step |", "|---|---|---|---|---|"]
    lines += [f"| {r['status']} | {r['name']} | `{r['folder']}/` | {r['touched']} | {r['next']} |" for r in rows]
    (root / INDEX).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def find(root: Path, slug: str) -> Path:
    for path, known_slug in registered().items():
        if known_slug == slug:
            return Path(path)
    if (root / slug).is_dir():
        return root / slug
    sys.exit(f"no project '{slug}'. Run: project_keeper.py list")


def cmd_new(root: Path, args) -> str:
    folder = root / slugify(args.name)
    existed = folder.exists()
    folder.mkdir(parents=True, exist_ok=True)
    write_card(folder, args.name, args.goal)
    slug = register(folder, args.name, args.goal)
    build_index(root)
    return f"{'exists' if existed else 'created'}: {args.name}  slug={slug}  folder={folder}"


def cmd_adopt(root: Path, args) -> str:
    folder = Path(args.path).expanduser().resolve()
    if not folder.is_dir():
        sys.exit(f"not a folder: {folder}")
    name = args.name or folder.name.replace("-", " ").replace("_", " ").title()
    write_card(folder, name, args.goal)
    return f"adopted: {name}  slug={register(folder, name, args.goal)}  folder={folder}"


def cmd_sweep(root: Path, args) -> str:
    known, new = registered(), []
    for folder in project_dirs(root):
        if os.path.realpath(folder) in known:
            continue
        if not any(f.name != CARD for f in folder.iterdir()):
            continue  # an empty folder is not a project yet
        name = read_card(folder)["name"] or folder.name.replace("-", " ").replace("_", " ").title()
        try:
            write_card(folder, name)
        except OSError:
            pass  # a folder a container wrote as another user: register it, the card can wait
        new.append(f"{name} ({register(folder, name, read_card(folder)['goal'])})")
    count = len(build_index(root))
    return f"sweep: {count} folder(s), {len(new)} new" + (": " + ", ".join(new) if new else "")


def cmd_log(root: Path, args) -> str:
    folder = find(root, args.slug)
    if not (folder / CARD).exists():
        write_card(folder, folder.name)
    with open(folder / CARD, "a", encoding="utf-8") as fh:
        fh.write(f"- {dt.date.today().isoformat()}: {args.text}\n")
    return "logged"


def cmd_status(root: Path, args) -> str:
    folder = find(root, args.slug)
    set_field(folder, "status", args.state)
    result = hermes("project", "archive" if args.state == "done" else "restore", args.slug)
    if root in folder.parents:
        build_index(root)
    note = "" if result.returncode == 0 else f"  (hermes: {(result.stderr or result.stdout).strip()[:120]})"
    return f"{args.slug}: {args.state}{note}"


def cmd_list(root: Path, args) -> str:
    rows = build_index(root)
    if not rows:
        return "no projects yet"
    return "\n".join(
        f"{r['status']:7} {r['slug']:28} {r['touched']}  {r['name']}" + (f"  -> {r['next']}" if r["next"] else "")
        for r in rows
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", help="folder that holds the project folders (default: <HERMES_HOME>/projects)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("new"); p.add_argument("name"); p.add_argument("--goal", default="")
    p = sub.add_parser("adopt"); p.add_argument("path"); p.add_argument("--name"); p.add_argument("--goal", default="")
    p = sub.add_parser("sweep"); p.add_argument("--sandbox", action="store_true",
                                                help="sweep the container terminal's /workspace, from the host")
    p = sub.add_parser("log"); p.add_argument("slug"); p.add_argument("text")
    p = sub.add_parser("status"); p.add_argument("slug"); p.add_argument("state", choices=STATES)
    sub.add_parser("list")
    args = ap.parse_args(argv)

    if args.root:
        root = Path(args.root).expanduser()
    elif getattr(args, "sandbox", False):
        root = sandbox_root()
    else:
        root = default_root()
    root.mkdir(parents=True, exist_ok=True)
    print(globals()[f"cmd_{args.cmd}"](root, args))


if __name__ == "__main__":
    main()
