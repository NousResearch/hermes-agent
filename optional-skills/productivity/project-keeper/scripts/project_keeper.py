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

The profile is whichever one HERMES_HOME names (default ~/.hermes). Like the
native store, every profile on a host shares <host root>/projects.db and sees only
the projects attached to it. The root is --root, else <HERMES_HOME>/projects.
Stdlib only.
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
import time
from pathlib import Path

CARD = "PROJECT.md"
INDEX = "PROJECTS.md"
STATES = ("active", "paused", "done")
SKIP_DIRS = {"node_modules", "__pycache__", "venv", ".venv"}


def hermes_home() -> Path:
    return Path(os.environ.get("HERMES_HOME") or Path.home() / ".hermes").expanduser()


def profile_scope() -> tuple[Path, str]:
    """``(host_root, profile_name)``, the rule of ``hermes_cli.projects_db.shared_projects_root``:
    ``<root>/profiles/<name>`` belongs to <root>; any other home is its own root."""
    home = hermes_home()
    if ".." in home.parts:
        home = Path(os.path.realpath(home))
    if home.parent.name == "profiles":
        return home.parent.parent, home.name
    return home, "default"


def default_root() -> Path:
    return hermes_home() / "projects"


def _has_entries(folder: Path) -> bool:
    try:
        return any(folder.iterdir())
    except OSError:
        return False


def sandbox_root() -> Path:
    """Host side of a container terminal's /workspace. Folders the agent makes in its
    sandbox are the projects; the sweep runs on the host.

    Layout is ``<sandbox dir>/docker/<task id>/workspace``. The newest non-empty one wins,
    so an empty probe container never shadows the workspace that holds the work."""
    custom = os.environ.get("TERMINAL_SANDBOX_DIR")
    docker = (Path(custom).expanduser() if custom else hermes_home() / "sandboxes") / "docker"
    hits = [p for p in docker.glob("*/workspace") if p.is_dir()]
    if custom:  # one directory can serve several profiles: leave the others' containers alone
        own = re.escape(profile_scope()[1])
        hits = [p for p in hits if not p.parent.name.startswith("profile_")
                or re.fullmatch(rf"profile_{own}-[0-9a-f]{{12}}", p.parent.name)]
    if not hits:
        sys.exit(f"no container workspace under {docker}: pass --root")
    return max(hits, key=lambda p: (_has_entries(p), p.stat().st_mtime))


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:48] or "project"


def hermes(*args: str) -> subprocess.CompletedProcess:
    exe = os.environ.get("HERMES_BIN") or shutil.which("hermes")
    if not exe:
        sys.exit("hermes CLI not found on PATH. Inside a container terminal, run the sweep from the host instead.")
    home = hermes_home()
    # From the host root the CLI follows a sticky `hermes profile use`; the helper reads "default", so write there too.
    sticky = home / "active_profile"
    pin = []
    if profile_scope()[1] == "default" and sticky.is_file() and sticky.read_text(encoding="utf-8-sig").strip() not in ("", "default"):
        pin = ["--profile", "default"]
    return subprocess.run([exe, *pin, *args], capture_output=True, text=True, timeout=120, check=False,
                          env={**os.environ, "HERMES_HOME": str(home)})


def _query(db: Path, sql: str, params: tuple = ()) -> list[tuple]:
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=10)
    try:
        return con.execute(sql, params).fetchall()
    finally:
        con.close()


def _has_table(db: Path, table: str) -> bool:
    return bool(_query(db, "select 1 from sqlite_master where type = 'table' and name = ?", (table,)))


def _databases() -> list[Path]:
    """The shared store, plus this profile's pre-sharing file while the store has not imported it."""
    root, name = profile_scope()
    shared, own = root / "projects.db", hermes_home() / "projects.db"
    found = [shared] if shared.is_file() else []
    if name != "default" and own.is_file() and not (
        found and _has_table(shared, "project_meta")
        and _query(shared, "select 1 from project_meta where key = ?", (f"migrated_profile:{name}",))
    ):
        found.append(own)
    return found


def _scope(db: Path) -> tuple[str, tuple]:
    """WHERE clause limiting *db* to the current profile's projects."""
    root, name = profile_scope()
    if db != root / "projects.db":
        return "1", ()  # the profile's own legacy file
    if not _has_table(db, "project_agents"):
        return ("1" if name == "default" else "0"), ()  # pre-sharing rows belong to default
    attached = "exists (select 1 from project_agents a where a.project_id = p.id and a.profile = ?)"
    if name == "default":  # the CLI backfills unattached rows to default the next time it opens the store
        attached = f"({attached} or not exists (select 1 from project_agents a where a.project_id = p.id))"
    return attached, (name,)


def projects() -> list[dict]:
    """This profile's native projects that have a folder, primary folder first."""
    found: dict[tuple, dict] = {}
    for db in _databases():
        where, params = _scope(db)
        sql = ("select p.id, p.slug, p.name, p.archived, f.path from projects p "
               f"join project_folders f on f.project_id = p.id where {where} order by f.is_primary desc")
        for pid, slug, name, archived, path in _query(db, sql, params):
            project = found.setdefault((db, pid), {"id": pid, "slug": slug, "name": name, "archived": archived, "folders": []})
            project["folders"].append(os.path.realpath(path))
    return list(found.values())


def registered() -> dict[str, str]:
    """Real folder path -> project slug, for this profile."""
    known: dict[str, str] = {}
    for project in projects():
        for path in project["folders"]:
            known.setdefault(path, project["slug"])
    return known


def taken_slugs() -> set[str]:
    """Every slug in the store: slugs are unique across the profiles that share it."""
    return {row[0] for db in _databases() for row in _query(db, "select slug from projects")}


def read_card(folder: Path) -> dict[str, str]:
    meta = {"name": "", "status": "active", "goal": "", "next": ""}
    card = folder / CARD
    if os.path.islink(card):
        return meta
    try:
        text = card.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return meta
    match = re.match(r"---\n(.*?)\n---", text, re.DOTALL)
    for line in (match.group(1).splitlines() if match else []):
        key, sep, value = line.partition(":")
        if sep:
            meta[key.strip()] = value.strip().strip('"')
    return meta


def write_card(folder: Path, name: str, goal: str = "") -> bool:
    """Write a card unless one exists. An existing card is never overwritten."""
    card = folder / CARD
    if os.path.islink(card) or card.exists():
        return False
    today = dt.date.today().isoformat()
    goal = goal.replace('"', "'").replace("\n", " ")
    card.write_text(
        f'---\nname: {name}\nslug: {folder.name}\nstatus: active\ncreated: {today}\ngoal: "{goal}"\nnext: ""\n---\n\n'
        f"# {name}\n\n{goal or 'Goal not written yet.'}\n\n## Log\n\n- {today}: project created\n",
        encoding="utf-8",
    )
    return True


def writable_card(folder: Path) -> Path:
    """The card path. A link is refused: a container could aim one at any host file."""
    card = folder / CARD
    if os.path.islink(card):
        sys.exit(f"{card} is a symlink: not writing through it")
    return card


def set_field(folder: Path, key: str, value: str) -> None:
    card = writable_card(folder)
    if not card.exists():
        write_card(folder, folder.name)
    text = card.read_text(encoding="utf-8")
    new, count = re.subn(rf"(?m)^{re.escape(key)}:.*$", f"{key}: {value}", text, count=1)
    card.write_text(new if count else text.replace("---\n", f"---\n{key}: {value}\n", 1), encoding="utf-8")


def lookup(folder: Path) -> tuple[dict, str] | None:
    """``(project, registered path)`` for *folder*, by exact real path first.

    The store holds host paths, so a container's ``/workspace/...`` is also matched by its
    trailing segments, longest first, down to the basename. Only ``/workspace`` paths: any
    other folder that merely shares a name is a different project."""
    real = os.path.realpath(folder)
    known: dict[str, dict] = {}
    for project in projects():
        for path in project["folders"]:
            known.setdefault(path, project)
    if real in known:
        return known[real], real
    parts = Path(real).parts
    if len(parts) < 3 or parts[:2] != (os.sep, "workspace"):
        return None
    for start in range(1, len(parts)):
        tail = parts[start:]
        hits = [(project, path) for path, project in known.items() if Path(path).parts[-len(tail):] == tail]
        if len({project["slug"] for project, _ in hits}) > 1:
            listing = "".join(f"\n  slug={project['slug']}  id={project['id']}  folder={path}" for project, path in hits)
            sys.exit(f"{real} matches more than one project, not guessing:{listing}")
        if hits:
            return hits[0]
    return None


def found_elsewhere(folder: Path) -> str | None:
    """The report for a project registered under another path than *folder*. Writes nothing."""
    hit = lookup(folder)
    if not hit or hit[1] == os.path.realpath(folder):
        return None
    project, path = hit
    return f"found: {project['name']}  slug={project['slug']}  id={project['id']}  folder={path}"


def register(folder: Path, name: str, description: str = "") -> dict:
    """Register *folder* as a native project and return its id and slug. Idempotent by folder."""
    hit = lookup(folder)
    if hit:
        return hit[0]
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
    created = lookup(folder)  # the CLI has the last word on the slug
    return created[0] if created else {"id": "-", "slug": slug}


def project_dirs(root: Path, follow_links: bool = True) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and (follow_links or not p.is_symlink())
                  and not p.name.startswith(".") and p.name not in SKIP_DIRS)


def last_touched(folder: Path) -> str:
    stamps = []
    for here, dirs, files in os.walk(folder):  # skips what it cannot read
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        stamps += [os.path.getmtime(f) for f in (os.path.join(here, n) for n in files) if os.path.isfile(f)]
    stamp = max(stamps, default=folder.stat().st_mtime)
    return time.strftime("%Y-%m-%d", time.localtime(stamp))


def build_index(root: Path, sandbox: bool = False) -> list[dict[str, str]]:
    """Index the folders under *root* and this profile's projects that live elsewhere.
    A container can read its own workspace, so a sandbox index stays inside it."""
    native = projects()
    by_path: dict[str, dict] = {}
    for project in native:
        for path in project["folders"]:
            by_path.setdefault(path, project)
    listed = {os.path.realpath(f): (f, f"{f.name}/") for f in project_dirs(root, follow_links=not sandbox)}
    real_root = Path(os.path.realpath(root))
    for project in [] if sandbox else native:
        if any(path in listed for path in project["folders"]):
            continue
        path = next((p for p in project["folders"] if os.path.isdir(p)), None)
        if path and Path(path) != real_root:
            folder = Path(path)
            inside = real_root in folder.parents
            listed[path] = (folder, f"{folder.relative_to(real_root)}/" if inside else path)

    rows = []
    for real, (folder, shown) in listed.items():
        meta, project = read_card(folder), by_path.get(real)
        status = meta["status"] if meta["status"] in STATES else "active"
        if project and project["archived"] and not os.path.exists(folder / CARD):
            status = "done"
        rows.append({
            "status": status,
            "name": meta["name"] or (project["name"] if project else folder.name),
            "folder": shown,
            "slug": project["slug"] if project else "-",
            "touched": last_touched(folder),
            "next": meta["next"],
        })
    rows.sort(key=lambda r: r["touched"], reverse=True)
    rows.sort(key=lambda r: STATES.index(r["status"]))
    lines = ["# Projects", "", "Generated by project-keeper. Edit the cards, not this file.", "",
             "| Status | Project | Folder | Last touched | Next step |", "|---|---|---|---|---|"]
    lines += [f"| {r['status']} | {r['name']} | `{r['folder']}` | {r['touched']} | {r['next']} |" for r in rows]
    if not os.path.islink(root / INDEX):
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
    if report := found_elsewhere(folder):
        return report
    existed = folder.exists()
    folder.mkdir(parents=True, exist_ok=True)
    write_card(folder, args.name, args.goal)
    project = register(folder, args.name, args.goal)
    build_index(root)
    verb = "exists" if existed else "created"
    return f"{verb}: {args.name}  slug={project['slug']}  id={project['id']}  folder={folder}"


def cmd_adopt(root: Path, args) -> str:
    folder = Path(args.path).expanduser().resolve()
    if report := found_elsewhere(folder):
        return report
    if not folder.is_dir():
        sys.exit(f"not a folder: {folder}")
    name = args.name or folder.name.replace("-", " ").replace("_", " ").title()
    write_card(folder, name, args.goal)
    project = register(folder, name, args.goal)
    build_index(root)
    return f"adopted: {name}  slug={project['slug']}  id={project['id']}  folder={folder}"


def cmd_sweep(root: Path, args) -> str:
    new = []
    for folder in project_dirs(root, follow_links=not args.sandbox):
        if lookup(folder):
            continue
        if not any(f.name != CARD for f in folder.iterdir()):
            continue  # an empty folder is not a project yet
        name = read_card(folder)["name"] or folder.name.replace("-", " ").replace("_", " ").title()
        try:
            write_card(folder, name)
        except OSError:
            pass  # a folder a container wrote as another user: register it, the card can wait
        new.append(f"{name} ({register(folder, name, read_card(folder)['goal'])['slug']})")
    count = len(build_index(root, sandbox=args.sandbox))
    return f"sweep: {count} project(s), {len(new)} new" + (": " + ", ".join(new) if new else "")


def cmd_log(root: Path, args) -> str:
    folder = find(root, args.slug)
    card = writable_card(folder)
    if not card.exists():
        write_card(folder, folder.name)
    with open(card, "a", encoding="utf-8") as fh:
        fh.write(f"- {dt.date.today().isoformat()}: {args.text}\n")
    return "logged"


def cmd_status(root: Path, args) -> str:
    folder = find(root, args.slug)
    set_field(folder, "status", args.state)
    result = hermes("project", "archive" if args.state == "done" else "restore", args.slug)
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
