#!/usr/bin/python3
"""Check a Hermes profile for skill names the LOADER cannot resolve.

A duplicate skill name is not "two files sharing a name:" in the abstract — it
is two candidates the loader refuses to choose between, which makes the name
unloadable by bare name. This checker asks the loader itself, so a report
reflects what `skill_view` would do.

The loader has THREE lookup strategies, and the third one is invisible to a
`SKILL.md` census: a legacy flat `<anywhere>/<name>.md` is a load candidate
even though it carries no `SKILL.md`.

Usage:
    check-skill-name-collisions.py --self-test
    check-skill-name-collisions.py [--profile NAME]... [--json]

With no `--profile`, every profile on disk is checked. Exit code 0 when no
profile has an ambiguity, 1 otherwise.
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

EXCLUDED = (".git", ".github", ".hub", ".archive", ".curator_backups", ".locks",
            ".venv", "venv", "node_modules", "site-packages", "__pycache__")
SUPPORT = ("references", "templates", "assets", "scripts")
AMBIGUOUS = "Ambiguous skill name"


# ---------------------------------------------------------------- interpreter
def reexec_for_payload():
    """The Hermes payload uses PEP 604 unions, so it needs Python 3.10+.

    A script under `scripts/` may be invoked with the host's /usr/bin/python3
    (3.9), which cannot import the payload at all. Re-exec into the venv
    interpreter rather than failing with a TypeError from deep inside an
    import.
    """
    return
    candidates = [os.path.expanduser("~/.hermes/hermes-agent/venv/bin/python"),
                  os.path.expanduser("~/.hermes/hermes-agent/.venv/bin/python3.11")]
    for c in candidates:
        if os.path.exists(c) and os.path.realpath(c) != os.path.realpath(sys.executable):
            os.execv(c, [c, os.path.abspath(__file__)] + sys.argv[1:])
    sys.stderr.write("ERROR: needs Python 3.10+ to import the Hermes payload; "
                     "no Hermes venv interpreter found.\n")
    raise SystemExit(2)


def bootstrap_payload():
    """Make `tools.skills_tool` importable.

    The venv python drops site-packages for script-file runs, so add both the
    source tree and the interpreter's purelib explicitly.
    """
    import sysconfig
    paths = [os.path.expanduser("~/.hermes/hermes-agent"),
             sysconfig.get_paths().get("purelib", "")]
    canary = ("/Applications/Hermes Agent Canary.app/Contents/Resources/"
              "agent-payload/hermes-agent")
    if os.path.isdir(canary):
        paths.append(canary)
    for p in paths:
        if p and p not in sys.path:
            sys.path.insert(0, p)


# ------------------------------------------------------------------- helpers
def declared_name(skill_md):
    """Frontmatter `name:` of a SKILL.md, or None."""
    try:
        text = skill_md.read_text(errors="replace")
    except OSError:
        return None
    if not text.startswith("---"):
        return None
    end = text.find("\n---", 3)
    fm = text[3:end] if end != -1 else text[3:]
    for line in fm.splitlines():
        if line.startswith("name:"):
            return line.split(":", 1)[1].strip().strip("\"'")
    return None


def live_names(root):
    """name -> [SKILL.md paths] for the loadable skills under root."""
    out = {}
    for sm in sorted(root.rglob("SKILL.md")):
        if any(p in EXCLUDED for p in sm.parts):
            continue
        n = declared_name(sm)
        if n:
            out.setdefault(n, []).append(sm)
    return out


def flat_rivals(root, names):
    """Legacy flat `<name>.md` files sitting beside a live skill of that name.

    Reported as a SIGNAL, not an assertion: such a file is invisible to a
    `SKILL.md` census yet is a load candidate for that name. Uses the loader's
    OWN filters (package-owned markdown and support dirs excluded) so the scan
    matches what the loader would actually collect.
    """
    try:
        from tools.skills_tool import _iter_legacy_flat_md, _is_package_owned_markdown
        exact = True
    except Exception:  # health: allow BLE001 -- the loader may be absent, older, or raise at import time; every one of those means the exact filters are unavailable, which is what this fallback reports
        exact = False

    hits = []
    for name in sorted(names):
        if exact:
            candidates = list(_iter_legacy_flat_md(root, name + ".md"))
        else:
            candidates = list(root.rglob(name + ".md"))
        for md in candidates:
            if any(p in EXCLUDED for p in md.parts):
                continue
            if md.parent.name in SUPPORT:
                continue
            if exact and _is_package_owned_markdown(md, root):
                continue
            hits.append((name, str(md.relative_to(root))))
    return hits


def profile_roots(base):
    """(profile name, HERMES_HOME, skills root) for every profile on disk."""
    out = [("default", base, base / "skills")]
    profiles = base / "profiles"
    if profiles.is_dir():
        for d in sorted(profiles.iterdir()):
            if (d / "skills").is_dir():
                out.append((d.name, d, d / "skills"))
    return out


# -------------------------------------------------------------------- checks
def check_profile(name, home, root):
    """Drive the loader over every live name; report what it refuses."""
    os.environ["HERMES_HOME"] = str(home)
    for mod in ("tools.skills_tool", "agent.skill_utils"):
        sys.modules.pop(mod, None)
    from tools.skills_tool import locate_skill, skill_search_dirs

    roots, active = skill_search_dirs()
    names = live_names(root)
    dupes = {n: ps for n, ps in names.items() if len(ps) > 1}
    refused, notfound = [], []
    for n in sorted(names):
        err, _sd, _smd = locate_skill(n, None, roots)
        if err:
            text = str(err)
            if AMBIGUOUS in text:
                refused.append((n, text))
            elif "not found" in text:
                notfound.append(n)
    return {
        "profile": name,
        "skills_root": str(root),
        "active_skills_dir": str(active),
        "search_roots": [str(d) for _t, d in roots],
        "live_names": len(names),
        "duplicate_frontmatter_names": {n: [str(p) for p in ps]
                                        for n, ps in dupes.items()},
        "loader_refused": {n: t for n, t in refused},
        "not_found": notfound,
        "flat_rivals": flat_rivals(root, names),
    }


def render(report):
    lines = []
    for r in report:
        lines.append("=" * 72)
        lines.append("profile: {}".format(r["profile"]))
        lines.append("  skills root      : {}".format(r["skills_root"]))
        lines.append("  search roots     : {}".format(", ".join(r["search_roots"])))
        lines.append(f'  live names       : {r["live_names"]:d}')
        dupes = r["duplicate_frontmatter_names"]
        if dupes:
            lines.append("  DUPLICATE frontmatter names:")
            for n, ps in sorted(dupes.items()):
                lines.append(f"    !! {n}")
                for p in ps:
                    lines.append(f"       {p}")
        refused = r["loader_refused"]
        if refused:
            lines.append("  LOADER REFUSED (name unloadable by bare name):")
            for n, text in sorted(refused.items()):
                lines.append(f"    !! {n}")
                lines.append(f"       {text[:300]}")
        rivals = r["flat_rivals"]
        if rivals:
            lines.append("  legacy flat rivals (load candidates invisible to a "
                         "SKILL.md census):")
            for n, rel in rivals:
                lines.append(f"    - {n}  <- {rel}")
        if not dupes and not refused and not rivals:
            lines.append("  CLEAN: every live name resolves; no duplicates, no "
                         "flat rivals.")
    return "\n".join(lines)


def self_test():
    """Prove the checker fires on a known positive before trusting its zero.

    Fixture: two SKILL.md files in one root carrying the same frontmatter
    name with DIFFERENT bytes — the shape the loader refuses.
    """
    from tools.skills_tool import locate_skill, skill_search_dirs
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "skills"
        for rel, body in (("cat/alpha/SKILL.md", "alpha body one\n"),
                           ("cat/beta/alpha/SKILL.md", "alpha body two\n")):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("---\nname: alpha\ndescription: fixture\n---\n\n" + body)
        lone = root / "cat" / "gamma" / "SKILL.md"
        lone.parent.mkdir(parents=True, exist_ok=True)
        lone.write_text("---\nname: gamma\ndescription: fixture\n---\n\nunique\n")

        os.environ["HERMES_HOME"] = str(root.parent)
        roots, _active = skill_search_dirs()
        err, _sd, _smd = locate_skill("alpha", None, roots)
        if not err or AMBIGUOUS not in str(err):
            raise AssertionError(f"SELF-TEST FAIL: duplicate name not refused: {err!r}")
        err2, _sd2, smd2 = locate_skill("gamma", None, roots)
        if err2 or smd2 is None:
            raise AssertionError(f"SELF-TEST FAIL: lone name did not resolve: {err2!r}")
        names = live_names(root)
        if set(names) != {"alpha", "gamma"}:
            raise AssertionError(f"SELF-TEST FAIL: live_names wrong: {names!r}")
        if len(names["alpha"]) != 2:
            raise AssertionError(f"SELF-TEST FAIL: duplicate not detected: {names!r}")
    print("SELF-TEST PASS: duplicate refused, lone name resolved, census agrees.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--profile", action="append", default=[])
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    reexec_for_payload()
    bootstrap_payload()

    if args.self_test:
        self_test()
        return 0

    base = Path(os.path.expanduser("~/.hermes"))
    all_profiles = profile_roots(base)
    if args.profile:
        wanted = set(args.profile)
        selected = [p for p in all_profiles if p[0] in wanted]
        missing = wanted - {p[0] for p in selected}
        if missing:
            sys.stderr.write("ERROR: no such profile(s): {}\n".format(", ".join(sorted(missing))))
            return 2
    else:
        selected = all_profiles

    reports = [check_profile(n, h, r) for n, h, r in selected]
    if args.json:
        print(json.dumps(reports, indent=1))
    else:
        print(render(reports))
    bad = [r["profile"] for r in reports
           if r["duplicate_frontmatter_names"] or r["loader_refused"]]
    if bad:
        print("\nAMBIGUOUS profiles: {}".format(", ".join(bad)))
        return 1
    print("\nNo ambiguous skill name found in: {}".format(", ".join(r["profile"] for r in reports)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
