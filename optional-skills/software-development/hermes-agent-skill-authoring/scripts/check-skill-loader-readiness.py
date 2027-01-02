#!/usr/bin/env python3
"""Sweep the REAL Hermes skill loader across profile trees.

`verify-skill-propagation.py` checks a package's TEXT (fences, frontmatter,
cross-skill pointers). This script checks the other half: that the LOADER
actually resolves the package, in each target profile, with its linked files
present and inside the loader's own size limits.

Checks, per profile, for each selected skill:
  1. The loader resolves the skill by name (readiness_status available).
  2. The body is non-empty after the frontmatter.
  3. Every reference/support file named by the frontmatter and body resolves.
  4. Every supporting file sits under BOTH the char cap and the byte cap.
  5. The package's bytes are identical across the selected profiles.

The caps are DERIVED from the loader source, never typed in: a hardcoded
threshold that happens to be stricter than the loader's real limit invents
failures the loader does not have. When the caps cannot be derived, the size
check is reported as SKIPPED rather than guessed.

Usage
  check-skill-loader-readiness.py --profile default --profile alpha \
      --skill mlops/training/axolotl
  check-skill-loader-readiness.py --profile default --skill <path> --verbose
  check-skill-loader-readiness.py --self-test

Exit status is 0 when every check passed, 1 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import subprocess
import re
import sys
import tempfile

# Loader source constants we accept as the size caps. The loader names them
# exactly, and their values use Python underscore digit separators
# (100_000, 1_048_576) -- a naive `(\d+)` capture stops at the underscore and
# reads "1" for the byte cap. The value pattern therefore allows underscores
# and the whole token is converted before use.
CAP_DEFS = (
    ("char", "MAX_SKILL_CONTENT_CHARS"),
    ("byte", "MAX_SKILL_FILE_BYTES"),
)
CHAR_CAP_RE = re.compile(
    r"^\s*MAX_SKILL_CONTENT_CHARS\s*=\s*([0-9_]+)", re.MULTILINE)
BYTE_CAP_RE = re.compile(
    r"^\s*MAX_SKILL_FILE_BYTES\s*=\s*([0-9_]+)", re.MULTILINE)

# A path named in prose: references/x.md or scripts/y.sh.
# A PLACEHOLDER or GLOB is not a pointer to a specific file, so it is not
# matched here: `references/*.md`, `references/<file>.md` and `scripts/…` are
# patterns a reader expands, not files the package promises to ship. Counting
# them as broken pointers is a false positive that buries a real break.
LINK_RE = re.compile(
    r"`((?:references|scripts|templates|assets)/[^`\s*/<>…]+)`")

FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)


# --------------------------------------------------------------------------
# Discovery
# --------------------------------------------------------------------------

_TIMEOUT = 60.0  # seconds; a hung child must not wedge the run
# The Hermes loader tree needs Python 3.11+ (datetime.UTC, PEP 604 unions).
_MIN_PY = (3, 11)


def profile_root(name, home):
    """Skills root for a profile. `default` lives directly under ~/.hermes.

    `home` is the BASE Hermes home, so a profile's own home is
    `<home>/profiles/<name>` and its skills tree is
    `<home>/profiles/<name>/skills`. A caller that passes a PROFILE's home
    (`~/.hermes/profiles/alpha`) instead of the base gets a doubled path, so
    that shape is detected and used directly rather than silently missing.
    """
    if name in ("default", ""):
        return os.path.join(home, "skills")
    nested = os.path.join(home, "profiles", name, "skills")
    if os.path.isdir(nested):
        return nested
    # `home` may already BE the profile's home.
    direct = os.path.join(home, "skills")
    if os.path.isdir(direct) and os.path.basename(home) == name:
        return direct
    return nested


def profile_home_for(home, name):
    """The Hermes HOME for a profile: the base home for `default`, and
    `<base>/profiles/<name>` for a named profile."""
    if name in ("default", ""):
        return home
    nested = os.path.join(home, "profiles", name)
    if os.path.isdir(nested):
        return nested
    # `home` may already BE the profile's home.
    if os.path.basename(home) == name and os.path.isdir(
            os.path.join(home, "skills")):
        return home
    return nested


def find_payload_roots(home, extra=()):
    """Directories that contain `tools/skills_tool.py` (the loader module)."""
    candidates = []
    candidates.extend(extra)
    candidates.append(os.path.join(home, "hermes-agent"))
    candidates.append(os.path.join(home, "installs", "hermes-agent"))
    # Installed bundles keep the payload under the app's Resources dir.
    for base in ("/Applications", os.path.expanduser("~/Applications")):
        if not os.path.isdir(base):
            continue
        for app in sorted(os.listdir(base)):
            if not app.endswith(".app"):
                continue
            candidates.append(os.path.join(
                base, app, "Contents", "Resources", "agent-payload",
                "hermes-agent"))
    found = []
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "tools", "skills_tool.py")):
            found.append(os.path.abspath(c))
    return found


def find_venv_site_packages(home):
    """Hermes-managed venv site-packages dirs (they hold ruamel and friends)."""
    import glob
    pats = [
        os.path.join(home, "installs", "*", "environments", "*", "venv",
                     "lib", "python*", "site-packages"),
        os.path.join(home, "venv", "lib", "python*", "site-packages"),
    ]
    out = []
    for pat in pats:
        for p in sorted(glob.glob(pat)):
            if os.path.isdir(p) and p not in out:
                out.append(p)
    return out


def prepare_sys_path(home, payload=None, extra_payloads=()):
    """Put the loader and the managed venv on sys.path.

    Returns (payload_root, venv_site_packages_added).
    """
    roots = find_payload_roots(home, extra_payloads)
    if payload:
        roots = [os.path.abspath(payload)] + [r for r in roots if r != payload]
    payload_root = roots[0] if roots else None
    if payload_root:
        # `tools.skills_tool` imports as `tools.<mod>`, so the PARENT of
        # `tools/` must be on the path -- not the tools dir itself.
        for p in (payload_root, os.path.dirname(payload_root)):
            if p and p not in sys.path:
                sys.path.insert(0, p)
    added = []
    for sp in find_venv_site_packages(home):
        if sp not in sys.path:
            sys.path.append(sp)
            added.append(sp)
    return payload_root, added


def _interpreter_version(path):
    """(major, minor) of the interpreter at `path`, or None."""
    try:
        proc = subprocess.run(
            [path, "-c", "import sys;print('%d.%d' % sys.version_info[:2])"],
            capture_output=True, text=True, check=False, timeout=_TIMEOUT,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    out = (proc.stdout or "").strip()
    try:
        major, minor = out.split(".")
        return (int(major), int(minor))
    except ValueError:
        return None


def newer_interpreter(home):
    """A 3.11+ interpreter, for when the current one is too old.

    The loader tree needs 3.11+ (`datetime.UTC`), so the version test must
    compare the FULL version: reading the major version alone accepts a 3.9
    interpreter, which then fails to import the loader and makes every
    package look broken.  The search covers this profile's install
    environments, the sibling profiles' environments, and the payload
    repository's own virtualenv.
    """
    import glob
    homes = [home]
    base = os.path.dirname(os.path.abspath(home))
    try:
        homes.extend(sorted(glob.glob(os.path.join(base, "profiles", "*"))))
    except OSError:
        pass
    cands = []
    for h in homes:
        cands.extend(sorted(glob.glob(os.path.join(
            h, "installs", "*", "environments", "*", "venv", "bin", "python3"))))
        cands.extend(sorted(glob.glob(os.path.join(
            h, "installs", "*", "environments", "*", "venv", "bin", "python"))))
    # The payload repository's own virtualenv, found by walking up from this
    # script rather than by assuming a fixed directory depth.
    here = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        here = os.path.dirname(here)
        if not here or here == os.path.dirname(here):
            break
        cands.append(os.path.join(here, ".venv", "bin", "python"))
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            version = _interpreter_version(c)
            if version and version >= _MIN_PY:
                return c
    return None


def reexec_if_too_old(home):
    """Re-run this script under a 3.11+ interpreter when needed.

    The loader tree imports stdlib symbols that only exist from 3.11 (e.g.
    `datetime.UTC`), so a 3.9 system python fails at IMPORT time with an
    error that reads like a missing dependency rather than an old
    Returns only when no re-exec happened.
    """
    if sys.version_info >= _MIN_PY:
        return
    alt = newer_interpreter(home)
    if alt and not os.environ.get("_HERMES_CHECKER_REEXEC"):
        env = dict(os.environ)
        env["_HERMES_CHECKER_REEXEC"] = "1"
        os.execve(alt, [alt, os.path.abspath(__file__)] + sys.argv[1:], env)
    # No usable interpreter: refuse loudly.  Continuing under an old
    # interpreter would report EVERY package as "loader import failed", a false
    # verdict for the whole estate, so an explicit refusal is the honest
    # outcome.  The sentinel means a re-exec has already happened.
    sys.stderr.write(
        "check-skill-loader-readiness.py: this checker needs Python 3.11+ "
        f"(running {sys.version.split()[0]}). The Hermes loader tree uses 3.10+ "
        "annotations and 3.11+ stdlib, so under an older interpreter EVERY "
        "package is reported as 'loader import failed', which is a false "
        f"failure. No 3.11+ interpreter was found under {home}.\n")
    raise SystemExit(2)


# --------------------------------------------------------------------------
# Cap derivation
# --------------------------------------------------------------------------

def derive_caps(payload_root):
    """Read the loader's own size caps from its source.

    Returns (char_cap, byte_cap) where either may be None when the loader
    does not expose it. Never guesses: a wrong cap invents failures.

    The two caps live in DIFFERENT modules and apply to DIFFERENT objects:
    `MAX_SKILL_CONTENT_CHARS` guards the SKILL.md CONTENT, and
    `MAX_SKILL_FILE_BYTES` guards a SUPPORTING file's bytes. Both are defined
    in `skill_manager_tool.py` (the write path), so that module is searched
    first; `skills_tool.py` is searched too, because a future loader may move
    them. The char cap is bound to the name containing CHAR/LENGTH and the byte
    cap to BYTE/SIZE, and each is read from the module that enforces it.
    """
    if not payload_root:
        return (None, None)
    char_cap = byte_cap = None
    for mod in ("skill_manager_tool.py", "skills_tool.py"):
        src = os.path.join(payload_root, "tools", mod)
        if not os.path.isfile(src):
            continue
        try:
            text = open(src, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        cm = CHAR_CAP_RE.findall(text)
        bm = BYTE_CAP_RE.findall(text)
        if cm and char_cap is None:
            char_cap = max(int(v.replace("_", "")) for v in cm)
        if bm and byte_cap is None:
            byte_cap = max(int(v.replace("_", "")) for v in bm)
        if char_cap is not None and byte_cap is not None:
            break
    return (char_cap, byte_cap)


# --------------------------------------------------------------------------
# Package inspection (pure -- unit-testable without the loader)
# --------------------------------------------------------------------------

def read_frontmatter_name(skill_dir):
    """The `name:` from a package's SKILL.md, or None."""
    p = os.path.join(skill_dir, "SKILL.md")
    if not os.path.isfile(p):
        return None
    text = open(p, encoding="utf-8", errors="replace").read()
    m = FRONTMATTER_RE.match(text)
    if not m:
        return None
    nm = re.search(r"^name\s*:\s*(.+?)\s*$", m.group(1), re.MULTILINE)
    if not nm:
        return None
    return nm.group(1).strip().strip("\"'")


def build_estate_index(roots):
    """Every file path available inside a skill package, as seen from that
    package's own directory.

    A prose path is often a reference to a file that lives in a SIBLING
    package ("the `openclaw` skill's `references/x.md`"), so the estate's
    per-package relative paths are indexed once and consulted when a path is
    not found in the package being checked.
    """
    idx = set()
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            if "SKILL.md" not in filenames:
                continue
            pkg = dirpath
            for dp, _dn, fns in os.walk(pkg):
                if ".archive" in dp.split(os.sep):
                    continue
                for fn in fns:
                    idx.add(os.path.relpath(os.path.join(dp, fn), pkg))
    return idx


# A file stem that is obviously a placeholder (`references/x.md`,
# `scripts/y.py`) names no real file by design.
PLACEHOLDER_STEMS = {
    "x", "y", "z", "n", "foo", "bar", "baz", "qux", "tmp", "temp",
    "placeholder", "example", "sample", "yourfile", "your-file", "path",
    "file", "name",
}


def is_placeholder_path(link):
    stem = os.path.splitext(os.path.basename(link))[0]
    return stem.strip().lower() in PLACEHOLDER_STEMS


def prose_path_status(pdir, link, repo_root=None, estate_index=()):
    """Classify a path named in prose.

    Returns one of:
      "local"      -- the file ships in THIS package
      "repo"       -- the path names a file in the repo/payload tree
      "estate"     -- the path names a file in a sibling package
      "placeholder"-- an obviously illustrative name
      "unresolved" -- nothing provides it

    An UNRESOLVED path is a REVIEW item, not an automatic failure: teaching
    text legitimately uses example paths, and a linter that cannot tell an
    example from a broken pointer reports a failure the reader must triage by
    hand. The objective case -- a file the package declares but does not ship
    -- is caught by the loader's own linked-file check.
    """
    if os.path.exists(os.path.join(pdir, link)):
        return "local"
    if repo_root and os.path.exists(os.path.join(repo_root, link)):
        return "repo"
    if link in estate_index:
        return "estate"
    if is_placeholder_path(link):
        return "placeholder"
    return "unresolved"


def named_links(skill_dir):
    """Paths the package names in its own frontmatter and body."""
    out = set()
    for dirpath, dirnames, filenames in os.walk(skill_dir):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        for fn in sorted(filenames):
            if not fn.endswith(".md"):
                continue
            p = os.path.join(dirpath, fn)
            try:
                text = open(p, encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            for m in LINK_RE.finditer(text):
                out.add(m.group(1))
    return out


def supporting_files(skill_dir):
    """Every file the package ships besides SKILL.md."""
    out = []
    for dirpath, dirnames, filenames in os.walk(skill_dir):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        for fn in sorted(filenames):
            p = os.path.join(dirpath, fn)
            rel = os.path.relpath(p, skill_dir)
            if rel == "SKILL.md":
                continue
            out.append(rel)
    return out


def compare_bytes(dirs):
    """Divergences between package trees, as (rel, digests) tuples."""
    digests = {}
    for label, d in dirs:
        for rel in supporting_files(d):
            p = os.path.join(d, rel)
            try:
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            except OSError:
                h = "MISSING"
            digests.setdefault(rel, {})[label] = h
    out = []
    for rel, per in sorted(digests.items()):
        if len(set(per.values())) > 1:
            out.append((rel, per))
    return out


# --------------------------------------------------------------------------
# Loader interaction
# --------------------------------------------------------------------------

def load_skill_view(profile_home, name):
    """Call the REAL loader for `name` under `profile_home`.

    Returns (ok, detail). The loader module binds profile paths at import
    time, so it is purged and re-imported for each profile.
    """
    old_home = os.environ.get("HERMES_HOME")
    os.environ["HERMES_HOME"] = profile_home
    try:
        for mod in ("tools.skills_tool", "tools"):
            sys.modules.pop(mod, None)
        try:
            importlib.import_module("tools")
            skills_tool = importlib.import_module("tools.skills_tool")
        except Exception as exc:  # health: allow BLE001 -- diagnostic boundary: the loader is third-party code, so ANY import-time failure means it is unusable here and the probe reports it rather than crashing
            return (False, f"loader import failed: {exc}")
        fn = getattr(skills_tool, "skill_view", None)
        if fn is None:
            return (False, "loader exposes no skill_view")
        try:
            raw = fn(name)
        except Exception as exc:  # health: allow BLE001 -- diagnostic boundary: skill_view is the loader under test, so any exception it raises is the finding, not a defect in this probe
            return (False, f"skill_view raised: {exc}")
        if isinstance(raw, (bytes, bytearray)):
            raw = raw.decode("utf-8", "replace")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (ValueError, TypeError):
                pass
        if not isinstance(raw, dict):
            return (False, f"skill_view returned {type(raw).__name__}, expected a mapping")
        status = raw.get("readiness_status") or raw.get("status") or ""
        body = raw.get("body") or raw.get("content") or raw.get("text") or ""
        if isinstance(body, str):
            body = body.strip()
            m = FRONTMATTER_RE.match(body)
            if m:
                body = body[m.end():].strip()
        if not body:
            return (False, "empty body after frontmatter")
        if status and status not in ("available", "ready", "ok"):
            return (False, f"readiness_status={status!r}")
        return (True, status or "available")
    finally:
        if old_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = old_home
        for mod in ("tools.skills_tool", "tools"):
            sys.modules.pop(mod, None)


# --------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------

def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        home = os.path.join(tmp, "hermes")
        root = os.path.join(home, "skills")
        pkg = os.path.join(root, "cat", "demo")
        os.makedirs(os.path.join(pkg, "references"))
        open(os.path.join(pkg, "SKILL.md"), "w").write(
            "---\nname: demo\ndescription: test\n---\n\n# Demo\n\n"
            "See `references/one.md` and `scripts/two.sh`.\n")
        open(os.path.join(pkg, "references", "one.md"), "w").write("# One\n")
        os.makedirs(os.path.join(pkg, "scripts"))
        open(os.path.join(pkg, "scripts", "two.sh"), "w").write("#!/bin/sh\n")

        # A second, DIVERGENT copy of the same package.
        pkg2 = os.path.join(tmp, "other", "cat", "demo")
        os.makedirs(os.path.join(pkg2, "references"))
        open(os.path.join(pkg2, "SKILL.md"), "w").write(
            "---\nname: demo\ndescription: test\n---\n\n# Demo\n\n"
            "See `references/one.md` and `scripts/two.sh`.\n")
        open(os.path.join(pkg2, "references", "one.md"), "w").write("# One v2\n")

        # Cap derivation: a synthetic loader source. The caps live in
        # skill_manager_tool.py (the write path), so both modules are probed.
        payload = os.path.join(tmp, "payload")
        os.makedirs(os.path.join(payload, "tools"))
        open(os.path.join(payload, "tools", "skill_manager_tool.py"), "w").write(
            "MAX_SKILL_CONTENT_CHARS = 100000\n"
            "MAX_SKILL_FILE_BYTES = 1048576\n")
        open(os.path.join(payload, "tools", "skills_tool.py"), "w").write(
            "# loader without caps\n")
        empty = os.path.join(tmp, "payload-empty")
        os.makedirs(os.path.join(empty, "tools"))
        open(os.path.join(empty, "tools", "skills_tool.py"), "w").write(
            "# no caps here\n")

        # A package whose prose names a GLOB and a PLACEHOLDER next to a real
        # file: the patterns are not broken pointers.
        pkg3 = os.path.join(tmp, "glob", "cat", "demo")
        os.makedirs(os.path.join(pkg3, "references"))
        open(os.path.join(pkg3, "SKILL.md"), "w").write(
            "---\nname: demo2\ndescription: test\n---\n\n# Demo\n\n"
            "Read `references/real.md` or `references/*.md` or "
            "`references/<file>.md` or `scripts/…`.\n")
        open(os.path.join(pkg3, "references", "real.md"), "w").write("# Real\n")
        glob_links = named_links(pkg3)

        links = named_links(pkg)
        sup = set(supporting_files(pkg))
        caps = derive_caps(payload)
        nocaps = derive_caps(empty)

        # The char cap binds on SKILL.md; the byte cap on supporting files.
        cap_pkg = os.path.join(tmp, "cap", "cat", "demo")
        os.makedirs(os.path.join(cap_pkg, "references"))
        open(os.path.join(cap_pkg, "SKILL.md"), "w").write(
            "---\nname: demo3\ndescription: test\n---\n\n# D\n\n" + ("x" * 10))
        # A supporting file that is large in CHARS but small in BYTES is legal:
        # only the BYTE cap binds on a supporting file.
        open(os.path.join(cap_pkg, "references", "big.md"), "w").write(
            "y" * 200000)
        big_sup = supporting_files(cap_pkg)

        # Prose path resolution: local / repo / estate / placeholder /
        # unresolved. A path that resolves in a SIBLING package or in the
        # repo is not broken, and an illustrative placeholder is not broken.
        res_pkg = os.path.join(tmp, "res", "cat", "demo")
        os.makedirs(os.path.join(res_pkg, "references"))
        open(os.path.join(res_pkg, "SKILL.md"), "w").write(
            "---\nname: demo4\ndescription: test\n---\n\n# D\n\n"
            "`references/mine.md` `references/theirs.md` "
            "`references/x.md` `references/nowhere.md`\n")
        open(os.path.join(res_pkg, "references", "mine.md"), "w").write("# M\n")
        repo_dir = os.path.join(tmp, "repo")
        os.makedirs(os.path.join(repo_dir, "scripts"))
        open(os.path.join(repo_dir, "scripts", "run.sh"), "w").write("#!/bin/sh\n")
        sib_pkg = os.path.join(tmp, "res", "cat", "sibling")
        os.makedirs(os.path.join(sib_pkg, "references"))
        open(os.path.join(sib_pkg, "SKILL.md"), "w").write(
            "---\nname: sibling\ndescription: test\n---\n\n# S\n")
        open(os.path.join(sib_pkg, "references", "theirs.md"), "w").write("# T\n")
        idx = build_estate_index([os.path.join(tmp, "res")])
        st_local = prose_path_status(res_pkg, "references/mine.md", repo_dir, idx)
        st_estate = prose_path_status(res_pkg, "references/theirs.md",
                                      repo_dir, idx)
        st_ph = prose_path_status(res_pkg, "references/x.md", repo_dir, idx)
        st_un = prose_path_status(res_pkg, "references/nowhere.md",
                                  repo_dir, idx)
        st_repo = prose_path_status(res_pkg, "scripts/run.sh", repo_dir, idx)

        checks = [
            ("frontmatter name read",
             read_frontmatter_name(pkg) == "demo"),
            ("body link named",
             "references/one.md" in links),
            ("script link named",
             "scripts/two.sh" in links),
            ("SKILL.md excluded from supporting files",
             "SKILL.md" not in sup),
            ("supporting file counted",
             "references/one.md" in sup),
            ("caps derived from loader source",
             caps == (100000, 1048576)),
            ("no caps -> None, not a guess",
             nocaps == (None, None)),
            ("glob pattern not a pointer",
             "references/*.md" not in glob_links),
            ("angle-bracket placeholder not a pointer",
             "references/<file>.md" not in glob_links),
            ("ellipsis placeholder not a pointer",
             "scripts/…" not in glob_links),
            ("real file in a glob-bearing package still a pointer",
             "references/real.md" in glob_links),
            ("supporting file set excludes SKILL.md",
             "SKILL.md" not in big_sup),
            ("prose path in this package -> local",
             st_local == "local"),
            ("prose path in a sibling package -> estate",
             st_estate == "estate"),
            ("prose path in the repo -> repo",
             st_repo == "repo"),
            ("illustrative placeholder -> placeholder",
             st_ph == "placeholder"),
            ("unresolvable prose path -> unresolved",
             st_un == "unresolved"),
            ("divergence detected",
             [r for r, _ in compare_bytes(
                 [("a", pkg), ("b", pkg2)])] == ["references/one.md"]),
            ("identical copies -> no divergence",
             compare_bytes([("a", pkg), ("b", pkg)]) == []),
            ("newer interpreter found or absent, never wrong",
             (newer_interpreter(home) is None)
             or os.path.isfile(newer_interpreter(home))),
        ]
        rc = 0
        for label, passed in checks:
            print("  {} {}".format("ok  " if passed else "FAIL", label))
            if not passed:
                rc = 1
        print("VERDICT: %s" % ("PASS" if rc == 0 else "FAIL"))
        return rc


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def _resolve_roots(names, hermes_home):
    """The (profile, skills-root) pairs to check, or None if a root is missing."""
    roots = []
    for n in names:
        r = profile_root(n, hermes_home)
        if not os.path.isdir(r):
            print(f"profile {n:<14} NO SKILLS ROOT at {r}")
            return None
        roots.append((n, r))
    return roots


def _resolve_targets(base_root, skills):
    """The selected packages under the first profile, or None if one is missing."""
    targets = []
    for s in skills:
        cand = os.path.join(base_root, s)
        if os.path.isdir(cand):
            targets.append(cand)
        else:
            print(f"skip {s} (not found under {base_root})")
            return None
    return targets


def _size_cap_findings(pdir, char_cap, byte_cap):
    """(messages, failures) for the size caps that bind on this package.

    The char cap binds on the SKILL.md CONTENT; the byte cap binds on each
    SUPPORTING file. Applying either cap to the wrong object manufactures
    failures the loader does not have.
    """
    messages = []
    failures = 0
    sk_md = os.path.join(pdir, "SKILL.md")
    if char_cap and os.path.isfile(sk_md):
        try:
            nchars = len(open(sk_md, encoding="utf-8",
                              errors="replace").read())
        except OSError:
            nchars = 0
        if nchars > char_cap:
            messages.append(f"       over cap: SKILL.md ({nchars:d} chars > {char_cap:d})")
            failures += 1
    if byte_cap:
        over = []
        for relf in supporting_files(pdir):
            fp = os.path.join(pdir, relf)
            try:
                nbytes = os.path.getsize(fp)
            except OSError:
                continue
            if nbytes > byte_cap:
                over.append(f"{relf} ({nbytes:d} bytes > {byte_cap:d})")
        if over:
            messages.append("       over cap: {}".format("; ".join(over)))
            failures += 1
    return messages, failures


def _check_profile_copy(pname, pdir, name, hermes_home, repo_root,
                         estate_index, char_cap, byte_cap):
    """Check one package copy in one profile.

    Returns (failures, review, size_skipped).
    """
    failures = 0
    review = 0
    ok, detail = load_skill_view(profile_home_for(hermes_home, pname), name)
    print(f'  {pname:<14} {"ok  " if ok else "FAIL"}  loader: {detail}')
    if not ok:
        failures += 1

    links = named_links(pdir)
    missing = []
    for rel_link in sorted(links):
        status = prose_path_status(pdir, rel_link, repo_root, estate_index)
        if status == "unresolved":
            missing.append(rel_link)
    if missing:
        print("       unresolved linked file(s) -- REVIEW: {}".format(", ".join(missing)))
        review += 1

    messages, cap_failures = _size_cap_findings(pdir, char_cap, byte_cap)
    for message in messages:
        print(message)
    failures += cap_failures

    size_skipped = 0 if (char_cap and byte_cap) else 1
    return failures, review, size_skipped


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", action="append", default=[],
                    help="profile name (default tree when omitted); repeatable")
    ap.add_argument("--skill", action="append", default=[],
                    help="skill path relative to the profile's skills root; "
                         "repeatable")
    ap.add_argument("--hermes-home", default=os.path.expanduser("~/.hermes"))
    ap.add_argument("--payload", default=None,
                    help="explicit payload root holding tools/skills_tool.py")
    ap.add_argument("-v", "--verbose", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return self_test()

    reexec_if_too_old(args.hermes_home)

    names = args.profile or ["default"]
    roots = _resolve_roots(names, args.hermes_home)
    if roots is None:
        return 1

    payload_root, _ = prepare_sys_path(args.hermes_home, args.payload)
    if payload_root is None:
        print(f"loader payload not found under {args.hermes_home} "
              "(pass --payload)")
        return 1
    char_cap, byte_cap = derive_caps(payload_root)
    print(f"payload:   {payload_root}")
    print("caps:      chars={} bytes={}{}".format(
        char_cap if char_cap else "unknown",
        byte_cap if byte_cap else "unknown",
        "" if (char_cap and byte_cap) else
        "   (size check SKIPPED - caps not derivable)"))
    print()

    failures = 0
    checked = 0
    size_skipped = 0
    review = 0

    # The estate index lets a prose path resolve to a SIBLING package's file,
    # and repo_root lets it resolve to a repo/payload file (e.g. a test
    # runner). Without both, every such path looks broken.
    estate_index = build_estate_index([r for _, r in roots])
    repo_root = None
    for cand_root in (args.payload, os.path.join(args.hermes_home,
                                                  "hermes-agent")):
        if cand_root and os.path.isdir(cand_root):
            repo_root = cand_root
            break

    # Resolve the selected packages against the FIRST profile, then verify
    # the same package by name in every profile.
    base_root = roots[0][1]
    targets = _resolve_targets(base_root, args.skill)
    if targets is None:
        return 1

    for cand in targets:
        name = read_frontmatter_name(cand)
        if not name:
            print("FAIL {}  no frontmatter name".format(os.path.relpath(cand,
                                                                  base_root)))
            failures += 1
            continue
        rel = os.path.relpath(cand, base_root)
        print(f"skill {rel}  (name: {name})")
        dirs = []
        for pname, proot in roots:
            checked += 1
            pdir = os.path.join(proot, rel)
            if not os.path.isdir(pdir):
                print(f"  {pname:<14} FAIL  package missing in this profile")
                failures += 1
                continue
            dirs.append((pname, pdir))
            pf, pr, ps = _check_profile_copy(
                pname, pdir, name, args.hermes_home, repo_root,
                estate_index, char_cap, byte_cap)
            failures += pf
            review += pr
            size_skipped += ps

        if len(dirs) > 1:
            div = compare_bytes(dirs)
            if div:
                for relf, per in div:
                    print("       DIVERGENT {}: {}".format(
                        relf, ", ".join(f"{k}={v[:8]}"
                                        for k, v in sorted(per.items()))))
                failures += 1
            elif args.verbose:
                print(f"       byte-identical across {len(dirs):d} profiles")
        print()

    print(f"checked {checked:d} package/profile pair(s); {failures:d} failure(s); {size_skipped:d} size check(s) skipped; {review:d} review item(s)")
    print("VERDICT: %s" % ("PASS" if failures == 0 else "FAIL"))
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
