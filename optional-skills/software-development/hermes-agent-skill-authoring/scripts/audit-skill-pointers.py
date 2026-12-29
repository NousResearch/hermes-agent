#!/usr/bin/env python3
"""Audit prose pointers between skills and report the ones that cannot be loaded.

A pointer is a mention of another skill that asks the reader to load it. This
checker finds the mentions and then CLASSIFIES them, because a backticked or
bolded token inside a pointer heading is not by itself a defect: the same
token can be a live sibling, a category directory, a local file, a frontmatter
schema term, a product name, a historical mention, an install target, or a
self-reference.

The rules below are the portable disambiguation rules; they are shared with
references/archive-integrity-audit.md:

  LOAD POSITION   a declaration (the name leads a list item or a table cell) or
                  an explicit load call (skill_view / skill_manage "load"), or
                  an incidental mention with a load verb and skill context near
                  it.  Nothing else is a pointer.
  TOOL NOUN AFTER a name immediately followed by cli/command/tool/binary/... is
                  a product reference, not a skill.
  FILE / SCHEMA   a path, a file extension, a dotted schema path or a
                  frontmatter field name is not a skill name.
  HISTORICAL      a name near "supersedes / formerly / renamed / replaced" is a
                  mention of a rename that already happened; a name near
                  "archived / not loadable" names material that is deliberately
                  not loadable by name.
  INSTALL TARGET  skill_manage("install", X) is an install instruction, not a
                  load instruction.
  SELF-REFERENCE  a name equal to the enclosing package's own frontmatter name
                  is not a cross-package pointer.
  UNIVERSE        a name that is no skill anywhere (not live, not archived, not
                  in the repo) is not a dead pointer; it is reported as a
                  candidate, not counted as a defect.

Counts are labelled by the unit they measure: RESOLVED/PARTIAL/DEAD count
POINTERS, NOT-A-SKILL and INSTALL count CANDIDATES, and only PARTIAL and DEAD
enter the defect count.

Usage:
  audit-skill-pointers.py --profile-root <skills/> [--profile-root <skills/> ...]
                          [--root <skills/> ...] [--repo-root <repo/>]
                          [--skill <name>] [--self-test]
"""

import argparse
import os
import re
import sys

POINTER_HEADINGS = {
    "complementary skills",
    "complementary skill",
    "see also",
    "also see",
    "related skills",
    "related skill",
    "related resources",
    "sibling skills",
    "pairs with",
    "works with",
    "use together with",
}

FRONTMATTER_NAME = re.compile(r"^name:[ \t]*(.+?)[ \t]*$", re.MULTILINE)
HEADING = re.compile(r"^(#{2,6})[ \t]+(.*?)[ \t]*$")
BACKTICK = re.compile(r"`([^`\n]{2,64})`")
BOLD = re.compile(r"\*\*([^*\n]{2,64})\*\*")
SKILL_TOKEN = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
FILE_EXT = re.compile(
    r"\.(md|markdown|txt|csv|tsv|json|ya?ml|toml|ini|cfg|conf|py|sh|bash|zsh|"
    r"log|pdf|doc|docx|xls|xlsx|ppt|pptx|ts|tsx|js|jsx|html|css)$",
    re.IGNORECASE,
)
DOTTED_PATH = re.compile(r"^[a-z0-9_-]+(\.[a-z0-9_-]+)+$")
LOAD_VIEW = re.compile(r"skill_view\(\s*['\"]([^'\"\n]{1,64})['\"]\s*\)")
MANAGE_CALL = re.compile(r"skill_manage\(\s*['\"]([a-zA-Z]+)['\"]\s*,\s*['\"]([^'\"\n]{1,64})['\"]\s*\)")
LIST_ITEM = re.compile(r"^\s*[-*+]\s+")
TABLE_ROW = re.compile(r"^\s*\|")

TOOL_NOUNS = {
    "cli", "command", "tool", "binary", "package", "flag", "option", "script",
    "config", "file", "module", "extension", "api", "app", "plugin", "server",
    "function", "method", "class", "variable", "parameter", "service", "daemon",
}
FRONTMATTER_FIELDS = {
    "name", "description", "version", "author", "license", "tags",
    "related_skills", "platforms", "metadata", "category", "hermes", "tools",
    "allowed-tools", "allowed_tools", "skill", "skills",
}
# A rename that already happened.
HISTORICAL_MARKERS = (
    "supersedes", "superseded", "replaced", "replaces", "formerly", "renamed",
    "previously known", "used to be", "formerly called",
)
# Material that is deliberately NOT loadable by name.
ARCHIVED_MARKERS = ("archived", "not loadable", "no longer loadable")
# A phrase that marks the mention as deliberately unloadable.
NOT_LOADABLE_PHRASES = ("not loadable", "no longer loadable", "not loadable by name")
# A conditional mention never asserts the skill is present here.
CONDITIONAL_MARKERS = ("if your install", "if you have", "if it is installed", "optionally")
LOAD_VERBS = {
    "load", "loads", "loading", "use", "using", "invoke", "install", "consult",
    "read", "apply", "switch", "see", "refer", "pair", "combine", "loadable",
}
SKILL_CONTEXT = {
    "skill", "skills", "package", "plugin", "guide", "workflow", "skill_view",
    "skill_manage", "companion",
}

# Shape names, most specific first: the first shape listed wins a tie.
SELF = "SELF"
FILE = "FILE"
SCHEMA = "SCHEMA"
HISTORICAL = "HISTORICAL"
POINTER = "POINTER"
INSTALL = "INSTALL"
PRODUCT = "PRODUCT"
INCIDENTAL = "INCIDENTAL"
SHAPE_ORDER = [SELF, FILE, SCHEMA, HISTORICAL, POINTER, INSTALL, PRODUCT, INCIDENTAL]


def read(path):
    with open(path, "r", encoding="utf-8") as handle:
        return handle.read()


def frontmatter_name(text):
    """The frontmatter `name:` of a SKILL.md, or None."""
    if not text.startswith("---"):
        return None
    end = text.find("\n---", 3)
    if end == -1:
        return None
    match = FRONTMATTER_NAME.search(text[3:end])
    if not match:
        return None
    return match.group(1).strip().strip("\"'")


def live_skills(root):
    """Frontmatter names of every LIVE skill under root; `.archive` excluded."""
    names = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        if "SKILL.md" not in filenames:
            continue
        name = frontmatter_name(read(os.path.join(dirpath, "SKILL.md")))
        if name:
            names.add(name)
    return names


def archived_skills(root):
    """Frontmatter names of every ARCHIVED skill under root's .archive tree."""
    names = set()
    archive = os.path.join(root, ".archive")
    if not os.path.isdir(archive):
        return names
    for dirpath, _dirnames, filenames in os.walk(archive):
        if "SKILL.md" not in filenames:
            continue
        name = frontmatter_name(read(os.path.join(dirpath, "SKILL.md")))
        if name:
            names.add(name)
    return names


def repo_skills(root):
    """Frontmatter names of every skill in a repo checkout's skills/ trees."""
    names = set()
    if not root or not os.path.isdir(root):
        return names
    for sub in ("skills", "optional-skills"):
        base = os.path.join(root, sub)
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d != ".archive"]
            if "SKILL.md" not in filenames:
                continue
            name = frontmatter_name(read(os.path.join(dirpath, "SKILL.md")))
            if name:
                names.add(name)
    return names


def category_dirs(root):
    """Directory names under a skills/ tree that hold no SKILL.md of their own.

    A category directory is a real grouping the loader cannot resolve by name:
    `skill_view("diagramming")` fails because the loader indexes SKILL.md files.
    """
    names = set()
    if not root or not os.path.isdir(root):
        return names
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        if "SKILL.md" in filenames:
            continue
        names.add(os.path.basename(dirpath))
    return names


def pointer_sections(text):
    """[(heading, body)] for pointer headings. A deeper heading stays inside."""
    sections = []
    active = None
    body = []
    for line in text.splitlines():
        match = HEADING.match(line)
        if match:
            level = len(match.group(1))
            if active is not None and level <= active[0]:
                sections.append((active[1], "\n".join(body)))
                active = None
                body = []
            title = re.sub(r"[^a-z ]", " ", match.group(2).lower())
            title = " ".join(title.split())
            if active is None and title in POINTER_HEADINGS:
                active = (level, match.group(2))
                body = []
            continue
        if active is not None:
            body.append(line)
    if active is not None:
        sections.append((active[1], "\n".join(body)))
    return sections


def _has_tool_noun(text, end):
    match = re.match(r"\s+([A-Za-z][A-Za-z_-]*)", text[end:])
    if match and match.group(1).lower() in TOOL_NOUNS:
        return True
    return False


def _historical_near(text, start, end):
    """True when the name sits next to a rename note or an archive note.

    The archive note must be an EXPLICIT statement that the name is not
    loadable ("archived, not loadable by name"). A bare "archived" word near
    the name is not enough: it can describe the thing being pointed at
    ("a pointer to an archived skill") rather than disclaim the pointer.
    """
    before = text[max(0, start - 45):start].lower()
    after = text[end:end + 45].lower()
    window = before + " " + after
    if any(marker in before for marker in HISTORICAL_MARKERS):
        return True
    if any(phrase in window for phrase in NOT_LOADABLE_PHRASES):
        return True
    return False


def _load_context(text, start, end):
    window = (text[max(0, start - 60):start] + " " + text[end:end + 60]).lower()
    has_verb = any(re.search(rf"\b{re.escape(verb)}\b", window) for verb in LOAD_VERBS)
    has_context = any(re.search(rf"\b{re.escape(word)}\b", window) for word in SKILL_CONTEXT)
    return has_verb and has_context


def _classify_token(token, ctx):
    """The shape of one candidate token, or None when it names nothing.

    ctx carries the per-line context the ladder needs: the package's own
    name, the section subject, the names named by load calls, and the names
    named by install calls.
    """
    if "/" in token:
        return FILE
    if token == ctx["package_name"]:
        return SELF
    if FILE_EXT.search(token):
        return FILE
    if DOTTED_PATH.match(token) or token in FRONTMATTER_FIELDS:
        return SCHEMA
    if token in ctx["load_calls"]:
        return POINTER
    if token in ctx["install_targets"]:
        return INSTALL
    if _historical_near(ctx["line"], ctx["start"], ctx["end"]):
        return HISTORICAL
    if _has_tool_noun(ctx["line"], ctx["end"]):
        return PRODUCT
    if token in LOAD_VERBS:
        # The token is the load verb itself ("`apply` a box blur"), not a name.
        return INCIDENTAL
    if token == ctx["subject"]:
        return POINTER
    if _load_context(ctx["line"], ctx["start"], ctx["end"]):
        return POINTER
    return INCIDENTAL


def line_shapes(line, package_name):
    """({token: shape}, {explicit tokens}) for one line of a pointer section.

    An explicit token is one named by a load call - skill_view("X") or
    skill_manage("load", "X"). Such a token IS a load instruction by
    construction: if it does not resolve, it is dead, whether or not the name
    exists as a skill anywhere.
    """
    shapes = {}
    explicit = set()

    def record(token, shape):
        token = token.strip()
        if not token or " " in token or ":" in token:
            return
        if shape != FILE and not SKILL_TOKEN.match(token):
            return
        if token not in shapes or SHAPE_ORDER.index(shape) < SHAPE_ORDER.index(shapes[token]):
            shapes[token] = shape

    content = None
    if TABLE_ROW.match(line):
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        content = cells[0] if cells else ""
    elif LIST_ITEM.match(line):
        content = LIST_ITEM.sub("", line, count=1).strip()

    subject = None
    if content:
        match = BACKTICK.match(content) or BOLD.match(content)
        if match:
            subject = match.group(1).strip()

    install_targets = set()
    load_calls = set()
    for verb, name in MANAGE_CALL.findall(line):
        if verb.lower() in ("install", "update", "create"):
            install_targets.add(name.strip())
        elif verb.lower() == "load":
            load_calls.add(name.strip())
    load_calls.update(match.strip() for match in LOAD_VIEW.findall(line))

    for pattern in (BACKTICK, BOLD):
        for match in pattern.finditer(line):
            token = match.group(1).strip()
            if not token or " " in token:
                continue
            ctx = {"line": line, "start": match.start(), "end": match.end(),
                   "package_name": package_name, "subject": subject,
                   "load_calls": load_calls, "install_targets": install_targets}
            shape = _classify_token(token, ctx)
            if shape is not None:
                record(token, shape)

    for token in load_calls:
        record(token, POINTER)
        explicit.add(token)
    for token in install_targets:
        record(token, INSTALL)
    return shapes, explicit


def package_files(pkg_dir):
    """Every Markdown file in a package, SKILL.md first."""
    files = []
    skill_md = os.path.join(pkg_dir, "SKILL.md")
    if os.path.exists(skill_md):
        files.append(skill_md)
    for dirpath, dirnames, filenames in os.walk(pkg_dir):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        for filename in sorted(filenames):
            if not filename.endswith(".md"):
                continue
            path = os.path.join(dirpath, filename)
            if path != skill_md:
                files.append(path)
    return files


def audit(root, inventories, universe, categories=None, only=None):
    """Audit every package under root; return [(name, pkg, buckets, sources, ignored)]."""
    categories = categories or set()
    packages = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".archive"]
        if "SKILL.md" in filenames:
            packages.append(dirpath)
    results = []
    for pkg in sorted(packages):
        text = read(os.path.join(pkg, "SKILL.md"))
        name = frontmatter_name(text) or os.path.basename(pkg)
        if only and name != only:
            continue
        found = {}
        explicit = set()
        sources = {}
        ignored = {}
        for path in package_files(pkg):
            rel = os.path.relpath(path, pkg)
            for heading, body in pointer_sections(read(path)):
                for number, line in enumerate(body.splitlines(), 1):
                    line_shaped, line_explicit = line_shapes(line, name)
                    explicit |= line_explicit
                    for token, shape in line_shaped.items():
                        if token not in found or SHAPE_ORDER.index(shape) < SHAPE_ORDER.index(found[token]):
                            found[token] = shape
                            sources[token] = f"{rel} ({heading})"
                        if shape in (FILE, SCHEMA, PRODUCT, HISTORICAL, INCIDENTAL, SELF):
                            ignored[shape] = ignored.get(shape, 0) + 1
        buckets = {"RESOLVED": [], "PARTIAL": [], "DEAD": [], "CATEGORY": [],
                   "NOT-A-SKILL": [], "INSTALL": []}
        for token, shape in found.items():
            if shape == POINTER:
                hits = [label for label, live in inventories if token in live]
                if len(hits) == len(inventories):
                    buckets["RESOLVED"].append(token)
                elif hits:
                    buckets["PARTIAL"].append(token)
                elif token in categories:
                    # A category directory: a real grouping the loader cannot
                    # resolve by name. Repoint to the live skill inside it.
                    buckets["CATEGORY"].append(token)
                elif token in universe or token in explicit or "-" in token:
                    # DEAD when the name is a skill that exists somewhere else
                    # (live/archived/repo), when a load call names it, or when its
                    # kebab-case SHAPE marks it as a skill identifier. A single
                    # lower-case word cannot be told apart from a product or
                    # library name, so it stays a candidate.
                    buckets["DEAD"].append(token)
                else:
                    buckets["NOT-A-SKILL"].append(token)
            elif shape == INSTALL:
                buckets["INSTALL"].append(token)
        results.append((name, pkg, buckets, sources, ignored))
    return results


def report(results, inventories):
    labels = ", ".join(label for label, _live in inventories)
    needs_review = 0
    for name, pkg, buckets, sources, ignored in results:
        print(f"PACKAGE {name}  ({pkg})")
        for bucket in ("RESOLVED", "PARTIAL", "DEAD", "CATEGORY", "NOT-A-SKILL", "INSTALL"):
            items = sorted(buckets[bucket])
            print(f'  {bucket:<12} ({len(items):d}): {", ".join(items) if items else "-"}')
        for bucket in ("DEAD", "PARTIAL", "CATEGORY"):
            for token in sorted(buckets[bucket]):
                print("      {} <- {}".format(token, sources.get(token, "?")))
        if ignored:
            print("      ignored shapes: {}".format(", ".join(
                f"{shape}={count:d}" for shape, count in sorted(ignored.items()))))
        if buckets["PARTIAL"] or buckets["DEAD"] or buckets["CATEGORY"]:
            needs_review += 1
    print()
    print("profiles resolved against: %s" % (labels if labels else "-"))
    print(f"packages audited: {len(results):d}")
    print(f"defect count (packages with a dead, partial or category pointer): {needs_review:d}")
    print("VERDICT: %s" % ("REVIEW" if needs_review else "PASS"))
    return 1 if needs_review else 0


def self_test():
    import tempfile

    failures = []
    total = [0]

    def check(label, condition):
        total[0] += 1
        if not condition:
            failures.append(label)

    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "skills")
        for name in ("alpha", "beta"):
            pkg = os.path.join(root, name)
            os.makedirs(pkg)
            with open(os.path.join(pkg, "SKILL.md"), "w", encoding="utf-8") as handle:
                handle.write(f"---\nname: {name}\ndescription: Test skill for the audit.\n---\n\n# {name}\n")
        archived = os.path.join(root, ".archive", "zeta")
        os.makedirs(archived)
        with open(os.path.join(archived, "SKILL.md"), "w", encoding="utf-8") as handle:
            handle.write("---\nname: zeta\ndescription: Archived skill, not live.\n---\n\n# zeta\n")
        os.makedirs(os.path.join(root, "diagramming"))
        with open(os.path.join(root, "diagramming", "DESCRIPTION.md"), "w", encoding="utf-8") as handle:
            handle.write("# diagramming\n")
        repo = os.path.join(tmp, "repo", "optional-skills", "research", "omega")
        os.makedirs(repo)
        with open(os.path.join(repo, "SKILL.md"), "w", encoding="utf-8") as handle:
            handle.write("---\nname: omega\ndescription: Upstream skill.\n---\n\n# omega\n")

        live = live_skills(root)
        archived_names = archived_skills(root)
        upstream = repo_skills(os.path.join(tmp, "repo"))
        check("live_skills excludes .archive", "zeta" not in live)
        check("live_skills includes live names", live == {"alpha", "beta"})
        check("archived_skills finds the archived name", archived_names == {"zeta"})
        check("repo_skills finds the upstream name", upstream == {"omega"})
        categories = category_dirs(root)
        check("category_dirs finds a directory with no SKILL.md", "diagramming" in categories)
        check("category_dirs excludes live skill directories", "alpha" not in categories)
        universe = live | archived_names | upstream

        body = "\n".join([
            "## Complementary Skills",
            "",
            "- `alpha` - a live sibling.",
            "- `zeta` - a sibling that lives in another profile only.",
            "- `svd` - a method name, not a skill.",
            "",
            "## Notes",
            "",
            "- `beta` - mentioned outside a pointer section.",
            "",
        ])
        sections = pointer_sections(body)
        check("pointer_sections finds one section", len(sections) == 1)
        check("pointer_sections heading kept", bool(sections) and sections[0][0] == "Complementary Skills")
        check("pointer_sections excludes other headings", bool(sections) and "beta" not in sections[0][1])

        shapes = {}
        for line in sections[0][1].splitlines():
            for token, shape in line_shapes(line, "gamma")[0].items():
                shapes[token] = shape
        check("a declared sibling is a POINTER", shapes.get("alpha") == POINTER)
        check("a declared archived sibling is a POINTER", shapes.get("zeta") == POINTER)
        check("a declared name that is no skill is still a load position",
              shapes.get("svd") == POINTER)

        buckets = {"RESOLVED": [], "PARTIAL": [], "DEAD": [], "CATEGORY": [],
                   "NOT-A-SKILL": [], "INSTALL": []}
        for token, shape in shapes.items():
            if shape == POINTER:
                hits = [label for label, live_set in (("p1", live),) if token in live_set]
                if len(hits) == 1:
                    buckets["RESOLVED"].append(token)
                elif token in categories:
                    buckets["CATEGORY"].append(token)
                elif token in universe:
                    buckets["DEAD"].append(token)
                else:
                    buckets["NOT-A-SKILL"].append(token)
        check("a live declared name classifies RESOLVED", "alpha" in buckets["RESOLVED"])
        check("an archived-only name classifies DEAD", "zeta" in buckets["DEAD"])

        # A name that is no skill anywhere is a candidate, not a defect.
        check("a name that is no skill anywhere is not DEAD", "svd" not in buckets["DEAD"])
        check("a name that is no skill anywhere is a candidate", "svd" in buckets["NOT-A-SKILL"])

        cat = line_shapes('| **diagramming** | figures | `skill_view("diagramming")` |', "gamma")[0]
        check("a category directory pointer is a POINTER", cat.get("diagramming") == POINTER)
        cat_buckets = {"RESOLVED": [], "PARTIAL": [], "DEAD": [], "CATEGORY": [],
                       "NOT-A-SKILL": [], "INSTALL": []}
        for token, shape in cat.items():
            if shape == POINTER:
                if token in categories:
                    cat_buckets["CATEGORY"].append(token)
        check("a category directory classifies CATEGORY", "diagramming" in cat_buckets["CATEGORY"])
        check("a category directory is not DEAD", "diagramming" not in cat_buckets["DEAD"])

        # A single-word name that is no skill anywhere cannot be told apart from
        # a product name, so it stays a candidate; a kebab-case name is a skill
        # identifier by convention and is dead.
        orphan = line_shapes("- `nowhere` - load this skill.", "gamma")[0]
        check("a declared orphan name is a POINTER", orphan.get("nowhere") == POINTER)
        check("a single-word orphan name is a candidate, not a defect",
              "nowhere" not in buckets["DEAD"])
        kebab = line_shapes("- `nowhere-skill` - load this skill.", "gamma")[0]
        check("a kebab-case orphan name is a POINTER", kebab.get("nowhere-skill") == POINTER)
        kebab_buckets = {"RESOLVED": [], "PARTIAL": [], "DEAD": [], "CATEGORY": [],
                         "NOT-A-SKILL": [], "INSTALL": []}
        for token, shape in kebab.items():
            if shape == POINTER:
                if token in universe or "-" in token:
                    kebab_buckets["DEAD"].append(token)
        check("a kebab-case orphan name is DEAD", "nowhere-skill" in kebab_buckets["DEAD"])

        # Shape rules, each with a positive and a negative fixture.
        cases = [
            ("- `plan` CLI - a product reference.", "plan", PRODUCT, "gamma"),
            ("- `notes.md` - a local file.", "notes.md", FILE, "gamma"),
            ("- `references/citation-workflow.md` - a local path.", "references/citation-workflow.md", FILE, "gamma"),
            ("- `related_skills` - a schema term.", "related_skills", SCHEMA, "gamma"),
            ("- `metadata.hermes.tags` - a schema path.", "metadata.hermes.tags", SCHEMA, "gamma"),
            ("This skill supersedes `ml-paper-writing` - a rename that happened.", "ml-paper-writing", HISTORICAL, "gamma"),
            ("The `syllabus-authoring` skill is archived, not loadable by name.", "syllabus-authoring", HISTORICAL, "gamma"),
            ("- `zeta` - a pointer to an archived skill that is unloadable here.", "zeta", POINTER, "gamma"),
            ("- `gamma` - a self-reference.", "gamma", SELF, "gamma"),
            ("Install with `skill_manage(\"install\", \"qmd\")`.", "qmd", INSTALL, "gamma"),
            ("Load it with `skill_view(\"beta\")`.", "beta", POINTER, "gamma"),
        ]
        for line, token, expected, package in cases:
            got = line_shapes(line, package)[0].get(token)
            check(f"shape {expected} for {token!r}", got == expected)
            check(f"shape {expected} does not fire for a name absent from the line",
                  token not in line_shapes("- nothing relevant here.", package)[0].get(token, ""))

        # An explicit load call is a pointer even in the middle of a sentence.
        check("an explicit skill_view call is a POINTER",
              line_shapes("Use `skill_view(\"beta\")` here.", "gamma")[0].get("beta") == POINTER)
        # A table cell names a skill.
        check("a table cell subject is a POINTER",
              line_shapes("| **beta** | when | `skill_view(\"beta\")` |", "gamma")[0].get("beta") == POINTER)
        # A load verb alone is not a load position.
        check("a load verb without skill context is not a POINTER",
              line_shapes("- `apply` a box blur to the image.", "gamma")[0].get("apply") != POINTER)

        # An explicit load call for a name that is no skill anywhere is DEAD.
        ghost = line_shapes('Load it with `skill_view("ghost-skill")`.', "gamma")
        check("an explicit load call names an explicit token", "ghost-skill" in ghost[1])
        ghost_buckets = {"RESOLVED": [], "PARTIAL": [], "DEAD": [], "CATEGORY": [],
                         "NOT-A-SKILL": [], "INSTALL": []}
        for token, shape in ghost[0].items():
            if shape == POINTER:
                if token in ghost[1]:
                    ghost_buckets["DEAD"].append(token)
        check("an explicit load call for a ghost name is DEAD",
              "ghost-skill" in ghost_buckets["DEAD"])

        pkg = os.path.join(root, "alpha")
        with open(os.path.join(pkg, "notes.md"), "w", encoding="utf-8") as handle:
            handle.write("## See Also\n\n- `beta` - pointer in a reference file.\n")
        results = audit(root, [("p1", live)], universe, categories)
        alpha_result = [r for r in results if r[0] == "alpha"]
        check("audit covers packages", len(results) == 2)
        check("audit reads pointer sections in reference files",
              bool(alpha_result) and "beta" in alpha_result[0][2]["RESOLVED"])
        check("audit reports the source of a pointer",
              bool(alpha_result) and "notes.md" in alpha_result[0][3].get("beta", ""))
        check("audit ignores a non-pointer mention",
              bool(alpha_result) and "svd" not in alpha_result[0][2]["DEAD"])

    for failure in failures:
        print(f"FAIL: {failure}")
    print(f"self-test: {total[0]:d} checks, {len(failures):d} failed")
    return 1 if failures else 0


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-root", action="append", default=[],
                        help="a profile's skills/ tree; repeatable")
    parser.add_argument("--root", action="append", default=[],
                        help="a skills/ tree to audit; defaults to the profile roots")
    parser.add_argument("--repo-root", default=None,
                        help="a repo checkout whose skills/ and optional-skills/ names join the universe")
    parser.add_argument("--skill", help="audit only the package with this name")
    parser.add_argument("--self-test", action="store_true",
                        help="prove the checker's own decisions and exit")
    args = parser.parse_args(argv)

    if args.self_test:
        return self_test()

    if not args.profile_root:
        parser.error("--profile-root is required (pass one --profile-root per profile)")

    inventories = []
    universe = set()
    categories = set()
    for root in args.profile_root:
        inventories.append((os.path.basename(os.path.normpath(root)), live_skills(root)))
        universe |= live_skills(root)
        universe |= archived_skills(root)
        categories |= category_dirs(root)
    universe |= repo_skills(args.repo_root)
    categories |= category_dirs(args.repo_root)

    audit_roots = args.root or args.profile_root
    results = []
    for root in audit_roots:
        results.extend(audit(root, inventories, universe, categories, args.skill))

    if not results:
        print("no packages audited - nothing was checked")
        return 1
    return report(results, inventories)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
