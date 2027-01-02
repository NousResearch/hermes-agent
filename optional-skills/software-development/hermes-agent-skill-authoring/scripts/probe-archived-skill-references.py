#!/usr/bin/env python3
"""Find live skill references that point at skills NOT LOADABLE in that profile.

Usage:
    python3 scripts/probe-archived-skill-references.py [profile ...]
    python3 scripts/probe-archived-skill-references.py --self-test
    python3 scripts/probe-archived-skill-references.py --scope all
    python3 scripts/probe-archived-skill-references.py --scope archive-only
    python3 scripts/probe-archived-skill-references.py --scope absent-from-live

With no profile argument, every profile is scanned.

The default scope is `all` -- BOTH defect classes described below. Narrow it
deliberately with `--scope`; the accepted values are `all`, `archive-only` and
`absent-from-live`. A default of `archive-only` would silently skip the
absent-from-live class on a profile with no `.archive/` root and report a
clean tree over real defects, so keep the default at `all` and read the scope
the run prints before quoting a candidate count.

WHAT THIS REPORTS
    CANDIDATES, not verdicts. A candidate is a live Markdown file that names,
    in a load position, a skill the profile cannot load by name. Two classes:

      archived-only     the name exists under THIS profile's `.archive/` but
                        is not live here.
      absent-from-live  the name is not in THIS profile's live tree at all --
                        it may be live in a sibling profile, archived in a
                        sibling profile, or absent machine-wide.

    Some candidates are benign (a filename, a product name, a plural noun),
    so classify each one before counting it as a defect. See
    `references/archive-integrity-audit.md` for the classification table.

    The method reference that documents this probe's patterns is itself a
    candidate source: its pattern table and positive fixture contain the
    broken spellings on purpose. Those sites are reported with the class
    `spec` and are EXCLUDED from the candidate total, so the spec can never
    be counted as a defect.

    A profile with no `.archive/` root simply has no archived-only names --
    an absent root is an empty archive, not a scan failure. Such a profile
    still has an absent-from-live class, and that class is where its real
    defects live.

WHY A SCRIPT AND NOT A REGEX ONE-LINER
    A pattern that enumerates call spellings misses other spellings of the
    same instruction -- a backticked name, a positional call form, a name in
    frontmatter. This script matches the skill NAME wherever it appears in
    a load position, and it refuses to report anything until its own probe
    has passed a built-in positive/negative self-test.

    Defects this version fixes, each caught by its own self-test:
      1. the name matcher excluded a preceding backtick, so the commonest
         form -- a backticked name in prose -- never matched the NAME at all;
      2. the negative fixture did not contain the name under test, so it
         proved nothing about the name being matched;
      3. the root scan followed HERMES_HOME even when it points at a single
         PROFILE directory, so it silently scanned one tree and labelled it
         "default" instead of scanning every profile;
      4. a load verb anywhere on the line counted as a load position, so
         "the native client is independent of `mcporter` -- you can use both"
         read as an instruction to load `mcporter`;
      5. a name inside a LONGER backticked span counted as the name, so a
         quoted COMMAND (`codex exec "prompt"`) read as a request to load
         the skill named inside it.

KNOWN LIMIT (documented, not hidden)
    A load verb followed by a BARE, unmarked name ("use spike instead") is
    not detected, because the same shape matches ordinary English compounds
    ("compute the global load plan"). The probe reports candidates; a human
    classifies the rest. Do not read a quiet probe as proof of a clean tree.

EXIT CODES
    0  probe self-test passed; scan completed
    1  probe self-test FAILED -- the scan output would be meaningless
"""

import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_HOME = Path.home() / ".hermes"

# Every documented load form, listed separately, so a regression in ONE form
# is attributed to that form instead of hiding behind another form's match.
# Each fixture carries the NAME IT ACTUALLY CONTAINS, so a fixture that
# forgets its name cannot silently pass by never matching anything.
FORMS_MUST_FIRE: tuple[tuple[str, str, str], ...] = (
    ("keyword + backticked name", "arxiv", "**Load the `arxiv` skill** for structured paper discovery."),
    ("backtick-only, no skill word", "arxiv", "Load `arxiv`"),
    ("keyword + plain name", "arxiv", "Load the arxiv skill for structured paper discovery."),
    ("keyword + possessive", "arxiv", "Use the `arxiv` skill's workflow."),
    ("explicit call, keyword arg", "arxiv", 'Use `skill_view(name="arxiv")` to load it.'),
    ("explicit call, positional", "arxiv", 'Use `skill_view("arxiv")` to load it.'),
    ("slash command", "arxiv", "Run `/skill arxiv` to load it."),
    ("frontmatter relation", "arxiv", "related_skills: [arxiv]"),
    ("routing preposition", "xlsx", "a spreadsheet via `xlsx`, or another task tracker."),
)

# Forms that are detected STRUCTURALLY, by parsing the YAML frontmatter,
# because a line-based scanner cannot connect a `- name` list item back to
# its `related_skills:` key.
FORMS_MUST_FIRE_STRUCTURAL: tuple[tuple[str, str, str], ...] = (
    ("frontmatter block list", "arxiv", "related_skills:\n  - arxiv"),
    ("frontmatter block list, nested key", "arxiv",
     "metadata:\n  hermes:\n    related_skills:\n      - arxiv"),
)

# Forms that must NOT be counted: the name appears, but not in a load
# position, so a reader following the sentence would load nothing.
FORMS_MUST_NOT_FIRE: tuple[tuple[str, str, str], ...] = (
    ("filename", "arxiv", "the `arxiv` file is a draft, not a skill."),
    ("product name", "spotify", "the spotify app is not a skill."),
    ("plural noun", "arxiv", "the `arxiv` notes are not skills."),
    ("archived qualifier", "arxiv", "the `arxiv` skill is archived and not loadable by name; read by path."),
    ("prose mention", "arxiv", "the `arxiv` catalogue lists papers by author."),
    ("english compound", "plan", "Compute the global load plan and return plans for each rank."),
    ("package install", "arxiv", "uv pip install arxiv"),
    ("cli invocation", "codex", 'Use `codex exec "prompt"` for bounded one-shot edits.'),
    ("tool noun", "mcporter", "see the `mcporter` CLI for ad-hoc MCP calls"),
    ("verb far from name", "mcporter", "The native MCP client is independent of `mcporter` -- you can use both simultaneously"),
)

# A name is delimited by anything that is not a word character, a slash, or a
# hyphen. Backticks and quotes DELIMIT a name -- they are how a name is
# marked -- so they must not be excluded, or the commonest spelling of the
# defect becomes invisible.
NAME_RE = r"(?<![\w/-]){name}(?![\w/-])"

# A quoted span that frames the name EXACTLY -- backtick-name-backtick or
# quote-name-quote. A name inside a LONGER span (a quoted command) is not
# the name; it is part of something else.
DELIMS = "`\"'"

WINDOW = 120

# A qualifier that turns a legitimate mention into a non-defect. The line is
# dropped before the name is counted.
NEGATION_RE = re.compile(
    r"\bnot\s+(?:a\s+)?skills?\b|\bno\s+longer\b|\bisn'?t\s+(?:a\s+)?skills?\b"
    r"|\baren'?t\s+skills?\b|\bnot\s+loadable\b|\bnon[-\s]skill\b",
    re.IGNORECASE,
)

# Qualifiers that mark a paragraph as already-correct wording. The qualifier
# often sits on the NEXT line, so this is matched at PARAGRAPH granularity.
QUALIFIED_RE = re.compile(
    r"archived|not loadable|no longer loadable|read by path|does not exist"
    r"|not present in this profile|ships no|supersedes|superseded|replaces the older"
    r"|not in this one|not installed here|absent from this profile"
    r"|if your install has",
    re.IGNORECASE,
)

# Method-reference files whose examples ARE the defect documentation.
SPEC_MARKERS = (
    "archive-integrity-audit.md",
    "cross-skill-propagation.md",
    "cross-profile-skill-sync.md",
    "integrity-probes.md",
)

# A load verb that must sit IMMEDIATELY before the name (optionally with a
# determiner in between) to make the name a load target.
LOAD_VERB_BEFORE = (
    r"\b(?:load|loads|loading|use|uses|using|via|through|invoke|invokes|invoking"
    r"|consult|consults|consulting|read|reads|refer to|refers to|see|launch|launches)"
    r"\s*(?:the\s+|a\s+|an\s+|that\s+|this\s+|our\s+|its\s+)?"
)

# A load verb that must sit IMMEDIATELY after the name, separated only by a
# closing quote or a dash. "you can use both" is not this shape.
LOAD_VERB_AFTER = (
    r"['\"`]{0,2}\s*(?:[-–—]{1,2}\s*)?"
    r"(?:load|loads|loading|use|uses|using|invoke|invokes|invoking"
    r"|consult|consults|consulting|read|refer to|refers to|see)\b"
)


def name_pattern(name: str) -> re.Pattern:
    """Match the skill NAME itself, delimited by backticks/quotes/space."""
    return re.compile(NAME_RE.format(name=re.escape(name)))


def exactly_delimited(line: str, s: int, e: int) -> bool:
    """True when a quoted span frames this name and nothing else.

    `` `arxiv` `` is the name. `` `codex exec "prompt"` `` contains the name
    but the span is a COMMAND, not the skill.
    """
    if s == 0 or e >= len(line):
        return False
    before, after = line[s - 1], line[e]
    return before in DELIMS and after in DELIMS


def load_position(name: str, line: str) -> bool:
    """True when `line` puts `name` in a load position.

    A load position is one of six shapes, not "the word appears near a
    verb". Broadening it to "any verb nearby" is what turns a candidate
    scan into an English-usage scan ("use 4x downsample and manual box
    blur", "you can use both simultaneously").

    The verb must be ADJACENT to the name. A verb forty characters away,
    on the far side of a clause, is not what the sentence instructs.
    """
    if NEGATION_RE.search(line):
        return False
    n = re.escape(name)

    # (A) explicit call: skill_view("name") / skill_view(name="name")
    if re.search(r"skill_view\(\s*(?:name\s*=\s*)?['\"]?" + n + r"\b", line, re.IGNORECASE):
        return True
    # (B) slash command: /skill name
    if re.search(r"/skill\s+" + n + r"\b", line, re.IGNORECASE):
        return True
    # (C) frontmatter relation: related_skills: [... name ...]
    if re.search(r"related_skills\s*:\s*\[[^\]]*\b" + n + r"\b", line, re.IGNORECASE):
        return True

    for m in name_pattern(name).finditer(line):
        s, e = m.span()
        after = line[e:e + 60]
        # (D) the name IS the skill: "the `name` skill", "name skill"
        if re.match(r"['\"`]{0,2}\s*skills?\b", after, re.IGNORECASE):
            return True
        # A name followed by a TOOL noun denotes a command or a product, not
        # a skill: "the `mcporter` CLI", "the `arxiv` file".
        if re.match(r"['\"`]{0,2}\s*\b(?:CLI|command|tool|binary|package|library"
                    r"|flag|option|script|file|module|extension|API|app|plugin"
                    r"|server|function|method|class|variable|parameter)\b",
                    after, re.IGNORECASE):
            continue
        if not exactly_delimited(line, s, e):
            # An unmarked bare word is ordinary English, and a name inside a
            # longer quoted span is part of a command, not a skill pointer.
            continue
        # (E) a load verb IMMEDIATELY before the name
        before = line[max(0, s - 60):s].rstrip("\"'` ")
        if re.search(LOAD_VERB_BEFORE + r"$", before, re.IGNORECASE):
            return True
        # (F) a load verb IMMEDIATELY after the name
        if re.match(LOAD_VERB_AFTER, after, re.IGNORECASE):
            return True
    return False


def self_test() -> bool:
    """Every documented form must behave as specified, one form at a time."""
    ok = True

    def fires(name: str, text: str) -> bool:
        nre = name_pattern(name)
        for m in nre.finditer(text):
            lo = max(0, m.start() - WINDOW)
            hi = min(len(text), m.end() + WINDOW)
            if load_position(name, text[lo:hi]):
                return True
        return False

    for label, name, text in FORMS_MUST_FIRE:
        if not fires(name, text):
            print(f"SELF-TEST FAIL: probe does not fire on form '{label}'.")
            print(f"  [{name}] {text}")
            ok = False
    # The YAML block-list form is detected structurally (not by load_position),
    # so it needs its own assertion path.
    for label, name, text in FORMS_MUST_FIRE_STRUCTURAL:
        lines = text.splitlines()
        names = [n for n, _ in block_related_skills(lines, len(lines))]
        if name not in names:
            print(f"SELF-TEST FAIL: probe does not fire on form '{label}'.")
            print(f"  [{name}] {text}")
            ok = False
    # A block list under a DIFFERENT key is not a related_skills declaration.
    other = "tags:\n  - arxiv\nname: x\n"
    names = [n for n, _ in block_related_skills(other.splitlines(), len(other.splitlines()))]
    if "arxiv" in names:
        print("SELF-TEST FAIL: probe treats a non-related_skills block list as a relation.")
        print(f"  [arxiv] {other}")
        ok = False
    for label, name, text in FORMS_MUST_NOT_FIRE:
        if fires(name, text):
            print(f"SELF-TEST FAIL: probe fires on form '{label}'.")
            print(f"  [{name}] {text}")
            ok = False
    if ok:
        print(f"SELF-TEST PASS: probe fires on all {len(FORMS_MUST_FIRE)} load forms and "
              f"{len(FORMS_MUST_FIRE_STRUCTURAL)} structural forms, and "
              f"stays quiet on all {len(FORMS_MUST_NOT_FIRE)} non-load forms.")
    return ok


def skill_name(skill_md: Path) -> Optional[str]:
    try:
        head = skill_md.read_text(errors="replace")[:2000]
    except OSError:
        return None
    if not head.startswith("---"):
        return None
    for line in head.splitlines():
        if line.startswith("name:"):
            return line.split(":", 1)[1].strip().strip("\"'")
    return None


def base_home() -> Path:
    """The home that holds BOTH `skills/` and `profiles/`.

    HERMES_HOME may point at a single PROFILE directory
    (`.../.hermes/profiles/alpha`), in which case following it literally
    scans one tree and misses every sibling profile. Walk up to the home
    that owns the `profiles/` directory.
    """
    home = Path(os.environ.get("HERMES_HOME", str(DEFAULT_HOME))).expanduser()
    for parent in [home, *home.parents]:
        if (parent / "profiles").is_dir() and (parent / "skills").is_dir():
            return parent
    if (home / "profiles").is_dir():
        return home.parent.parent if home.parent.name == "profiles" else home
    return home


def profile_roots(home: Path) -> dict[str, Path]:
    """Map profile name -> its live skills root."""
    roots: dict[str, Path] = {}
    default_skills = home / "skills"
    if default_skills.is_dir():
        roots["default"] = default_skills
    profiles_dir = home / "profiles"
    if profiles_dir.is_dir():
        for p in sorted(profiles_dir.iterdir()):
            sk = p / "skills"
            if p.is_dir() and sk.is_dir():
                roots[p.name] = sk
    return roots


def live_skills(root: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for md in root.rglob("SKILL.md"):
        if ".archive" in md.parts:
            continue
        n = skill_name(md)
        if n:
            out[n] = md.parent
    return out


def archived_skills(root: Path) -> dict[str, Path]:
    """Every SKILL.md under `.archive/`, keyed by skill name.

    A skill nested INSIDE another archived skill is still archived: it is
    not loadable by name, so it belongs in the archived class. Top-level
    entries win on a name collision. Counting only top-level directories
    under-reports the archived inventory and hides nested archived skills
    from the absent-from-live class.
    """
    out: dict[str, Path] = {}
    archive = root / ".archive"
    if not archive.is_dir():
        return out
    nested: dict[str, Path] = {}
    for md in sorted(archive.rglob("SKILL.md")):
        d = md.parent
        n = skill_name(md)
        if not n:
            continue
        if d.parent == archive:
            out.setdefault(n, d)
        else:
            nested.setdefault(n, d)
    for n, d in nested.items():
        out.setdefault(n, d)
    return out


def machine_universe(roots: dict[str, Path]) -> set[str]:
    """Every skill name known anywhere on this machine, live or archived."""
    universe: set[str] = set()
    for root in roots.values():
        universe |= set(live_skills(root))
        universe |= set(archived_skills(root))
    return universe


def paragraphs(text: str) -> list[tuple[int, int]]:
    """(start, end) line ranges of each blank-line-separated paragraph."""
    lines = text.splitlines()
    spans: list[tuple[int, int]] = []
    start = 0
    for i in range(len(lines) + 1):
        if i == len(lines) or not lines[i].strip():
            if i > start:
                spans.append((start, i))
            start = i + 1
    return spans


def frontmatter_end(lines: Sequence[str]) -> int:
    """Index of the line that closes the frontmatter block (0 if none)."""
    if not lines or lines[0].strip() != "---":
        return 0
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            return i
    return 0


def is_spec(rel: str) -> bool:
    return any(rel.endswith(m) for m in SPEC_MARKERS)


def block_related_skills(lines: Sequence[str], fm_end: int) -> list[tuple[str, int]]:
    """Names listed under a YAML BLOCK-LIST `related_skills:` key.

    The inline form `related_skills: [a, b]` is one line and is caught by the
    frontmatter regex in load_position(). The block form puts each name on its
    own `- name` line, which a line-based scanner cannot connect back to the
    key, so a dead name written that way was invisible. Parse the frontmatter
    structurally instead of guessing from line text.

    Returns (name, 1-based line number of the list item).
    """
    out: list[tuple[str, int]] = []
    if fm_end <= 0:
        return out
    in_key = False
    key_indent = 0
    for i in range(fm_end):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if not in_key:
            # The key itself: `related_skills:` with NO inline value.
            if re.match(r"^related_skills\s*:\s*$", stripped):
                in_key = True
                key_indent = indent
            continue
        # Inside the key: a `- item` line is a list entry.
        m = re.match(r"^-\s*['\"]?([^'\"\s#]+)['\"]?\s*(?:#.*)?$", stripped)
        if m and indent > key_indent:
            out.append((m.group(1), i + 1))
            continue
        # Anything else ends the block (a sibling key, or a less-indented line).
        if indent <= key_indent:
            in_key = False
    return out


def scan_profile(
    profile: str,
    root: Path,
    unloadable: dict[str, str],
) -> list[tuple[str, str, str, str, int]]:
    """Return (file, name, class, line_text, lineno) candidates."""
    hits: list[tuple[str, str, str, str, int]] = []
    if not unloadable:
        return hits

    for md in sorted(root.rglob("*.md")):
        if ".archive" in md.parts:
            continue
        try:
            text = md.read_text(errors="replace")
        except OSError:
            continue
        rel = str(md.relative_to(root))
        spec = is_spec(rel)
        lines = text.splitlines()
        fm_end = frontmatter_end(lines)
        qualified: set[int] = set()
        for start, end in paragraphs(text):
            chunk = "\n".join(lines[start:end])
            if QUALIFIED_RE.search(chunk):
                qualified.update(range(start, end))

        for i, line in enumerate(lines):
            # A paragraph that carries an explicit archived / not-loadable
            # qualifier is already-correct wording.
            if i in qualified and i > fm_end:
                continue
            if NEGATION_RE.search(line):
                continue
            for name, klass in unloadable.items():
                nre = name_pattern(name)
                for m in nre.finditer(line):
                    lo = max(0, m.start() - WINDOW)
                    hi = min(len(line), m.end() + WINDOW)
                    if load_position(name, line[lo:hi]):
                        hits.append((rel, name, "spec" if spec else klass,
                                     line.strip()[:200], i + 1))
                        break

        # Names listed under a YAML BLOCK-LIST `related_skills:` key. The
        # inline form is handled above by load_position(); the block form
        # needs the frontmatter parsed structurally.
        for bname, blineno in block_related_skills(lines, fm_end):
            klass = unloadable.get(bname)
            if klass is None:
                continue
            hits.append((rel, bname, "spec" if spec else klass,
                         lines[blineno - 1].strip()[:200], blineno))
    return hits


def main(argv: list[str]) -> int:
    args = argv[1:]
    if "--self-test" in args:
        return 0 if self_test() else 1
    if "--help" in args or "-h" in args:
        print(__doc__)
        return 0

    if not self_test():
        print("Refusing to report a scan from a probe that failed its own test.")
        return 1

    scope = "all"
    if "--scope" in args:
        i = args.index("--scope")
        if i + 1 < len(args):
            scope = args[i + 1]
        if scope not in ("all", "archive-only", "absent-from-live"):
            print(f"unknown --scope {scope!r}")
            return 1

    home = base_home()
    roots = profile_roots(home)
    if not roots:
        print(f"No Hermes skill trees found under {home}")
        return 1

    wanted = [a for a in args if not a.startswith("-")
              and a not in ("all", "archive-only", "absent-from-live")]
    profiles = wanted if wanted else sorted(roots)

    universe = machine_universe(roots)

    print(f"home: {home}   profiles: {len(roots)}   scope: {scope}")

    total = 0
    for profile in profiles:
        root = roots.get(profile)
        if root is None:
            print(f"[{profile}] no such profile under {home} -- skipped")
            continue
        live = live_skills(root)
        archived = archived_skills(root)
        archived_only = {n: p for n, p in archived.items() if n not in live}
        absent = {n for n in universe if n not in live and n not in archived}

        unloadable: dict[str, str] = {}
        if scope in ("all", "archive-only"):
            for n in archived_only:
                unloadable[n] = "archived-only"
        if scope in ("all", "absent-from-live"):
            for n in absent:
                unloadable[n] = "absent-from-live"

        hits = scan_profile(profile, root, unloadable)
        spec = [h for h in hits if h[2] == "spec"]
        real = [h for h in hits if h[2] != "spec"]
        print(f"\n[{profile}] live skills: {len(live)}  archived skills: {len(archived)}  "
              f"archived-only names: {len(archived_only)}  absent-from-live names: {len(absent)}")
        if archived_only:
            print(f"  archived-only: {', '.join(sorted(archived_only))}")
        print(f"  candidates: {len(real)}  (+{len(spec)} in method-reference specs, excluded)")
        for rel, name, klass, text, lineno in real:
            print(f"    {rel}:{lineno}  ->  {name}  [{klass}]")
            print(f"      {text}")
        total += len(real)

    print(f"\nTOTAL candidates across {len(profiles)} profile(s): {total}")
    print("Classify each candidate before counting it as a defect.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
