#!/usr/bin/env python3
"""Desktop redesign design-token guard (drift guard G1) and DESIGN.md token-table generator.

The redesign ("portal shell", ``:root[data-shell='portal']``) keeps every design value in one
folder, ``apps/desktop/src/app/redesign/tokens/``. Outside it, redesign CSS reads tokens; it does
not restate values. This guard finds the declarations that still do:

  raw-color      a hex, rgb()/hsl()/… or named colour (transparent/currentColor/inherit are fine)
  inline-mix     an inline ``color-mix(…var(--ui-base) N%…)`` or brand-fill mix (use an ink/role token)
  radius         a px/rem/em literal in ``border-*-radius``
  font-size      a px/rem literal in ``font-size`` or the ``font`` shorthand
  letter-spacing a non-zero length literal in ``letter-spacing``
  line-height    a px/rem literal in ``line-height`` (unitless ratios are fine)
  duration       an ms/s literal in a ``transition*``/``animation*`` declaration
  z-index        an integer literal above 1
  token-literal  a ``--portal-*`` property defined outside tokens/ with a literal value

Scope: every rule gated on ``[data-shell='portal']`` in any ``apps/desktop/src`` CSS file, plus
every rule of the redesign-only files (``_REDESIGN_ONLY``), never ``tokens/`` itself. Classic CSS
is never judged. One listed file is mixed: ``app/capabilities/ui/page.css`` opens with classic's
page layout and the rest is the redesign's. It is judged whole, which is safe only because
classic's rules there declare none of the judged properties; a classic rule that gains one would
show up as a finding, and the answer then is to move the redesign's rules to their own file, not
to restyle classic.

Ratchet: ``scripts/desktop_design_tokens_baseline.json`` holds each file's finding count from the
day the guard landed; a file may only go down. A higher count fails; a lower one is an advisory
to refresh the baseline (``--write-baseline``). Four findings always fail, baseline or not:

  undefined-token  ``var(--portal-…)`` naming a property defined nowhere (a CSS declaration, a TS
                   style key or ``setProperty``; a comment neither defines nor reads): a typo or a
                   token deleted while still in use
  page-column      ``var(--portal-column-page)`` read outside tokens/ and the page stage contract
                   (``app/redesign/portal-pages.css``): a page sizing its own column instead of
                   marking its stage ``page-stage``, which is how pages drift apart
  page-top         a negated ``--portal-page-top``/``--portal-settings-top`` on a block-start margin,
                   inset or translate: a row pulled up into the page's top inset, onto the stage's
                   edge (the routine detail's breadcrumb did this)
  stale-docs       the generated token tables in ``apps/desktop/DESIGN.md`` differ from tokens/

Two performance rules judge every desktop stylesheet, portal-gated or not, and always fail:
``shell-ancestor-has`` (a descendant ``:has()`` on a root/shell/thread container) and
``editor-ancestor-has`` (a ``:has()`` relation anchored on an ancestor of the composer editor, or a
Tailwind ``group-has-*``/``peer-has-*`` utility, which restyles the thread per keystroke).

Tokens defined in tokens/ that nothing reads are listed as an advisory.

Opt out of one declaration with ``/* token-exempt: <why> */`` directly before it or after it on
the same line, or of a whole rule with the comment directly before its selector. Use it for
values the language deliberately does not tokenise (a Figma optical offset, art-direction
percentages), never to dodge a token that exists.

CSS stability guardrails judge every non-token desktop stylesheet, classic included:

  css-important    ``!important`` in a declaration value
  css-nested-has   a ``:has()`` nested in another functional pseudo (``:not(:has())``) or attached
                   to the root (``:root:has(...)`` / ``:root[...]:has(...)``)
  css-utility-sniff ``[class~=…]``/``[class*=…]``: a Tailwind utility name is not a contract
  css-raw-z-index  a raw numeric ``z-index`` above 1 (a ``token-exempt`` declaration is already
                   accounted for by the token guard)

Opt out of one declaration or rule with ``/* css-stability-exempt: <why> */`` before it (or, for a
declaration, trailing on the same line). The counts are ratcheted in
``scripts/desktop_css_stability_baseline.json``; a stylesheet over its count fails, under it is an
advisory, and a new stylesheet starts at 0. Every ungated non-token stylesheet must also be
classified: redesign-only (``_REDESIGN_ONLY``), gated on the portal shell, or listed in
``_SHARED_UNJUDGED_CSS``; an unlisted one fails as ``unclassified-css``.

Run: python scripts/check_desktop_design_tokens.py [--list] [--write-baseline]
     [--write-stability-baseline] [--write-docs]
  --list                     print every finding (burn-down view)
  --write-baseline           rewrite the design-token baseline from the current tree
  --write-stability-baseline rewrite the CSS-stability baseline from the current tree
  --write-docs               regenerate the token tables in apps/desktop/DESIGN.md
Exit 1 on a violation, 0 when clean.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DESKTOP = REPO / "apps" / "desktop"
SRC = DESKTOP / "src"
TOKENS = "app/redesign/tokens/"
DESIGN_MD = DESKTOP / "DESIGN.md"
BASELINE = REPO / "scripts" / "desktop_design_tokens_baseline.json"
STABILITY_BASELINE = REPO / "scripts" / "desktop_css_stability_baseline.json"
# The rail pages' one column and the only file outside tokens/ that may lay it out.
PAGE_COLUMN = "--portal-column-page"
PAGE_STAGE_CONTRACT = "app/redesign/portal-pages.css"
# Global Settings' one 640px column and shared card bleed (HADESK-379): only portal-layout.css lays
# the settings column, and only the shared surface contracts (portal-layout.css, global-overviews.css,
# and page-section.css) may bleed surfaces over --portal-settings-inset.
SETTINGS_COLUMN = "--portal-settings-column"
SETTINGS_INSET = "--portal-settings-inset"
SETTINGS_LAYOUT_CONTRACT = "app/redesign/portal-layout.css"
SETTINGS_SURFACE_CONTRACTS = (
    SETTINGS_LAYOUT_CONTRACT,
    "app/redesign/page-section.css",
    "app/settings/global-overviews.css",
)
# Stylesheets whose rules only redesign markup can match: their classes and hooks
# (``[data-page-surface]``, ``.onboarding-v2``, …) are emitted only on the redesign's branch of the
# TSX. Which branch emits a class is not visible from the CSS, so the set is named, not derived.
_REDESIGN_ONLY = (
    re.compile(r"^app/redesign/[^/]+\.css$"),
    re.compile(r"^app/redesign/design-system/[^/]+\.css$"),
    re.compile(r"^app/chat/sidebar/portal/[^/]+\.css$"),
    re.compile(r"^components/assistant-ui/thread/redesign\.css$"),
    re.compile(r"^app/agent-settings/[^/]+\.css$"),
    re.compile(r"^app/settings/(global-overviews|appearance-overview|portal-safety-fields|agent-config-fields)\.css$"),
    re.compile(r"^app/routines/[^/]+\.css$"),
    re.compile(r"^app/overlays/panel\.css$"),
    re.compile(r"^app/(library/library|messaging/messaging|session-import/session-import|page-search-shell)\.css$"),
    re.compile(r"^app/capabilities/ui/(capability-search|page)\.css$"),
    re.compile(r"^app/discovery/discovery\.css$"),
    re.compile(r"^app/chat/(stage|items/chat-items)\.css$"),
    re.compile(r"^components/(onboarding/surface|ui/pixel-icon)\.css$"),
)
_GATE = re.compile(r"data-shell=['\"]?portal")
# Non-token stylesheets that are neither redesign-only nor gated on the portal shell. The stability
# guard still scans them; the token guard does not judge them. Classify a new ungated stylesheet
# here deliberately (shared/classic chrome), or the guard fails it as unclassified.
_SHARED_UNJUDGED_CSS = frozenset({
    "app/chat/composer/status-stack/drawer.css",
    "app/settings/appearance-thumbnails.css",
    "app/shell/butterbar.css",
    "app/wake-indicator/wake-indicator.css",
    "components/assistant-ui/thread/review-note.css",
    "components/assistant-ui/thread/timeline.css",
    "components/free-tier/plan-limit.css",
    "components/gateway-connecting-overlay.css",
    "components/onboarding/first-run/intro-copy.css",
    "components/particles/particle-field.css",
    "components/tips/tips.css",
    "components/ui/agent-orb.css",
    "components/ui/glyph-spinner.css",
    "components/ui/masonry.css",
    "components/ui/portal-status-glyph.css",
    "components/ui/sheet.css",
    "components/ui/tooltip.css",
    "lib/tour/app-tour.css",
    "plugins/kanban/kanban.css",
})
# Token files in the order the cascade imports them (tokens/index.css); the docs follow it.
TOKEN_FILES = ("raw", "color", "type", "space", "shape", "motion", "layers", "bridge", "sidebar")
DOCS_BEGIN = "<!-- design-tokens:begin (generated by scripts/check_desktop_design_tokens.py --write-docs) -->"
DOCS_END = "<!-- design-tokens:end -->"


# ── A small CSS reader (no dependencies: the guard also runs in hook snapshots) ─────────────────

@dataclass
class Decl:
    prop: str
    value: str
    line: int
    exempt: bool = False
    note: str = ""
    stability_exempt: bool = False


@dataclass
class Block:
    prelude: str  # selector, or "@media …" for an at-rule
    line: int
    parent: Block | None = None
    exempt: bool = False
    decls: list[Decl] = field(default_factory=list)
    children: list[Block] = field(default_factory=list)
    stability_exempt: bool = False

    @property
    def is_rule(self) -> bool:
        return bool(self.prelude) and not self.prelude.startswith("@")

    def gated(self) -> bool:
        node: Block | None = self
        while node is not None:
            if node.is_rule and _GATE.search(node.prelude):
                return True
            node = node.parent
        return False

    def walk(self) -> Iterator[Block]:
        yield self
        for child in self.children:
            yield from child.walk()


def parse_css(text: str) -> Block:
    """Blocks with their declarations. Comments carrying ``token-exempt`` mark the next declaration
    or rule (or, trailing on the same line, the declaration before them); other comments directly
    before a declaration become its ``note`` (the docs' description column)."""
    root = Block("", 1)
    stack = [root]
    buf: list[str] = []
    buf_line = 0
    line = 1
    i = 0
    n = len(text)
    pending_exempt = False
    pending_stability_exempt = False
    pending_note = ""
    last_decl: tuple[Decl, int] | None = None  # (decl, line its ';' was on)
    depth = 0

    def flush_decl(end_line: int) -> None:
        nonlocal pending_exempt, pending_note, last_decl, pending_stability_exempt
        stmt = "".join(buf).strip()
        buf.clear()
        if not stmt or ":" not in stmt or stmt.startswith("@"):
            pending_exempt = False
            pending_stability_exempt = False
            pending_note = ""
            return
        prop, _, value = stmt.partition(":")
        decl = Decl(
            prop.strip(), " ".join(value.split()), buf_line or end_line, pending_exempt, pending_note,
            pending_stability_exempt,
        )
        stack[-1].decls.append(decl)
        last_decl = (decl, end_line)
        pending_exempt = False
        pending_stability_exempt = False
        pending_note = ""

    while i < n:
        ch = text[i]
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end
            body = text[i + 2:end].strip()
            marked = False
            if "token-exempt" in body:
                marked = True
                if not "".join(buf).strip() and last_decl and last_decl[1] == line:
                    last_decl[0].exempt = True
                else:
                    pending_exempt = True
            if "css-stability-exempt" in body:
                marked = True
                if not "".join(buf).strip() and last_decl and last_decl[1] == line:
                    last_decl[0].stability_exempt = True
                else:
                    pending_stability_exempt = True
            if not marked and not "".join(buf).strip():
                pending_note = " ".join(body.split())
            line += text.count("\n", i, end)
            i = end + 2
            continue
        if ch in "'\"":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            if not "".join(buf).strip():
                buf_line = line
            buf.append(text[i:j + 1])
            line += text.count("\n", i, j + 1)
            i = j + 1
            continue
        if ch == "\n":
            line += 1
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if depth == 0 and ch == "{":
            prelude = " ".join("".join(buf).split())
            buf.clear()
            block = Block(prelude, buf_line or line, stack[-1], pending_exempt, stability_exempt=pending_stability_exempt)
            stack[-1].children.append(block)
            stack.append(block)
            pending_exempt = False
            pending_stability_exempt = False
            pending_note = ""
            last_decl = None
        elif depth == 0 and ch == ";":
            flush_decl(line)
        elif depth == 0 and ch == "}":
            flush_decl(line)
            if len(stack) > 1:
                stack.pop()
            last_decl = None
        else:
            if not ch.isspace() and not "".join(buf).strip():
                buf_line = line
            buf.append(ch)
        i += 1
    return root


# ── Findings ─────────────────────────────────────────────────────────────────────────────────

_NAMED_COLORS = frozenset("""
aliceblue antiquewhite aqua aquamarine azure beige bisque black blanchedalmond blue blueviolet brown
burlywood cadetblue chartreuse chocolate coral cornflowerblue cornsilk crimson cyan darkblue darkcyan
darkgoldenrod darkgray darkgreen darkgrey darkkhaki darkmagenta darkolivegreen darkorange darkorchid
darkred darksalmon darkseagreen darkslateblue darkslategray darkslategrey darkturquoise darkviolet
deeppink deepskyblue dimgray dimgrey dodgerblue firebrick floralwhite forestgreen fuchsia gainsboro
ghostwhite gold goldenrod gray green greenyellow grey honeydew hotpink indianred indigo ivory khaki
lavender lavenderblush lawngreen lemonchiffon lightblue lightcoral lightcyan lightgoldenrodyellow
lightgray lightgreen lightgrey lightpink lightsalmon lightseagreen lightskyblue lightslategray
lightslategrey lightsteelblue lightyellow lime limegreen linen magenta maroon mediumaquamarine
mediumblue mediumorchid mediumpurple mediumseagreen mediumslateblue mediumspringgreen
mediumturquoise mediumvioletred midnightblue mintcream mistyrose moccasin navajowhite navy oldlace
olive olivedrab orange orangered orchid palegoldenrod palegreen paleturquoise palevioletred
papayawhip peachpuff peru pink plum powderblue purple rebeccapurple red rosybrown royalblue
saddlebrown salmon sandybrown seagreen seashell sienna silver skyblue slateblue slategray slategrey
snow springgreen steelblue tan teal thistle tomato turquoise violet wheat white whitesmoke yellow
yellowgreen
""".split())
_NO_COLOR_PROPS = frozenset({
    "font-family", "content", "grid-template-areas", "grid-area", "transition-property", "will-change",
    "animation-name", "container", "container-name", "view-transition-name", "anchor-name",
    "position-anchor", "counter-reset", "counter-increment", "list-style-type", "font-feature-settings",
})
_HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")
_COLOR_FN = re.compile(r"\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch)\(", re.IGNORECASE)
_WORD = re.compile(r"(?<![\w-])([a-zA-Z]+)(?![\w-])")
_INK_MIX = re.compile(r"color-mix\([^;]*?var\(\s*--(?:ui-base|portal-brand-fill|portal-raw-blue)\s*\)", re.IGNORECASE)
_LENGTH = re.compile(r"(?<![\w.#-])(-?\d*\.?\d+)(px|rem|em)\b")
_TIME = re.compile(r"(?<![\w.#-])(\d*\.?\d+)(ms|s)\b")
_VAR_NAME = re.compile(r"--[\w-]+")
# The page's top inset genuinely negated: a unary ``-`` (``calc(-1 * var(--portal-page-top))``,
# ``calc(-var(…))``), a zero subtrahend (``calc(0px - …)``), or a trailing ``* -1``. A positive value
# minus the inset (``calc(100% - …)``) leaves the row below the top and is not a pull.
_PAGE_TOP_TOKENS = r"--portal-(?:page|settings)-top\b"
_PAGE_TOP_PULL = re.compile(
    rf"(?:(?<=[(,])|^)\s*-\s*(?:1\s*\*\s*)?var\(\s*{_PAGE_TOP_TOKENS}"
    rf"|(?<![\w.%])0(?:\.0+)?(?:px|rem|em)?\s*-\s*var\(\s*{_PAGE_TOP_TOKENS}"
    rf"|var\(\s*{_PAGE_TOP_TOKENS}\s*\)\s*\*\s*-1"
)
_BLOCK_START_PROPS = frozenset({
    "margin", "margin-top", "margin-block", "margin-block-start", "top", "inset", "inset-block", "inset-block-start",
    "translate",
})
_PAGE_COLUMN_CALC = re.compile(r"100%\s*-\s*var\(--page-content-max-width\b")
_STRINGS = re.compile(r"'[^']*'|\"[^\"]*\"|url\([^)]*\)")


def _bare(value: str) -> str:
    return _VAR_NAME.sub("", _STRINGS.sub("", value))


def _nonzero_lengths(value: str, units: tuple[str, ...]) -> bool:
    return any(float(num) != 0 and unit in units for num, unit in _LENGTH.findall(_bare(value)))


def declaration_findings(decl: Decl) -> list[str]:
    prop = decl.prop.lower()
    bare = _bare(decl.value)
    kinds: list[str] = []
    if prop not in _NO_COLOR_PROPS and (
        _HEX.search(bare) or _COLOR_FN.search(bare) or any(w.lower() in _NAMED_COLORS for w in _WORD.findall(bare))
    ):
        kinds.append("raw-color")
    if _INK_MIX.search(decl.value):
        kinds.append("inline-mix")
    if re.fullmatch(r"border(-[a-z]+)*-radius", prop) and _nonzero_lengths(decl.value, ("px", "rem", "em")):
        kinds.append("radius")
    if prop in ("font-size", "font") and (
        _nonzero_lengths(decl.value, ("px", "rem"))
        or (prop == "font-size" and "calc(" in decl.value and "--chat-text-scale" not in decl.value)
    ):
        kinds.append("font-size")
    if prop == "font-weight" and re.fullmatch(r"\d+|bold|bolder|lighter|normal", decl.value.strip(), re.IGNORECASE):
        kinds.append("font-weight")
    if prop == "letter-spacing" and _nonzero_lengths(decl.value, ("px", "rem", "em")):
        kinds.append("letter-spacing")
    if prop == "line-height" and _nonzero_lengths(decl.value, ("px", "rem")):
        kinds.append("line-height")
    if prop.startswith(("transition", "animation")) and any(float(x) != 0 for x, _ in _TIME.findall(bare)):
        kinds.append("duration")
    if prop == "z-index" and (
        (re.fullmatch(r"\d+", decl.value.strip()) and int(decl.value) > 1)
        or "calc(" in decl.value
    ):
        kinds.append("z-index")
    if prop in _BLOCK_START_PROPS and _PAGE_TOP_PULL.search(decl.value):
        kinds.append("page-top")
    if _PAGE_COLUMN_CALC.search(decl.value):
        kinds.append("page-column-calc")
    if prop.startswith("--portal-") and "var(" not in decl.value and (
        _LENGTH.search(bare) or _TIME.search(bare) or "raw-color" in kinds or re.fullmatch(r"-?\d*\.?\d+%?", decl.value.strip())
    ):
        kinds.append("token-literal")
    return kinds


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    kind: str
    text: str

    def __str__(self) -> str:
        return f"{self.file}:{self.line}: {self.kind}: {self.text}"


def _rel(path: Path) -> str:
    return path.relative_to(SRC).as_posix()


def _scan_files(src: Path, suffixes: tuple[str, ...]) -> list[Path]:
    """List non-ignored files under ``src`` (git-aware when in a repo, else rglob)."""
    proc = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "."],
        cwd=src,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=60,
        check=False,
    )
    if proc.returncode == 0:
        out: list[Path] = []
        for raw in proc.stdout.split(b"\0"):
            if not raw:
                continue
            p = src / raw.decode("utf-8", errors="surrogateescape")
            if p.suffix in suffixes and "node_modules" not in p.parts and p.is_file():
                out.append(p)
        return sorted(out)
    return sorted(p for p in src.rglob("*") if p.suffix in suffixes and "node_modules" not in p.parts)


def css_files(src: Path) -> list[Path]:
    return _scan_files(src, (".css",))


def file_findings(rel: str, text: str) -> list[Finding]:
    if rel.startswith(TOKENS):
        return []
    whole = any(rx.match(rel) for rx in _REDESIGN_ONLY)
    if not whole and not _GATE.search(text):
        return []
    found: list[Finding] = []
    for block in parse_css(text).walk():
        if block.exempt or not block.decls or not (whole or block.gated()):
            continue
        for decl in block.decls:
            if decl.exempt:
                continue
            for kind in declaration_findings(decl):
                found.append(Finding(rel, decl.line, kind, f"{decl.prop}: {decl.value}"))
    return found


# ── CSS stability guardrails ─────────────────────────────────────────────────────────────────
# These judge every non-token stylesheet, classic and redesign alike: they are browser-work
# footguns and utility-name contracts, not redesign design values. Each is ratcheted in its own
# baseline so the existing debt burns down without blocking the guard's landing.
_UTILITY_SNIFF = re.compile(r"\[class[~*]=")
# `:has()` attached directly to the root: Blink re-evaluates the whole document when anything it
# can see changes. A `:has()` nested in `:not()`/`:is()`/`:where()` cannot be page-scoped either.
_ROOT_HAS = re.compile(
    r"^(?:html|:root)(?:\[[^\]]*\]|\.[\w-]+|:(?!has\()[\w-]+(?:\([^)]*\))?)*:has\(",
    re.IGNORECASE,
)
_HAS = re.compile(r":has\(", re.IGNORECASE)
_IMPORTANT = re.compile(r"!\s*important\b", re.IGNORECASE)


def _has_escapes_subject(prelude: str) -> bool:
    """A `:has()` nested inside another pseudo, or anchored on the root element."""
    for selector in _split_top_level(prelude, ","):
        trimmed = selector.strip()
        for match in _HAS.finditer(trimmed):
            before = trimmed[:match.start()]
            if before.count("(") > before.count(")") or _ROOT_HAS.match(before + ":has("):
                return True
    return False


def _stability_rule_findings(rel: str, block: Block) -> list[Finding]:
    found: list[Finding] = []
    if _has_escapes_subject(block.prelude):
        found.append(Finding(rel, block.line, "css-nested-has", block.prelude[:160]))
    if _UTILITY_SNIFF.search(block.prelude):
        found.append(Finding(rel, block.line, "css-utility-sniff", block.prelude[:160]))
    return found


def _stability_decl_findings(rel: str, decl: Decl, *, rule_token_exempt: bool = False) -> list[Finding]:
    found: list[Finding] = []
    bare = _bare(decl.value)
    if _IMPORTANT.search(bare):
        found.append(Finding(rel, decl.line, "css-important", f"{decl.prop}: {decl.value}"))
    raw_z = _IMPORTANT.sub("", bare).strip()
    if (
        decl.prop.lower() == "z-index"
        and not (decl.exempt or rule_token_exempt)
        and re.fullmatch(r"\d+", raw_z)
        and int(raw_z) > 1
    ):
        found.append(Finding(rel, decl.line, "css-raw-z-index", f"{decl.prop}: {decl.value}"))
    return found


def _stability_findings(rel: str, text: str) -> list[Finding]:
    found: list[Finding] = []
    for block in parse_css(text).walk():
        if block.stability_exempt:
            continue
        if block.is_rule:
            found += _stability_rule_findings(rel, block)
        for decl in block.decls:
            if not decl.stability_exempt:
                found += _stability_decl_findings(rel, decl, rule_token_exempt=block.exempt)
    return found

def stability_findings(src: Path) -> list[Finding]:
    """CSS-stability findings across every non-token stylesheet under ``src``."""
    found: list[Finding] = []
    for path in css_files(src):
        rel = path.relative_to(src).as_posix()
        if not rel.startswith(TOKENS):
            found += _stability_findings(rel, path.read_text(encoding="utf-8-sig", errors="replace"))
    return sorted(found, key=lambda f: (f.file, f.line, f.kind))


def unclassified_css(src: Path) -> tuple[list[Finding], list[str]]:
    """(ungated non-token stylesheets missing a classification, stale ``_SHARED_UNJUDGED_CSS``
    entries). A stylesheet is classified by ``_REDESIGN_ONLY``, a ``[data-shell='portal']`` gate,
    or the curated shared list; the token guard cannot safely judge anything else."""
    unclassified: list[Finding] = []
    shared: set[str] = set()
    for path in css_files(src):
        rel = path.relative_to(src).as_posix()
        if rel.startswith(TOKENS) or any(rx.match(rel) for rx in _REDESIGN_ONLY):
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        if _GATE.search(text):
            continue
        shared.add(rel)
        if rel not in _SHARED_UNJUDGED_CSS:
            unclassified.append(Finding(rel, 1, "unclassified-css", "ungated non-token stylesheet"))
    stale = sorted(name for name in _SHARED_UNJUDGED_CSS if name not in shared)
    return unclassified, stale



# ── Card composition (HADESK-446) ─────────────────────────────────────────────────────────────
# A card family renders as ONE borderless rounded surface whose rows sit on its text edge. The
# defects this guard names are the ones a token guard cannot see, because every value involved is
# legal on its own:
#
#   card-flat-box        a rule zeroes the radius of a card's child while that child keeps (or may
#                        keep, from its component) a fill or stroke, so a sharp-cornered box is drawn
#                        inside the rounded card. Legal only as a full-bleed band (the card clips it)
#                        or as a row that also declares itself borderless/surface-less.
#   card-inset-surface   a rule draws a filled/stroked and rounded box on a card's child — an inset
#                        surface inside the card instead of a full-bleed band or a token-concentric
#                        inner surface.
#   card-flat-corner     a rule gives a card's child a partial radius (``0 X X 0``): a flat edge inside
#                        a rounded card.
#   card-spacing-literal a rule on a card or its children states a raw px/rem in margin/padding/gap:
#                        the card's rhythm and its header-to-first-child spacing come from tokens.
#   card-pad-one-sided   ``padding-inline: A B`` with a zero on exactly one side — the row hugs one
#                        card edge and floats off the other.
#   card-pad-block-one-sided
#                        the block-axis twin: a nonzero `padding-block-start`/`-end` with no
#                        counterpart, or ``padding-block: 0 X``. The row hugs its top or bottom edge.
#   full-bleed-width     a rule combines a negative `margin-inline` outset with ``width: 100%``; the
#                        negative margin shifts the box left without widening it, so the right edge
#                        clips by twice the inset. Use ``width: calc(100% + 2 * <inset>)``.
#   field-utility-sniff  a Portal selector sniffs a Tailwind styling utility (``[class~='border-0']``)
#                        to decide a field's chrome; a renamed or ``!``-important utility silently
#                        drops the field out of the contract. Opt out with ``[data-field='bare']``.
#   field-contract-scattered
#                        a rule outside ``portal-controls.css`` redefines a field's control-radius
#                        chrome: the field contract must have one source.
#   field-adhoc-radius   a Portal rule gives a field a radius other than the control/chip step.
#   field-ghost          a Portal rule strips a field's stroke or fill outside ``[data-field='bare']``,
#                        which is how a "ghost" input appears beside a real one.
CARD_FAMILY = (
    "portal-card",
    "global-settings-card",
    "agent-settings-card",
    "global-settings-disclosure",
    "provider-keys-card",
    "credential-keys-card",
    "portal-provider-list",
    "agent-capability-rows",
)
_CARD_ALT = "|".join(dict.fromkeys(CARD_FAMILY))
_CARD_CHILD_RX = re.compile(rf"\.(?:{_CARD_ALT})\b[^{{}}]*>")
# A section head and the first card under it are one rhythm: the heading's own spacing is a token too.
_SECTION_HEAD_RX = re.compile(r"\.(?:portal-section-head|global-settings-section-head|global-settings-disclosure-title)\b")
# The one marker of a deliberate full-bleed band (page-section.css / global-overviews.css).
_FULL_BLEED_RX = re.compile(r"calc\(\s*-1\s*\*\s*var\(\s*--portal-settings-inset\s*\)\s*\)")
_PARTIAL_FLAT_RX = re.compile(r"^0(?:px|rem|em)?\s+\S|\s0(?:px|rem|em)?(?:\s|$)")
# A genuine negative inline outset: ``calc(-1 * <inset>)`` or ``calc(-1*<inset>)``.
_NEGATIVE_INLINE_OUTSET_RX = re.compile(r"calc\(\s*-\s*1\s*\*")
# A field the contract owns. Only its own identity selectors count: an ``input`` nested under a
# wrapper that draws the chrome (``.conn-search input``) is the wrapper's field, not a second one.
_FIELD_SLOT_RX = re.compile(r"\[data-slot=['\"](?:input|input-group|textarea)['\"]\]")
_UTILITY_SNIFF_RX = re.compile(r"\[class[~*]=['\"](?:border|rounded|bg-)")
_CONTROL_RADII = ("--portal-radius-control", "--portal-radius-chip")
_SPACING_PROPS = ("margin", "padding", "gap")
_FIELD_CONTRACT_FILE = "app/redesign/portal-controls.css"
# The files that AUTHOR the card and control geometry. Their spacing values are the contract's
# own; every other Portal file must read a token instead of restating one.
_CARD_CONTRACT_FILES = ("app/redesign/page-section.css", _FIELD_CONTRACT_FILE)


def _decl(block: Block, prop: str) -> Decl | None:
    for decl in block.decls:
        if decl.prop.lower() == prop and not decl.exempt:
            return decl
    return None


def _decl_prefix(block: Block, prefix: str) -> Decl | None:
    for decl in block.decls:
        if decl.prop.lower().startswith(prefix) and not decl.exempt:
            return decl
    return None


def _is_stroke_prop(prop: str) -> bool:
    """A property that draws a box's stroke. Never a radius (``border-radius`` is shape, not stroke)."""
    if "radius" in prop or not prop.startswith("border"):
        return False
    rest = prop[len("border"):].lstrip("-")
    return rest == "" or rest.split("-")[0] in {"width", "style", "color", "top", "right", "bottom", "left", "inline", "block"}


def _is_zero(value: str) -> bool:
    return bool(re.fullmatch(r"0(?:px|rem|em|%)?", value.strip(), re.IGNORECASE))


def _is_flat(value: str) -> bool:
    """A partial radius: at least one corner is square and at least one is not."""
    corners = [part for part in value.split("/")[0].split() if part]
    if len(corners) < 2:
        return False
    flat = [_is_zero(corner) for corner in corners]
    return any(flat) and not all(flat)


def _surface_removed(block: Block) -> bool:
    """The rule genuinely stops drawing a surface: it removes the stroke AND the fill. Removing only
    one of the two still leaves a box, so a flat corner on it is still a flat box in a round card."""
    strokes = [d for d in block.decls if not d.exempt and _is_stroke_prop(d.prop.lower())]
    fills = [d for d in block.decls if not d.exempt and d.prop.lower() in ("background", "background-color")]
    stroke_gone = any(_is_zero(d.value.split()[0]) for d in strokes)
    fill_gone = any(d.value.strip().lower() in ("none", "transparent", "0 0") for d in fills)
    return stroke_gone and fill_gone


def _card_rule_findings(rel: str, prelude: str, block: Block, radii: list[Decl]) -> list[Finding]:
    """Card-child findings: a flat box, a flat corner or a second surface inside one card."""
    if not (_CARD_CHILD_RX.search(prelude) or _SECTION_HEAD_RX.search(prelude)):
        return []
    child = bool(_CARD_CHILD_RX.search(prelude))
    full_bleed = child and any(_FULL_BLEED_RX.search(d.value) for d in block.decls)
    found: list[Finding] = []
    if child and not full_bleed:
        for decl in radii:
            if _is_zero(decl.value):
                if not _surface_removed(block):
                    found.append(Finding(rel, decl.line, "card-flat-box", f"{prelude[:110]} -> border-radius: {decl.value}"))
            elif _is_flat(decl.value):
                found.append(Finding(rel, decl.line, "card-flat-corner", f"{prelude[:110]} -> border-radius: {decl.value}"))
        rounded = next((d for d in radii if d.value.strip().startswith("var(") and not _is_zero(d.value)), None)
        if rounded is not None and _draws_surface(block):
            found.append(Finding(rel, rounded.line, "card-inset-surface", f"{prelude[:110]} -> border-radius: {rounded.value}"))
    if rel in _CARD_CONTRACT_FILES:
        return found
    for decl in block.decls:
        if decl.exempt:
            continue
        prop = decl.prop.lower()
        if any(prop.startswith(prefix) for prefix in _SPACING_PROPS) and _LENGTH.search(_bare(decl.value)):
            found.append(Finding(rel, decl.line, "card-spacing-literal", f"{prelude[:100]} -> {prop}: {decl.value}"))
        if prop == "padding-inline" and _pad_is_one_sided(decl.value):
            found.append(Finding(rel, decl.line, "card-pad-one-sided", f"{prelude[:100]} -> padding-inline: {decl.value}"))
    one_sided_block = _block_padding_is_one_sided(block)
    if one_sided_block is not None:
        found.append(Finding(
            rel, one_sided_block.line, "card-pad-block-one-sided",
            f"{prelude[:100]} -> {one_sided_block.prop}: {one_sided_block.value}",
        ))
    return found


def _draws_surface(block: Block) -> bool:
    background = _decl_prefix(block, "background")
    strokes = [d for d in block.decls if not d.exempt and _is_stroke_prop(d.prop.lower())]
    return bool(
        background is not None and background.value.strip().lower() not in ("none", "transparent", "0 0")
    ) or any(not _is_zero(stroke.value.split()[0]) for stroke in strokes)


def _pad_is_one_sided(value: str) -> bool:
    left, _, right = value.strip().partition(" ")
    if not right or not _PARTIAL_FLAT_RX.search(value):
        return False
    return _is_zero(left) != _is_zero(right)


def _block_padding_is_one_sided(block: Block) -> Decl | None:
    """A card row whose block padding lands on only one edge: a nonzero ``padding-block-end``/
    ``-start`` with the opposite longhand absent, or ``padding-block: 0 X``. A one-value shorthand
    (symmetric) or an explicit pair is fine; the row is only off the edge when one side is empty."""
    props = {d.prop.lower(): d for d in block.decls if not d.exempt}
    if "padding" in props:
        return None
    shorthand = props.get("padding-block")
    if shorthand is not None:
        parts = shorthand.value.split()
        if len(parts) == 2 and _is_zero(parts[0]) != _is_zero(parts[1]):
            return shorthand
        return None
    start, end = props.get("padding-block-start"), props.get("padding-block-end")
    if end is not None and start is None and not _is_zero(end.value):
        return end
    if start is not None and end is None and not _is_zero(start.value):
        return start
    return None


def _full_bleed_width(block: Block) -> Decl | None:
    """The width that clips a negative inline outset: ``margin-inline: calc(-1 * …)`` shifts the box
    left without widening it, so a literal ``width: 100%`` leaves the right edge short by 2 × inset."""
    outset = next(
        (d for d in block.decls if not d.exempt and d.prop.lower() == "margin-inline"
         and _NEGATIVE_INLINE_OUTSET_RX.search(d.value)),
        None,
    )
    if outset is None:
        return None
    return next(
        (d for d in block.decls if not d.exempt and d.prop.lower() in ("width", "inline-size")
         and d.value.strip() == "100%"),
        None,
    )


_BARE_OPT_OUT_RX = re.compile(r"\[data-field=['\"]bare['\"]\]")


def _opts_out_of_chrome(prelude: str) -> bool:
    """The rule IS the explicit bare opt-out. A selector that merely excludes bare
    (``[data-slot='input']:not([data-field='bare'])``) is still a rule stripping the contract's field,
    so it must be judged like any other."""
    for match in _BARE_OPT_OUT_RX.finditer(prelude):
        head = prelude[:match.start()]
        if head.rstrip().endswith(":not("):
            continue
        return True
    return False


def _field_rule_findings(rel: str, prelude: str, block: Block) -> list[Finding]:
    """A field must read the one control contract and opt out of chrome only explicitly."""
    found: list[Finding] = []
    if _UTILITY_SNIFF_RX.search(prelude):
        found.append(Finding(rel, block.line, "field-utility-sniff", prelude[:120]))
    if not _FIELD_SLOT_RX.search(prelude):
        return found
    bare = _opts_out_of_chrome(prelude)
    for decl in block.decls:
        if decl.exempt:
            continue
        prop = decl.prop.lower()
        if re.fullmatch(r"border(-[a-z]+)*-radius", prop) and "var(" in decl.value:
            if "--portal-radius-control" in decl.value and rel != _FIELD_CONTRACT_FILE:
                found.append(Finding(rel, decl.line, "field-contract-scattered", f"{prelude[:100]} -> {decl.value}"))
            if not any(token in decl.value for token in _CONTROL_RADII):
                found.append(Finding(rel, decl.line, "field-adhoc-radius", f"{prelude[:100]} -> {decl.value}"))
        if bare:
            continue
        strips_stroke = _is_stroke_prop(prop) and _is_zero(decl.value.split()[0])
        strips_fill = prop in ("background", "background-color") and decl.value.strip().lower() in ("transparent", "none")
        if strips_stroke or strips_fill:
            found.append(Finding(rel, decl.line, "field-ghost", f"{prelude[:100]} -> {prop}: {decl.value}"))
    return found


def structure_findings(rel: str, text: str) -> list[Finding]:
    """Card-composition and field-contract findings (never ratcheted: these always fail)."""
    if rel.startswith(TOKENS):
        return []
    whole = any(rx.match(rel) for rx in _REDESIGN_ONLY)
    if not whole and not _GATE.search(text):
        return []
    found: list[Finding] = []
    for block in parse_css(text).walk():
        if block.exempt or not block.decls or not block.is_rule or not (whole or block.gated()):
            continue
        prelude = block.prelude
        radii = [d for d in block.decls if re.fullmatch(r"border(-[a-z]+)*-radius", d.prop.lower()) and not d.exempt]
        found += _card_rule_findings(rel, prelude, block, radii)
        found += _field_rule_findings(rel, prelude, block)
        clipped = _full_bleed_width(block)
        if clipped is not None:
            found.append(Finding(
                rel, clipped.line, "full-bleed-width",
                f"{prelude[:110]} -> margin-inline: calc(-1 * …) with {clipped.prop}: {clipped.value}",
            ))
    return found

# ── Root / shell / thread ancestor :has() guard ──────────────────────────────────────────────
# A descendant `:has(...)` on a root or full-app container forces Blink to mark the entire shell
# subtree as affected by `:has()` and invalidate style on every chat DOM mutation (e.g. #165125
# jumped multitab frame p95 from ~13ms to ~40ms via `[data-contrib-shell]:not(:has(...))`).
# Direct single-sibling checks (`:has(+ .x)`, `:has(~ .x)`) do not scan subtrees and stay allowed.
_SHELL_TYPE_TARGETS = frozenset({"html", "body"})
_SHELL_ATTR_TARGETS = frozenset({"data-contrib-shell", "data-tree-split", "data-chat-surface"})
_SHELL_SLOT_VALUES = frozenset({"layout-cover", "workspace-frame", "aui_thread-viewport", "aui_thread-root"})
_ATTR_SELECTOR_RX = re.compile(
    r"^\s*([\w-]+)(?:\s*(?:[~|^$*]?=)\s*(?:'([^']*)'|\"([^\"]*)\"|([^\s\]]+))(?:\s+[is])?)?\s*$",
    re.IGNORECASE,
)
_LEADING_TYPE_RX = re.compile(r"^(?:[\w*-]*\|)?([a-zA-Z_][\w-]*)")


def _split_top_level(text: str, sep: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    paren = 0
    bracket = 0
    quote = ""
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif ch == sep and paren == 0 and bracket == 0:
            parts.append("".join(buf).strip())
            buf.clear()
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_compounds(selector: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    paren = 0
    bracket = 0
    quote = ""
    for ch in selector:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "'\"":
            quote = ch
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        elif paren == 0 and bracket == 0 and ch in " \t\r\n>+~":
            if buf:
                parts.append("".join(buf))
                buf.clear()
            continue
        buf.append(ch)
    if buf:
        parts.append("".join(buf))
    return parts


def _read_balanced(text: str, start: int, opener: str, closer: str) -> tuple[str, int]:
    """Read from just after ``opener`` until the matching ``closer`` (respecting quotes)."""
    depth = 1
    i = start
    quote = ""
    while i < len(text) and depth > 0:
        ch = text[i]
        if quote:
            if ch == quote:
                quote = ""
        elif ch in "'\"":
            quote = ch
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
        i += 1
    body = text[start : i - 1] if depth == 0 else text[start:]
    return body.strip(), i


def _iter_has_args(compound: str) -> Iterator[str]:
    needle = ":has("
    lower = compound.lower()
    pos = 0
    while True:
        idx = lower.find(needle, pos)
        if idx < 0:
            return
        body, end = _read_balanced(compound, idx + len(needle), "(", ")")
        yield body
        pos = end


def _attr_targets_shell(body: str) -> bool:
    match = _ATTR_SELECTOR_RX.match(body)
    if not match:
        return False
    name = match.group(1).lower()
    if name in _SHELL_ATTR_TARGETS:
        return True
    if name != "data-slot":
        return False
    raw_val = match.group(2) if match.group(2) is not None else (
        match.group(3) if match.group(3) is not None else (match.group(4) or "")
    )
    return raw_val.lower() in _SHELL_SLOT_VALUES


def _compound_targets_shell(compound: str) -> bool:
    """True when the compound selector's own positive subject targets a root/shell/thread ancestor."""
    lead = _LEADING_TYPE_RX.match(compound)
    if lead and lead.group(1).lower() in _SHELL_TYPE_TARGETS:
        return True
    i = lead.end() if lead else 0
    n = len(compound)
    while i < n:
        ch = compound[i]
        if ch == "[":
            body, i = _read_balanced(compound, i + 1, "[", "]")
            if _attr_targets_shell(body):
                return True
        elif ch == ":":
            i += 1
            if i < n and compound[i] == ":":
                i += 1
            name_start = i
            while i < n and (compound[i].isalnum() or compound[i] in "-_"):
                i += 1
            pseudo = compound[name_start:i].lower()
            if i < n and compound[i] == "(":
                body, i = _read_balanced(compound, i + 1, "(", ")")
                if pseudo in ("is", "where"):
                    for branch in _split_top_level(body, ","):
                        compounds = _split_compounds(branch)
                        if compounds and _compound_targets_shell(compounds[-1]):
                            return True
            elif pseudo == "root":
                return True
        else:
            i += 1
    return False


def _has_scans_descendants(arg: str) -> bool:
    for rel in _split_top_level(arg, ","):
        if not rel:
            continue
        if rel[0] not in ("+", "~"):
            return True
        # `+ X Y` or `+ X > Y` still scans the sibling's subtree; only a single sibling compound is flat.
        if len(_split_compounds(rel[1:].lstrip())) > 1:
            return True
    return False


def _effective_selectors(block: Block) -> list[str]:
    own = _split_top_level(block.prelude, ",")
    parent = block.parent
    while parent is not None and not parent.is_rule:
        parent = parent.parent
    if parent is None:
        return own
    ancestors = _effective_selectors(parent)
    out: list[str] = []
    for sel in own:
        if "&" in sel:
            out.extend(sel.replace("&", anc) for anc in ancestors)
        else:
            out.extend(f"{anc} {sel}" for anc in ancestors)
    return out


def shell_has_findings(rel: str, text: str) -> list[Finding]:
    """Descendant `:has()` on root/shell/thread ancestors across every desktop CSS file."""
    if ":has(" not in text.lower():
        return []
    found: list[Finding] = []
    seen_lines: set[int] = set()
    for block in parse_css(text).walk():
        # Token-exempt comments waive design-value literals, never full-shell `:has()` scans.
        if not block.is_rule or ":has(" not in block.prelude.lower():
            continue
        if block.line in seen_lines:
            continue
        for selector in _effective_selectors(block):
            for compound in _split_compounds(selector):
                if ":has(" not in compound.lower():
                    continue
                if not _compound_targets_shell(compound):
                    continue
                if any(_has_scans_descendants(arg) for arg in _iter_has_args(compound)):
                    found.append(Finding(rel, block.line, "shell-ancestor-has", block.prelude[:120]))
                    seen_lines.add(block.line)
                    break
            if block.line in seen_lines:
                break
    return found

def shell_ancestor_has_findings(src: Path) -> list[Finding]:
    found: list[Finding] = []
    for path in css_files(src):
        rel = _rel(path)
        found += shell_has_findings(rel, path.read_text(encoding="utf-8-sig", errors="replace"))
    return sorted(found, key=lambda f: (f.file, f.line))


# ── Composer-editor ancestor :has() relation guard ───────────────────────────────────────────
# `A:has(B) C` anchored on an element that contains the composer's editor makes Blink re-check A on
# every DOM mutation below it as you type, then restyle A's subtree. The chat surface is the
# chat-stage size container, so that restyle runs as a whole-document container-query layout: on a
# 350-message thread it measured 31-36 ms of style + layout per keystroke against 1.3 ms with every
# `:has()` disabled; `[data-chat-landing]:where(:not(:has([data-chat-empty-host]:not(:empty))))` was
# +20 ms per key on its own. Tailwind's `group-has-*` / `peer-has-*` compile to the same shape with
# a universal descendant (#154748). Cheap, and allowed: a `:has()` that is the selector's subject
# (only A restyles), a flat argument (`> X`, `+ X`, `~ X`: one compound, no subtree walk), and an
# argument whose subject waits on a pointer/focus state (`:hover`, `:focus-within`), which typing
# never flips (each measured within 0.5 ms per key).
_EDITOR_ANCESTOR_ATTRS = frozenset({
    "data-chat-surface", "data-chat-landing", "data-redesigned-composer", "data-portal-composer",
    "data-pane-shell", "data-tree-group",
})
_EDITOR_ANCESTOR_SLOTS = frozenset({"thread", "composer-dock", "composer-root", "composer-surface"})
_INTERACTION_STATE_RX = re.compile(r":(?:hover|active|focus|focus-within|focus-visible)(?![\w-])", re.IGNORECASE)
_TAILWIND_HAS_VARIANT_RX = re.compile(r"(?<![\w-])(?:group|peer)-has-[^\s'\"`]+")
EDITOR_HAS_FIX = (
    "anchor the relation on a small element that is not an ancestor of the composer editor (a sibling, "
    "a row, a toggle), or mirror the state onto a data-* attribute from the component that knows it"
)


def _attr_targets_editor_ancestor(body: str) -> bool:
    match = _ATTR_SELECTOR_RX.match(body)
    if not match:
        return False
    name = match.group(1).lower()
    if name in _EDITOR_ANCESTOR_ATTRS:
        return True
    value = next((v for v in match.group(2, 3, 4) if v is not None), "")
    return name == "data-slot" and value.lower() in _EDITOR_ANCESTOR_SLOTS


def _compound_targets_editor_ancestor(compound: str) -> bool:
    """True when the compound's own positive subject is an element that contains the editor."""
    i, n = 0, len(compound)
    while i < n:
        ch = compound[i]
        if ch == "[":
            body, i = _read_balanced(compound, i + 1, "[", "]")
            if _attr_targets_editor_ancestor(body):
                return True
        elif ch == ":":
            match = re.match(r"::?([\w-]+)", compound[i:])
            i += match.end() if match else 1
            if i < n and compound[i] == "(":
                body, i = _read_balanced(compound, i + 1, "(", ")")
                if match and match.group(1).lower() in ("is", "where") and any(
                    (parts := _split_compounds(branch)) and _compound_targets_editor_ancestor(parts[-1])
                    for branch in _split_top_level(body, ",")
                ):
                    return True
        else:
            i += 1
    return False


def _has_arg_flips_while_typing(arg: str) -> bool:
    for relative in _split_top_level(arg, ","):
        compounds = _split_compounds(relative)
        if not compounds:
            continue
        flat = relative[0] in "+~>" and len(compounds) == 1
        if not flat and not _INTERACTION_STATE_RX.search(compounds[-1]):
            return True
    return False


def editor_has_findings(rel: str, text: str) -> list[Finding]:
    """`:has()` relations anchored on an ancestor of the composer editor, in one stylesheet."""
    if ":has(" not in text.lower():
        return []
    found: list[Finding] = []
    for block in parse_css(text).walk():
        if not block.is_rule or ":has(" not in block.prelude.lower():
            continue
        for selector in _effective_selectors(block):
            compounds = _split_compounds(selector)
            if any(
                ":has(" in compound.lower()
                and _compound_targets_editor_ancestor(compound)
                and any(_has_arg_flips_while_typing(arg) for arg in _iter_has_args(compound))
                for compound in compounds[:-1]
            ):
                found.append(Finding(rel, block.line, "editor-ancestor-has", " ".join(selector.split())[:160]))
                break
    return found


def tailwind_has_variant_findings(rel: str, text: str) -> list[Finding]:
    """`group-has-*` / `peer-has-*` utilities in one script file (comments ignored)."""
    if "-has-" not in text:
        return []
    code = strip_comments(text, script=True)
    return [
        Finding(rel, code.count("\n", 0, m.start()) + 1, "editor-ancestor-has", f"Tailwind {m.group(0)}")
        for m in _TAILWIND_HAS_VARIANT_RX.finditer(code)
    ]


def editor_ancestor_has_findings(src: Path) -> list[Finding]:
    found: list[Finding] = []
    for path in css_files(src):
        found += editor_has_findings(path.relative_to(src).as_posix(), path.read_text(encoding="utf-8-sig", errors="replace"))
    for path in _script_files(src):
        if not path.name.endswith((".test.ts", ".test.tsx")):
            rel = path.relative_to(src).as_posix()
            found += tailwind_has_variant_findings(rel, path.read_text(encoding="utf-8-sig", errors="replace"))
    return sorted(found, key=lambda f: (f.file, f.line))


# ── Definitions and references (undefined / unused tokens) ───────────────────────────────────

_CSS_DEF = re.compile(r"(?<![\w-])(--portal-[\w-]+)\s*:")
_REF = re.compile(r"var\(\s*(--portal-[\w-]+)|\((?:[a-z-]+:)?(--portal-[\w-]+)\)")
# What publishes a token at runtime from TS/TSX: a style-object key (``'--portal-x': …``), CSS text in a
# template (``--portal-x: …;``), a Tailwind arbitrary property (``[--portal-x:…]``) or setProperty.
_TS_DEF = re.compile(
    r"(?<![\w-])(--portal-[\w-]+)['\"`]?\s*:|setProperty\(\s*['\"`](--portal-[\w-]+)['\"`]"
)


def _script_files(src: Path) -> list[Path]:
    return _scan_files(src, (".ts", ".tsx", ".mts"))


def strip_comments(text: str, script: bool) -> str:
    """``text`` with every comment blanked to spaces (newlines kept, so line numbers hold): CSS block
    comments, plus line comments in a script. Strings and template literals (with their ``${…}``)
    are skipped whole, so a ``//`` in a URL is not a comment."""
    out = list(text)
    n = len(text)

    def blank(start: int, end: int) -> None:
        for k in range(start, end):
            if out[k] != "\n":
                out[k] = " "

    def string_end(i: int) -> int:
        quote = text[i]
        i += 1
        while i < n and text[i] not in (quote, "\n"):
            i += 2 if text[i] == "\\" else 1
        return i + 1

    def template_end(i: int) -> int:
        i += 1
        while i < n and text[i] != "`":
            if text[i] == "\\":
                i += 2
            elif text.startswith("${", i):
                i = code_end(i + 2, closing=True)
            else:
                i += 1
        return i + 1

    def code_end(i: int, closing: bool) -> int:
        depth = 0
        while i < n:
            ch = text[i]
            if text.startswith("/*", i):
                end = text.find("*/", i + 2)
                end = n if end < 0 else end + 2
                blank(i, end)
                i = end
            elif script and text.startswith("//", i):
                end = text.find("\n", i)
                end = n if end < 0 else end
                blank(i, end)
                i = end
            elif ch in "'\"":
                i = string_end(i)
            elif script and ch == "`":
                i = template_end(i)
            else:
                if closing and ch == "{":
                    depth += 1
                elif closing and ch == "}":
                    if depth == 0:
                        return i + 1
                    depth -= 1
                i += 1
        return n

    code_end(0, closing=False)
    return "".join(out)


def references(src: Path) -> tuple[set[str], dict[str, list[tuple[str, int]]]]:
    """(names defined anywhere, name → reference sites), comments excluded. A TS/TSX definition is a
    style-object key, CSS text, a Tailwind arbitrary property or a setProperty call, never a mere
    mention."""
    defined: set[str] = set()
    refs: dict[str, list[tuple[str, int]]] = {}
    for path in [*css_files(src), *_script_files(src)]:
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
        if "--portal-" not in raw:
            continue
        script = path.suffix != ".css"
        text = strip_comments(raw, script)
        rel = path.relative_to(src).as_posix()
        for m in _REF.finditer(text):
            refs.setdefault(m.group(1) or m.group(2), []).append((rel, text.count("\n", 0, m.start()) + 1))
        if script:
            defined.update(m.group(1) or m.group(2) for m in _TS_DEF.finditer(text))
        else:
            defined.update(_CSS_DEF.findall(text))
    return defined, refs


# ── Generated docs ───────────────────────────────────────────────────────────────────────────

# A token file's root-level blocks: the base (both themes), the dark override and the light one.
_MODE_SELECTORS = {
    ":root[data-shell='portal']": "base",
    ":root.dark[data-shell='portal']": "dark",
    ":root[data-shell='portal']:not(.dark)": "light",
}
# The root element under extra conditions (a host, a pointer) inside an at-rule.
_ROOT_VARIANT = re.compile(r"^(?:html|:root)(?:\[[^\]]+\]|\.[\w-]+|:not\([^)]*\))+$")
_FILE_TITLES = {
    "raw": "Primitives (`raw.css`): the only colour literals",
    "color": "Colour roles (`color.css`)",
    "type": "Type (`type.css`)",
    "space": "Space and layout (`space.css`)",
    "shape": "Shape: radii, strokes, shadows (`shape.css`)",
    "motion": "Motion (`motion.css`)",
    "layers": "Layers (`layers.css`)",
    "bridge": "Bridge (`bridge.css`): portal roles under the names shared components read",
    "sidebar": "Chat sidebar (`sidebar.css`): the Variation 1 variant's own roles",
}


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


@dataclass
class TokenRow:
    values: dict[str, str] = field(default_factory=dict)  # mode → value
    note: str = ""
    overrides: list[str] = field(default_factory=list)  # "`(condition)`: `value`", in source order

    def cells(self) -> tuple[str, str, str]:
        dark = self.values.get("dark", self.values.get("base", ""))
        light = self.values.get("light", self.values.get("base", ""))
        light_cell = "″" if not light or light == dark else f"`{_cell(light)}`"
        note = " ".join(filter(None, [self.note, "; ".join(self.overrides) + "." if self.overrides else ""]))
        return f"`{_cell(dark)}`", light_cell, _cell(note)


def _token_rows(css: str) -> dict[str, TokenRow]:
    """A token file's custom properties: the theme values from its root-level mode blocks, then each
    override an at-rule makes (a width class, a coarse pointer) noted with its condition. Only
    root-level blocks set the base: a nested block's value applies under its condition alone."""
    rows: dict[str, TokenRow] = {}
    for block in parse_css(css).children:
        mode = _MODE_SELECTORS.get(block.prelude)
        if mode is not None:
            for decl in block.decls:
                if decl.prop.startswith("--"):
                    row = rows.setdefault(decl.prop, TokenRow())
                    row.values[mode] = decl.value
                    row.note = row.note or decl.note
        elif block.prelude.startswith("@"):
            condition = block.prelude.split(None, 1)[-1]
            for rule in block.children:
                rule_mode = _MODE_SELECTORS.get(rule.prelude)
                if rule_mode == "base":
                    scope = ""
                elif rule_mode is not None:
                    scope = f" ({rule_mode})"
                elif _ROOT_VARIANT.match(rule.prelude):
                    scope = f" on `{rule.prelude}`"
                else:
                    continue
                for decl in rule.decls:
                    if decl.prop.startswith("--"):
                        rows.setdefault(decl.prop, TokenRow()).overrides.append(
                            f"`{condition}`{scope}: `{decl.value}`"
                        )
    return rows


def render_docs(tokens_dir: Path) -> str:
    out = [DOCS_BEGIN, ""]
    for stem in TOKEN_FILES:
        path = tokens_dir / f"{stem}.css"
        if not path.exists():
            continue
        rows = _token_rows(path.read_text(encoding="utf-8-sig"))
        if not rows:
            continue
        out += [f"#### {_FILE_TITLES[stem]}", "", "| Token | Dark | Light | Note |", "|---|---|---|---|"]
        for name, row in rows.items():
            dark, light, note = row.cells()
            out.append(f"| `{name}` | {dark} | {light} | {note} |")
        out.append("")
    out.append(DOCS_END)
    return "\n".join(out)


def docs_block(markdown: str) -> str | None:
    start = markdown.find(DOCS_BEGIN)
    end = markdown.find(DOCS_END)
    if start < 0 or end < 0:
        return None
    return markdown[start:end + len(DOCS_END)]


# ── Main ─────────────────────────────────────────────────────────────────────────────────────

def collect(src: Path) -> list[Finding]:
    found: list[Finding] = []
    for path in css_files(src):
        found += file_findings(_rel(path), path.read_text(encoding="utf-8-sig", errors="replace"))
    return found


def page_column_findings(refs: dict[str, list[tuple[str, int]]]) -> list[Finding]:
    """Reads of the page column outside tokens/ and the page stage contract."""
    return sorted(
        Finding(rel, line, "page-column", PAGE_COLUMN)
        for rel, line in refs.get(PAGE_COLUMN, [])
        if not rel.startswith(TOKENS) and rel != PAGE_STAGE_CONTRACT
    )


def settings_column_findings(refs: dict[str, list[tuple[str, int]]]) -> list[Finding]:
    """Reads of Global Settings' column/inset tokens outside their layout and surface contracts."""
    out = [
        Finding(rel, line, "settings-column", SETTINGS_COLUMN)
        for rel, line in refs.get(SETTINGS_COLUMN, [])
        if not rel.startswith(TOKENS) and rel != SETTINGS_LAYOUT_CONTRACT
    ]
    out += [
        Finding(rel, line, "settings-column", SETTINGS_INSET)
        for rel, line in refs.get(SETTINGS_INSET, [])
        if not rel.startswith(TOKENS) and rel not in SETTINGS_SURFACE_CONTRACTS
    ]
    return sorted(out, key=lambda f: (f.file, f.line, f.text))


def card_composition_findings(src: Path) -> list[Finding]:
    """Card-composition and field-contract findings across every Portal CSS file."""
    found: list[Finding] = []
    for path in css_files(src):
        rel = _rel(path)
        found += structure_findings(rel, path.read_text(encoding="utf-8-sig", errors="replace"))
    return sorted(found, key=lambda f: (f.file, f.line, f.kind))


def _format_rule_findings(findings: list[Finding], note: str) -> list[str]:
    return [f"{f}  ({note})" for f in findings]


def _collect_check_output(
    found: list[Finding],
    counts: dict[str, int],
    baseline: dict[str, int],
    refs: dict[str, list[tuple[str, int]]],
    undefined: list[Finding],
    stale: bool,
    unused: list[str],
    composition: list[Finding],
    shell_has: list[Finding] | None = None,
    editor_has: list[Finding] | None = None,
    stability: list[Finding] | None = None,
    stability_counts: dict[str, int] | None = None,
    stability_baseline: dict[str, int] | None = None,
    unclassified: list[Finding] | None = None,
    stale_shared: list[str] | None = None,
    *,
    list_all: bool,
    write_baseline: bool,
    write_stability_baseline: bool = False,
) -> tuple[int, list[str]]:
    over, under = ratchet(counts, baseline)
    shell_has = shell_has or []
    editor_has = editor_has or []
    stability = stability or []
    stability_counts = stability_counts or {}
    unclassified = unclassified or []
    stale_shared = stale_shared or []
    stability_over, stability_under = ratchet(stability_counts, stability_baseline or {})
    own_column = page_column_findings(refs)
    own_settings_column = settings_column_findings(refs)
    pulled = [f for f in found if f.kind == "page-top"]
    hand_rolled_col = [f for f in found if f.kind == "page-column-calc"]
    lines: list[str] = [str(f) for f in found] if list_all else []
    for rel in over:
        lines.append(f"{rel}: {counts[rel]} design-token findings, baseline {baseline.get(rel, 0)} (it may only go down):")
        lines.extend(f"  {f}" for f in found if f.file == rel)
    lines.extend(_format_rule_findings(unclassified, (
        "add it to _REDESIGN_ONLY when only the redesign renders it, gate its rules on "
        "[data-shell='portal'], or list it in _SHARED_UNJUDGED_CSS"
    )))
    if list_all:
        lines.extend(_format_rule_findings(stability, "CSS stability"))
    for rel in stability_over:
        lines.append(
            f"{rel}: {stability_counts[rel]} CSS-stability findings, baseline "
            f"{(stability_baseline or {}).get(rel, 0)} (it may only go down):"
        )
        lines.extend(f"  {f}" for f in stability if f.file == rel)
    lines.extend(_format_rule_findings(undefined, "defined nowhere: a typo or a deleted token"))
    lines.extend(_format_rule_findings(own_column, f"mark the page's stage `page-stage`; only {PAGE_STAGE_CONTRACT} lays the column"))
    lines.extend(_format_rule_findings(
        own_settings_column,
        f"use SettingsCard/SettingsDisclosure/[data-settings-surface]; only {SETTINGS_SURFACE_CONTRACTS} lay the Settings column",
    ))
    lines.extend(_format_rule_findings(pulled, "a page's first row starts at its top inset; put the row in the flow under it"))
    lines.extend(_format_rule_findings(
        hand_rolled_col,
        "centre page content with max-width: var(--page-content-max-width); margin-inline: auto; padding-inline: var(--page-content-inset) or .page-stage",
    ))
    lines.extend(_format_rule_findings(
        composition,
        "card composition: a card is one borderless rounded surface whose rows sit on its text edge "
        "(full-bleed bands use `margin-inline: calc(-1 * var(--portal-settings-inset)); padding-inline: "
        "var(--portal-settings-inset); border-radius: 0` and `width: calc(100% + 2 * var(--portal-settings-inset))`, "
        "never `width: 100%`; rows keep their padding symmetric on both axes), fields read the one control "
        f"contract in {_FIELD_CONTRACT_FILE} and opt out of chrome only with [data-field='bare']",
    ))
    lines.extend(_format_rule_findings(
        shell_has,
        "descendant :has() on a root/shell/thread ancestor forces Blink to invalidate style across "
        "the full subtree on every chat DOM mutation; stamp a static data-* attribute on the ancestor instead",
    ))
    lines.extend(_format_rule_findings(
        editor_has,
        "a :has() relation on an ancestor of the composer editor restyles the thread on every keystroke; "
        + EDITOR_HAS_FIX,
    ))
    if stale:
        lines.append("apps/desktop/DESIGN.md token tables are stale: run python scripts/check_desktop_design_tokens.py --write-docs")
    if under and not write_baseline:
        lines.append("advisory: below baseline, lock it in with --write-baseline: "
                     + ", ".join(f"{r} {counts.get(r, 0)}<{baseline[r]}" for r in under))
    if stability_under and not write_stability_baseline:
        lines.append("advisory: CSS stability below baseline, lock it in with --write-stability-baseline: "
                     + ", ".join(f"{r} {stability_counts.get(r, 0)}<{(stability_baseline or {})[r]}" for r in stability_under))
    if stale_shared:
        lines.append("advisory: _SHARED_UNJUDGED_CSS entries that are no longer ungated non-token "
                     f"stylesheets (remove them): {', '.join(stale_shared)}")
    if unused:
        lines.append(f"advisory: {len(unused)} token(s) in tokens/ that nothing reads: {', '.join(unused)}")
    lines.append(
        f"desktop design tokens: {len(found)} findings in {len(counts)} files (ratcheted), "
        f"{len(undefined)} undefined, docs {'stale' if stale else 'current'}"
    )
    lines.append(
        f"desktop css stability: {len(stability)} findings in {len(stability_counts)} files (ratcheted), "
        f"{len(unclassified)} unclassified"
    )
    failed = bool(
        over or undefined or stale or own_column or own_settings_column or pulled or hand_rolled_col or composition or shell_has
        or editor_has or stability_over or unclassified
    )
    return (1 if failed else 0), lines


def run_check(
    *,
    list_all: bool = False,
    write_baseline: bool = False,
    write_stability_baseline: bool = False,
    write_docs: bool = False,
) -> tuple[int, str]:
    if not (SRC / TOKENS).is_dir():
        return 0, "desktop design tokens: no tokens folder in this tree, nothing to check"
    found = collect(SRC)
    counts: dict[str, int] = {}
    for f in found:
        counts[f.file] = counts.get(f.file, 0) + 1
    prefix: list[str] = []
    if write_baseline:
        BASELINE.write_text(json.dumps({"files": dict(sorted(counts.items()))}, indent=2) + "\n", encoding="utf-8")
        prefix.append(f"desktop design tokens: baseline written ({len(found)} findings in {len(counts)} files)")
    stability = stability_findings(SRC)
    stability_counts: dict[str, int] = {}
    for f in stability:
        stability_counts[f.file] = stability_counts.get(f.file, 0) + 1
    if write_stability_baseline:
        STABILITY_BASELINE.write_text(
            json.dumps({"files": dict(sorted(stability_counts.items()))}, indent=2) + "\n", encoding="utf-8"
        )
        prefix.append(
            f"desktop css stability: baseline written ({len(stability)} findings in {len(stability_counts)} files)"
        )
    stability_baseline = (
        json.loads(STABILITY_BASELINE.read_text(encoding="utf-8-sig"))["files"] if STABILITY_BASELINE.exists() else {}
    )
    unclassified, stale_shared = unclassified_css(SRC)
    docs = render_docs(SRC / TOKENS)
    markdown = DESIGN_MD.read_text(encoding="utf-8-sig")
    if write_docs:
        current = docs_block(markdown)
        if current is None:
            return 1, f"desktop design tokens: {DESIGN_MD} has no {DOCS_BEGIN!r} marker"
        DESIGN_MD.write_text(markdown.replace(current, docs), encoding="utf-8")
        markdown = DESIGN_MD.read_text(encoding="utf-8-sig")
        prefix.append("desktop design tokens: DESIGN.md token tables regenerated")
    baseline = json.loads(BASELINE.read_text(encoding="utf-8-sig"))["files"] if BASELINE.exists() else {}
    defined, refs = references(SRC)
    undefined = sorted(
        Finding(rel, line, "undefined-token", name) for name, sites in refs.items() if name not in defined for rel, line in sites
    )
    token_names = set()
    for stem in TOKEN_FILES:
        path = SRC / TOKENS / f"{stem}.css"
        if path.exists():
            token_names.update(_CSS_DEF.findall(path.read_text(encoding="utf-8-sig")))
    unused = sorted(name for name in token_names if name not in refs)
    stale = docs_block(markdown) != docs
    rc, lines = _collect_check_output(
        found, counts, baseline, refs, undefined, stale, unused, card_composition_findings(SRC),
        shell_ancestor_has_findings(SRC), editor_ancestor_has_findings(SRC),
        stability, stability_counts, stability_baseline, unclassified, stale_shared,
        list_all=list_all, write_baseline=write_baseline,
        write_stability_baseline=write_stability_baseline,
    )
    return rc, "\n".join([*prefix, *lines])


def ratchet(counts: dict[str, int], baseline: dict[str, int]) -> tuple[list[str], list[str]]:
    """(files over their baseline, files under it)."""
    over = sorted(f for f, n in counts.items() if n > baseline.get(f, 0))
    under = sorted(f for f, n in baseline.items() if counts.get(f, 0) < n)
    return over, under


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="print every finding")
    parser.add_argument("--write-baseline", action="store_true", help="rewrite the per-file baseline")
    parser.add_argument(
        "--write-stability-baseline", action="store_true", help="rewrite the per-file CSS-stability baseline"
    )
    parser.add_argument("--write-docs", action="store_true", help="regenerate DESIGN.md token tables")
    args = parser.parse_args(argv)
    rc, output = run_check(
        list_all=args.list,
        write_baseline=args.write_baseline,
        write_stability_baseline=args.write_stability_baseline,
        write_docs=args.write_docs,
    )
    if output:
        print(output)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
