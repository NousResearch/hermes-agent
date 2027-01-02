"""Structural checks on credential regexes before they join the redaction prefix matcher."""

import re
from dataclasses import dataclass, field

# ``(?flags:`` or ``(?flags)``, letters optionally negated with ``-``. Only flag constructs can match
# this: every other ``(?`` form (named groups, lookarounds, conditionals) starts with a character
# outside the class.
_FLAG_CONSTRUCT_RE = re.compile(r"\(\?[aiLmsux-]+([:)])")

# Atoms whose source ``re.fullmatch`` can test against a separator.
_SIMPLE_ATOMS = frozenset({"char", "class", "classescape"})


def _skip_char_class(pattern: str, i: int) -> int:
    """Given ``pattern[i] == "["``, return the index of the closing ``]``."""
    i += 2 if pattern[i + 1:i + 2] == "]" else 1  # a leading "]" is literal
    while i < len(pattern) and pattern[i] != "]":
        i += 2 if pattern[i] == "\\" else 1
    return i


def _split_top_level_alternation(pattern: str) -> list[str]:
    """Split ``pattern`` at each ``|`` outside any group or class.

    ``nvapi-x|nvkey-y`` -> ``["nvapi-x", "nvkey-y"]``; a pattern without top-level alternation comes
    back as a single-element list. Escaped pipes and pipes inside ``[...]`` or ``(...)`` are
    literals/branch separators of their own scope and do not split.

    The literal-prefix guarantee behind the pre-screen gate is per BRANCH, not per pattern: in
    ``ab|.*`` the ``.*`` branch is not bound by the ``ab`` prefix. Callers therefore validate and
    register every branch on its own, which keeps multi-prefix vendor patterns
    (``nvapi-...|nvkey_...``) registrable without weakening the gate.
    """
    branches = []
    depth = start = i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "[":
            i = _skip_char_class(pattern, i)
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        elif ch == "|" and depth == 0:
            branches.append(pattern[start:i])
            start = i + 1
        i += 1
    branches.append(pattern[start:])
    return branches


def _read_quantifier(pattern: str, j: int) -> tuple[str | None, int]:
    """Classify the quantifier at ``pattern[j:]`` for the atom that just ended:
    (``"unbounded"`` | ``"bounded"`` | None, index past it). A lazy ``?`` suffix is consumed with it.
    A ``{`` that is not a valid quantifier body is a literal and classifies as no quantifier."""
    ch = pattern[j:j + 1]
    if ch == "?":
        return "bounded", j + 1
    if ch in ("*", "+"):
        kind, end = "unbounded", j + 1
    elif ch == "{":
        k = pattern.find("}", j)
        body = pattern[j + 1:k] if k != -1 else ""
        if body.endswith(",") and body[:-1].isdigit():
            kind, end = "unbounded", k + 1
        elif body and all(c.isdigit() or c == "," for c in body):
            kind, end = "bounded", k + 1
        else:
            return None, j
    else:
        return None, j
    return kind, end + 1 if pattern[end:end + 1] == "?" else end


def _read_atom(pattern: str, i: int) -> tuple[str, str, int]:
    """The atom at ``pattern[i]`` as (kind, source, index past it). ``\\d \\w \\s`` and friends are
    single-char classes the disjointness test can evaluate; punctuation escapes are literals;
    everything else (``\\x41``, ``\\1``, ``\\b``, ``\\N{...}``) is opaque and treated conservatively."""
    if pattern[i] == "[":
        end = min(_skip_char_class(pattern, i) + 1, len(pattern))
        return "class", pattern[i:end], end
    if pattern[i] != "\\":
        return "char", pattern[i], i + 1
    src = pattern[i:i + 2]
    if len(src) == 2 and src[1] in "dDwWsS":
        return "classescape", src, i + 2
    return "escape" if len(src) == 2 and not src[1].isalnum() else "opaque", src, i + 2


@dataclass(slots=True)
class _Group:
    """Scan state of one open group. ``simple_unbounded`` holds the source of each
    unbounded-quantified simple atom (char / class / class escape), usable directly in
    ``re.fullmatch`` for the separator disjointness test. ``complex_unbounded`` covers everything
    that test can't reason about (quantified groups, opaque escapes, alternation mixed with repeats)."""

    simple_unbounded: list[str] = field(default_factory=list)
    complex_unbounded: bool = False
    has_alternation: bool = False
    atoms: list[tuple[str, str, str | None]] = field(default_factory=list)  # (kind, source, quantifier kind)
    transparent: bool = True

    def add_atom(self, kind: str, src: str, qkind: str | None) -> None:
        if qkind == "unbounded":
            if kind in _SIMPLE_ATOMS:
                self.simple_unbounded.append(src)
            else:
                self.complex_unbounded = True
        self.atoms.append((kind, src, qkind))


def _separator_clears(group: _Group) -> bool:
    """True when the repeated group is one simple repeat plus a required single literal that repeat
    cannot match. Anchors, ``.``, classes, and anything quantified or optional do not qualify as the
    literal. A delimiter alone cannot disambiguate ``a+a+`` or ``a+a?`` inside each segment, so only
    the single-atom repeat + delimiter shape is proven."""
    if len(group.atoms) != 2:
        return False
    (first_kind, _, first_quantifier), (kind, src, quantifier) = group.atoms
    if first_kind not in _SIMPLE_ATOMS or first_quantifier != "unbounded" or quantifier is not None:
        return False
    if kind not in ("char", "escape") or (kind == "char" and src in ".^$"):
        return False
    try:
        return not any(re.fullmatch(atom, src[-1]) for atom in group.simple_unbounded)
    except re.error:
        return False


def _open_group(pattern: str, i: int) -> tuple[_Group, int]:
    """The group opening at ``pattern[i] == "("`` and the index its content starts at."""
    if pattern.startswith("(?:", i):
        return _Group(), i + 3
    if pattern.startswith("(?P<", i):
        return _Group(), pattern.index(">", i + 4) + 1
    return _Group(transparent=not pattern.startswith("(?", i)), i + 1


def _close_group(group: _Group, parent: _Group, qkind: str | None, has_inline_flags: bool) -> bool:
    """Fold a closed group into its parent; True when its quantifier makes the catastrophic shape."""
    # Alternation branches inside a repeated group can overlap in ways this scan doesn't model, so
    # repeats behind alternation count as complex.
    is_complex = group.complex_unbounded or (group.has_alternation and bool(group.simple_unbounded))
    if qkind == "unbounded":
        if is_complex or (group.simple_unbounded and (has_inline_flags or not _separator_clears(group))):
            return True
        # The safe-or-empty quantified group is still unbounded content of a shape the separator
        # test can't vouch for one level up, so a repeat of THIS repeat stays rejected.
        parent.complex_unbounded = True
    elif is_complex:
        parent.complex_unbounded = True
    else:
        parent.simple_unbounded.extend(group.simple_unbounded)
    if qkind is None and group.transparent and not group.has_alternation:
        parent.atoms.extend(group.atoms)
    else:
        parent.atoms.append(("group", "", qkind))
    return False


def _has_nested_unbounded_repeat(pattern: str) -> bool:
    """True if the pattern has the catastrophic-backtracking (ReDoS) shape.

    ``(a+)+``, ``(?:x*)*``, ``(a{2,})+``: an unbounded quantifier applied to a group whose content is
    itself ambiguously unbounded. Registered patterns run against every log line, tool output, and
    transcript chunk, so a pathological pattern from a buggy plugin would stall the host process,
    not just the plugin.

    One structurally-safe shape is allowed through: separator repetition, ``(?:A+sep)+`` where
    ``sep`` is a required literal character that ``A`` cannot match (``(?:[0-9]+-)+`` in a
    Slack-style token). Each iteration must end at the separator and the separator cannot be
    absorbed by ``A``, so iteration boundaries are unambiguous and matching stays linear. Everything
    the analysis cannot positively clear stays rejected: quantified last atoms, optional separators,
    alternation inside the repeated group, zero-width or wildcard separators, opaque escapes.

    Detection is structural only; ambiguity between overlapping alternation branches (``(a|aa)+``)
    is not statically detected and remains the plugin author's responsibility.

    The separator disjointness test runs each inner atom under default flags, so inline regex flags
    (``(?i)``, ``(?i:...)``, ``(?im-sx:...)``) invalidate its verdict: under IGNORECASE the
    "disjoint" separator can be absorbed by the inner class. Patterns containing any inline flag
    construct therefore never get the separator carve-out.
    """
    groups = [_Group()]
    has_inline_flags = False
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "(":
            if flags := _FLAG_CONSTRUCT_RE.match(pattern, i):
                has_inline_flags = True
                if flags[1] == ":":
                    groups.append(_Group())
                i = flags.end()
                continue
            group, i = _open_group(pattern, i)
            groups.append(group)
        elif ch == ")":
            group = groups.pop() if len(groups) > 1 else _Group()
            qkind, i = _read_quantifier(pattern, i + 1)
            if _close_group(group, groups[-1], qkind, has_inline_flags):
                return True
        elif ch == "|":
            groups[-1].has_alternation = True
            i += 1
        else:
            kind, src, i = _read_atom(pattern, i)
            qkind, i = _read_quantifier(pattern, i)
            groups[-1].add_atom(kind, src, qkind)
    return False
