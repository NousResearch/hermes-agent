"""Base vs head: the ratchet verdict.

Every unit has its own cap: a function or file already over target may not grow past the value
it has on the base revision; anything new must meet the target. Pattern rules compare multisets
of fingerprints, so fixing one violation and adding another still fails.

Code that moves keeps its cap and its existing violations. Head units are matched to base
units ONE-TO-ONE (a base unit is consumed by at most one head unit), in this order:

1. same file, same name, same body (unchanged code; reserved first, so a copy of it is new);
2. same file, same body (a rename, or an anonymous callback whose ordinal shifted);
3. any file, same body, when the origin's name is gone from its own file (a real move);
4. same file, same name (edited in place). Repeated names (Python `_`, `f#2`; TS `<anon>#3`)
   are one group per name, paired by body similarity, never by their source-order ordinal;
   the last unit left with a name is that name's unit, as for a unique name;
5. another file, same name, similar body (moved AND edited), only when the name is gone
   from its origin file and exactly one unit of that name left and one arrived unmatched.

Every base hit is then owned by exactly one head scope: the head unit its unit matched, else the
same scope in the file's head path. Each old occurrence pays for one new occurrence, never two.

An occurrence is old only if it still sits where it was: inside a unit whose body is unchanged
(matched by passes 1-3, so moves and renames keep their debt), or on a line that survives from
the base file (compared without comments or whitespace, so dropping an allow comment or
re-indenting is not new debt). An identical violation re-added on a new line is new, even in
the same function as one that was removed.

Splitting a file moves lines to ANOTHER file, where they cannot survive in place. Inside a
unit matched across files and edited (pass 5), lines are compared with the origin unit's, as
in an edit in place. At module level, a base occurrence whose line left its file pays, once,
for an identical occurrence arriving in another file in the same diff, when its whole
top-level statement moved unchanged (an import guard, a module constant). A copy is never a
move: the origin line survives, so nothing departed.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import replace
from difflib import SequenceMatcher

from scripts.code_health.config import RULES_BY_ID, targets_for
from scripts.code_health.gitio import Change
from scripts.code_health.model import MODULE_SCOPE, FileMeasure, Finding, Hit, Unit

Key = tuple[str, str]  # (path, qualname)


# Bodies at least this similar (difflib ratio over their code lines) are the same unit edited.
# An edit of a few lines in a 40-line function scores ~0.9+; an unrelated body that happens to
# reuse a name shares little beyond its `def` line and scores well under 0.3.
SIMILAR = 0.6
_ORDINAL = re.compile(r"#\d+$")
_MAX_PAIRS = 250_000  # ~1 s of similarity checks


def _base_name(qual: str) -> str:
    """``f#2`` -> ``f``: ordinals are source order, not identity."""
    return _ORDINAL.sub("", qual)


def _span(unit: Unit) -> range | None:
    end = unit.end_line
    if end is None and "FUNC_LINES" in unit.metrics:
        # The measurer did not report the end: its own lines from its first line approximate it.
        end = unit.line + unit.metrics["FUNC_LINES"] - 1
    return None if end is None else range(unit.line, end + 1)


def _code(fm: FileMeasure, unit: Unit) -> tuple[str, ...] | None:
    """The unit's code lines (comments and whitespace dropped), for similarity only."""
    span = _span(unit)
    return None if span is None else tuple(code for n in span if (code := fm.code_line(n)))


def _similarity(old: tuple[str, ...] | None, new: tuple[str, ...] | None) -> float | None:
    if old is None or new is None:
        return None
    matcher = SequenceMatcher(None, old, new, autojunk=False)
    if matcher.real_quick_ratio() < SIMILAR or matcher.quick_ratio() < SIMILAR:
        return 0.0
    return matcher.ratio()


class _Matcher:
    def __init__(self, base: dict[str, FileMeasure], head: dict[str, FileMeasure],
                 base_of: dict[str, str | None], head_of: dict[str, str | None]) -> None:
        self.base, self.head, self.base_of, self.head_of = base, head, base_of, head_of
        self.taken: set[Key] = set()
        self.match: dict[Key, tuple[str, Unit]] = {}
        self.same_body: set[Key] = set()  # head units matched to an identical base body
        self.by_hash: dict[str, list[tuple[str, Unit]]] = defaultdict(list)
        for bpath, bf in sorted(base.items()):
            for unit in bf.units.values():
                self.by_hash[unit.body_hash].append((bpath, unit))

    def _base_file(self, hpath: str) -> tuple[str | None, FileMeasure | None]:
        bpath = self.base_of.get(hpath, hpath)
        return bpath, (self.base.get(bpath) if bpath else None)

    def _name_gone(self, bpath: str, qual: str) -> bool:
        if "<anon>" in qual:  # ordinals are positional, never evidence that the unit survived
            return True
        hpath = self.head_of.get(bpath, bpath)
        hf = self.head.get(hpath) if hpath else None
        return hf is None or qual not in hf.units

    def _claim(self, key: Key, origin: tuple[str, Unit]) -> None:
        self.match[key] = origin
        self.taken.add((origin[0], origin[1].qualname))

    def _free(self, bpath: str | None, qual: str) -> bool:
        return bpath is not None and (bpath, qual) not in self.taken

    def run(self) -> dict[Key, tuple[str, Unit]]:
        pending = [(hpath, q, u) for hpath, hf in sorted(self.head.items()) for q, u in hf.units.items()]
        for step in (self._same_unchanged, self._same_file_body, self._moved_body):
            pending = [(hpath, q, u) for hpath, q, u in pending if not step(hpath, q, u)]
        self.same_body = set(self.match)
        self._same_name(pending)
        self._moved_edited([(hpath, q, u) for hpath, q, u in pending if (hpath, q) not in self.match])
        return self.match

    def _same_unchanged(self, hpath: str, qual: str, unit: Unit) -> bool:
        bpath, bf = self._base_file(hpath)
        prior = bf.units.get(qual) if bf else None
        if bpath is None or prior is None or prior.body_hash != unit.body_hash:
            return False
        if not self._free(bpath, qual):
            return False
        self._claim((hpath, qual), (bpath, prior))
        return True

    def _same_file_body(self, hpath: str, qual: str, unit: Unit) -> bool:
        bpath, _ = self._base_file(hpath)
        for opath, origin in self.by_hash.get(unit.body_hash, []):
            if opath == bpath and self._free(opath, origin.qualname):
                self._claim((hpath, qual), (opath, origin))
                return True
        return False

    def _moved_body(self, hpath: str, qual: str, unit: Unit) -> bool:
        for opath, origin in self.by_hash.get(unit.body_hash, []):
            if self._free(opath, origin.qualname) and self._name_gone(opath, origin.qualname):
                self._claim((hpath, qual), (opath, origin))
                return True
        return False

    def _same_name(self, pending: list[tuple[str, str, Unit]]) -> None:
        """Edited in place: same file, same name. Repeated names (`_`, `f#2`, `<anon>#3`) are
        one group per base name, paired by body, so inserting a unit above another never
        hands it the other's cap."""
        groups: dict[tuple[str, str], list[tuple[str, Unit]]] = defaultdict(list)
        for hpath, qual, unit in pending:
            groups[(hpath, _base_name(qual))].append((qual, unit))
        by_name: dict[str, dict[str, list[tuple[str, Unit]]]] = {}
        for (hpath, name), heads in sorted(groups.items()):
            bpath, bf = self._base_file(hpath)
            if bpath is None or bf is None:
                continue
            if bpath not in by_name:
                by_name[bpath] = defaultdict(list)
                for qual, unit in bf.units.items():
                    by_name[bpath][_base_name(qual)].append((qual, unit))
            olds = [(q, u) for q, u in by_name[bpath].get(name, []) if self._free(bpath, q)]
            if len(heads) > 1 or len(olds) > 1:
                heads, olds = self._pair_similar(hpath, bpath, heads, olds)
            # The one unit left with a name is that name's unit, edited (as for a unique name).
            if len(heads) == 1 and len(olds) == 1:
                self._claim((hpath, heads[0][0]), (bpath, olds[0][1]))

    def _pair_similar(self, hpath: str, bpath: str, heads: list[tuple[str, Unit]],
                      olds: list[tuple[str, Unit]]) -> tuple[list[tuple[str, Unit]], list[tuple[str, Unit]]]:
        """Pair the most similar bodies first; returns the units left unpaired."""
        hf, bf = self.head[hpath], self.base[bpath]
        new_code = [_code(hf, u) for _, u in heads]
        old_code = [_code(bf, u) for _, u in olds]
        # Bodies unknown, or a group so large (a codemod over hundreds of callbacks in one scope)
        # that all-pairs similarity would dominate the run: the ordinal is all there is.
        if None in new_code or None in old_code or len(heads) * len(olds) > _MAX_PAIRS:
            old_by_qual = dict(olds)
            for qual, _ in heads:
                if qual in old_by_qual:
                    self._claim((hpath, qual), (bpath, old_by_qual[qual]))
            return [], []
        scored = sorted((-(_similarity(o, n) or 0.0), hi, oi)
                        for hi, n in enumerate(new_code) for oi, o in enumerate(old_code))
        paired_h: set[int] = set()
        paired_o: set[int] = set()
        for neg_score, hi, oi in scored:
            if -neg_score >= SIMILAR and hi not in paired_h and oi not in paired_o:
                paired_h.add(hi)
                paired_o.add(oi)
                self._claim((hpath, heads[hi][0]), (bpath, olds[oi][1]))
        return ([h for i, h in enumerate(heads) if i not in paired_h],
                [o for i, o in enumerate(olds) if i not in paired_o])

    def _moved_edited(self, pending: list[tuple[str, str, Unit]]) -> None:
        """Moved to another file AND edited: the name left its origin file, exactly one unit
        of that name left anywhere and exactly one arrived unmatched, and the bodies are
        similar. A copy (origin keeps the name), an ambiguous name, or an unrelated body
        reusing a deleted name stays new code."""
        gone: dict[str, list[tuple[str, Unit]]] = defaultdict(list)
        for bpath, bf in sorted(self.base.items()):
            hpath = self.head_of.get(bpath, bpath)
            hf = self.head.get(hpath) if hpath else None
            left = {_base_name(q) for q in hf.units} if hf else set()
            for qual, unit in bf.units.items():
                if self._free(bpath, qual) and _base_name(qual) not in left:
                    gone[_base_name(qual)].append((bpath, unit))
        arrived: dict[str, list[tuple[str, str, Unit]]] = defaultdict(list)
        for hpath, qual, unit in pending:
            arrived[_base_name(qual)].append((hpath, qual, unit))
        for name, heads in sorted(arrived.items()):
            olds = gone.get(name, [])
            if len(heads) != 1 or len(olds) != 1:
                continue
            (hpath, qual, unit), (bpath, origin) = heads[0], olds[0]
            score = _similarity(_code(self.base[bpath], origin), _code(self.head[hpath], unit))
            if score is not None and score >= SIMILAR:
                self._claim((hpath, qual), (bpath, origin))


def _file_findings(path: str, hf: FileMeasure, bf: FileMeasure | None) -> list[Finding]:
    if hf.error:
        return [Finding(path, "MEASURE", MODULE_SCOPE, 1, f"could not be measured: {hf.error}")]
    lines = hf.metrics.get("FILE_LINES", 0)
    target = targets_for(path)["FILE_LINES"]
    if lines <= target:
        return []
    base_lines = bf.metrics.get("FILE_LINES", 0) if bf else 0
    if lines <= max(target, base_lines):
        return []
    return [Finding(path, "FILE_LINES", MODULE_SCOPE, 1, _detail(
        lines, target, base_lines if bf else None, "lines"))]


def _unit_findings(path: str, hf: FileMeasure, match: dict[Key, tuple[str, Unit]]) -> list[Finding]:
    findings: list[Finding] = []
    targets = targets_for(path)
    for qual, unit in hf.units.items():
        origin = match.get((path, qual))
        prior = origin[1] if origin else None
        for metric, value in unit.metrics.items():
            target = targets[metric]
            if value <= target:
                continue
            was = prior.metrics.get(metric) if prior else None
            if value > max(target, was or 0):
                findings.append(Finding(path, metric, qual, unit.line,
                                        _detail(value, target, was, metric)))
    return findings


def _detail(value: int, target: int, was: int | None, what: str) -> str:
    if was is None:
        return f"{what} {value} > target {target} (new code must meet the target)"
    if was <= target:
        return f"{what} {value} > target {target} (was {was})"
    return f"{what} {value} > {was}, its value on main (over target {target}: it may only go down)"


def _owners(head_of: dict[str, str | None],
            match: dict[Key, tuple[str, Unit]]) -> Callable[[str, str], tuple[str | None, str]]:
    """The head (path, scope) that owns a base (path, scope): its matched unit, else the same
    scope in the file's head path."""
    owner = {(opath, origin.qualname): key for key, (opath, origin) in match.items()}
    return lambda bpath, scope: owner.get((bpath, scope), (head_of.get(bpath, bpath), scope))


def _owned_base_hits(base: dict[str, FileMeasure],
                     owner_of: Callable[[str, str], tuple[str | None, str]]) -> dict[str, Counter[Hit]]:
    """Each base hit, re-keyed once to the head (path, scope) that now owns it."""
    owned: dict[str, Counter[Hit]] = defaultdict(Counter)
    for bpath, bf in base.items():
        for hit, count in bf.hits.items():
            hpath, scope = owner_of(bpath, hit.scope)
            if hpath is None:
                continue
            owned[hpath][Hit(hit.rule, scope, hit.text)] += count
    return owned


_FROM_IMPORT = re.compile(r"^from\s+[\w.]+\s+import\b\s*")


def _import_without_source(code: str) -> str:
    """A ``from`` import with its module left out: the same names imported from the module that now
    defines them are the same import, so a line that only follows a name to its new module is unchanged."""
    if not code.startswith("from"):
        return code
    return _FROM_IMPORT.sub("from * import ", code)


def _trie_regex(keys: Iterable[str]) -> str:
    """Factor shared prefixes of ``keys`` into a nested non-capturing alternation so ``re``
    does not backtrack through every key at every position."""
    tree: dict[str, dict] = {}
    for key in keys:
        node = tree
        for part in re.split(r"([./])", key):
            if part:
                node = node.setdefault(part, {})
        node[""] = {}

    def emit(node: dict[str, dict]) -> str:
        end = "" in node
        branches = []
        for token, child in sorted(node.items(), key=lambda kv: (-len(kv[0]), kv[0])):
            if not token:
                continue
            sub = emit(child)
            branches.append(re.escape(token) + sub)
        if not branches:
            return ""
        body = branches[0] if len(branches) == 1 else "(?:" + "|".join(branches) + ")"
        return f"(?:{body})?" if end else body

    return emit(tree)


def module_renames(moves: dict[str, str]) -> Callable[[str], str]:
    """Head code with every moved module named as it was: a line a move only renamed is unchanged."""
    if not moves:
        return _import_without_source
    first: dict[str, str] = {}
    for old, new in moves.items():
        first.setdefault(new, old)
    # Modules folded into one file read as its first old name, on both sides: the other old names too.
    dotted = first | {old: first[new] for old, new in moves.items() if first[new] != old}
    old_of = dotted | {name.replace(".", "/"): spelled.replace(".", "/") for name, spelled in dotted.items()}
    names = re.compile(r"(?<![\w./])(" + _trie_regex(old_of) + r")(?!\w)")
    # ``from pkg import module`` names a moved module in two pieces, which the pattern above cannot see.
    # The local name is dropped on both sides: a move may add ``as`` to keep it, and it is the same import.
    split_of = {tuple(name.rpartition(".")[::2]): spelled.rpartition(".")[::2]
                for name, spelled in dotted.items() if "." in name and "." in spelled}
    moved = set(split_of.values())
    split = re.compile(r"\bfrom\s+([\w.]+)\s+import\s+(\(?\s*)(\w+)(?:\s+as\s+\w+)?(?!\w)")

    def as_base(code: str) -> str:
        if not code:
            return ""
        if "from" in code:
            def whole(m: re.Match[str]) -> str:
                pair = (m.group(1), m.group(3))
                old = split_of.get(pair, pair if pair in moved else None)
                return m.group(0) if old is None else f"from {old[0]} import {m.group(2)}{old[1]}"
            code = split.sub(whole, code)
        code = names.sub(lambda m: old_of[m.group(1)], code)
        return _import_without_source(code)
    return as_base


def _spelled_as_base(fm: FileMeasure, renamed: Callable[[str], str]) -> FileMeasure:
    """``fm`` with each hit's text renamed the same way, so an old violation on a renamed line keeps its debt."""
    hits: Counter[Hit] = Counter()
    hit_lines: dict[Hit, list[int]] = {}
    for hit, count in fm.hits.items():
        key = Hit(hit.rule, hit.scope, renamed(hit.text))
        hits[key] += count
        hit_lines.setdefault(key, []).extend(fm.hit_lines.get(hit, []))
    return replace(fm, hits=hits, hit_lines=hit_lines)


_KGRAM = 6


def _kgram_ids(lines: list[str], ids: dict[tuple[str, ...], int]) -> list[int]:
    if len(lines) < _KGRAM:
        return []
    return [ids.setdefault(gram, len(ids)) for gram in zip(*(lines[i:] for i in range(_KGRAM)))]


def _matching_blocks_for_hits(
    old: list[str],
    new: list[str],
    old_hits: list[int] | None = None,
    new_hits: list[int] | None = None,
) -> list[tuple[int, int, int]]:
    """Exact ``SequenceMatcher(None, old, new, autojunk=False)`` matching blocks (unmerged) for
    all sub-ranges containing a hit line, accelerated with 6-line k-grams.

    A match of length L >= K on lines is 1-to-1 with a match of length L - K + 1 on K-grams with
    identical earliest-(i, j) tie-breaking; ranges with no K-gram match fall back to single lines.
    """
    ids: dict[tuple[str, ...], int] = {}
    g_old = _kgram_ids(old, ids)
    g_new = _kgram_ids(new, ids)
    g_matcher = SequenceMatcher(None, g_old, g_new, autojunk=False) if g_old and g_new else None
    line_matcher: SequenceMatcher[str] | None = None
    stack = [(0, len(old), 0, len(new))]
    blocks: list[tuple[int, int, int]] = []
    while stack:
        al, ah, bl, bh = stack.pop()
        if al >= ah or bl >= bh:
            continue
        if (
            old_hits is not None
            and new_hits is not None
            and bisect_left(old_hits, al) == bisect_left(old_hits, ah)
            and bisect_left(new_hits, bl) == bisect_left(new_hits, bh)
        ):
            continue
        size = 0
        if g_matcher is not None and ah - al >= _KGRAM and bh - bl >= _KGRAM:
            i, j, size = g_matcher.find_longest_match(al, ah - _KGRAM + 1, bl, bh - _KGRAM + 1)
            if size:
                size += _KGRAM - 1
        if not size:
            if line_matcher is None:
                line_matcher = SequenceMatcher(None, old, new, autojunk=False)
            i, j, size = line_matcher.find_longest_match(al, ah, bl, bh)
        if size:
            blocks.append((i, j, size))
            stack.append((al, i, bl, j))
            stack.append((i + size, ah, j + size, bh))
    return blocks


def _line_survival(hf: FileMeasure | None, bf: FileMeasure | None,
                   renamed: Callable[[str], str]) -> tuple[set[int], set[int]]:
    """(head lines, base lines) that are the same unchanged lines (code only: comments and
    whitespace ignored; module names as the base spelled them)."""
    # Line matching only places hits; without any on either side it is pure cost.
    if hf is None or bf is None or not (hf.hit_lines or bf.hit_lines):
        return set(), set()
    memo: dict[str, str] = {}

    def norm(code: str) -> str:
        res = memo.get(code)
        if res is None:
            res = renamed(code)
            memo[code] = res
        return res

    old = [norm(bf.code_line(n)) for n in range(1, len(bf.lines) + 1)]
    new = [norm(hf.code_line(n)) for n in range(1, len(hf.lines) + 1)]
    old_hits = sorted({ln - 1 for lines in bf.hit_lines.values() for ln in lines})
    new_hits = sorted({ln - 1 for lines in hf.hit_lines.values() for ln in lines})
    # autojunk off: `except Exception:` and `pass` are frequent lines, never noise here.
    blocks = _matching_blocks_for_hits(old, new, old_hits, new_hits)
    kept = {j + k + 1 for _, j, size in blocks for k in range(size)}
    survived = {i + k + 1 for i, _, size in blocks for k in range(size)}
    return kept, survived


_CONTINUATION = re.compile(r"(?:except|else|elif|finally)\b|[)\]}]")


def _module_statement(fm: FileMeasure, line: int) -> tuple[str, ...]:
    """The code of the top-level statement around ``line`` (found by indentation, so a whole
    ``try:``/``except`` block, or a one-line constant), comments and whitespace dropped."""
    def starts(n: int) -> bool:
        code = fm.code_line(n)
        return bool(code) and not fm.source_line(n)[:1].isspace() and not _CONTINUATION.match(code)

    first, last = line, line
    while first > 1 and not starts(first):
        first -= 1
    while last < len(fm.lines) and not starts(last + 1):
        last += 1
    return tuple(code for n in range(first, last + 1) if (code := fm.code_line(n)))


class _Departures:
    """Module-level base occurrences whose line left its own file, each spendable once by an
    identical occurrence arriving at module level in ANOTHER file in the same diff: a split
    moves import guards and module constants. A copy is not a move (the origin line
    survives, so nothing departed), and a re-add in the same file is not one either (that
    stays new, like any identical violation on a new line). An occurrence moves only with its
    whole top-level statement unchanged, so dropping one `try: import a / except Exception:
    pass` never pays for a different guard elsewhere."""

    def __init__(self, base: dict[str, FileMeasure], survived: dict[str, set[int]]) -> None:
        self.pool: Counter[tuple] = Counter()  # (path, rule, text, statement)
        self.paths: dict[tuple, list[str]] = defaultdict(list)
        for bpath, bf in sorted(base.items()):
            alive = survived.get(bpath, set())
            for hit, lines in bf.hit_lines.items():
                for line in lines:
                    if hit.scope == MODULE_SCOPE and line not in alive:
                        fingerprint = (hit.rule, hit.text, _module_statement(bf, line))
                        self.pool[(bpath, *fingerprint)] += 1
                        if bpath not in self.paths[fingerprint]:
                            self.paths[fingerprint].append(bpath)

    def take(self, hit: Hit, hf: FileMeasure, line: int, own_base: str | None) -> str | None:
        """Spend one departed occurrence for ``hit`` on ``line``; returns its base path."""
        if hit.scope != MODULE_SCOPE:
            return None
        fingerprint = (hit.rule, hit.text, _module_statement(hf, line))
        for bpath in self.paths.get(fingerprint, []):
            if bpath != own_base and self.pool[(bpath, *fingerprint)] > 0:
                self.pool[(bpath, *fingerprint)] -= 1
                return bpath
        return None


def _moved_unit_lines(base: dict[str, FileMeasure], head: dict[str, FileMeasure],
                      base_of: dict[str, str | None], match: dict[Key, tuple[str, Unit]],
                      same_body: set[Key], renamed: Callable[[str], str]) -> dict[str, set[int]]:
    """Head lines of a unit moved to another file AND edited that are unchanged lines of its
    origin: its existing hits stay old there, exactly as in an edit in place."""
    kept: dict[str, set[int]] = defaultdict(set)
    for (hpath, qual), (opath, origin) in match.items():
        hf, bf = head[hpath], base[opath]
        if (hpath, qual) in same_body or opath == base_of.get(hpath, hpath) or not hf.hit_lines:
            continue
        new_span, old_span = _span(hf.units[qual]), _span(origin)
        if new_span is None or old_span is None:
            continue
        old = [renamed(bf.code_line(n)) for n in old_span]
        new = [renamed(hf.code_line(n)) for n in new_span]
        for block in SequenceMatcher(None, old, new, autojunk=False).get_matching_blocks():
            kept[hpath].update(new_span[block.b + i] for i in range(block.size))
    return kept


Split = dict[Hit, tuple[list[int], list[int]]]  # hit -> (old lines, new lines)


def _split_hits(hf: FileMeasure, kept: set[int], unchanged_scopes: set[str]) -> Split:
    split: Split = {}
    for hit, lines in hf.hit_lines.items():
        if hit.scope in unchanged_scopes:
            split[hit] = (list(lines), [])
        else:
            split[hit] = ([n for n in lines if n in kept], [n for n in lines if n not in kept])
    return split


def _hit_findings(path: str, split: Split, credit: Counter[Hit]) -> list[Finding]:
    findings: list[Finding] = []
    for hit, (old, fresh) in sorted(split.items(), key=lambda kv: min(kv[1][0] + kv[1][1], default=0)):
        extra = max(0, len(old) - credit.get(hit, 0))
        rule = RULES_BY_ID[hit.rule]
        for line in sorted(fresh + old[len(old) - extra:]):
            findings.append(Finding(path, hit.rule, hit.scope, line, rule.title,
                                    blocking=rule.blocking))
    return findings


def _spend_departures(head: dict[str, FileMeasure], splits: dict[str, Split],
                      base_of: dict[str, str | None], departures: _Departures,
                      owner_of: Callable[[str, str], tuple[str | None, str]],
                      owned: dict[str, Counter[Hit]]) -> None:
    """New-looking module-level occurrences that are moves pay with a departed occurrence,
    which then no longer counts as credit where its origin went (one base occurrence pays once)."""
    for path in sorted(splits):
        own_base = base_of.get(path, path)
        for hit, (old, fresh) in splits[path].items():
            remaining = []
            for line in fresh:
                source = departures.take(hit, head[path], line, own_base)
                if source is None:
                    remaining.append(line)
                    continue
                hpath, scope = owner_of(source, MODULE_SCOPE)
                spent = Hit(hit.rule, scope, hit.text)
                if hpath is not None and owned[hpath][spent] > 0:
                    owned[hpath][spent] -= 1
            splits[path][hit] = (old, remaining)


def compare(base: dict[str, FileMeasure], head: dict[str, FileMeasure],
            changes: list[Change], moves: dict[str, str] | None = None) -> list[Finding]:
    renamed = module_renames(moves or {})
    head = {path: _spelled_as_base(fm, renamed) for path, fm in head.items()}
    base = {path: _spelled_as_base(fm, renamed) for path, fm in base.items()}
    base_of = {c.new: c.old for c in changes if c.new}
    head_of = {c.old: c.new for c in changes if c.old}
    matcher = _Matcher(base, head, base_of, head_of)
    match = matcher.run()
    owner_of = _owners(head_of, match)
    owned = _owned_base_hits(base, owner_of)
    moved_kept = _moved_unit_lines(base, head, base_of, match, matcher.same_body, renamed)
    splits: dict[str, Split] = {}
    survived: dict[str, set[int]] = {}
    head_for_base: dict[str, FileMeasure] = {}
    same_body_by_path: dict[str, set[str]] = defaultdict(set)
    for hpath, qual in matcher.same_body:
        same_body_by_path[hpath].add(qual)
    for path, hf in head.items():
        bpath = base_of.get(path, path)
        if bpath:
            head_for_base[bpath] = hf
        unchanged = same_body_by_path.get(path, set())
        if any(hit.scope not in unchanged for hit in hf.hit_lines):
            kept, survived_lines = _line_survival(hf, base.get(bpath) if bpath else None, renamed)
            if bpath:
                survived[bpath] = survived_lines
        else:
            kept = set()
        splits[path] = _split_hits(hf, kept | moved_kept.get(path, set()), unchanged)
    fresh_module_keys = {
        (hit.rule, hit.text)
        for split in splits.values()
        for hit, (_, fresh) in split.items()
        if hit.scope == MODULE_SCOPE and fresh
    }
    if fresh_module_keys:
        for bpath, bf in base.items():
            if bpath in survived:
                continue
            if any(h.scope == MODULE_SCOPE and (h.rule, h.text) in fresh_module_keys for h in bf.hit_lines):
                _, survived[bpath] = _line_survival(head_for_base.get(bpath), bf, renamed)
        _spend_departures(head, splits, base_of, _Departures(base, survived), owner_of, owned)
    findings: list[Finding] = []
    for path in sorted(head):
        hf = head[path]
        bpath = base_of.get(path, path)
        findings += _file_findings(path, hf, base.get(bpath) if bpath else None)
        findings += _unit_findings(path, hf, match)
        findings += _hit_findings(path, splits[path], owned.get(path, Counter()))
    return findings
