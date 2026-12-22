"""The ``id`` a Desktop plugin's default export carries, read from the text of its ``plugin.js``.

The app learns this id by importing the file (``mod.default.id``,
``apps/desktop/src/contrib/runtime-loader.ts``). This module reads it from the source: it splits the text
into JavaScript tokens, finds the default export and follows it through top-level constants to a string
literal. It evaluates nothing, and it is not a JavaScript parser.

It is exact for these forms, which cover every Desktop file in the catalog that it resolves:

- the export: ``export default <object>`` or ``export { name as default }``
- the object: a literal, a top-level constant that holds one, a chain of such constants (as bundlers write
  it), or any of these in parentheses or in ``Object.freeze(...)``
- its ``id``: a string, a template without expressions, a top-level constant that holds one, a property of a
  constant object (``META.id``), the shorthand ``{ id }``, or an ``id`` that a spread of a constant object brings
- the rest of the file: a constant on the way to the id is assigned once, before the place that reads it, and an
  object on the way is only exported, copied or read by property

For anything it recognises as outside these forms the answer is an :class:`Unresolved` reason.

The work is bounded: a file with more than ``MAX_TOKENS`` tokens, or one whose names take more than ``WORK_BUDGET``
steps to follow, gets the reason ``TOO_MUCH_WORK``. Values nested in more than ``MAX_DEPTH`` others are "nested too
deeply"; a name, a property read and an object literal each count as one. The reader counts and never looks at a
clock, so neither answer depends on the machine. The second one does not depend on the caller either, while that is
at most 500 calls deep (at Python's default limit of 1,000).

Known limits. For these shapes it can return a literal that running the file would not give:

- a getter that changes its own object when another property is read
- code that is built from text while the file runs
- a division after a variable named like an operator word: ``const of = 4; const h = of / 2; ID = 'b'; 1 / 2``
- a division after a function expression: ``const h = function () {} / 2; ID = 'b'; 1 / 2``
- a division after a class expression: ``const h = class {} / 2; ID = 'b'; 1 / 2``
- a division after a call of a method named like a statement word: ``const h = o.if(4) / 2; ID = 'b'; 1 / 2``
- a ``var`` that is the body of an ``if``, an ``else`` or a loop, when that body never runs:
  ``if (false) var ID = 'x'``
- a carriage return without a line feed in a template, which JavaScript reads as a line feed: ``id: `a<CR>b```
- an escape for half a character (a lone surrogate), which is read as U+FFFD: ``id: 'a\\ud800'``
- a built-in replaced through its property: ``Object.freeze = () => ({ id: 'b' })``
- a built-in replaced through the global object: ``globalThis.Object = { freeze: () => ({ id: 'b' }) }``
- a file that does not load (a syntax error, or an error while it runs): only the ends of brackets,
  strings and comments are checked, so an id can be read from it

A literal is therefore evidence, not proof, and callers word their findings that way. The real id is the one
Desktop gets when it loads the plugin; whatever depends on the exact id has to compare that one.
"""

from __future__ import annotations

import enum
import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cache


class Unresolved(enum.Enum):
    """Why the source text alone does not give the id."""

    COMPUTED = "computed"
    TEMPLATE = "template with expressions"
    NOT_FOUND = "not found"
    SEVERAL = "several candidates"
    UNREADABLE = "unreadable source"
    TOO_MUCH_WORK = "too much work to read"


@dataclass(frozen=True)
class DesktopId:
    """Either a literal ``id``, or the ``unresolved`` reason with a ``detail`` for the reader."""

    id: str | None = None
    unresolved: Unresolved | None = None
    detail: str = ""


def read_desktop_id(source: str) -> DesktopId:
    """The ``id`` of the default export of *source* (the text of a ``plugin.js``)."""
    try:
        module = _Module(_tokenize(source))
        value = module.member(module.default_export(), "id", 0)
    except _Stop as stop:
        return DesktopId(unresolved=stop.reason, detail=stop.detail)
    except RecursionError:                                   # raised at MAX_DEPTH, or by Python for a very deep caller
        return DesktopId(unresolved=Unresolved.UNREADABLE, detail="nested too deeply")
    if not value:
        return DesktopId(unresolved=Unresolved.NOT_FOUND, detail="the exported id is empty")
    return DesktopId(id=value)


class _Stop(Exception):
    def __init__(self, reason: Unresolved, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


class _NoMember(_Stop):
    """The object is fully known and does not have the property."""

    def __init__(self, name: str) -> None:
        super().__init__(Unresolved.NOT_FOUND, f"the object has no {_shown(name)!r} property")


# When these were set, no file in the catalog reached a twentieth of any of them.
MAX_TOKENS = 60_000_000   # for the work done once for every token
WORK_BUDGET = 3_000_000   # for the work that can come back to the same tokens
MAX_DEPTH = 200           # each level takes at most two Python calls


def _shown(text: str) -> str:
    """The start of *text*, for a detail."""
    return text[:80]


# ── Tokens ───────────────────────────────────────────────────────────────────

_WORD, _STRING, _NUMBER, _REGEX, _PUNCT = "word", "string", "number", "regex", "punct"

_SPACE_RE = re.compile(r"(?:\s|\ufeff|//[^\n\r\u2028\u2029]*|/\*.*?\*/)+", re.DOTALL)
_WORD_RE = re.compile(r"#?(?!\d)(?:\\u\{[\da-fA-F]+\}|\w|[$\\\u200c\u200d])+")
_NUMBER_RE = re.compile(r"0[xXbBoO][\da-fA-F_]+n?|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?n?")
_STRING_RE = re.compile(r"'((?:[^'\\\n\r]|\\(?:\r\n|.))*)'|\"((?:[^\"\\\n\r]|\\(?:\r\n|.))*)\"", re.DOTALL)
_TEMPLATE_TEXT_RE = re.compile(r"((?:[^`\\$]|\\.|\$(?!\{))*)(`|\$\{)", re.DOTALL)
_REGEX_RE = re.compile(r"/(?:[^/\\\[\n\r]|\\.|\[(?:[^\]\\\n\r]|\\.)*\])+/\w*")
_PUNCT_RE = re.compile(
    r">>>=|\.\.\.|===|!==|\*\*=|<<=|>>=|>>>|&&=|\|\|=|\?\?=|=>|==|!=|<=|>=|\+\+|--|&&|\|\||\?\?|\?\.(?!\d)"
    r"|\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<|>>|\*\*|[-+*/%&|^!~<>=?:;,.(){}\[\]@]")
_ESCAPE_RE = re.compile(r"\\(?:u\{([\da-fA-F]+)\}|u([\da-fA-F]{4})|x([\da-fA-F]{2})|(\r\n|.))", re.DOTALL)
_SIMPLE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f", "v": "\v", "0": "\0",
                   "\n": "", "\r\n": "", "\r": "", "\u2028": "", "\u2029": ""}
_CLOSERS = {")": "(", "]": "[", "}": "{"}
_ASSIGNMENTS = frozenset({"=", "+=", "-=", "*=", "/=", "%=", "**=", "<<=", ">>=", ">>>=", "&=", "|=", "^=",
                          "&&=", "||=", "??="})
# Words after which an operand follows, so a ``/`` starts a pattern and a line break ends nothing.
_OPERATOR_WORDS = frozenset({"return", "typeof", "case", "in", "of", "delete", "void", "instanceof", "new", "do",
                             "else", "throw", "yield", "await", "default", "extends"})
_CONDITION_WORDS = frozenset({"if", "while", "for", "with", "switch"})


@dataclass(slots=True)
class _Token:
    kind: str
    text: str           # decoded for a string, as written for a name
    after_newline: bool
    parent: int         # index of the bracket that encloses it, -1 at the top level
    pair: int = -1      # index of the matching bracket (a template with expressions pairs its backticks)


def _unescape(text: str) -> str:
    def decode(match: re.Match[str]) -> str:
        point = match[1] or match[2] or match[3]
        if point:
            if int(point, 16) > sys.maxunicode:
                raise _Stop(Unresolved.UNREADABLE, f"no such character: {_shown(match[0])}")
            return chr(int(point, 16))
        return _SIMPLE_ESCAPES.get(match[4], match[4])
    if "\\" not in text:
        return text
    # JavaScript may spell one character as two escapes (a UTF-16 pair).
    return _ESCAPE_RE.sub(decode, text).encode("utf-16", "surrogatepass").decode("utf-16", "replace")


class _Tokenizer:
    def __init__(self, source: str) -> None:
        self.source = source
        self.at = 0
        self.tokens: list[_Token] = []
        self.open: list[int] = []
        self.newline = False

    def run(self) -> list[_Token]:
        if self.source.startswith("#!"):
            self.at = len(self.source.split("\n", 1)[0])
        while True:
            space = _SPACE_RE.match(self.source, self.at)
            self.newline = bool(space and re.search(r"[\n\r\u2028\u2029]", space[0]))
            self.at = space.end() if space else self.at
            if self.at >= len(self.source):
                break
            if self.source.startswith("/*", self.at):
                raise self._unreadable("a comment is never closed")
            self._next()
        if self.open:
            raise self._unreadable("a bracket is never closed")
        return self.tokens

    def _unreadable(self, what: str) -> _Stop:
        line = self.source.count("\n", 0, self.at) + 1
        return _Stop(Unresolved.UNREADABLE, f"line {line}: {what}")

    def _add(self, kind: str, text: str, end: int) -> None:
        if len(self.tokens) >= MAX_TOKENS:
            raise _Stop(Unresolved.TOO_MUCH_WORK, f"it has more than {MAX_TOKENS} tokens")
        self.tokens.append(_Token(kind, text, self.newline, self.open[-1] if self.open else -1))
        self.at = end

    def _next(self) -> None:
        char = self.source[self.at]
        if char in "'\"":
            match = _STRING_RE.match(self.source, self.at)
            if not match:
                raise self._unreadable("a string is never closed")
            self._add(_STRING, _unescape(match[1] if match[1] is not None else match[2]), match.end())
        elif char == "`":
            self.at += 1
            self._template(first=True)
        elif match := _WORD_RE.match(self.source, self.at):
            self._add(_WORD, match[0], match.end())
        elif match := _NUMBER_RE.match(self.source, self.at):
            self._add(_NUMBER, match[0], match.end())
        elif char == "/" and self._operand_expected():
            match = _REGEX_RE.match(self.source, self.at)
            if not match:
                raise self._unreadable("a pattern is never closed")
            self._add(_REGEX, match[0], match.end())
        elif match := _PUNCT_RE.match(self.source, self.at):
            self._punctuator(match[0], match.end())
        else:
            raise self._unreadable(f"unexpected character {char!r}")

    def _template(self, *, first: bool) -> None:
        """Template text up to its end or its next ``${``, whose expression then becomes ordinary tokens."""
        match = _TEMPLATE_TEXT_RE.match(self.source, self.at)
        if not match:
            raise self._unreadable("a template is never closed")
        if first and match[2] == "`":
            self._add(_STRING, _unescape(match[1].replace("\r\n", "\n")), match.end())
            return
        if first:
            self._open("`", match.end())
        if match[2] == "`":
            self._close("`", match.end())
        else:
            self._open("${", match.end())

    def _punctuator(self, text: str, end: int) -> None:
        if text in ("(", "[", "{"):
            self._open(text, end)
        elif text == "}" and self.open and self.tokens[self.open[-1]].text == "${":
            self._close("${", end)
            self._template(first=False)
        elif text in _CLOSERS:
            self._close(_CLOSERS[text], end, text)
        else:
            self._add(_PUNCT, text, end)

    def _open(self, text: str, end: int) -> None:
        self._add(_PUNCT, text, end)
        self.open.append(len(self.tokens) - 1)

    def _close(self, opener: str, end: int, text: str = "") -> None:
        if not self.open or self.tokens[self.open[-1]].text != opener:
            raise self._unreadable("brackets do not match")
        start = self.open.pop()
        self.tokens[start].pair = len(self.tokens)
        self._add(_PUNCT, text or opener, end)
        self.tokens[-1].pair = start

    def _operand_expected(self) -> bool:
        """Whether a ``/`` here starts a pattern rather than a division."""
        if not self.tokens:
            return True
        last = self.tokens[-1]
        if last.kind == _WORD:
            return last.text in _OPERATOR_WORDS and not self._is_punct(len(self.tokens) - 2, ".", "?.")
        if last.kind != _PUNCT:
            return False
        if last.text == ")":
            before = self.tokens[last.pair - 1] if last.pair else None
            return before is not None and before.kind == _WORD and before.text in _CONDITION_WORDS
        if last.text == "}":
            return self._closes_block(last.pair)
        return last.text not in ("]", "++", "--") and not (last.text == "`" and last.pair >= 0)

    def _closes_block(self, start: int) -> bool:
        return start == 0 or self._is_punct(start - 1, ";", "{", "}", ")", "=>") or (
            self.tokens[start - 1].kind == _WORD and self.tokens[start - 1].text not in ("return", "default"))

    def _is_punct(self, index: int, *texts: str) -> bool:
        return index >= 0 and self.tokens[index].kind == _PUNCT and self.tokens[index].text in texts


def _tokenize(source: str) -> list[_Token]:
    return _Tokenizer(source).run()


# ── Following names ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Span:
    """The expression made of tokens ``start`` up to, not including, ``end``."""

    start: int
    end: int


_LONG = 1_000           # characters of a name that are looked at in about the time of one step
_OPAQUE = _Span(0, 0)   # a declaration without a readable value: a function, class, import or pattern


class _Module:
    """The top level of one module: its default export and what each name is bound to."""

    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.steps = 0
        self.words: dict[str, list[int]] = defaultdict(list)
        for index, token in enumerate(tokens):
            if token.kind == _WORD:
                self.words[_unescape(token.text)].append(index)
        self.top = list(self._level(0, len(tokens)))
        self.bindings: dict[str, tuple[int, _Span]] = {}     # the first one of each name; a later one is a write
        for name, at, value in self._declared(self.top):
            self.bindings.setdefault(name, (at, value))
        self.members: dict[tuple[str, str], str | _Stop] = {}
        # Every use of a name asks about the scopes around it, so each scope is worked out once.
        self.is_parameter_list = cache(self._is_parameter_list)
        self.parameters = cache(self._parameters)
        self.scope_names = cache(self._scope_names)
        self.arrow_scopes = cache(self._arrow_scopes)

    # Token helpers

    def _spend(self, steps: int) -> None:
        self.steps += steps
        if self.steps > WORK_BUDGET:
            raise _Stop(Unresolved.TOO_MUCH_WORK, f"it takes more than {WORK_BUDGET} steps")

    def _is(self, index: int, *texts: str) -> bool:
        """Whether the token at *index* is one of *texts*. Every search asks this, so it counts as a step. What takes
        time without asking it and can come back to the same tokens counts its own steps."""
        self._spend(1)
        return (0 <= index < len(self.tokens) and self.tokens[index].text in texts
                and self.tokens[index].kind in (_PUNCT, _WORD))

    def _level(self, start: int, end: int) -> Iterator[int]:
        """Token indexes from *start* to *end* that are not inside a nested bracket (openers included)."""
        while start < end:
            yield start
            start = self._after(start)

    def _after(self, index: int) -> int:
        """The index following the token at *index*, or following its whole bracket."""
        return max(index, self.tokens[index].pair) + 1

    def _before(self, index: int) -> int:
        """The index preceding the token at *index*, or preceding its whole bracket."""
        pair = self.tokens[index].pair
        return (min(index, pair) if pair >= 0 else index) - 1

    def _expression(self, start: int, limit: int, *, arrow_body: bool = False) -> _Span:
        """The expression that starts at *start*: to a ``,``, a ``;`` or the line break that ends it. The body of
        an arrow function also ends at the ``:`` of a choice around it."""
        at, choices = start, 0
        while at < limit and not self._is(at, ",", ";", ")", "]", "}"):
            if at > start and self.tokens[at].after_newline and self._ends_statement(at):
                break
            choices += self._is(at, "?") - self._is(at, ":")
            if arrow_body and choices < 0:
                break
            at = self._after(at)
        return _Span(start, at)

    def _ends_statement(self, at: int) -> bool:
        """Whether the line break before *at* ends the statement (automatic semicolon insertion)."""
        before, here = self.tokens[at - 1], self.tokens[at]
        if before.kind == _PUNCT and before.text not in (")", "]", "}", "`", "++", "--"):
            return False
        if before.kind == _WORD and before.text in _OPERATOR_WORDS and not self._is(at - 2, ".", "?."):
            return False
        if self._is(at - 1, "}") and self._is_arrow_block(before.pair):
            return not self._is(at, ":")                     # nothing can call or continue such a function
        if here.kind == _PUNCT:
            return here.text in ("{", "++", "--", "@", "!", "~")
        return not (here.kind == _WORD and here.text in ("in", "instanceof"))

    def _is_arrow_block(self, opener: int) -> bool:
        return self._is(opener, "{") and self._is(opener - 1, "=>")

    # Declarations

    def _declared(self, indexes: list[int]) -> Iterator[tuple[str, int, _Span]]:
        """``(name, index, value)`` for every declaration among *indexes* (one nesting level)."""
        for at in indexes:
            token = self.tokens[at]
            if token.kind != _WORD or self._is(at - 1, ".", "?."):
                continue
            if token.text in ("const", "let", "var"):
                yield from self._declarators(at + 1)
            elif token.text in ("function", "class") and self._starts_statement(at):
                name = at + 2 if self._is(at + 1, "*") else at + 1
                if name < len(self.tokens) and self.tokens[name].kind == _WORD:
                    yield self.tokens[name].text, name, _OPAQUE
            elif token.text == "import" and token.parent < 0 and not self._is(at + 1, "(", "."):
                end = self._expression_list_end(at + 1)
                yield from ((self.tokens[i].text, i, _OPAQUE) for i in range(at + 1, end)
                            if self.tokens[i].kind == _WORD)

    def _starts_statement(self, at: int) -> bool:
        """Whether the ``function`` or ``class`` at *at* is a declaration. An expression names only itself."""
        if self._is(at - 1, "async"):
            at -= 1
        return at == 0 or self._is(at - 1, ";", "{", "}", "export", "default") or (
            self.tokens[at].after_newline and self._ends_statement(at))

    def _expression_list_end(self, start: int) -> int:
        while start < len(self.tokens) and self.tokens[start].kind != _STRING and not self._is(start, ";"):
            start += 1
        return start

    def _declarators(self, at: int) -> Iterator[tuple[str, int, _Span]]:
        size = len(self.tokens)
        while at < size:
            target, after = at, self._after(at)
            value = self._expression(after + 1, size) if self._is(after, "=") else _OPAQUE
            if self.tokens[target].kind == _WORD:
                yield self.tokens[target].text, target, value
            else:
                yield from ((name, i, _OPAQUE) for name, i in self._targets(target + 1, after - 1))
            at = value.end if value is not _OPAQUE else after
            if not self._is(at, ","):
                return
            at += 1

    def _targets(self, start: int, end: int) -> Iterator[tuple[str, int]]:
        """``(name, index)`` for each name a parameter list or pattern binds; keys and default values are not."""
        left = [(start, end)]                                # the rest of each pattern around the current entry
        while left:
            start, end = left.pop()
            if start >= end:
                continue
            stop = self._entry_end(start, end)
            left.append((stop + 1, end))
            at = start + 1 if self._is(start, "...") else start
            if at < stop and self._is(self._after(at), ":"):
                at = self._after(at) + 1
            if at < stop and self._is(at, "[", "{"):
                left.append((at + 1, self.tokens[at].pair))
            elif at < stop and self.tokens[at].kind == _WORD:
                yield self.tokens[at].text, at

    # The default export

    def default_export(self) -> _Span:
        found = []
        for at in self.top:
            if not self._is(at, "export") or self._is(at - 1, "."):
                continue
            if self._is(at + 1, "default"):
                found.append(self._expression(at + 2, len(self.tokens)))
            elif self._is(at + 1, "{"):
                found.extend(self._listed_default(at + 1))
        if not found:
            raise _Stop(Unresolved.NOT_FOUND, "the file has no default export")
        if len(found) > 1:
            raise _Stop(Unresolved.SEVERAL, "the file has more than one default export")
        return found[0]

    def _listed_default(self, start: int) -> Iterator[_Span]:
        """``export { x as default }`` (or a bare ``default``, which only a re-export can list)."""
        end = self.tokens[start].pair
        for at in range(start + 1, end):
            if self.tokens[at].text == "default" and (self._is(at + 1, ",") or at + 1 == end):
                if self._is(end + 1, "from"):
                    raise _Stop(Unresolved.COMPUTED, "the default export comes from another module")
                yield _Span(at - 2, at - 1)

    # Values. *depth* counts the values around the current one.

    def string(self, span: _Span, depth: int) -> str:
        """The string *span* always evaluates to."""
        self._check_depth(depth)
        span = self._unwrapped(span)
        first = self.tokens[span.start] if span.start < span.end else None
        if first is not None and span.end == span.start + 1:
            if first.kind == _STRING:
                return first.text
            if first.kind == _WORD:
                return self.string(self._binding(span.start), depth + 1)
        if first is not None and self._is(span.start, "`") and first.pair == span.end - 1:
            raise _Stop(Unresolved.TEMPLATE, f"template with expressions: {self._text(span)}")
        owner = self._member_access(span)
        if owner is not None:
            return self.member(owner, self.tokens[span.end - 1].text, depth + 1)
        raise _Stop(Unresolved.COMPUTED, f"not a string literal: {self._text(span)}")

    def member(self, span: _Span, name: str, depth: int) -> str:
        """The string held by property *name* of the object *span* evaluates to."""
        self._check_depth(depth)
        span = self._unwrapped(span)
        if self._is(span.start, "{") and self.tokens[span.start].pair == span.end - 1:
            return self._property(span, name, depth + 1)
        if span.end == span.start + 1 and self.tokens[span.start].kind == _WORD:
            holder = self.tokens[span.start].text
            value = self._binding(span.start)
            self._refuse_other_uses(holder, span.start)
            if (holder, name) not in self.members:           # looked up once, however often the object is spread
                try:
                    self.members[holder, name] = self.member(value, name, depth + 1)
                except _Stop as stop:
                    self.members[holder, name] = stop
            found = self.members[holder, name]
            if isinstance(found, _Stop):
                raise found.with_traceback(None)
            return found
        raise _Stop(Unresolved.COMPUTED, f"not an object literal: {self._text(span)}")

    def _check_depth(self, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise RecursionError

    def _unwrapped(self, span: _Span) -> _Span:
        """*span* without enclosing parentheses or an ``Object.freeze``, which returns its argument."""
        while span.end - span.start > 1 and self._is(span.end - 1, ")"):
            start = self.tokens[span.end - 1].pair
            inner = _Span(start + 1, span.end - 1)
            is_freeze = (start == span.start + 3 and self._is(span.start, "Object") and self._is(span.start + 1, ".")
                         and self._is(span.start + 2, "freeze") and not self._is_replaced("Object"))
            if (start > span.start and not is_freeze) or self._expression(*_ends(inner)) != inner:
                break
            span = inner
        return span

    def _member_access(self, span: _Span) -> _Span | None:
        is_access = (span.end - span.start >= 3 and self._is(span.end - 2, ".")
                     and self.tokens[span.end - 1].kind == _WORD)
        return _Span(span.start, span.end - 2) if is_access else None

    def _text(self, span: _Span) -> str:
        shown = " ".join(_shown(token.text) for token in self.tokens[span.start:min(span.end, span.start + 12)])
        return _shown(shown) or "nothing"

    # Object literals

    def _property(self, span: _Span, name: str, depth: int) -> str:
        """Property *name* of an object literal. Later entries win, as they do at run time."""
        found: str | _Stop = _NoMember(name)
        at, end = span.start + 1, span.end - 1
        while at < end:
            stop = self._entry_end(at, end)
            try:
                if self._is(at, "..."):
                    found = self.member(_Span(at + 1, stop), name, depth)
                elif self._entry_key(at, stop, depth) == name:
                    found = self._entry_value(at, stop, depth)
            except _NoMember as missing:
                if not self._is(at, "..."):                  # what the entry refers to is missing, not the entry
                    found = _Stop(missing.reason, missing.detail)
            except _Stop as unknown:
                found = unknown
            at = stop + 1
        if isinstance(found, _Stop):
            raise found
        return found

    def _entry_end(self, at: int, end: int) -> int:
        return next((i for i in self._level(at, end) if self._is(i, ",")), end)

    def _entry_key(self, at: int, stop: int, depth: int) -> str:
        while at + 1 < stop and (self._is(at, "*") or (
                self._is(at, "get", "set", "async") and not self._is(at + 1, ":", "(", ","))):
            at += 1
        if self._is(at, "["):
            return self.string(_Span(at + 1, self.tokens[at].pair), depth)
        key = self.tokens[at].text
        self._spend(len(key) // _LONG)
        if self.tokens[at].kind == _WORD and "\\" in key:
            raise _Stop(Unresolved.COMPUTED, f"a key is written with an escape: {_shown(key)}")
        return key

    def _entry_value(self, at: int, stop: int, depth: int) -> str:
        after_key = self._after(at)
        if stop == at + 1:
            return self.string(_Span(at, stop), depth)
        if self._is(after_key, ":"):
            return self.string(_Span(after_key + 1, stop), depth)
        raise _Stop(Unresolved.COMPUTED, f"the property is a method: {self._text(_Span(at, stop))}")

    # What a name is bound to

    def _binding(self, read_at: int) -> _Span:
        """The one value the top-level name read at *read_at* ever has. It stands before that place, so following names
        only leads backwards and always ends."""
        name = self.tokens[read_at].text
        self._spend(len(name) // _LONG)
        if "\\" in name:
            raise _Stop(Unresolved.COMPUTED, f"a name is written with an escape: {_shown(name)}")
        declared_at, value = self.bindings.get(name, (-1, _OPAQUE))
        if value is _OPAQUE:
            raise _Stop(Unresolved.COMPUTED, f"{_shown(name)} is not a top-level constant with a value")
        if read_at < value.end and not self._is_exported_name(read_at):
            raise _Stop(Unresolved.COMPUTED, f"{_shown(name)} is read before it has its value")
        if any(at != declared_at and self._is_written(at) and not self._is_shadowed(name, at)
               for at in self.words[name]):
            raise _Stop(Unresolved.SEVERAL, f"{_shown(name)} is assigned more than once")
        return value

    def _is_exported_name(self, at: int) -> bool:
        """Whether *at* is in an ``export { ... }`` list, which may stand before the declarations it names."""
        opener = self.tokens[at].parent
        return self._is(opener, "{") and self._is(opener - 1, "export")

    def _is_written(self, at: int) -> bool:
        if self._is(at - 1, ".", "?.") or self._is(at + 1, ".", "?.", "[") or self._is_key(at):
            return False
        return self._is_target(at, at + 1)

    def _is_replaced(self, name: str) -> bool:
        """Whether the file gives the built-in *name* a meaning of its own."""
        return name in self.bindings or any(map(self._is_written, self.words[name]))

    def _is_target(self, start: int, end: int) -> bool:
        """Whether something is assigned to the name or property at tokens *start* up to *end*."""
        start, end = self._with_parentheses(start, end)
        if self._is(end, *_ASSIGNMENTS, "++", "--") or self._is(start - 1, "++", "--"):
            return True
        if self._is(end, "of", "in") and self._is(start - 1, "(", "var"):
            return True
        for opener in self._enclosing(start):
            after = self.tokens[opener].pair + 1
            if self._is(opener, "[", "{") and (
                    self._is(after, "=") or (self._is(after, "of", "in") and self._is(opener - 1, "(", "var"))):
                return True
        return False

    def _with_parentheses(self, start: int, end: int) -> tuple[int, int]:
        """Tokens *start* up to *end* with the parentheses that only group them."""
        while self._is(start - 1, "(") and self._is(end, ")") and not self._is_call(start - 1):
            start, end = start - 1, end + 1
        return start, end

    def _is_call(self, opener: int) -> bool:
        """Whether the ``(`` at *opener* follows something it calls (or a condition word)."""
        before = self.tokens[opener - 1] if opener else None
        return before is not None and (before.text in (")", "]", "?.") if before.kind == _PUNCT
                                       else before.text not in _OPERATOR_WORDS)

    def _refuse_other_uses(self, holder: str, followed: int) -> None:
        """Stop when a use of the object *holder*, other than the one at *followed*, could change it."""
        for at in self.words[holder]:
            if at in (followed, self.bindings[holder][0]) or self._is_shadowed(holder, at):
                continue
            use = self._changing_use(at)
            if use:
                shown = self._text(_Span(max(at - 3, 0), min(at + 5, len(self.tokens))))
                raise _Stop(Unresolved.COMPUTED, f"{_shown(holder)} {use}: {shown}")

    def _changing_use(self, at: int) -> str | None:
        """What the use of an object's name at *at* does that could change the object, if anything."""
        if self._is(at - 1, ".", "?.") or self._is_key(at):
            return None                                      # the same word, but not this name
        opener = self.tokens[at].parent
        is_copy = self._is(at - 1, "...") and self._is(at + 1, ",", "}")
        if self._is_exported_name(at) or (self._is(opener, "{") and is_copy):
            return None                                      # an export list, or a copy of the properties
        if self._is(at + 1, "["):
            end = self._after(at + 1)
        elif self._is(at + 1, ".", "?.") and at + 2 < len(self.tokens):
            end = self._after(at + 2)
        elif self._is(opener, "(") and self._is_call(opener):
            return "is handed to a call"
        else:
            return "is used under another name or as a value"
        if self._is_target(at, end):
            return "is changed after it is declared"
        at, end = self._with_parentheses(at, end)
        if self._is(at - 1, "delete"):
            return "loses a property"
        is_tag = end < len(self.tokens) and self.tokens[end].kind == _STRING
        if is_tag or self._is(end, "(", "`") or (self._is(end, "?.") and self._is(end + 1, "(")):
            return "has a method called, which may change it"
        return None

    def _is_key(self, at: int) -> bool:
        """Whether the word at *at* names a property or method of the literal or class around it."""
        if not self._is(self.tokens[at].parent, "{"):
            return False
        if self._is(at + 1, "("):
            return self._is(self._after(at + 1), "{")
        return self._is(at + 1, ":") and self._is(at - 1, "{", ",")

    # Scopes

    def _enclosing(self, at: int) -> Iterator[int]:
        """The openers of every bracket around *at*, innermost first."""
        while (at := self.tokens[at].parent) >= 0:
            yield at

    def _is_shadowed(self, name: str, at: int) -> bool:
        """Whether *name* at *at* belongs to an inner scope, so it is not the top-level one."""
        if self._is(at + 1, "=>"):
            return True
        inside = at
        for opener in self._enclosing(at):
            if self.is_parameter_list(opener) and name in self.parameters(opener):
                return True
            if name in self._arrow_parameters(inside):
                return True
            if self._is(opener, "{") and name in self.scope_names(opener):
                return True
            inside = opener
        return name in self._arrow_parameters(inside)

    def _is_parameter_list(self, opener: int) -> bool:
        after = self.tokens[opener].pair + 1
        if not self._is(opener, "(") or self._is(after, "=>"):
            return self._is(opener, "(")
        if not self._is(after, "{") or self._is(opener - 1, *_CONDITION_WORDS, "await"):
            return False
        if self._follows_function(opener) or self._is_catch(after):
            return True
        # Left are methods, and two calls that also stand before a brace: one on the line before a block, and
        # one that gives a class its base.
        return not self.tokens[after].after_newline and not self._is_in_heritage(opener)

    def _follows_function(self, opener: int) -> bool:
        """Whether ``function``, with its optional ``*`` and name, stands right before *opener*."""
        at = opener - 1
        if self.tokens[at].kind == _WORD and not self._is(at, "function"):
            at -= 1
        if self._is(at, "*"):
            at -= 1
        return self._is(at, "function") and not self._is(at - 1, ".", "?.")

    def _is_in_heritage(self, opener: int) -> bool:
        """Whether an ``extends`` stands before *opener* in the same statement or list entry."""
        at = opener - 1
        while at > self.tokens[opener].parent and not self._is(at, ",", ";"):
            if self._is(at, "extends"):
                return True
            at = self._before(at)
        return False

    def _is_catch(self, opener: int) -> bool:
        """Whether the ``{`` at *opener* starts the block of a ``catch`` with a parameter."""
        if not self._is(opener, "{") or not self._is(opener - 1, ")"):
            return False
        word = self.tokens[opener - 1].pair - 1
        return self._is(word, "catch") and not self._is(word - 1, ".", "?.")

    def _is_function_body(self, opener: int) -> bool:
        return self._is_arrow_block(opener) or (
            self._is(opener, "{") and self._is(opener - 1, ")") and not self._is_catch(opener)
            and self.is_parameter_list(self.tokens[opener - 1].pair))

    def _parameters(self, opener: int) -> set[str]:
        return {name for name, _ in self._targets(opener + 1, self.tokens[opener].pair)}

    def _arrow_parameters(self, inside: int) -> frozenset[str]:
        """Parameters of the arrow functions without braces whose body holds *inside*."""
        return self.arrow_scopes(self.tokens[inside].parent).get(inside, frozenset())

    def _arrow_scopes(self, parent: int) -> dict[int, frozenset[str]]:
        """:meth:`_arrow_parameters` of every token right inside the bracket *parent* that has any."""
        scopes: dict[int, frozenset[str]] = {}
        arrows: list[tuple[int, set[str]]] = []              # where each body ends, and its parameters
        names: frozenset[str] = frozenset()
        for at in self._level(parent + 1, self.tokens[parent].pair if parent >= 0 else len(self.tokens)):
            held = [arrow for arrow in arrows if arrow[0] > at]    # counted: the search for each end passed *at* too
            if len(held) < len(arrows):
                arrows, names = held, frozenset().union(*(own for _, own in held))
            if names:
                scopes[at] = names
            if self._is(at, "=>"):
                own = self._parameters_before(at)
                arrows.append((self._expression(at + 1, len(self.tokens), arrow_body=True).end, own))
                names |= own
                self._spend(sum(len(held_names) for _, held_names in arrows))   # copied here, and where one ends
        return scopes

    def _parameters_before(self, end: int) -> set[str]:
        """The parameter names that end right before *end*: ``(a, b)`` or a bare ``a``."""
        last = end - 1
        if not self._is(last, ")"):
            return {self.tokens[last].text}
        return self.parameters(self.tokens[last].pair)

    def _scope_names(self, opener: int) -> set[str]:
        """Names the block or function body at *opener* declares, with the function's parameters."""
        end = self.tokens[opener].pair
        names: set[str] = set()
        is_function = self._is_function_body(opener)
        if is_function or self._is_catch(opener):
            names |= self._parameters_before(opener - 1 if self._is(opener - 1, "=>") else opener)
        if is_function:                                      # a ``var`` in a ``catch`` belongs to the scope outside
            names |= self._function_vars(opener + 1, end)
        level = [i for i in self._level(opener + 1, end) if is_function or not self._is(i, "var")]
        return names | {name for name, _, _ in self._declared(level)}

    def _function_vars(self, start: int, end: int) -> set[str]:
        """``var`` names anywhere in a function body, nested functions left out."""
        names: set[str] = set()
        at = start
        while at < end:
            if self._is_function_body(at):
                at = self._after(at)
                continue
            if self._is(at, "var") and not self._is(at - 1, "."):
                names |= {name for name, _, _ in self._declarators(at + 1)}
            at += 1
        return names


def _ends(span: _Span) -> tuple[int, int]:
    return span.start, span.end
