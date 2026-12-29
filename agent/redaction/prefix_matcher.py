"""Compile the key-prefix patterns of ``agent.redact`` into the two alternations it scans with."""

import functools
import re

from agent.redact_control_split import _iter_with_swallowed


def _last_char_class(pattern: str) -> "str | None":
    """Text of the last ``[...]`` class in ``pattern`` (escape-aware), or None.

    For the built-in shape ``<literal prefix><body class><quantifier>`` this is the
    pattern's body class.
    """
    last = None
    i = 0
    while i < len(pattern):
        if pattern[i] == "\\":
            i += 2
            continue
        if pattern[i] == "[":
            j = i + 1
            if pattern[j:j + 1] == "^":
                j += 1
            if pattern[j:j + 1] == "]":  # a leading "]" is literal
                j += 1
            while j < len(pattern) and pattern[j] != "]":
                j += 2 if pattern[j] == "\\" else 1
            last = pattern[i:j + 1]
            i = j + 1
            continue
        i += 1
    return last


def _trailing_guard(pattern: str) -> str:
    """Lookahead ending ``pattern``: reject a following alphanumeric (word boundary), and ``_``/``-``
    only when the pattern's body class admits them. Never stricter than the shared guard, so a
    plugin pattern whose last class is a delimiter check (``(?=[\\s.,])``) still matches."""
    body_class = _last_char_class(pattern)
    try:  # a "[" inside a (?#...) comment is no class: fall back to the shared guard
        seps = "".join(c for c in "_-" if re.fullmatch(body_class, c)) if body_class else None
    except re.error:
        seps = None
    return r"(?![A-Za-z0-9_-])" if seps is None else f"(?![A-Za-z0-9{seps}])"


# An escape that stands for a separator ends the text before a key like the separator itself: ``%22``,
# ``\\u0022`` or a JSON-escaped line break (backslash + ``n``) in front of a key. Escapes of letters, digits
# and ``_`` do not count (``Gda\\u0144sk-…`` is a word), and neither does an escaped ``-`` (``2D``): a
# literal ``-`` before a key is no boundary for _PREFIX_RE either. ``20xx`` is General Punctuation.
# A backslash + letter is also how a Windows path reads (``C:\\projects\\tsk-build-scripts``), so there
# only a random-looking body is masked, the rule for a key glued to other text. No capture group is
# added: a plugin pattern may name or number its own.
# Random-looking also covers what the long-run test of that rule cannot see: a UUID body (Langfuse
# ``sk-lf-<uuid>``, Context7) and the prefixes whose random bodies are cut into short parts by ``-``/``_``.
# None of them reads as a path component after one of ``n r t b f v``.
_UUID_RE = re.compile(r"[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}")
_SEGMENTED_PREFIXES = ("GOCSPX-", "ya29.", "1//0", "glpat-")
_ESCAPED_SEP = r"(?:[01][0-9a-fA-F]|2[0-9a-cA-CeEfF]|3[a-fA-F]|40|5[b-eB-E]|60|7[b-fB-F])"
# An escaped ESC and its colour code (``\\u001b[32m``) are one boundary: the code ends in a letter. Every
# branch starts with a literal ``\\`` or ``%`` (no group around the ESC forms), or the scan loses its
# first-character skip and takes three times as long on text full of escapes.
_CSI = r"\[[0-?]*[ -/]*[@-~]"
_ESCAPED_BOUNDARY = (rf"(?:\\u001[bB]{_CSI}|\\x1[bB]{_CSI}|\\U0000001[bB]{_CSI}|%1[bB]{_CSI}"
                     rf"|\\[nrtbfv]|%{_ESCAPED_SEP}|\\x{_ESCAPED_SEP}|\\u(?:00{_ESCAPED_SEP}|20[0-6][0-9a-fA-F])"
                     rf"|\\U0000(?:00{_ESCAPED_SEP}|20[0-6][0-9a-fA-F]))")
_SUB_LEFT_EDGE = r"(?<![A-Za-z0-9])"


def _compile_prefix_matcher(patterns: list) -> re.Pattern[str]:
    # Each branch gets its own guard (_trailing_guard): a following alphanumeric always
    # blocks, ``_``/``-`` only when the body class admits them. The old shared
    # ``(?![A-Za-z0-9_-])`` failed ``ghp_…[A-Za-z0-9]{10,}`` at the body's end and at every
    # backtrack step, so a token followed by ``_``/``-`` was missed and shipped in cleartext
    # (#142852). A pattern without a ``[...]`` class falls back to the shared class.
    return re.compile(r"(?<![A-Za-z0-9_-])(" + "|".join(f"(?:{p}){_trailing_guard(p)}" for p in patterns) + r")")


def _compile_prefix_sub_matcher(patterns: list) -> re.Pattern[str]:
    """_PREFIX_RE for the masking pass, also admitting a key glued to an identifier by ``-``/``_``
    (``backup-sk-…``, ``x-ghp_…``), which _PREFIX_RE rejects so ``scikit-learn`` stays whole. One
    fixed-width lookbehind keeps main's single scan; _is_glued_identifier keeps a glued match unless
    its body is opaque, so ``backup-sk-learn`` stays whole too (#147240)."""
    # Branches grouped by their literal first char (every pattern opens on one, see
    # register_redaction_patterns): admitting ``-``/``_`` before a key makes every separator a
    # candidate, and a flat 60-way alternation per candidate doubled the cost of a ``_ghp_`` flood.
    # Groups are disjoint by first char, so leftmost-first match order is unchanged.
    by_first: dict = {}
    for pattern in patterns:
        by_first.setdefault(pattern[0], []).append(f"(?:{pattern[1:]}){_trailing_guard(pattern)}")
    body = "|".join(f"{re.escape(c)}(?:{'|'.join(rest)})" for c, rest in by_first.items())
    return re.compile(_SUB_LEFT_EDGE + "(" + body + r")")


@functools.lru_cache(maxsize=4)
def _after_escape_matcher(sub_re: re.Pattern[str]) -> re.Pattern[str]:
    """*sub_re* (from _compile_prefix_sub_matcher) with an escaped separator as its left edge. Its own pattern,
    so the scan stops only at a ``\\`` or ``%`` and the two main matchers keep their one-character edge."""
    return re.compile(_ESCAPED_BOUNDARY + sub_re.pattern.removeprefix(_SUB_LEFT_EDGE))


def key_spans_after_escapes(text: str, sub_re: re.Pattern[str], is_opaque) -> list:
    """``(start, end, True)`` of every *sub_re* key that directly follows an escaped separator; the escape is not
    in the span. After a backslash + letter only a key that looks random counts: ``is_opaque(key)``, a UUID body
    or a segmented prefix.

    The caller masks these together with the keys at plain boundaries (mask_prefix_matches), all found on the
    same text. Masking one kind first cuts keys of the other: the plain pass takes only the ``fc-`` part of
    ``%22glpat-a-fc-…``, and a key masked here inside an ``xoxd-`` cookie (its body admits ``%``) ends that
    cookie's match at the mask and leaves its tail readable."""
    if "\\" not in text and "%" not in text:
        return []
    pattern = _after_escape_matcher(sub_re)

    def is_path_word(m: re.Match[str]) -> bool:
        key = m.group(1)
        return (m.start(1) - m.start() == 2  # 2: backslash + letter
                and not (is_opaque(key) or key.startswith(_SEGMENTED_PREFIXES) or _UUID_RE.search(key)))

    spans = []
    for m in _iter_with_swallowed(pattern, text):
        if not is_path_word(m):
            spans.append((m.start(1), m.end(1), True))
            continue
        # A word-like match can run on through keys after a percent escape (``\\nxoxd-learn-foo%22<key>``).
        pos = m.start(1) + 1
        while ((inner := pattern.search(text, pos)) is not None and inner.start(1) < m.end(1)
               and not is_path_word(inner)):
            spans.append((inner.start(1), inner.end(1), True))
            pos = inner.end(1)
    return spans
