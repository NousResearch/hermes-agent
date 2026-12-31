"""Passes that build detection variants from one text, for :mod:`approval.detection.patterns`.

Run on the quote-preserving text for the shell's reading, and on the escape-stripped text for the
reading of shells that take a backslash literally.
"""

import bisect

from approval.detection.grep_spans import _grep_safe_detection_variant


def payload_variants(source: str, eval_depth: int, capped: list[str] | None):
    """The payloads *source*'s program-bearing options and `eval`s run, nested ones included, each as is
    and with its command starts marked: a payload may start with an option-looking program and then
    invoke a hardline command after a separator."""
    from approval.detection.patterns import _mark_command_starts, _nested_payloads

    pending = [(source, eval_depth)]
    seen: set[str] = set()
    while pending:
        source, depth = pending.pop()
        for payload, payload_depth in _nested_payloads(source, depth, capped):
            if payload not in seen:
                seen.add(payload)
                yield payload
                yield _mark_command_starts(payload)
                pending.append((payload, payload_depth))


def _spliced_command_words(text: str, command_words):
    """``(spliced text, edits)`` with *text*'s command words deobfuscated, one per nesting level.

    Quoting/escaping can spell an executable in pieces (r\\m, r''m). Keep that deobfuscation scoped
    to command words so arguments don't false-positive.
    One variant with EVERY command word deobfuscated, not one full-length variant per word: a heredoc
    body of quoted lines has hundreds of quoted command words, and per-word variants made both
    detection passes O(words * len) — minutes of GIL-held regex on a 15 KB command (#113535).
    Spans arrive out of order (loop/conditional bodies after their keywords) and can nest (a
    backtick word and the command inside it), so apply them sorted; spans overlapping an applied
    one wait for the next round, one combined variant per nesting level."""
    from approval.detection.patterns import _deobfuscate_shell_word_for_detection, _splice

    pending = sorted(
        ((word_start, word_end, deobfuscated)
         for word_start, word_end, word in command_words
         if (deobfuscated := _deobfuscate_shell_word_for_detection(word)) and deobfuscated != word),
        key=lambda span: span[:2],
    )
    while pending:
        applied, carry, cursor = [], [], 0
        for span in pending:
            if span[0] < cursor:
                carry.append(span)
            else:
                applied.append(span)
                cursor = span[1]
        yield _splice(text, applied), applied
        pending = carry


def command_word_variants(preserved: str, command_words):
    """*preserved* (escapes intact) with its command words deobfuscated, without and with its command
    starts marked, then normalized."""
    from approval.detection.patterns import _command_start_offsets, _normalize_command_for_detection, _splice
    from approval.detection.wrappers import literal_heredoc_bodies

    start_offsets: list[int] | None = None
    for spliced, applied in _spliced_command_words(preserved, command_words):
        yield _normalize_command_for_detection(spliced)
        if start_offsets is None:
            # A dequoted verb after a separator (`ls; "reboot"`) reaches _CMDPOS only once its start is marked; not
            # inside a quoted-delimiter heredoc fed to a non-shell (that body is literal data).
            start_offsets = _command_start_offsets(preserved, skip=literal_heredoc_bodies(preserved))
        # Splice start markers from `preserved` rather than re-lexing `spliced`, whose dequoted
        # words can end in `\` or `"`.
        applied_starts = [a for a, _, _ in applied]
        start_edits = [
            (o, o, " \n") for o in start_offsets
            if not ((k := bisect.bisect_left(applied_starts, o) - 1) >= 0 and o < applied[k][1])
        ]
        merged = sorted([*applied, *start_edits], key=lambda edit: (edit[0], edit[1]))
        yield _normalize_command_for_detection(_splice(preserved, merged))


def escape_stripped_variants(text: str, eval_depth: int, capped: list[str] | None):
    """The passes over *text*, a normalized command: its dropped escapes leave the quotes as cmd and
    PowerShell, which take a backslash literally, see them. The ``&`` of
    ``cmd /c "dir \\"logs\\\\\\" & shutdown /s /t 0"`` is unquoted for cmd."""
    from approval.detection.patterns import _iter_shell_command_word_spans, _mark_command_starts
    from approval.detection.wrappers import literal_heredoc_bodies

    yield _mark_command_starts(_grep_safe_detection_variant(text)[0])
    yield from payload_variants(text, eval_depth, capped)
    if not capped:
        for spliced, _ in _spliced_command_words(text, _iter_shell_command_word_spans(text)):
            yield spliced
            # Re-lexed: dequoting a word can also drop the shell's own closing quote (`"dir "x; y" | z"`).
            yield _mark_command_starts(spliced, skip=literal_heredoc_bodies(spliced))
