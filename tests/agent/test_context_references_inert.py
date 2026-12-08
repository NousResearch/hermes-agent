"""``inert_references`` is the one way text the sender did not write joins their message without a live
``@`` reference: whatever the parser reads (built-in kinds and any plugin kind) must not survive it."""

from __future__ import annotations

import random
import time

import pytest

from agent.context_references import (
    ContextCompletionItem,
    ContextReferenceProvider,
    _context_reference_providers,
    inert_references,
    parse_context_references,
    register_context_reference_provider,
)


class _Provider(ContextReferenceProvider):
    description = "probe"

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix

    async def autocomplete(self, query: str, *, limit: int = 10) -> list[ContextCompletionItem]:
        return []

    async def expand(self, target: str) -> str | None:
        return "expanded"


@pytest.fixture(autouse=True)
def _plugin_kinds():
    _context_reference_providers.clear()
    for prefix in ("jira", "x-y", "a_b", "z9", "diff-pr"):
        register_context_reference_provider(_Provider(prefix))
    yield
    _context_reference_providers.clear()


FORMS = [
    "@file:notes.txt", "@file:notes.txt:2-4", '@file:"a b.txt"', "@file:`a b`:3", "@file:'a b'", "@folder:src",
    "@git:3", "@url:https://example.com", "@diff", "@staged", "(@diff)", "x.@staged!", "line\n@file:x",
    ",@file:x", "**@file:x**", "[@folder:y]", "@jira:ABC-1", "@x-y:1", "@a_b:2", "@z9:3", "@@file:x",
    "\u200b@file:x", "@file:", "@jira:", "@file:@diff", "@file:@/../notes.txt",
]
_ALPHABET = "@:`\"' /._-\n" + "fileoldrgtuxdsajz9" + "\u200b\uff20\u00e9"


def _fuzz(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(_ALPHABET) for _ in range(rng.randint(1, 14))) for _ in range(n)]


def test_nothing_the_parser_reads_survives():
    for text in FORMS + _fuzz(20000, 7):
        assert parse_context_references(inert_references(text)) == [], text


def _overlapping(text: str, span: tuple[int, int]) -> list[str]:
    start, end = span
    return [r.raw for r in parse_context_references(text) if r.start < end and start < r.end]


@pytest.mark.parametrize("before, inserted, after", [
    ("hey ", "@file:", "@/../notes.txt"),  # two adjacent member names
    ("hey @file:", "@/../notes.txt", ""),  # the sender's prefix, a member's target
    ("hey ", "@file", ":notes.txt"),  # a member's name, the sender's tail
    ("", "@jira:", "X-1"),
    ("see @fil", "e:notes.txt", ""),
    ("see @diff-pr:", "@notes", ""),  # a plugin kind that starts like @diff
])
def test_text_spliced_in_never_completes_a_reference(before, inserted, after):
    """Neutralising the spliced text alone is not enough: the reference can start or end in the
    sender's words around it. Every reference touching the spliced span goes inert."""
    span = (len(before), len(before) + len(inserted))
    out = inert_references(before + inserted + after, within=[span])
    assert _overlapping(out, span) == []


def test_spliced_fuzz_never_leaves_a_reference_touching_the_span():
    rng = random.Random(11)
    frags = FORMS + _fuzz(400, 3)
    for _ in range(20000):
        before, inserted, after = (rng.choice(frags) for _ in range(3))
        span = (len(before), len(before) + len(inserted))
        out = inert_references(before + inserted + after, within=[span])
        assert _overlapping(out, span) == [], (before, inserted, after, out)


def test_the_senders_own_reference_beside_spliced_text_stays_live():
    text = "read @file:mine.txt and ask @Bob"
    out = inert_references(text, within=[(text.index("@Bob"), len(text))])
    assert out == text
    assert [r.raw for r in parse_context_references(out)] == ["@file:mine.txt"]
    text = "see @diff:@Bob"  # the parser reads only ``@diff`` here, which the name does not touch
    assert inert_references(text, within=[(text.index("@Bob"), len(text))]) == text


@pytest.mark.parametrize("text", ["ada@example.com", "@Alice Example", "@alice", "@bob: hi", "ping @diffie",
                                  "https://x.example/@user", "@here"])
def test_ordinary_at_signs_are_left_alone(text):
    assert inert_references(text) == text


@pytest.mark.parametrize("within", [None, [], [(0, 1)], [(5, 6), (150_000, 150_010)]])
def test_one_long_run_of_starts_is_scanned_once(within):
    """Adapters run this on the gateway's event loop over text up to an inlined 100 KB file. A run of
    nested starts (``@a:@a:…``) must cost one pass, not a rescan of the rest of the run per ``@``:
    quadratic, this input took tens of seconds."""
    text = "@a:" * 100_000 + " @file:x.txt " + "@a:" * 1000
    started = time.perf_counter()
    out = inert_references(text, within=within)
    assert time.perf_counter() - started < 2
    assert len(out) == len(text)
    if within is None:
        assert parse_context_references(out) == []
    else:  # the sender's own reference touches no span
        assert "@file:x.txt" in out
