"""Which providers answered when an explicit model refresh asked them for their list.

A failed listing falls back to a saved or curated one, so the rows alone cannot tell "nothing new" from
"the server is off". Code that sends the request notes the result; outside a refresh a note does nothing.
A provider that is not asked (no listing endpoint, discovery off, pinned models) leaves no note."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterable, Literal

_answers: ContextVar[dict[str, bool] | None] = ContextVar("catalog_answers", default=None)
_ENDPOINT = "endpoint:"


@contextmanager
def collect_catalog_answers():
    token = _answers.set({})
    try:
        yield _answers.get()
    finally:
        _answers.reset(token)


def note_catalog_answer(slug: str, answered: bool) -> None:
    """The first note for a provider counts; ``""`` is one more custom endpoint, always shown in the picker."""
    if (answers := _answers.get()) is not None:
        answers.setdefault(slug or f"{_ENDPOINT}{len(answers)}", answered)


def refresh_failure(answers: dict[str, bool], shown: Iterable[str]) -> Literal["some", "all"] | None:
    """How many of the *shown* providers that were asked did not answer; None when all did."""
    from hermes_cli.models import normalize_provider

    listed = {name for slug in shown for name in (slug, normalize_provider(slug))}
    asked = [ok for slug, ok in answers.items() if slug.startswith(_ENDPOINT) or slug in listed]
    if all(asked):
        return None
    return "some" if any(asked) else "all"
