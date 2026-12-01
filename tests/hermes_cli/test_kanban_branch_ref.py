"""Branch refs handed to ``git worktree add`` must always be refs git accepts.

A card title can produce a branch name git refuses (``..`` anywhere, a trailing
``.``, a ``.lock`` component), and a hand-written ``branch_name`` can carry any of
the characters git bans outright (tilde, caret, colon, question, star, open
bracket, backslash, space, ``@{``).
``branch_name_for`` no longer emits those, but a card created earlier — or one
carrying a hand-written ``branch_name`` — would still fail on every retry, so the
worktree layer repairs what it is given.

The mirror rule matters as much as the repair: a name git already accepts is
returned untouched. Rewriting one would move the card onto a different branch, and
the dispatcher persists whatever this returns, so the original would be gone.
"""

from __future__ import annotations

import pytest

from hermes_cli.kanban_db_workspace import _sanitize_branch_ref


@pytest.mark.parametrize(
    "raw, expected",
    [
        # Refused: dots — a trailing '.', '..' anywhere, a '.lock' component.
        ("jomform/t_x-word_budget.", "jomform/t_x-word_budget"),
        ("jomform/t_x-go-test-.-...-runs", "jomform/t_x-go-test-runs"),
        ("jomform/t_x-fix.lock", "jomform/t_x-fix-lock"),
        # Refused: characters git bans anywhere in a ref.
        ("jomform/t_x-has spaces", "jomform/t_x-has-spaces"),
        ("jomform/t_x-what?who", "jomform/t_x-what-who"),
        ("jomform/t_x-cache:*", "jomform/t_x-cache"),
        ("jomform/t_x-rebase@{1}", "jomform/t_x-rebase-1"),
        ("jomform/t_x-a~b^c", "jomform/t_x-a-b-c"),
        ("jomform/t_x-back\\slash", "jomform/t_x-back-slash"),
        ("jomform/t_x-glob[1]", "jomform/t_x-glob-1"),
        ("jomform//t_x-double", "jomform/t_x-double"),
    ],
)
def test_sanitize_branch_ref_repairs_a_ref_git_refuses(raw, expected, git_accepts_ref):
    assert not git_accepts_ref(raw), "this case must be one git actually refuses"
    assert _sanitize_branch_ref(raw) == expected
    assert git_accepts_ref(expected)


@pytest.mark.parametrize(
    "legal",
    [
        "jomform/t_abc123-fix-the-thing",
        # Dots are legal in a ref. Rewriting one would move a card pinned to an
        # existing branch (an open PR branch, say) off it.
        "release/v1.2",
        "fix/v2.3-cache",
        "release/2024.11",
        "feat/t_x-ünïcode",
    ],
)
def test_sanitize_branch_ref_leaves_a_legal_ref_untouched(legal, git_accepts_ref):
    assert git_accepts_ref(legal), "this case must be one git accepts"
    assert _sanitize_branch_ref(legal) == legal


@pytest.mark.parametrize("raw", ["", "  ", "..", "./.", "...", "HEAD"])
def test_sanitize_branch_ref_never_returns_an_unusable_ref(raw, git_accepts_ref):
    ref = _sanitize_branch_ref(raw)

    assert ref == "wt/task"
    assert git_accepts_ref(ref)


def test_sanitize_branch_ref_falls_back_per_task_so_cards_do_not_collide(git_accepts_ref):
    """Two cards holding equally unusable names must not share one branch."""
    first = _sanitize_branch_ref("...", fallback="wt/t_aaa111")
    second = _sanitize_branch_ref("", fallback="wt/t_bbb222")

    assert (first, second) == ("wt/t_aaa111", "wt/t_bbb222")
    assert first != second
    assert git_accepts_ref(first) and git_accepts_ref(second)
