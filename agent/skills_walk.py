"""One walk of a skills folder answers everything a turn start asks about it.

A turn start needs the skills index, the notices for revoked installs and the note about changed skills,
and each of them listed the whole folder again. Every file call may hand the GIL to another thread and
wait to get it back, so on a busy gateway the repeats cost seconds.

The walk is shared only inside :func:`one_skills_walk_per_turn`: the next turn, another session and
another profile each make their own, so a changed skill is still noticed at the start of the next turn.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from agent.skill_utils import SkillTree


class _Turn:
    """The walks of one turn start; ``trees`` is None once it ended. A thread started meanwhile holds a copy
    of the context, so it still sees this object afterwards and must find nothing to reuse in it."""

    def __init__(self) -> None:
        self.trees: Optional[dict[str, SkillTree]] = {}


_TURN: ContextVar[Optional[_Turn]] = ContextVar("skills_walk_turn", default=None)


@contextmanager
def one_skills_walk_per_turn() -> Iterator[None]:
    """Until this exits, :func:`skill_tree` walks each root once."""
    turn = _Turn()
    token = _TURN.set(turn)
    try:
        yield
    finally:
        _TURN.reset(token)
        turn.trees = None


def _shared() -> Optional[dict[str, SkillTree]]:
    turn = _TURN.get()
    return turn.trees if turn is not None else None


def skill_tree(root: Path) -> SkillTree:
    """The SKILL.md and DESCRIPTION.md files under *root*, from this turn's walk when there is one."""
    # Not at the top: after an update pulls, the old process imports agent.turn_context (and so this module)
    # with the old agent.skill_utils, which has no SkillTree, still loaded.
    from agent.skill_utils import SkillTree, iter_skill_index_files

    trees = _shared()
    tree = trees.get(str(root)) if trees is not None else None
    if tree is None:
        tree = SkillTree()
        tree.files = [str(path) for path in iter_skill_index_files(root, "SKILL.md", "DESCRIPTION.md", tree=tree)]
        if trees is not None:
            trees[str(root)] = tree
    return tree


def forget_skills_walk() -> None:
    """Walk again on the next question: this process changed a skill, or one changed while it was read."""
    if (trees := _shared()) is not None:
        trees.clear()
