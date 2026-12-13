"""Skills Hub search merges sources in their configured order, not in the order they answer."""

import threading

from tools.skills_hub_models import SkillMeta, SkillSource
from tools.skills_hub_search import unified_search


class _Source(SkillSource):
    def __init__(self, source_id, meta, *, wait_for=None, done=None):
        self._id, self._meta, self._wait_for, self._done = source_id, meta, wait_for, done

    def source_id(self):
        return self._id

    def search(self, query, limit=10):
        if self._wait_for is not None:
            assert self._wait_for.wait(10), "the other source never answered"
        if self._done is not None:
            self._done.set()
        return [self._meta]

    def fetch(self, identifier):
        return None

    def inspect(self, identifier):
        return None


def test_equal_trust_tie_keeps_the_earlier_source_even_when_it_answers_last():
    def meta(source, description):
        return SkillMeta(name="skill", description=description, source=source,
                         identifier="shared/skill", trust_level="community")

    b_answered = threading.Event()
    first = _Source("a", meta("a", "from A"), wait_for=b_answered)
    second = _Source("b", meta("b", "from B"), done=b_answered)

    results = unified_search("skill", [first, second])

    assert [r.description for r in results] == ["from A"]
