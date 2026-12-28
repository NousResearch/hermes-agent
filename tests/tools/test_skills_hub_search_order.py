"""Skills Hub search merges sources in their configured order, not in the order they answer."""

import threading

from tools.skills_hub_models import SkillMeta, SkillSource, _dedupe_by_trust
from tools.skills_hub_search import parallel_search_sources


class _Source(SkillSource):
    def __init__(self, source_id, meta, release=None):
        self._id, self._meta, self._release = source_id, meta, release

    def source_id(self):
        return self._id

    def search(self, query, limit=10):
        if self._release is not None:
            assert self._release.wait(10), "the other source was never collected"
        return [self._meta]

    def fetch(self, identifier):
        return None

    def inspect(self, identifier):
        return None


def test_equal_trust_tie_keeps_the_earlier_source_even_when_it_answers_last():
    def meta(source, description):
        return SkillMeta(name="skill", description=description, source=source,
                         identifier="shared/skill", trust_level="community")

    # ``a`` answers only once the collector has taken ``b``'s results (its progress callback).
    b_collected = threading.Event()
    sources: list[SkillSource] = [_Source("a", meta("a", "from A"), release=b_collected),
                                  _Source("b", meta("b", "from B"))]

    def on_source_done(source_id, _count):
        if source_id == "b":
            b_collected.set()

    results, counts, timed_out = parallel_search_sources(sources, query="skill", on_source_done=on_source_done)

    assert counts == {"a": 1, "b": 1} and timed_out == []
    assert [r.description for r in results] == ["from A", "from B"]
    assert [r.description for r in _dedupe_by_trust(results)] == ["from A"]
