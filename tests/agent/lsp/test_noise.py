"""Missing ``self`` attributes owned by a ``*Mixin`` are not reported; any other miss is."""
from __future__ import annotations

from agent.lsp.noise import drop_mixin_self_attributes

SOURCE = """class FooMixin:
    def run(self, other):
        return self._helper() + other._gone

    class Inner:
        def go(self):
            return self._typo
"""
LINES = SOURCE.splitlines()


def _miss(line: int, token: str) -> dict:
    return {"range": {"start": {"line": line, "character": LINES[line].index(token)}},
            "code": "missing-attribute", "message": "has no attribute"}


def test_only_self_attribute_misses_owned_by_a_mixin_are_dropped():
    on_self, on_attr = _miss(2, "self."), _miss(2, "_helper")    # where ty and pyright report it
    other_receiver, nested_class = _miss(2, "_gone"), _miss(6, "self.")
    undefined = {"range": {"start": {"line": 2, "character": 15}}, "code": "unresolved-reference", "message": "x"}

    kept = drop_mixin_self_attributes("m.py", SOURCE, [on_self, on_attr, other_receiver, nested_class, undefined])
    assert kept == [other_receiver, nested_class, undefined]
    assert drop_mixin_self_attributes("m.ts", SOURCE, [on_self]) == [on_self]
