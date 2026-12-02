"""Missing ``self`` attributes inside a ``*Mixin`` are not reported; the same miss elsewhere is."""
from __future__ import annotations

from agent.lsp.noise import drop_mixin_self_attributes

SOURCE = """class FooMixin:
    def run(self):
        return self._helper()


class Plain:
    def go(self):
        return self._typo()
"""


def _miss(line: int, receiver: str) -> dict:
    return {"range": {"start": {"line": line, "character": 15}}, "code": "missing-attribute", "severity": 1,
            "message": f"Object of type `{receiver}` has no attribute `x`"}


def test_mixin_self_attribute_misses_are_dropped_and_others_kept():
    in_mixin, in_plain = _miss(2, "Self@run"), _miss(6, "Self@go")
    undefined = {"range": {"start": {"line": 2, "character": 0}}, "code": "unresolved-reference", "message": "x"}

    assert drop_mixin_self_attributes("m.py", SOURCE, [in_mixin, in_plain, undefined]) == [in_plain, undefined]
    assert drop_mixin_self_attributes("m.ts", SOURCE, [in_mixin]) == [in_mixin]
