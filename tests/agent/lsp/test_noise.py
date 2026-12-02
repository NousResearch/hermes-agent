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


def test_mixin_findings_that_are_not_missing_attributes_or_are_uncertain_are_kept():
    # pyright's own messages: the same rule code covers real errors that a host class cannot fix.
    source = "class FooMixin:\n    def go(self):\n        del self.r\n        self.n = 2\n        s = 'é'; self.yes; other.typo\n"
    lines = source.splitlines()

    def pyright(line, token, message):
        return {"range": {"start": {"line": line, "character": lines[line].index(token)}},
                "code": "reportAttributeAccessIssue", "message": message}

    no_deleter = pyright(2, "r", 'Cannot delete attribute "r" for class "FooMixin*"\n  Property "r" has no defined deleter')
    classvar = pyright(3, "n", 'Cannot assign to attribute "n" for class "FooMixin*"\n  Attribute "n" cannot be '
                               "assigned through a class instance because it is a ClassVar")
    # Non-ASCII line: the UTF-16 column of other.typo is the byte column of self.yes.
    shifted = {"range": {"start": {"line": 4, "character": len(lines[4].encode()) - len(lines[4]) + lines[4].index("yes")}},
               "code": "reportAttributeAccessIssue", "message": 'Cannot access attribute "typo"\n  Attribute "typo" is unknown'}
    assert drop_mixin_self_attributes("m.py", source, [no_deleter, classvar, shifted]) == [no_deleter, classvar, shifted]

    deep = "class FooMixin:\n    def go(self):\n        return self.x" + " + 1" * 3000 + "\n"
    miss = {"range": {"start": {"line": 2, "character": 15}}, "code": "missing-attribute", "message": "has no attribute"}
    assert drop_mixin_self_attributes("m.py", deep, [miss]) == [miss]
