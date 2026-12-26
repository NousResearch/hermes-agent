"""Startup-laziness contract for the gateway status-line regexes.

``gateway.run`` builds two status-line regexes from
``agent.conversation_compression`` template constants. Importing that
module at gateway boot pulls in a ~1.4s transitive import graph
(auxiliary_client -> codex_runtime -> display -> tools.results), so the
patterns are compiled on first use instead. This pins the wrapper's
contract: nothing is compiled until the first match call, and it then
behaves like the compiled pattern (incl. attribute delegation).
"""

import re


def test_lazy_regex_compiles_on_first_use_and_delegates():
    from gateway.run import _LazyRegex

    builds = []

    def build():
        builds.append(1)
        return re.compile(r"abc")

    rx = _LazyRegex(build)
    assert builds == []
    match = rx.search("zabc")
    assert match is not None and match.start() == 1
    assert builds == [1]
    assert rx.match("abc") and rx.fullmatch("abc") and rx.pattern == "abc"
    assert builds == [1]
