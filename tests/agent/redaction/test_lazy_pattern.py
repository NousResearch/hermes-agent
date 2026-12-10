"""Importing ``agent.redact`` snapshots the redaction switch, so every process that logs imports it at
startup; compiling its few hundred patterns there cost each start ~20 ms. They compile on first use,
and once compiled match exactly as the eager ``re.compile`` did."""

import re
import subprocess
import sys
from pathlib import Path

from agent.redaction.lazy_pattern import LazyPattern, lazy_compile


def test_importing_redaction_compiles_only_the_patterns_matched_by_identity():
    code = (
        "import re, sys\n"
        "compiled = []\n"
        "_compile = re._compile\n"
        "def recording(pattern, flags):\n"
        "    frame = sys._getframe(1)\n"
        "    while frame.f_globals.get('__name__') == 're':\n"
        "        frame = frame.f_back\n"
        "    if frame.f_globals.get('__name__', '').startswith('agent.redact'):\n"
        "        compiled.append(pattern)\n"
        "    return _compile(pattern, flags)\n"
        "re._compile = recording\n"
        "import agent.redact as r\n"
        "print(sorted(compiled) == sorted([r._CLI_SECRET_FLAG_RE.pattern, r._CLI_SECRET_ARGV_RE.pattern]))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            cwd=Path(__file__).resolve().parents[3])
    assert result.stdout.strip() == "True"


def test_a_lazy_pattern_matches_as_its_compiled_pattern_does():
    eager = re.compile(r"(?P<key>tok)en=(\w+)", re.IGNORECASE)
    lazy = lazy_compile(r"(?P<key>tok)en=(\w+)", re.IGNORECASE)
    text = "a TOKEN=abc b token=def"
    assert lazy.sub("***", text) == eager.sub("***", text)
    assert [m.span() for m in lazy.finditer(text)] == [m.span() for m in eager.finditer(text)]
    assert (lazy.pattern, lazy.flags, lazy.groups, lazy.groupindex) == (
        eager.pattern, eager.flags, eager.groups, eager.groupindex)


def test_a_lazy_pattern_builds_once():
    built = []
    lazy = LazyPattern(lambda: built.append(1) or re.compile("x"))
    assert built == []
    for _ in range(3):
        lazy.search("x")
    assert lazy.match("x") and built == [1]
