"""check-windows-footguns.py: the per-file needle prefilter never hides a line a rule's regex flags."""
import importlib.util
import sys
from pathlib import Path

import pytest

WRITE = "write with encoding='utf-8-sig' (emits a BOM)"
READ = "read with encoding='utf-8' (BOM-intolerant — use 'utf-8-sig')"
KILL = "os.kill(pid, 0)"


@pytest.fixture(scope="module")
def linter():
    path = Path(__file__).resolve().parents[2] / "scripts/check-windows-footguns.py"
    spec = importlib.util.spec_from_file_location("prefilter_footguns", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("source,rule", [
    # re.IGNORECASE matches U+017F LATIN SMALL LETTER LONG S to "s"; str.lower() does not.
    ("open(path, 'w', encoding='utf-8-\u017fig')", WRITE),
    # ... and U+0130 / U+0131 (dotted/dotless I) to "i".
    ("data = path.read_text(encod\u0131ng='utf-8')", READ),
    ("data = path.read_text(encod\u0130ng='utf-8')", READ),
    # A one-line triple-quoted string is cut out of the scanned code, joining what surrounds it.
    ('os.k"""x"""ill(pid, 0)', KILL),
    # Leading UTF-8 BOM is decoded identically standalone and under RepoIndex (utf-8-sig).
    ("\ufeffimport fcntl", "module-level import of a POSIX-only stdlib module"),
])
def test_prefilter_keeps_every_line_the_rule_matches(linter, tmp_path, source, rule):
    path = tmp_path / "input.py"
    path.write_text(source + "\n", encoding="utf-8")
    rules = [r for r in linter.FOOTGUNS if r.name == rule]
    assert [(line, r.name) for line, _, r in linter.scan_file(path, rules)] == [(1, rule)]
