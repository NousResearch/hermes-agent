"""Each catalog's submission guide mirrors its canonical admission rules word for word.

``plugin-catalog/README.md`` and ``agent-catalog/README.md`` are where reviewers and the CI gates point;
the docs pages are where submitters read. A rule edited in one and not the other tells authors a
different policy than the one their PR is reviewed against.
"""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GUIDES = ROOT / "apps/docs/content/en/developer-guide"
_BLOCK = re.compile(r"<!-- admission-rules:start[^>]*-->(.*?)<!-- admission-rules:end -->", re.DOTALL)


def _rules(path: Path) -> str:
    match = _BLOCK.search(path.read_text(encoding="utf-8"))
    assert match, f"{path.relative_to(ROOT)} lost its admission-rules markers"
    return " ".join(match.group(1).split())


@pytest.mark.parametrize(("catalog", "guide"), [
    ("plugin-catalog", GUIDES / "plugins/catalog-submission.md"),
    ("agent-catalog", GUIDES / "agent-catalog-submission.md"),
])
def test_docs_page_mirrors_readme_admission_rules(catalog, guide):
    readme = _rules(ROOT / catalog / "README.md")
    assert re.search(r"\b1\. \*\*", readme)
    assert _rules(guide) == readme, (
        f"{guide.relative_to(ROOT)} must carry the exact rule block from {catalog}/README.md "
        "(copy everything between the admission-rules markers)"
    )
