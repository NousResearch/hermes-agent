"""Every active (uncommented) key in ``.env.example`` must be read by some code path (#181513).

``.env.example`` is the template new installs copy to ``.env``, so an uncommented ``KEY=value``
line is a promise that setting the key changes behaviour. Two keys outlived their readers
(``BROWSER_SESSION_TIMEOUT``, ``MOA_TOOLS_DEBUG``) and silently did nothing; this guard fails on
any active key that no production code mentions. A key that is intentionally kept for external
consumers rather than read here does not belong uncommented in ``.env.example``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE = ROOT / ".env.example"

_ACTIVE_KEY = re.compile(r"^([A-Z][A-Z0-9_]*)=")
# Code that could read the environment. Markdown, JSON and YAML are documentation/data, not readers.
_CODE_SUFFIXES = frozenset({
    ".py", ".pyi", ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd",
    ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".rs", ".go", ".rb",
})
# Directories never holding production readers: tests, docs, locales, generated catalogs, caches.
_SKIP_PREFIXES = (
    ("tests",), ("tests-js",), ("evals",), ("locales",), ("contributors",), ("plugin-catalog",),
    ("apps", "docs"),
)
_SKIP_DIR_NAMES = frozenset({
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache",
    ".mypy_cache", ".tox", "dist", "build", ".next", "target", "site-packages",
    "tests", "__tests__", "testdata", "fixtures",
})


def _active_keys(text: str) -> list[str]:
    keys = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ACTIVE_KEY.match(stripped)
        if match:
            keys.append(match.group(1))
    return keys


def _skipped(rel: tuple[str, ...]) -> bool:
    return any(rel[: len(prefix)] == prefix for prefix in _SKIP_PREFIXES)


def _unread_keys(root: Path) -> list[str]:
    """Active ``.env.example`` keys whose name occurs in no production code file under *root*."""
    keys = _active_keys((root / ".env.example").read_text(encoding="utf-8"))
    if not keys:
        return []
    needles = {key: key.encode("utf-8") for key in keys}
    found: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        rel = tuple(Path(dirpath).relative_to(root).parts)
        dirnames[:] = [
            d for d in dirnames
            if d not in _SKIP_DIR_NAMES and not _skipped((*rel, d))
        ]
        if _skipped(rel):
            continue
        for name in filenames:
            if Path(name).suffix.lower() not in _CODE_SUFFIXES:
                continue
            try:
                data = (Path(dirpath) / name).read_bytes()
            except OSError:
                continue
            for key, needle in needles.items():
                if key not in found and needle in data:
                    found.add(key)
        if len(found) == len(keys):
            break
    return [key for key in keys if key not in found]


def test_every_active_env_example_key_is_read_by_code():
    unread = _unread_keys(ROOT)
    assert unread == [], (
        ".env.example documents settings that no code reads; remove them or wire them to a reader: "
        + ", ".join(unread)
    )


def test_guard_flags_a_key_no_code_reads(tmp_path):
    (tmp_path / ".env.example").write_text(
        "# DEAD_KEY=1\n"
        "LIVE_KEY=on\n",
        encoding="utf-8",
    )
    (tmp_path / "reader.py").write_text('import os\nos.getenv("LIVE_KEY")\n', encoding="utf-8")
    assert _unread_keys(tmp_path) == []

    (tmp_path / ".env.example").write_text(
        "LIVE_KEY=on\n"
        "DEAD_KEY=1\n",
        encoding="utf-8",
    )
    assert _unread_keys(tmp_path) == ["DEAD_KEY"]


def test_guard_ignores_tests_and_docs_as_readers(tmp_path):
    (tmp_path / ".env.example").write_text("ONLY_MENTIONED_ELSEWHERE=1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_thing.py").write_text('KEY = "ONLY_MENTIONED_ELSEWHERE"\n', encoding="utf-8")
    (tmp_path / "apps" / "docs").mkdir(parents=True)
    (tmp_path / "apps" / "docs" / "page.ts").write_text('doc = "ONLY_MENTIONED_ELSEWHERE"\n', encoding="utf-8")
    (tmp_path / "notes.md").write_text("ONLY_MENTIONED_ELSEWHERE\n", encoding="utf-8")
    assert _unread_keys(tmp_path) == ["ONLY_MENTIONED_ELSEWHERE"]
