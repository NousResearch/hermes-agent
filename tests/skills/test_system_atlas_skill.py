"""Exercise the system-atlas builder with a chapter containing literal entities."""

import shutil
import subprocess
from pathlib import Path

import pytest

ASSETS = Path(__file__).resolve().parents[2] / "optional-skills/creative/system-atlas/assets"


def test_chapter_markdown_decodes_entities_once(tmp_path):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to build the atlas")
    atlas = shutil.copytree(ASSETS, tmp_path / "atlas")
    (atlas / "data.mjs").write_text(
        "export * from './data.example.mjs';\n"
        "export const CH = [{title: 'Notation', reveal: [], "
        "lede: '<code>&amp;lt;x&amp;gt;</code>&nbsp;&amp; &lt;y&gt; &copy;'}];\n",
        encoding="utf-8",
    )
    subprocess.run([node, "build.mjs"], cwd=atlas, check=True, timeout=15)
    markdown = (tmp_path / "SYSTEM.md").read_text(encoding="utf-8")
    chapter = next(line for line in markdown.splitlines() if "**Notation**" in line)
    assert chapter == "1. **Notation** — `&lt;x&gt;` & <y> &copy;"
