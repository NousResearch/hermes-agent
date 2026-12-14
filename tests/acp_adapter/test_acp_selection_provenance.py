"""An editor selection reaches the model as the selected lines, labelled with where they came from.

Regression for #51842: a ``file:///a.py#L2:3`` mention (the URI an editor sends for a selection)
inlined the whole file and dropped the range.
"""
import pytest
from acp.schema import EmbeddedResourceContentBlock, ResourceContentBlock, TextResourceContents

from acp_adapter.content import _content_blocks_to_openai_user_content

SAVED = "def greet():\n    return 'héllo'\n\nprint(greet())\nzzz\n"


def _link(uri):
    return ResourceContentBlock(type="resource_link", name="app.py", uri=uri)


def _embedded(uri, text):
    return EmbeddedResourceContentBlock(type="resource", resource=TextResourceContents(uri=uri, text=text))


@pytest.mark.parametrize("make, fragment, text, expect_body, expect_note", [
    # A link carries only the range: the saved file is clipped to it, either fragment spelling.
    (_link, "L2:3", None, "    return 'héllo'\n\n", "lines 2-3 of 5"),
    (_link, "L2-L3", None, "    return 'héllo'\n\n", "lines 2-3 of 5"),
    (_link, "L4", None, "print(greet())\n", "line 4 of 5"),
    # The editor's own text wins, and an unsaved edit is called out rather than silently trusted.
    (_embedded, "L2:2", "    return 'héllo'", "    return 'héllo'", "line 2 of 5"),
    (_embedded, "L2:3", "return 'héllo'\n", "return 'héllo'\n", "lines 2-3 of 5"),
    (_embedded, "L2:2", "    return 'こんにちは'  # unsaved",
     "    return 'こんにちは'  # unsaved", "line 2 of 5; differs from the saved file (unsaved edits)"),
    # A range past the end keeps the whole file rather than dropping the attachment.
    (_link, "L40:44", None, SAVED, "lines 40-44 requested; the file has 5 lines"),
])
def test_selection_carries_its_range_and_text(tmp_path, make, fragment, text, expect_body, expect_note):
    src = tmp_path / "app.py"
    src.write_text(SAVED, encoding="utf-8", newline="\n")
    uri = f"{src.as_uri()}#{fragment}"
    block = make(uri) if text is None else make(uri, text)

    content = _content_blocks_to_openai_user_content([block])

    header, uri_line, _, body = content.split("\n", 3)
    assert header == f"[Attached file: app.py] ({expect_note})"
    assert uri_line == f"URI: {uri}"
    assert body == expect_body
