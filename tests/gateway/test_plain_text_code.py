"""Plain-text chats lose the Markdown markers around code, never characters of the code or of literal stars."""
import pytest

from gateway.platforms.helpers import strip_markdown
from plugins.platforms.irc.adapter import IRCAdapter
from plugins.platforms.line.adapter import strip_markdown_preserving_urls


@pytest.mark.parametrize("strip", [strip_markdown, IRCAdapter._strip_markdown, strip_markdown_preserving_urls])
@pytest.mark.parametrize("wrapped,payload", [
    ("`__init__.py` and `*args, **kwargs`", "__init__.py and *args, **kwargs"),
    ("``value = `literal` * 2``", "value = `literal` * 2"),
    ("```python\n# comment\ndef __init__(self, *args, **kw):\n```", "# comment\ndef __init__(self, *args, **kw):"),
    ("Do: ```sh\nrm *.a *.b\n```", "Do: rm *.a *.b"),
    ("~~~~\r\na * b * c\r\n~~~~", "a * b * c"),
    ("A lone ` here.\n```\n[a](b)\n```\nThen `ok`", "A lone ` here.\n[a](b)\nThen ok"),
    ('````md\nfence = "```"\nx = "**y**"\n````', 'fence = "```"\nx = "**y**"'),
    ("`a*b` \x00HERMESCODE0\x00", "a*b \x00HERMESCODE0\x00"),
    ("2 * 3 * 4 = 24, 5*3*2 and x**2 + y**2", "2 * 3 * 4 = 24, 5*3*2 and x**2 + y**2"),
    ("- Input: x.*, *.png\n- Size: 1920*1080", "- Input: x.*, *.png\n- Size: 1920*1080"),
    ("***both***, *a*, GPT**模型**", "both, a, GPT模型"),
])
def test_only_real_markdown_is_removed(strip, wrapped, payload):
    out = strip(f"**Run:**\n{wrapped}\n**Done.**").replace("•", "-")  # LINE's bullet
    assert out == f"Run:\n{payload}\nDone."
