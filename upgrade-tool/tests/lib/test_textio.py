import codecs
from dataclasses import replace

import pytest

from hermes_upgrade.lib import textio


@pytest.mark.parametrize("data", [b"", b"ab", b"a\n\n", codecs.BOM_UTF8 + b"a\r\n\r\n"])
def test_bytes(data: bytes) -> None:
    assert textio.encode(textio.decode(data)) == data


def test_style() -> None:
    t = textio.decode(b"a\r\nb\nc\r\n")
    assert t == textio.Text("a\nb\nc\n", False, "\r\n", True)
    assert textio.encode(replace(t, text="changed")) == b"changed\r\n"
    with pytest.raises(UnicodeError):
        textio.decode(b"\xff")
