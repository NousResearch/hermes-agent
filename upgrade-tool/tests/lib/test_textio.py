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

def test_physical_envelope():
    for data in (b'a\rb\r', b'a\r\nb\nc\r', codecs.BOM_UTF8 + b'a\rb\r\nc\n'):
        assert textio.encode(textio.decode(data)) == data
    t = textio.decode(b'a\r\nb\rc\nd\r')
    assert textio.encode(replace(t, text='a\nb\nadded\nc\nd\n')) == b'a\r\nb\radded\rc\nd\r'

@pytest.mark.parametrize('raw,expected', [(b'a\rb\r\n', b'\r\n'), (b'a\r\nb\n', b'\n'),
                                          (b'a\rb\n', b'\n'), (b'a\r', b'\r')])
def test_dominant_ending_ties(raw, expected):
    t = textio.decode(raw)
    assert textio.encode(replace(t, text=t.text+'extra\n')) == raw + b'extra' + expected
