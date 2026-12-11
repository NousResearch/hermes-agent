import pytest

from hermes_upgrade.lib import envfile


def test_lossless_edits() -> None:
    s = "# pre\n\nexport A = old # earlier\n A=\"quoted # value\"  # attached\nB='xy'\nbad line"
    e = envfile.parse(s)
    assert e.render() == s
    assert e.keys() == ("A", "B")
    assert e.get("A") == "quoted # value"
    e.set("A", 'a"b')
    assert e.render() == s.replace("quoted # value", 'a\\"b')
    assert envfile.parse(e.render()).get("A") == 'a"b'
    assert e.rename("A", "B") and e.get("B") == "xy" and e.get("A") is None
    assert "# earlier" in e.render() and "# attached" in e.render()
    assert e.comment_out("B") and not e.remove("B")
    assert "bad line" in e.render()


def test_multiline_quoted_values_are_not_assignments() -> None:
    src = 'export A="first\nINNER=not-a-key\nlast" # note\nB=two'
    e = envfile.parse(src)
    assert e.get('INNER') is None and e.get('A') == 'first\nINNER=not-a-key\nlast'
    assert e.render() == src
    e.set('A', 'one')
    assert e.render() == 'export A="one" # note\nB=two'
    assert e.comment_out('A') and e.render().startswith('# export A="one"')
    e = envfile.parse(src)
    e.comment_out('A')
    assert envfile.parse(e.render()).keys() == ('B',)


def test_duplicates_and_opaque_lines() -> None:
    e = envfile.parse("X=first\nexport X='second'\nY=\"unclosed\nZ='v'garbage\n")
    assert e.rename("X", "ZZ") and e.get("ZZ") == "second"
    assert e.render().startswith("ZZ=first\nexport ZZ='second'")
    assert e.keys() == ("ZZ",)
    assert e.remove("ZZ") and not e.rename("X", "Y") and not e.comment_out("X")
    for value in ["needs # quotes", "ends ", "abc#xyz", "'", "one\ntwo", "\\n"]:
        e.set("TEST", value)
        assert envfile.parse(e.render()).get("TEST") == value
    with pytest.raises(ValueError):
        e.set("BAD KEY", "x")

def test_physical_input_and_endings():
    e = envfile.parse('\ufeffA=1\rB="abc"\rC=3\r\n')
    assert e.get('A') == '1' and e.get('B') == 'abc'
    e.set('D', '4')
    assert e.render() == '\ufeffA=1\rB="abc"\rC=3\r\nD=4\r'
    assert envfile.physical_lines('x\u2028y\r\r\nz') == ['x\u2028y\r', '\r\n', 'z']
    assert envfile.decode_input('A=\x00'.encode('utf-16'), repair=True) == ('A=\x00', True)
    for raw in ('A'.encode('utf-32'), b'\xff\xfeA', b'\xffoops'):
        with pytest.raises(UnicodeError):
            envfile.decode_input(raw, repair=True)
    assert envfile.decode_input(b'\xffoops', repair=False) == ('\ufffdoops', False)

def test_opaque_physical_comments_and_blank_lines():
    source = '  # keep  \r  \nA="val\rINNER=opaque"\r\nB=end'
    doc = envfile.parse(source)
    assert doc.render() == source
    assert doc.get('INNER') is None
    assert doc.comment_out('A')
    assert doc.render() == source.replace('A="', '# A="').replace('INNER=', '# INNER=')
    assert envfile.parse(doc.render()).keys() == ('B',)

def test_append_after_removal_uses_source_majority():
    doc = envfile.parse('A=first\rA=last\rB=keep\n')
    assert doc.remove('A')
    doc.set('C', 'new')
    assert doc.render() == 'B=keep\nC=new\r'
