import json
from itertools import product

import pytest

from hermes_upgrade.lib import jsonio


@pytest.mark.parametrize("indent,ascii_,ending", list(product([None, 2, 4], [True, False], ["", "\n"])))
def test_styles(indent: int | None, ascii_: bool, ending: str) -> None:
    obj = {"z": ["é, :", 42], "a": {"nested": "😃"}}
    s = json.dumps(obj, indent=indent, ensure_ascii=ascii_) + ending
    assert jsonio.dumps(jsonio.loads(s), jsonio.detect_style(s)) == s


def test_mixed_indentation_uses_dominant_style() -> None:
    src = '{\n "a": 1,\n    "b": [\n        1,\n        2\n    ],\n    "c": 3\n}'
    assert jsonio.detect_style(src).indent == 4


def test_minified() -> None:
    s = '{"z":[2,1],"a":"x , :"}'
    assert jsonio.dumps(jsonio.loads(s), jsonio.detect_style(s)) == s
    assert jsonio.loads(jsonio.dumps({"x": 1}, jsonio.default_style())) == {"x": 1}
    with pytest.raises(ValueError):
        jsonio.loads('{"bad":}')
