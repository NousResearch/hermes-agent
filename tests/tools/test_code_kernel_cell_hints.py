"""Invariant: common cell errors carry a pointed recovery hint."""

import json
import re
import traceback

from tools.code_kernel import _cell_error_hint


def _trace(raise_fn):
    try:
        raise_fn()
    except Exception:
        return traceback.format_exc()
    return ""


def test_file_not_found_hint():
    hint = _cell_error_hint(_trace(lambda: open("/nonexistent-path-xyz/x")))
    assert "directory listing" in hint


def test_module_not_found_hint():
    hint = _cell_error_hint(_trace(lambda: __import__("definitely_not_a_module_xyz")))
    assert "not importable" in hint


def test_import_error_hint():
    hint = _cell_error_hint(_trace(lambda: from_import_stub()))
    assert "exports" in hint


def from_import_stub():
    exec("from json import definitely_not_a_name_xyz")


def test_regex_error_hint():
    hint = _cell_error_hint(_trace(lambda: re.compile("(")))
    assert "regular expression" in hint


def test_json_error_hint():
    hint = _cell_error_hint(_trace(lambda: json.loads("{bad")))
    assert "not valid JSON" in hint


def test_generic_traceback_has_no_hint():
    assert _cell_error_hint(_trace(lambda: 1 / 0)) == ""
