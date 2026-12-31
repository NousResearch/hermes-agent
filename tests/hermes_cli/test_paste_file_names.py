"""Two sessions that share a home never write their collapsed pastes to one file.

The counter in the name starts at 1 in every process and the clock part has one-second resolution, so
two sessions pasting in the same second chose the same path: the second write replaced the first, and
the first session then submitted the other one's text.
"""
from datetime import datetime
from types import SimpleNamespace

import pytest

import cli
from hermes_cli.cli_tui_mixin import CLITuiMixin
from tui_gateway import server


class _FrozenClock(datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 10, 22, 9, 54, 25)


def _cli_session():
    shell = SimpleNamespace(_tui_paste_counter=0)
    return lambda text: CLITuiMixin._tui_collapse_paste(shell, text, text.count("\n"), fallback=False)


def _gateway_process(monkeypatch):
    def collapse(text):
        monkeypatch.setattr(server, "_paste_counter", 0)
        request = {"jsonrpc": "2.0", "id": 1, "method": "paste.collapse", "params": {"text": text}}
        return server.handle_request(request)["result"]["placeholder"]
    return collapse


@pytest.mark.parametrize("second", ["cli", "gateway"])
@pytest.mark.parametrize("first", ["cli", "gateway"])
def test_pastes_of_two_sessions_in_one_second_stay_apart(tmp_path, monkeypatch, first, second):
    monkeypatch.setattr(cli, "_hermes_home", tmp_path)
    monkeypatch.setattr(server, "_hermes_home", tmp_path)
    monkeypatch.setattr(cli, "datetime", _FrozenClock)
    monkeypatch.setattr("datetime.datetime", _FrozenClock)  # paste.collapse imports it per call
    make = {"cli": _cli_session, "gateway": lambda: _gateway_process(monkeypatch)}

    placeholders = [make[first]()("first\nsession"), make[second]()("second\nsession")]

    # What the classic CLI submits: the text read back from the file its placeholder names.
    assert [cli._PASTE_REF_RE.search(p) is not None for p in placeholders] == [True, True]
    texts = [open(cli._PASTE_REF_RE.search(p).group(1), encoding="utf-8").read() for p in placeholders]
    assert texts == ["first\nsession", "second\nsession"]
    assert {p.name.rsplit("_", 1)[0] for p in (tmp_path / "pastes").iterdir()} == {"paste_1_095425"}
