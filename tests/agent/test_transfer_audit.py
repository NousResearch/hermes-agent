"""A trace upload leaves a content-free, per-profile audit trail: grant first, transmission only on confirmation."""

import json
import sys
import types
from unittest.mock import MagicMock

import pytest

from agent import trace_upload
from agent.transfer_audit import audit_path, read_events, summarize

_PRIVATE = ("secret plan for the merger", "quarterly-numbers.xlsx", "the merger is off")


def _messages():
    return [
        {"role": "user", "content": _PRIVATE[0]},
        {"role": "assistant", "content": "Reading.", "tool_calls": [
            {"id": "c1", "function": {"name": "read_file", "arguments": json.dumps({"path": _PRIVATE[1]})}}]},
        {"role": "tool", "tool_call_id": "c1", "content": _PRIVATE[2]},
    ]


@pytest.fixture
def fake_hub(monkeypatch):
    api = MagicMock()
    api.whoami.return_value = {"name": "someone"}
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=lambda token: api))
    import pm
    monkeypatch.setattr(pm, "ensure_import", lambda *_a, **_k: None)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(trace_upload, "load_session_messages", lambda *_a, **_k: (_messages(), {"model": "m"}))
    return api


def test_approved_upload_cancelled_before_send_records_grant_without_transmission(tmp_path, monkeypatch, fake_hub):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    fake_hub.upload_file.side_effect = KeyboardInterrupt  # the user cancels while the upload is pending

    with pytest.raises(KeyboardInterrupt):
        trace_upload.upload_session_trace("s1")

    [row] = summarize(read_events())
    assert row["transmitted"] is False
    assert row["destination_class"] == "huggingface-dataset"
    assert row["decision"] == "approved:redacted:private"
    assert row["counts"]["user_messages"] == 1 and row["counts"]["tool_calls"] == 1
    raw = audit_path().read_text(encoding="utf-8")
    assert not any(text in raw for text in _PRIVATE)


def test_confirmed_upload_is_transmitted_and_export_stays_in_its_profile(tmp_path, monkeypatch, fake_hub, capsys):
    from hermes_cli.sessions_transfers import cmd_transfers

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "work"))
    assert "Uploaded" in trace_upload.upload_session_trace("s2")
    [row] = summarize(read_events())
    assert row["transmitted"] is True and row["session_id"] == "s2"

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "personal"))
    out = tmp_path / "personal-export.jsonl"
    assert cmd_transfers(types.SimpleNamespace(output=str(out), json=False)) == 0
    assert out.read_text(encoding="utf-8") == ""

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "work"))
    capsys.readouterr()
    assert cmd_transfers(types.SimpleNamespace(output="-", json=False)) == 0
    exported = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["event"] for e in exported] == ["grant", "transmitted"]
    assert not any(text in json.dumps(exported) for text in _PRIVATE)
