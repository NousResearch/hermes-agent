"""protected-results: tool results are screened on the device before they join the conversation.

Synthetic records only. Invariants: repeated names mask to the same alias across results of one
session; a restricted field refuses the whole result; images and unreadable payloads are held; the
plugin's own log lines never carry the raw values.
"""

import json
import logging

import pytest


@pytest.fixture()
def protected_home(tmp_path, monkeypatch):
    import hermes_yaml as yaml
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {
        "enabled": ["protected-results"],
        "entries": {"protected-results": {"settings": {
            "names": ["Avery Quill", "Rowan Fenn"], "restricted_fields": ["ssn", "diagnosis"]}}},
    }}))
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli import plugins as pmod
    pmod._reset_plugin_managers_for_tests()
    pmod.discover_plugins(force=True)
    yield home
    pmod._reset_plugin_managers_for_tests()


def _released(result, session_id="s-1"):
    """The real transform_tool_result dispatch the tool executor uses."""
    from tools.calls import _apply_transform_tool_result_hook
    from tools.context import CallIds
    return _apply_transform_tool_result_hook("read_file", {"path": "x"}, result, 3,
                                             CallIds(session_id=session_id, tool_call_id="c1"))


def test_results_are_masked_refused_or_held_before_release(protected_home, caplog):
    caplog.set_level(logging.DEBUG)
    first = _released("Ticket 1: Avery Quill called; rowan fenn copied. Contact avery.q@example.test")
    second = _released(json.dumps({"owner": "AVERY QUILL", "note": "follow up"}))
    for raw in ("Avery Quill", "rowan fenn", "AVERY QUILL", "avery.q@example.test"):
        assert raw not in first + second
    assert "[PERSON-1]" in first and "[PERSON-2]" in first and "[EMAIL-1]" in first
    assert json.loads(second.split("\n\n[protected-results]")[0])["owner"] == "[PERSON-1]"  # same alias

    refused = _released(json.dumps({"patient": {"name": "Rowan Fenn", "SSN": "900-12-3456"}}))
    assert "900-12-3456" not in refused and "Rowan Fenn" not in refused
    assert "refused" in refused.lower() and "ssn" in refused.lower()
    assert "synthetic-condition-7" not in _released("Diagnosis: synthetic-condition-7\nok")

    image = {"_multimodal": True, "content": [{"type": "text", "text": "Avery Quill badge"},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}
    held = _released(image)
    assert isinstance(held, str) and "held" in held.lower() and "iVBORw0KGgo" not in held
    held_binary = _released("PK\x03\x04\x00\x00binary\x00attachment")
    assert "held" in held_binary.lower() and "binary" not in held_binary

    assert _released("plain build log, nothing protected") == "plain build log, nothing protected"
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for raw in ("Avery Quill", "Rowan Fenn", "900-12-3456", "synthetic-condition-7", "avery.q@example.test"):
        assert raw not in logged


def test_aliases_are_scoped_to_one_session(protected_home):
    _released("Rowan Fenn", session_id="a")
    assert _released("Avery Quill", session_id="b").startswith("[PERSON-1]")
