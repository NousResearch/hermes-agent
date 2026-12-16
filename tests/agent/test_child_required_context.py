"""A delegated child's explicit mandatory manifest survives compaction, and nothing else is inferred.

Required skills come only from the task contract (``output_schema["x-hermes-required-skills"]``), never from
``[SKILL_PRUNED]`` markers or other transcript text. Each is resolved once, restored verbatim into every handoff
that lost it, and a missing or over-budget one stops the child before its next model call.
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.context_compressor import ContextCompressor
from agent.subagents.required_context import RESTORED_HEADING, RequiredContext, split_manifest, stop_message


def _texts(messages):
    return "\n".join(str(m.get("content") or "") for m in messages)


def _transcript(skills):
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "BRIEF: fix the schema\n\nOUTPUT CONTRACT (machine-validated): {\"type\": \"object\"}"}]
    for i, name in enumerate(skills):
        messages += [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": f"s{i}", "type": "function", "function": {"name": "skill_view", "arguments": f'{{"name":"{name}"}}'}}]},
            {"role": "tool", "tool_call_id": f"s{i}", "content": f"# {name}\n" + "rule " * 2000},
        ]
    for i in range(20):
        messages += [{"role": "assistant", "content": f"a{i} " + "detail " * 1500},
                     {"role": "user", "content": f"q{i} " + "facts " * 300}]
    messages += [{"role": "assistant", "content": "working"}, {"role": "user", "content": "continue the schema fix"}]
    return messages


def _compressor(required=None):
    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        comp = ContextCompressor(model="test/model", quiet_mode=True, threshold_percent=0.5,
                                 protect_first_n=2, protect_last_n=4)
    comp.pin_task_turn = True
    if required:
        comp.required_context = RequiredContext(required)
    return comp


def _compress(comp, messages):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nFix the schema.\n\n## Completed Actions\n1. read files."
    with patch("agent.context_compressor.call_llm", return_value=response):
        return comp.compress(messages, force=True)


def _make_skill(name, body):
    d = Path(os.environ["HERMES_HOME"]) / "skills" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: test skill\n---\n{body}\n")


def test_manifest_skill_restored_once_per_compaction_and_optional_skills_stay_markers():
    _make_skill("required-skill", "REQUIRED-RULE-7: field ids are integers")
    _make_skill("optional-skill", "OPTIONAL-RULE")
    schema, names, err = split_manifest({"type": "object", "x-hermes-required-skills": ["required-skill"]})
    assert err is None and names == ["required-skill"] and "x-hermes-required-skills" not in schema
    comp = _compressor(names)
    first = _compress(comp, _transcript(["required-skill", "optional-skill"]))
    second = _compress(comp, first + [{"role": "assistant", "content": "x " * 4000},
                                      {"role": "user", "content": "correct the schema field"}])
    for out in (first, second):
        text = _texts(out)
        assert "BRIEF: fix the schema" in text and "OUTPUT CONTRACT" in text
        assert text.count("REQUIRED-RULE-7: field ids are integers") == 1
        assert "OPTIONAL-RULE" not in text  # never reloaded: it was not in the manifest
    assert comp.required_context.resolve_count == 1
    assert stop_message(MagicMock(context_compressor=comp)) is None


def test_missing_or_oversize_manifest_stops_and_marker_text_declares_nothing():
    _make_skill("huge-skill", "big " * 200_000)
    missing = _compressor(["gone-skill"])
    out = _compress(missing, _transcript(["gone-skill"]))
    assert RESTORED_HEADING not in _texts(out)
    assert "gone-skill" in stop_message(MagicMock(context_compressor=missing))
    assert "budget" in stop_message(MagicMock(context_compressor=_compressor(["huge-skill"])))
    # No manifest: pruned markers for a missing skill never become a requirement or a stop.
    plain = _compressor()
    _compress(plain, _transcript(["gone-skill"]))
    assert stop_message(MagicMock(context_compressor=plain)) is None


def test_summary_failure_fallback_and_anti_growth_salvage_keep_the_restored_body():
    """Summarizer down -> static fallback handoff still restores the body; the commit-site salvage that elides a long
    handoff to its head keeps the restored section (appended last) instead of cutting it off."""
    from agent.context_compressor import salvage_grown_transcript
    body = "REQUIRED-RULE-7: field ids are integers " + "keep " * 2000 + f"\n\n{RESTORED_HEADING}\nExample."
    _make_skill("required-skill", body)
    comp = _compressor(["required-skill"])
    with patch("agent.context_compressor.call_llm", side_effect=RuntimeError("summarizer exploded")):
        failed = comp.compress(_transcript(["required-skill"]), force=True)
    assert comp._last_summary_fallback_used is True
    assert _texts(failed).count("REQUIRED-RULE-7: field ids are integers") == 1
    long_summary = MagicMock()
    long_summary.choices = [MagicMock()]
    long_summary.choices[0].message.content = "## Goal\nFix the schema.\n" + "finding " * 3000
    original = _transcript(["required-skill"])
    with patch("agent.context_compressor.call_llm", return_value=long_summary):
        compressed = _compressor(["required-skill"]).compress(original, force=True)
    salvaged = salvage_grown_transcript(original, compressed, budget=10**9)
    assert salvaged is not None and _texts(salvaged).count("REQUIRED-RULE-7: field ids are integers") == 1
    assert body in _texts(salvaged)
    assert "Fix the schema." in _texts(salvaged)
    assert salvage_grown_transcript(original, compressed, budget=1) is None


def test_required_reads_obey_child_access_and_stop_before_advisors():
    from agent.turn_request_assembly import _prepare_moa_request
    comp = _compressor()
    child = MagicMock(context_compressor=comp, valid_tool_names={"web_search"})
    comp.required_context = RequiredContext(["private"], child=child)
    with patch("agent.subagents.required_context._load_skill") as load:
        assert comp.required_context.with_restored("summary", [], 10000) == "summary"
        load.assert_not_called()
    assert stop_message(child)
    comp.required_context = RequiredContext(["missing-reference"])
    assert _prepare_moa_request(child, [], None) == (None, [], None)
    child.client.chat.completions.prepare.assert_not_called()
    from agent.subagents.child_run import _build_result_entry, _SchemaOutcome
    result = {"failed": True, "failure_reason": "required_context_unavailable", "final_response": stop_message(child)}
    entry = _build_result_entry(child, result, 0, 0.0, _SchemaOutcome({}, False, [], 0))
    assert entry["status"] == "failed" and "schema_note" not in entry


def test_restoration_redacts_and_recognizes_escaped_skill_results():
    import json
    from agent.redact import redact_derived_text
    from tools.skills_tool import skill_view
    _make_skill("private-check", "Step one\nhttps://user:synthetic-pass@example.org/path\nStep two")
    rc = RequiredContext(["private-check"])
    result = skill_view("private-check", reference_only=True)
    safe = redact_derived_text(json.loads(result)["content"])
    restored = rc.with_restored("summary", [], 10000)
    assert safe in restored and "synthetic-pass" not in restored
    assert rc.with_restored(safe, [], 10000) == safe
    retained = [{"role": "tool", "content": result}]
    assert rc.with_restored("summary", retained, 10000) == "summary"
    from agent.subagents.required_context import salvage_keeps_references
    child = MagicMock()
    child.context_compressor.required_context = rc
    assert salvage_keeps_references(child, retained)
    assert not salvage_keeps_references(child, [{"role": "tool", "content": "[pruned]"}])


def test_provider_413_retry_sends_the_restored_body(monkeypatch):
    """A 413 overflow retry compacts through the real compressor; the retried request carries the required body."""
    import time as _time
    from tests.agent.test_413_compression import _make_413_error, _mock_response, _new_test_agent
    monkeypatch.setattr(_time, "sleep", lambda *_a, **_k: None)
    _make_skill("required-skill", "REQUIRED-RULE-7: field ids are integers")
    agent = _new_test_agent()
    agent.context_compressor.required_context = RequiredContext(["required-skill"])
    agent.context_compressor.pin_task_turn = True
    sent = []

    def create(**kwargs):
        sent.append(_texts(kwargs["messages"]))
        if len(sent) == 1:
            raise _make_413_error()
        return _mock_response(content="done", finish_reason="stop")

    agent.client.chat.completions.create.side_effect = create
    history = _transcript(["required-skill"])[1:-1]
    with (patch.object(agent, "_persist_session"), patch.object(agent, "_save_trajectory"),
          patch.object(agent, "_cleanup_task_resources"), patch("agent.context_compressor.call_llm",
          return_value=MagicMock(choices=[MagicMock(message=MagicMock(content="## Goal\nFix the schema."))]))):
        result = agent.run_conversation("continue the schema fix", conversation_history=history)
    assert result["completed"] is True and len(sent) == 2
    assert "[CONTEXT COMPACTION" in sent[1] and len(sent[1]) < len(sent[0])
    assert sent[1].count("REQUIRED-RULE-7: field ids are integers") == 1
