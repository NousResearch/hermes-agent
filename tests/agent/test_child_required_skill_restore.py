"""A delegated child's compaction checks that each skill it prunes can still be restored.

A ``[SKILL_PRUNED: ...]`` marker only tells the model to reload a skill; when the skill is gone (deleted,
renamed, disabled mid-run) the reload fails and a small-window child would carry on without the instructions
that governed its task. The child's handoff must name each unrestorable skill and tell it to stop, once,
across repeated compactions, without listing skills that still load.
"""

import os
from pathlib import Path
from unittest.mock import MagicMock, patch

from agent.context_compressor import ContextCompressor
from agent.context_compressor_tail import REQUIRED_SKILLS_UNAVAILABLE_HEADING


def _texts(messages):
    return "\n".join(str(m.get("content") or "") for m in messages)


def _transcript(skills):
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": "BRIEF: fix the schema; output must match schema.json"}]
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


def _compressor(pinned):
    with patch("agent.context_compressor.get_model_context_length", return_value=1_000_000):
        comp = ContextCompressor(model="test/model", quiet_mode=True, threshold_percent=0.5,
                                 protect_first_n=2, protect_last_n=4)
    comp.pin_task_turn = pinned
    return comp


def _compress(comp, messages):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nFix the schema.\n\n## Completed Actions\n1. read files."
    with patch("agent.context_compressor.call_llm", return_value=response):
        return comp.compress(messages, force=True)


def _make_skill(name):
    d = Path(os.environ["HERMES_HOME"]) / "skills" / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: test skill\n---\n# {name}\nrule\n")


def test_pinned_child_blocks_on_unrestorable_skill_once_across_two_compactions():
    _make_skill("present-skill")
    comp = _compressor(pinned=True)
    first = _compress(comp, _transcript(["present-skill", "gone-skill"]))
    second = _compress(comp, first + [{"role": "assistant", "content": "x " * 4000},
                                      {"role": "user", "content": "correct the schema field"}])
    for out in (first, second):
        text = _texts(out)
        assert "BRIEF: fix the schema" in text  # the pinned brief survives both boundaries
        assert text.count(REQUIRED_SKILLS_UNAVAILABLE_HEADING) == 1
        block = text.split(REQUIRED_SKILLS_UNAVAILABLE_HEADING, 1)[1]
        assert "gone-skill" in block and "present-skill" not in block
    assert comp.unrestorable_required_skills == ["gone-skill"]


def test_ordinary_session_handoff_is_unchanged():
    comp = _compressor(pinned=False)
    out = _compress(comp, _transcript(["gone-skill"]))
    assert REQUIRED_SKILLS_UNAVAILABLE_HEADING not in _texts(out)
    assert comp.unrestorable_required_skills == []
