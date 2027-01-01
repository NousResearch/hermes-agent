"""Transcript builder kept for an importer outside this file.

The tests that lived here are replaced by
``tests/agent/compaction/test_compaction_r1_agent_properties/test_events_offload_replay_lockdefer_properties.py``.
``_transcript`` stays because ``tests/agent/test_prepared_compaction_manual.py`` imports it; rehome it and delete
this module once nothing does.
"""

import json


def _round(i, content, name="read_file"):
    cid = f"call_{i}"
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps({"path": f"f{i}.py"})}}]},
        {"role": "tool", "tool_call_id": cid, "content": content}]


def _transcript(n=24, chars=12_000):
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "read them"}]
    for i in range(n):
        body = json.dumps({"content": f"{i}|" + chr(65 + i % 26) * chars}) if i % 2 else f"line {i}\n" + "x" * chars
        msgs += _round(i, body)
    return msgs + [{"role": "assistant", "content": "all read"}, {"role": "user", "content": "now summarize"}]
