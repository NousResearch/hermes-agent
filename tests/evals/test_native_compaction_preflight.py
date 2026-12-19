"""The native preflight eval must exercise replay, not just receive a scripted item."""

import json
import sys

from evals.native_compaction import ab_checkpoint_preflight as probe


def test_checkpoint_replay_survives_history_reload_and_restart(tmp_path, monkeypatch):
    out = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["ab_checkpoint_preflight", "--out", str(out)])
    monkeypatch.setattr(probe.tempfile, "tempdir", str(tmp_path))
    assert probe.main() == 0
    result = json.loads(out.read_text(encoding="utf-8"))

    for name in ("capture_cli_same_objects", "capture_gateway_reloaded_history", "over_threshold_negative"):
        capture = result[name]
        assert capture["requests"][1]["replayed_compaction_items"] == 1
        assert capture["preflight_estimate_before_turn2"] is not None
        assert capture["local_compress_calls_turn2"] == 0
    restored = result["restore"]
    assert restored["requests"][0]["replayed_compaction_items"] == 1
    assert restored["preflight_estimate_fresh_agent"] is not None
    assert restored["local_compress_calls_resume"] == 0
    assert result["over_threshold_negative"]["local_compress_calls_turn3"] == 1
