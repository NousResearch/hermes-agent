from unittest.mock import Mock

import harness
import pytest
from test_room_replay import TARGETS, execute, sql

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import registry, room_replay

PAIRS = [p for t in TARGETS for p in harness.pass_pairs("room-replay", t)]
TABLES = {
    "hosted_room_policy_" + name
    for name in (
        "cursors",
        "transcript_state",
        "transcript",
        "threads",
        "events",
        "watermarks",
        "publications",
    )
}
OWNED = [harness.Owned(key, tables=TABLES) for key in ("state.db", "shared-state.db")]
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


@pytest.mark.parametrize("lineage,source,target", PAIRS)
def test_golden(tmp_path, lineage, source, target, monkeypatch):
    root = harness.stage(lineage, source, tmp_path)
    # The driver explicitly visits its fixture authority, rather than deriving
    # the runtime installation id. Do not edit the DB: active event JSON must
    # still be derived from its real input rows.
    monkeypatch.setattr(room_replay, "_local", lambda _: "fixture-gateway")
    before = None
    if target in {"0.21.4", "0.22.1"}:
        # The forward receipt and the partial user index are prerequisites,
        # not replay writes. v0.22.1:gateway/hosted_room_policy_checkpoint.py:56-58,111-115
        prerequisite = "room-open" if target == "0.21.4" else "room-policy"
        installation = discover(root)
        steps = tuple(step for step in registry.steps(target) if step.id == prerequisite)
        result = run(
            installation,
            [Migration(source, target, steps)],
            evidence=detect(installation),
            reporter=Mock(spec=Reporter),
        )
        assert not result.owed
        receipt = harness.Owned(
            "shared-state.db",
            tables={"hosted_room_legacy_imports"},
            objects={
                "hosted_room_legacy_imports",
                "sqlite_autoindex_hosted_room_legacy_imports_1",
            },
        )
        prepared = [receipt] if target == "0.21.4" else [
            harness.Owned(key, objects={"idx_hosted_room_user_thread"})
            for key in ("state.db", "shared-state.db")
        ]
        if target == "0.21.4":
            harness.assert_owned_matches(root, lineage, target, owned=prepared)
        else:
            # Other openers allocate pages in the full driver. Compare the tagged
            # index definition, not the physical address of its b-tree.
            for path in root.rglob("*.db"):
                if path.name not in {"state.db", "shared-state.db"} or ".upgrade" in path.parts:
                    continue
                if sql(path, "SELECT 1 FROM sqlite_master WHERE name='hosted_rooms'"):
                    query = "SELECT sql FROM sqlite_master WHERE name='idx_hosted_room_user_thread'"
                    assert sql(path, query) == [
                        ("CREATE INDEX idx_hosted_room_user_thread\n"
                         "       ON hosted_room_events(room_id, "
                         "json_extract(payload_json, '$.thread_id'), seq)\n"
                         "       WHERE kind='message.user'",)
                    ]
        harness.assert_rest_untouched(root, lineage, source, owned=[*prepared, *ENGINE])
        before = harness.snapshot(root)
    _, owed = execute(root, target)
    assert not owed
    harness.assert_owned_matches(root, lineage, target, owned=OWNED)
    if before is None:
        harness.assert_rest_untouched(root, lineage, source, owned=[*OWNED, *ENGINE])
    else:
        after = harness.snapshot(root)
        outside = [
            rest.format()
            for path in sorted(before.keys() | after.keys())
            for change in harness.changes(path, after.get(path), before.get(path), target, expand=True)
            if (rest := change.partition([*OWNED, *ENGINE])[1])
        ]
        assert not outside, "\n".join(outside)
