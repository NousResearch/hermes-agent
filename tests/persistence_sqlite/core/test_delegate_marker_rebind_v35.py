"""v35 re-binds a continued subagent's ``_delegate_from`` to the row's own parent.

Before the fix a continue stamped the session of whichever owner ran it over the child's marker
(#162922): the delegator's newer segment once it had rotated by compression, or an ancestor further up.
A row whose marker does not name its parent reads as that parent's compression continuation, so the
child's turns took the parent's turn lease and the parent's lineage ran into the subagent.

The store cannot say which rows are first segments, so the test keeps that truth beside it while it
replays random histories of spawns, rotations, old-style continues and chat adoptions, then upgrades.
"""

from __future__ import annotations

import json
import random
from collections import Counter

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.compression import _session_turn_lease_key_on_conn
from persistence.sqlite.conversation._store.sessions import create_session, end_session


class _History:
    """A store plus what its rows cannot say for themselves: ``first`` maps a worker's first segment to the
    session that delegated it, ``continues`` a compression continuation to the segment before it."""

    def __init__(self, db: StoreHolder, rng: random.Random):
        self.db, self.rng, self.count = db, rng, 0
        self.first: dict[str, str] = {}
        self.continues: dict[str, str] = {}
        create_session(db, "chat", source="cli")
        self.agents = [{"tip": "chat", "config": {}, "owners": [], "source": "cli", "adopted": False}]

    def _row(self, kind: str) -> str:
        self.count += 1
        return f"{kind}-{self.count}"

    def spawn(self, parent: dict, stores: str) -> None:
        row = self._row("worker")
        config = {"_delegate_from": parent["tip"], "_subagent_id": f"sa-{self.count}"}
        # An older reserved row lost its constructor markers; v33 put the delegate one back, except on a
        # row a chat had been switched onto (relabelled, and from before ``created_source`` if old enough).
        stored = {"all": config, "marker": {"_delegate_from": parent["tip"]}, "nothing": None}[stores]
        create_session(self.db, row, source="subagent", parent_session_id=parent["tip"], model_config=stored)
        if stored is None:
            self.db._conn.execute("UPDATE sessions SET source = 'telegram', created_source = NULL WHERE id = ?", (row,))
        self.first[row] = parent["tip"]
        self.agents.append({"tip": row, "config": dict(config), "owners": [parent, *parent["owners"]],
                            "source": "subagent" if stored else "telegram", "adopted": stored is None})

    def rotate(self, agent: dict) -> None:
        row, config = self._row("segment"), agent["config"]
        end_session(self.db, agent["tip"], "compression")
        # The chat a row was switched onto rotates it with the conversation keys only; the worker's own run
        # carries its whole config.
        if agent["adopted"] and self.rng.random() < 0.5:
            config = {key: config[key] for key in ("_chat_adopted",) if key in config}
        create_session(self.db, row, source=agent["source"], parent_session_id=agent["tip"],
                       model_config=dict(config) or None)
        self.continues[row], agent["tip"] = agent["tip"], row

    def continue_as_before_the_fix(self, worker: dict, owner: dict) -> None:
        worker["config"]["_delegate_from"] = owner["tip"]  # the first turn's config merge wrote it to the row
        self.db._conn.execute("UPDATE sessions SET model_config = json_patch(COALESCE(model_config, '{}'), ?) "
                              "WHERE id = ?", (json.dumps(worker["config"]), worker["tip"]))

    def adopt(self, worker: dict) -> None:
        worker["config"]["_chat_adopted"], worker["source"], worker["adopted"] = True, "telegram", True
        self.db._conn.execute(  # the peer stamp relabels the row
            "UPDATE sessions SET source = 'telegram', model_config = "
            "json_set(COALESCE(model_config, '{}'), '$._chat_adopted', json('true')) WHERE id = ?", (worker["tip"],))

    def play(self, steps: int) -> None:
        for _ in range(steps):
            workers, roll = [agent for agent in self.agents if agent["owners"]], self.rng.random()
            if roll < 0.3 or not workers:
                self.spawn(self.rng.choice(self.agents), self.rng.choices(("all", "marker", "nothing"), (6, 3, 2))[0])
            elif roll < 0.55:
                self.rotate(self.rng.choice(self.agents))
            elif roll < 0.93:
                worker = self.rng.choice(workers)
                self.continue_as_before_the_fix(worker, self.rng.choice(worker["owners"]))
            else:
                self.adopt(self.rng.choice(workers))

    def first_segment_of(self, row: str) -> str:
        while row in self.continues:
            row = self.continues[row]
        return row

    def is_later_segment(self, row: str, earlier: str) -> bool:
        while row in self.continues:
            row = self.continues[row]
            if row == earlier:
                return True
        return False


def _configs(db: StoreHolder) -> dict[str, dict]:
    return {row[0]: json.loads(row[1] or "{}") for row in db._conn.execute("SELECT id, model_config FROM sessions")}


def _lease_keys(db: StoreHolder) -> dict[str, str]:
    with db._read_ctx() as conn:
        return {row[0]: _session_turn_lease_key_on_conn(db, conn, row[0])
                for row in conn.execute("SELECT id FROM sessions").fetchall()}


def test_v35_gives_every_continued_subagent_its_own_marker_and_lease_back(tmp_path):
    seen: Counter[str] = Counter()
    for seed in range(3):
        db_path = tmp_path / f"state-{seed}.db"
        old = StoreHolder(db_path=db_path)
        history = _History(old, random.Random(seed))
        history.play(150)
        before, keys_before = _configs(old), _lease_keys(old)
        old._conn.execute("UPDATE schema_version SET version = 34")
        old._conn.commit()
        old.close()

        migrated = StoreHolder(db_path=db_path)
        try:
            after, keys = _configs(migrated), _lease_keys(migrated)
        finally:
            migrated.close()
        left = set()  # first segments v35 has nothing to repair on, or cannot tell from a continuation
        for row, parent in history.first.items():
            marker = before[row].get("_delegate_from")
            later = marker is not None and history.is_later_segment(marker, parent)
            if marker is None:
                left.add(row)
            elif marker != parent and not later and "_subagent_id" not in before[parent]:
                left.add(row)
                seen["left: its parent stores no id"] += 1
            elif marker != parent:
                seen["re-bound: " + ("a later segment of the parent" if later else "an ancestor further up")
                     + (" (relabelled row)" if before[row].get("_chat_adopted") else "")] += 1
            # A row in ``left`` is a first segment all the same, so re-binding it would not be wrong.
            assert after[row].get("_delegate_from") in ((marker, parent) if row in left else (parent,)), (seed, row)
        for row, earlier in history.continues.items():
            assert after[row] == before[row], (seed, row)
            if before[row].get("_delegate_from") is not None:
                seen["continuation kept" + ("" if "_subagent_id" in before[earlier] else
                                            ", earlier segment without an id" if "_delegate_from" in before[earlier] else
                                            ", earlier segment without a marker or an id")] += 1
        for row, key in keys.items():
            if history.first_segment_of(row) not in left:
                assert key == history.first_segment_of(row), (seed, row)
            seen["lease key repaired"] += keys_before[row] != key
    assert all(seen[shape] for shape in (
        "re-bound: a later segment of the parent", "re-bound: an ancestor further up",
        "re-bound: a later segment of the parent (relabelled row)", "re-bound: an ancestor further up (relabelled row)",
        "left: its parent stores no id", "continuation kept", "continuation kept, earlier segment without an id",
        "continuation kept, earlier segment without a marker or an id", "lease key repaired")), seen
