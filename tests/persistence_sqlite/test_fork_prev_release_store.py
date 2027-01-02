"""The previous-release store check (the two-code handoff): a store the BASE commit built (parent with two
turns, a ``/branch`` child through the base ``branch_in_transaction``, a delegate-shaped child) is opened by the
NEW code read-only without drift and read-write with the two new columns added in place, every projection equal
to the base dump; a label the new code writes below the verbs is ignored by the base code re-opening the store.
Every path sits under the pytest tmp path (the ``__main__`` driver uses a temp dir); never ``~/.hermes``."""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

import pytest

from persistence import SessionId
from persistence.conversation.messages import TranscriptRead, TranscriptView
from persistence.conversation.sessions import SessionOrder, SessionQuery, SessionWindow
from persistence_assembly import open_persistence, open_persistence_reader, open_store_admin, profile_scope

BASE_COMMIT = "7879443a7bc5b4bfddd611cff33f3782377bb2c3"

# The base side, run under the BASE code (PYTHONPATH = the archive, cwd = the archive). ``build`` creates the
# store and dumps its projections; ``verify`` re-opens it read-write and dumps them again.
_BASE_SIDE = '''
import json, pathlib, sys
from dataclasses import asdict
import hermes_cli, persistence
root = pathlib.Path(sys.argv[1]).resolve()
for module in (persistence, hermes_cli):
    assert pathlib.Path(module.__file__).resolve().is_relative_to(root), (module.__name__, module.__file__)
home, mode, dump_path = pathlib.Path(sys.argv[2]), sys.argv[3], pathlib.Path(sys.argv[4])
from persistence import SessionId
from persistence.authority.bindings import local_session_id
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession, SessionLineageKind, SessionOrder, SessionQuery, SessionWindow
from persistence.sqlite.conversation._store.local import POLICY_PREFIX
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_session


def _default(o):
    return asdict(o) if hasattr(o, "__dataclass_fields__") else str(o)


def _rows(entry):
    row = entry.as_list_row()
    return row if isinstance(row, dict) else asdict(row)


def projections(store, ids):
    entries = store.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE, include_children=True),
                                           SessionWindow(limit=20, offset=0), compact_rows=True)
    return {"list": [_rows(e) for e in entries],
            "records": {str(s): asdict(store.sessions.get(s)) for s in ids},
            "rows": {str(s): [asdict(r) for r in store.messages.read_transcript(s, TranscriptRead(view=TranscriptView.ALL))]
                     for s in ids}}


if mode == "build":
    home.mkdir(parents=True, exist_ok=True)
    from persistence.sqlite.authority._mutation_publish import branch_in_transaction
    db = open_persistence(profile_scope(home=home), eager=True)
    parent = local_session_id(str(home), "local", "req-parent")
    seed_session(db, parent, "desktop", title="Base parent")
    db.messages.append_batch(parent, [NewMessage(role="user", content="prompt 1", timestamp=1.0),
                                      NewMessage(role="assistant", content="reply 1", timestamp=1.5),
                                      NewMessage(role="user", content="prompt 2", timestamp=2.0),
                                      NewMessage(role="assistant", content="reply 2", timestamp=2.5)])
    receipt = {"profile_id": str(home), "principal_id": "local", "request_id": "req-parent", "route": f"local:{parent}",
               "session_id": parent, "entry": {"session_id": parent, "origin": {"platform": "local", "profile": "default"}},
               "policy": {"source": "desktop", "model": "test-model", "cwd": str(home)}}
    holder = db._bound_store().holder()

    def _run_branch(conn):
        conn.execute("INSERT INTO state_meta(key, value) VALUES(?, ?)", (POLICY_PREFIX + parent, json.dumps(receipt)))
        return branch_in_transaction(holder, conn, parent, {})[1]

    child = SessionId(holder._execute_write(_run_branch)["branched_session_id"])
    delegate = local_session_id(str(home), "local", "req-delegate")
    db.sessions.create(NewSession(session_id=delegate, source="subagent", parent_session_id=parent,
                                  lineage_kind=SessionLineageKind.DELEGATE))
    db.messages.append_batch(delegate, [NewMessage(role="user", content="child goal", timestamp=3.0)])
    dump = projections(db, [parent, child, delegate])
    db.close()
    # The settled store, as the new code and the verify pass will see it: dumped after a fresh reopen, not before the close.
    db = open_persistence(profile_scope(home=home), eager=True)
    dump = projections(db, [parent, child, delegate])
    db.close()
    dump_path.write_text(json.dumps(dump, sort_keys=True, default=_default))
else:
    db = open_persistence(profile_scope(home=home), eager=True)
    prior = json.loads(dump_path.read_text())
    # The same serialization the dump went through: dataclasses as dicts, enums by str().
    again = json.loads(json.dumps(projections(db, [SessionId(s) for s in prior["records"]]), default=_default))
    db.close()
    if again != prior:
        for key in ("list", "records", "rows"):
            if again[key] != prior[key]:
                items = again[key] if isinstance(again[key], list) else list(again[key].items())
                base_items = prior[key] if isinstance(prior[key], list) else list(prior[key].items())
                for new_item, base_item in zip(items, base_items):
                    if new_item != base_item:
                        name = new_item[0] if isinstance(new_item, tuple) else None
                        left, right = (new_item[1], base_item[1]) if isinstance(new_item, tuple) else (new_item, base_item)
                        detail = {k: (left.get(k), right.get(k)) for k in set(left) | set(right) if left.get(k) != right.get(k)} if isinstance(left, dict) else (left, right)
                        raise AssertionError(f"base projections differ in {key}[{name!r}]: {detail!r}")
    assert again == prior, "the base code's projections changed after the new code wrote a label"
    print("base_reopen=ok")
'''


def _repo_root() -> Path:
    """The git repository this test file lives in (a worktree or a clone): the first ``.git`` above it."""
    here = Path(__file__).resolve()
    for candidate in (here, *here.parents):
        if (candidate / ".git").exists():
            return candidate
    pytest.skip("no git directory above the test file: the base archive cannot be produced")


def _base_archive(work: Path) -> Path:
    """``git archive`` of the base commit extracted under the pytest tmp path; skips only when it cannot be produced."""
    root = _repo_root()
    known = subprocess.run(["git", "-C", str(root), "cat-file", "-e", BASE_COMMIT + "^{commit}"], capture_output=True, check=False)
    if known.returncode != 0:
        pytest.skip(f"commit {BASE_COMMIT} is unknown to {root}: a shallow checkout cannot produce the base archive")
    dest = work / "base-archive"
    dest.mkdir()
    tar = subprocess.run(["git", "-C", str(root), "archive", BASE_COMMIT], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)
    return dest


def _run_side(script: Path, code_root: Path, home: Path, mode: str, dump: Path) -> None:
    """One base-side subprocess under the BASE code: PYTHONPATH and cwd are the archive, HERMES_HOME the store."""
    env = {k: v for k, v in os.environ.items() if k not in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")}
    env.update(PYTHONPATH=str(code_root), HERMES_HOME=str(home))
    done = subprocess.run([sys.executable, str(script), str(code_root), str(home), mode, str(dump)],
                          cwd=code_root, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, f"base side ({mode}) failed:\n{done.stdout}\n{done.stderr}"


def _projections(store, ids):
    entries = store.sessions.list_sessions(SessionQuery(order=SessionOrder.LAST_ACTIVE, include_children=True),
                                           SessionWindow(limit=20, offset=0), compact_rows=True)
    rows = [entry.as_list_row() for entry in entries]
    return {"list": [row if isinstance(row, dict) else asdict(row) for row in rows],
            "records": {str(s): asdict(store.sessions.get(s)) for s in ids},
            "rows": {str(s): [asdict(r) for r in store.messages.read_transcript(s, TranscriptRead(view=TranscriptView.ALL))]
                     for s in ids}}


def _default(o):
    return asdict(o) if hasattr(o, "__dataclass_fields__") else str(o)


def _normalized(value: dict) -> dict:
    """The new code's projections in the base dump's shape: dataclasses as dicts, every other object by ``str``
    (the base side serializes with the same rule)."""
    return json.loads(json.dumps(value, default=_default))


def _load(dump: Path) -> dict:
    """The base dump as the new code's projections compare: dataclass-shaped dicts and enum names as the base wrote them."""
    return json.loads(dump.read_text())


def _check(work: Path) -> None:
    work.mkdir(parents=True, exist_ok=True)
    archive = _base_archive(work)
    print(f"base_archive={BASE_COMMIT}")
    script = work / "base_side.py"
    script.write_text(_BASE_SIDE.lstrip())
    home, dump = work / "home", work / "dump.json"
    _run_side(script, archive, home, "build", dump)
    base_dump = _load(dump)
    path = home / "state.db"
    ids = [SessionId(s) for s in base_dump["records"]]
    assert len(ids) == 3

    # (2) Read-only under the NEW code: no drift; the reader opens and reads all three sessions.
    assert open_store_admin(path, read_only=True).schema_drift_reason() is None
    with open_persistence_reader(path, check_drift=True) as reader:
        reader.ready()
        read_ids = {str(e.session.session_id) for e in reader.sessions.list_sessions(
            SessionQuery(order=SessionOrder.LAST_ACTIVE, include_children=True), SessionWindow(limit=20, offset=0))}
        assert read_ids == {str(s) for s in ids}, read_ids
    print("store_ro_open=ok")

    # (2) Read-write under the NEW code: the two columns exist with NULL on every row; the projections equal the base dump.
    with open_persistence(profile_scope(home=home), eager=True) as store:
        with sqlite3.connect(path) as conn:
            columns = [row[1] for row in conn.execute("PRAGMA table_info(sessions)")]
            assert columns[-2:] == ["label", "branch_summary"], columns[-3:]
            assert conn.execute("SELECT COUNT(*) FROM sessions WHERE label IS NOT NULL OR branch_summary IS NOT NULL").fetchone()[0] == 0
        again = _normalized(_projections(store, ids))
    for record in again["records"].values():     # the only new keys are the two declared ones, both NULL on an old store
        assert record.pop("label") is None and record.pop("branch_summary") is None
    if again != base_dump:
        for key in ("list", "records", "rows"):
            if again[key] != base_dump[key]:
                first = next((k for k in again[key] if again[key][k] != base_dump[key][k]), None) if key != "list" else 0
                raise AssertionError(f"projection {key} differs at {first!r}: new={again[key][first]!r} base={base_dump[key][first]!r}")
    assert again == base_dump
    print("store_rw_open=ok")
    print("projection_diff_lines=0")

    # (3) The NEW code writes a label below the verbs; the BASE code re-opens read-write and sees everything unchanged.
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE sessions SET label=? WHERE id=?", ("alpha", str(ids[1])))
        conn.commit()
    _run_side(script, archive, home, "verify", dump)


def test_previous_release_store_handoff(tmp_path):
    _check(tmp_path / "cp3d")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="cp3d-compat-") as tmp:
        _check(Path(tmp) / "check")
