"""Generated values are validated at creation only, never on a carried store."""

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import harness as h
import pytest


def test_generated_store(tmp_path):
    release = "0.23.1"
    name = "fresh-" + release
    root = h.stage(name, release, tmp_path)
    now = datetime.now(UTC)
    run = (now - timedelta(seconds=1), now)
    owned = [h.Owned("state.db")]
    fields = [f for f in h.generated(name, release) if f.path == "state.db"]
    assert {f.key or f.pragma for f in fields} == {
        "store_instance_id",
        "db_file_generation",
        "store_created_at_utc",
        "application_id",
    }
    for f in fields:
        good, bad = {
            "UUID4": (str(uuid4()), uuid4().hex),
            "UUID4 hex": (uuid4().hex, "invalid"),
            "RFC3339 UTC within run": (now.isoformat(), (now + timedelta(days=1)).isoformat()),
            "positive integer": (12, 0),
        }[f.validator]
        assert f.valid(good, run) and not f.valid(bad, run)
        with closing(sqlite3.connect(root / "state.db", autocommit=True)) as db:
            if f.key:
                db.execute("UPDATE state_meta SET value=? WHERE key=?", (good, f.key))
            else:
                db.execute("pragma application_id=12")
    h.assert_owned_matches(root, name, release, owned=owned, created=True, run=run)
    with closing(sqlite3.connect(root / "state.db", autocommit=True)) as db:
        db.execute("pragma application_id=0")
    with pytest.raises(AssertionError, match="application_id"):
        h.assert_owned_matches(root, name, release, owned=owned, created=True, run=run)
    assert not h.generated(name, "0.23.2")
    with pytest.raises(AssertionError, match="store_instance_id"):
        h.assert_owned_matches(root, name, "0.23.2", owned=owned, created=True, run=run)


def test_auth_and_install(tmp_path):
    name = "0.23.1"
    root = h.stage(name, name, tmp_path)
    owned = [h.Owned("auth.json"), h.Owned("install_id")]
    now = datetime.now(UTC)
    run = (now, now)
    for path in root.rglob("auth.json"):
        raw = path.read_bytes()
        path.write_bytes(raw.replace(json.loads(raw)["updated_at"].encode(), now.isoformat().encode()))
    (root / "install_id").write_bytes(uuid4().hex.encode() + b"\n")
    h.assert_owned_matches(root, name, name, owned=owned, created=True, run=run)
    (root / "install_id").write_bytes(b"wrong\n")
    with pytest.raises(AssertionError, match="install_id"):
        h.assert_owned_matches(root, name, name, owned=owned, created=True, run=run)
    with pytest.raises(AssertionError, match=r"auth\.json"):
        h.assert_owned_matches(
            root, name, name, owned=owned, created=True, run=(now, now - timedelta(seconds=1))
        )
