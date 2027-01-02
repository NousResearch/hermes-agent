"""Write ``v1_0_4.db``: a state.db as Hermes v1.0.4 leaves it, one release before ``sessions_change_journal``.

Tag ``v1.0.4`` is commit 3158e0779add50282a6fa69e16e4eb2a26a9a623. The tag's own ``hermes_state.SessionDB`` writes
the store in a child interpreter under a throwaway HERMES_HOME, so the schema is exactly what that release creates:

    git worktree add --detach <checkout> v1.0.4
    python tests/fixtures/state_db/make_v1_0_4.py <checkout>

The interpreter must import the tag's dependencies (this repo's test environment does). The script checks that the
three ``sessions_list_revision`` triggers exist and ``sessions_change_journal`` does not, then writes the
checkpointed store beside itself in WAL mode, as the release leaves it at rest.
"""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path

TAG_COMMIT = "3158e0779add50282a6fa69e16e4eb2a26a9a623"
OUT = Path(__file__).with_name("v1_0_4.db")
SESSIONS = (("fixture-alpha", "Fixture alpha"), ("fixture-beta", "Fixture beta"), ("fixture-gamma", "Fixture gamma"))
TRIGGERS = {"sessions_list_revision_insert", "sessions_list_revision_delete", "sessions_list_revision_update"}

_WRITE = """
import sys
from pathlib import Path
from hermes_state import SessionDB

db = SessionDB(Path(sys.argv[1]))
for sid, title in {sessions!r}:
    db.create_session(sid, "cli")
    db.set_session_title(sid, title)
    db.append_message(sid, "user", "hello from " + title)
    db.append_message(sid, "assistant", "reply to " + title)
db.close()
"""


def main(checkout: Path) -> None:
    head = subprocess.run(["git", "-C", str(checkout), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    if head.stdout.strip() != TAG_COMMIT:
        raise SystemExit(f"{checkout} is at {head.stdout.strip()}, not v1.0.4 ({TAG_COMMIT})")
    with tempfile.TemporaryDirectory() as home:
        store = Path(home) / "state.db"
        # The tag's modules first; the rest of the path keeps the test environment's dependencies importable.
        path = os.pathsep.join(filter(None, (str(checkout), os.environ.get("PYTHONPATH"))))
        env = {**os.environ, "HERMES_HOME": home, "PYTHONPATH": path}
        subprocess.run([sys.executable, "-c", _WRITE.format(sessions=SESSIONS), str(store)], cwd=checkout, env=env,
                       check=True)
        with closing(sqlite3.connect(store)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master")}
            if TRIGGERS - names:
                raise SystemExit(f"v1.0.4 store lacks triggers {sorted(TRIGGERS - names)}")
            if "sessions_change_journal" in names:
                raise SystemExit("v1.0.4 store already has sessions_change_journal")
            count = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            if count != len(SESSIONS):
                raise SystemExit(f"expected {len(SESSIONS)} sessions, found {count}")
            OUT.unlink(missing_ok=True)
            conn.execute("VACUUM INTO ?", (str(OUT),))
        with closing(sqlite3.connect(OUT)) as out:  # VACUUM INTO writes rollback mode; the release keeps WAL
            if out.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise SystemExit("could not put the fixture in WAL mode")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
