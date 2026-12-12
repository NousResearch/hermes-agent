"""A blank is not authorization to guess who originally subscribed."""

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import registry


def test_missing_identity_is_untouched_until_registration(tmp_path: Path) -> None:
    path = tmp_path / "kanban.db"
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript("""
            CREATE TABLE kanban_notify_subs(task_id, platform, chat_id, thread_id, user_id, user_id_alt,
                notifier_profile, PRIMARY KEY(task_id, platform, chat_id, thread_id));
            INSERT INTO kanban_notify_subs VALUES('test', 'slack', 'chat', '', 'user', '', 'owner');
        """)
    before = path.read_bytes(), path.stat().st_mtime_ns
    installation = discover(tmp_path)
    (step,) = (s for s in registry.steps("0.20.1") if s.id == "notify-identity")
    migration = api.Migration("0.20.0", "0.20.1", (step,))
    reporter = Mock(spec=api.Reporter)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    assert not result.owed
    assert reporter.step_finished.call_args.kwargs["skipped"]
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
