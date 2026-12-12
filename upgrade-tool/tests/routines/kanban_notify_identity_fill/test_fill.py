"""Only a matching authoritative identity fills a blank, in the tagged cell."""

from dataclasses import replace
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.notify_identity_memory import Identity, Memory
from hermes_upgrade.routines.kanban_notify_identity_fill import VARIANTS


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: v.since)
def test_matching_identity_does_not_register_or_override(db, variant):
    db.executescript("""
      CREATE TABLE kanban_notify_subs(task_id, platform, chat_id, thread_id, user_id, user_id_alt,
        notifier_profile, chat_type, last_event_id, PRIMARY KEY(task_id,platform,chat_id,thread_id));
      INSERT INTO kanban_notify_subs VALUES('test','slack','chat','',NULL,'','bound','group',19),
                                          ('test','slack','chat','thread',NULL,'',NULL,'dm',25);
    """)
    registration = Identity("test", "slack", "chat", user_id="u", user_id_alt="alt", notifier_profile="other")
    state = PassState(variant.since, Mock(spec=HomeView), "kanban.db", Memory(), Mock(spec=StepContext))
    assert not variant.pending(db, state)
    variant.run(db, state)
    state.extra = Memory(replace(registration, chat_id="wrong"))
    assert not variant.pending(db, state)
    variant.run(db, state)
    state.extra = Memory(registration)
    assert variant.pending(db, state)
    variant.run(db, state)
    assert not variant.pending(db, state)
    assert db.execute(
        "SELECT user_id,user_id_alt,notifier_profile,chat_type,last_event_id "
        "FROM kanban_notify_subs ORDER BY thread_id"
    ).fetchall() == [
        ("u" if variant.since == "0.21.4" else None, "alt", "bound", "group", 19),
        (None, "", None, "dm", 25),
    ]


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda variant: variant.since)
def test_mixed_case_key_and_write_time_fill_guard(db, variant):
    db.executescript("""
      CREATE TABLE kanban_notify_subs(task_id, platform, chat_id, thread_id, user_id, user_id_alt,
        notifier_profile, PRIMARY KEY(task_id,platform,chat_id,thread_id));
      INSERT INTO kanban_notify_subs VALUES('test','Slack','chat','thread','bound','','');
      INSERT INTO kanban_notify_subs VALUES('test','slack','chat','thread','other','','');
      CREATE TRIGGER bind_profile AFTER UPDATE OF user_id_alt ON kanban_notify_subs
        WHEN NEW.platform='Slack' BEGIN
          UPDATE kanban_notify_subs SET notifier_profile='trigger-owner'
          WHERE task_id=NEW.task_id AND platform=NEW.platform AND thread_id=NEW.thread_id;
        END;
    """)
    identity = Identity(
        "test", "Slack", "chat", "thread", user_id="u", user_id_alt="alt", notifier_profile="p"
    )
    state = PassState(
        variant.since, Mock(spec=HomeView), "kanban.db", Memory(identity), Mock(spec=StepContext)
    )
    variant.run(db, state)
    assert db.execute(
        "SELECT platform,user_id,user_id_alt,notifier_profile FROM kanban_notify_subs ORDER BY platform"
    ).fetchall() == [
        ("Slack", "bound", "alt", "trigger-owner"),
        ("slack", "other", "", ""),
    ]
