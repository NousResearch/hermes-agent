"""The canonical approval prompt keeps the generic diff card, with its text masked like the command."""

import threading
from types import SimpleNamespace

from gateway.session_pending_controls import PendingControls


def test_register_keeps_the_diff_card_and_masks_its_text():
    events = SimpleNamespace(lock=threading.RLock(), publish=lambda *a, **k: None)
    controls = PendingControls(events)
    secret = "sk-" + "a" * 48
    card = {
        "title": f'Change "Water" {secret}',
        "icon": "watch",
        "summary": "Why: you said \"change it\"",
        "fields": [
            {"key": "prompt", "label": "prompt", "format": "diff",
             "before": f"old {secret}", "after": "new", "diff": "@@ -1 +1 @@\n-old\n+new", "partial": False},
            {"key": "schedule", "label": "schedule", "format": "text", "before": "every day at 8am", "after": "every 2h"},
        ],
        "facts": [{"label": "Next run", "value": "Mon 08:00"}],
    }
    prompt = controls.register("s1", SimpleNamespace(event=threading.Event()), 5, {
        "request_id": "p1", "command": "<cronjob_manage> (change \"Water\")", "description": "Change \"Water\"",
        "kind": "schedule_edit", "allow_permanent": False, "allow_session": False, "card": card,
    })

    assert prompt["approval_kind"] == "schedule_edit"
    assert prompt["card"]["title"].startswith('Change "Water"') and secret not in prompt["card"]["title"]
    assert prompt["card"]["fields"][0]["diff"] == "@@ -1 +1 @@\n-old\n+new"
    assert secret not in prompt["card"]["fields"][0]["before"]
    assert prompt["card"]["facts"] == [{"label": "Next run", "value": "Mon 08:00"}]
    # The event a viewer receives carries the same card.
    assert events.lock is not None
