"""Presentation-only compatibility for Discord routing preambles already in saved rows."""
from copy import deepcopy

from tui_gateway.server import _history_to_messages


def test_legacy_routing_note_requires_matching_saved_message_id():
    note = (
        "[Triggering message id: `123` \u2014 only needed for an explicit message action. "
        "Hermes sends your final reply to this conversation automatically.]"
    )
    stock_note = (
        "[Triggering message id: `456` \u2014 use as `message_id` for reply/react/pin via the discord tools.]"
    )
    history = [
        {"role": "user", "platform_message_id": "123", "content": f"{note}\n\nA real message."},
        {"role": "user", "message_id": "123", "content": f"[Earlier context]\n{note}\n\nA reply."},
        {"role": "user", "platform_message_id": "123", "content": f"{note}\n\nI quoted the note:\n{note}\n\nThen continued."},
        {"role": "user", "platform_message_id": "other", "content": f"I saw:\n{note}"},
        {"role": "user", "content": note},
        {"role": "user", "message_id": "123", "content": f"{note} was included above."},
        {"role": "assistant", "content": f"Echo: {note}"},
        {"role": "user", "message_id": "456", "content": f"{stock_note}\n\nA stock reply."},
    ]
    original = deepcopy(history)

    assert [row["text"] for row in _history_to_messages(history)] == [
        "A real message.",
        "[Earlier context]\nA reply.",
        f"I quoted the note:\n{note}\n\nThen continued.",
        f"I saw:\n{note}",
        note,
        f"{note} was included above.",
        f"Echo: {note}",
        "A stock reply.",
    ]
    assert history == original
