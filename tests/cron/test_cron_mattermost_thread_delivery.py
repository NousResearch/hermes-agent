"""Cron delivery to a Mattermost thread target ('mattermost:<channel_id>:<root_post_id>')."""

from unittest.mock import patch

from cron.scheduler import _resolve_delivery_target


def test_mattermost_thread_target_keeps_thread_id():
    """'mattermost:<chat_id>:<root_post_id>' must resolve to chat_id + thread_id, NOT the raw
    composite as chat_id. Without the Mattermost target parser, pass_unresolved_references handed
    the composite to the adapter as the channel id, every post failed with a Mattermost 403
    permissions error, and thread-form cron deliveries were silently dropped."""
    job = {"deliver": "mattermost:abcdefghijklmnopqrstuvwxyz:zyxwvutsrqponmlkjihgfedcba"}
    with patch("gateway.channel_directory.resolve_channel_name", return_value=None):
        result = _resolve_delivery_target(job)
    assert result == {
        "platform": "mattermost",
        "chat_id": "abcdefghijklmnopqrstuvwxyz",
        "thread_id": "zyxwvutsrqponmlkjihgfedcba",
        "_resolved_from": "explicit",
    }
