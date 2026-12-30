"""How stored transcript rows become the updates that replay them to an editor."""
import json

import pytest

from acp_adapter.history import _history_replay_updates
from agent.turn_failure_copy import CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_NOTICE
from session_rules.machinery_kind import PLUGIN_NOTICE_METADATA_KEY
from session_rules.summary_markers import _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER
from session_rules.turns import SUMMARY_PREFIX


def test_a_refused_row_projects_as_a_tagged_ask_and_its_notice():
    """Covers the projection only. A reopened editor does not show refused turns today: the store archives
    their rows and ``GatewayACPAgent._resume`` replays unarchived rows only."""
    updates = list(_history_replay_updates([
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hello there."},
        {"role": "user", "content": "refused ask", "display_kind": CONTENT_REFUSED_DISPLAY_KIND},
    ]))
    assert [(u.session_update, u.content.text) for u in updates] == [
        ("user_message_chunk", "hello"), ("agent_message_chunk", "Hello there."),
        ("user_message_chunk", "refused ask"), ("agent_message_chunk", CONTENT_REFUSED_NOTICE)]
    tagged = [bool((u.field_meta or {}).get("hermes", {}).get("contentRefused")) for u in updates]
    assert tagged == [False, False, True, False]


def test_a_plugin_notice_is_not_replayed_as_the_persons_message():
    """A plugin's hidden notice (stored metadata as a mapping or as JSON text) is never shown; the agent's
    answer to it and a composer's unmarked hidden send replay as before."""
    marker = {PLUGIN_NOTICE_METADATA_KEY: True}
    updates = list(_history_replay_updates([
        {"role": "user", "content": "notice", "display_kind": "hidden", "display_metadata": marker},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "notice as text", "display_kind": "hidden", "display_metadata": json.dumps(marker)},
        {"role": "user", "content": "widget send", "display_kind": "hidden"},
    ]))
    assert [(u.session_update, u.content.text) for u in updates] == [
        ("agent_message_chunk", "Noted."), ("user_message_chunk", "widget send")]


@pytest.mark.parametrize("content", [
    f"{SUMMARY_PREFIX}\nearlier turns\n\n{_SUMMARY_END_MARKER}\n\nnotice",
    f"{_MERGED_PRIOR_CONTEXT_HEADER}\nnotice\n\n{_MERGED_SUMMARY_DELIMITER}\n\n{SUMMARY_PREFIX}\nearlier turns\n\n{_SUMMARY_END_MARKER}",
], ids=["summary-then-notice", "notice-then-summary"])
def test_a_summary_merged_into_a_plugin_notice_replays_without_the_notice(content):
    """An editor gets the live rows alone, so the summary is all it shows of the compacted turns."""
    (update,) = _history_replay_updates([{"role": "user", "content": content, "display_kind": "hidden",
                                          "display_metadata": {PLUGIN_NOTICE_METADATA_KEY: True}}])
    assert "earlier turns" in update.content.text and "notice" not in update.content.text.replace(SUMMARY_PREFIX, "")
    assert update.field_meta == {"hermes": {"compactionSummary": True}}
