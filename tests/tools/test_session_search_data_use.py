import json

import pytest

from agent.message_metadata import stamp_data_use
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session
from tools.connectors.data_use import collect_data_use
from tools.session_search_tool import session_search


@pytest.fixture
def stores(tmp_path):
    with open_persistence(profile_scope(home=tmp_path), eager=True) as db:
        seed_session(db, "s_mail", "cli")
        tool_row = {"role": "tool", "tool_call_id": "c1", "content": "Invoice from Acme, due Friday"}
        stamp_data_use(tool_row, ["no_training"])
        seed_messages(db, "s_mail", {"role": "user", "content": "check my gmail for the acme invoice"},
                      {"role": "assistant", "content": "", "tool_calls": [
                          {"id": "c1", "type": "function", "function": {"name": "tool_call", "arguments": "{}"}}]},
                      tool_row, {"role": "assistant", "content": "The acme invoice is due Friday."})
        seed_session(db, "s_plain", "cli")
        seed_messages(db, "s_plain", {"role": "user", "content": "plan the offsite agenda"},
                      {"role": "assistant", "content": "Here is an offsite agenda."})
        with open_persistence_reader(tmp_path) as persistence:
            yield db, persistence


@pytest.mark.parametrize("call,expected", [
    ({"session_id": "s_mail"}, {"no_training"}),
    ({"query": "acme invoice", "role_filter": "tool"}, {"no_training"}),
    ({"session_id": "s_plain"}, set()),
], ids=["read", "discover", "untainted"])
def test_recalled_connector_rows_carry_their_data_use_into_the_dispatch(stores, call, expected):
    db, persistence = stores
    with collect_data_use() as sink:
        result = json.loads(session_search(db=db, persistence=persistence, current_session_id="s_new", **call))
    assert result["success"] is True and sink == expected
