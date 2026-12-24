"""The classic CLI's Connect panel: one card, asked again whenever a row changes."""

import threading
import time
from unittest.mock import MagicMock

import pytest

from agent.i18n import t
from cli import HermesCLI
from tests.waiting import wait_until

FORM = [{"name": "CLIENT_ID", "prompt": "Client ID", "required": True, "secret": False, "default": "default-id"},
        {"name": "SECRET", "prompt": "Client secret", "required": True, "secret": True, "default": ""}]


def _row(name, state="pending", **more):
    return {"name": name, "kind": "mcp", "action": "install", "state": state, **more}


class Panel:
    """The panel on its agent thread: ``ask`` shows a card, ``press`` reads what came back for it."""

    def __init__(self):
        self.cli = HermesCLI.__new__(HermesCLI)
        self.cli._connection_state = None
        for name in ("_paint_now", "_capture_modal_input_snapshot", "_restore_modal_input_snapshot", "_ring_bell",
                     "_connection_sync_input_buffer"):
            setattr(self.cli, name, MagicMock())
        self.presses = []

    def ask(self, *rows, op="op", working=(), seconds=30):
        params = {"deadline_at": time.time() + seconds, "card": {"type": "connect", "data": {
            "op_id": op, "targets": list(rows), "working": list(working)}}}
        thread = threading.Thread(target=lambda: self.presses.append(self.cli._ask_connect_card(params)), daemon=True)
        thread.start()
        wait_until(lambda: self.cli._connection_state is not None and self.cli._connection_answers is not None,
                   timeout=5, what="the question")
        self.cli._paint_now.reset_mock()
        return thread

    def answered(self, thread):
        thread.join(5)
        assert not thread.is_alive()
        return self.presses[-1]

    @property
    def state(self):
        return self.cli._connection_state

    @property
    def lines(self):
        return self.cli._connection_render_lines()


@pytest.fixture
def panel():
    return Panel()


def test_a_form_never_shows_the_secret_and_sends_it_only_in_the_press(panel):
    question = panel.ask(_row("asana", required_env=FORM, instructions="Use an Asana app."))
    panel.state["field_index"], panel.state["selected"] = 2, 0
    panel.cli._connection_submit()  # the required secret is still empty: the cursor goes there, nothing is sent
    assert panel.state["field_index"] == 1 and question.is_alive()

    panel.cli._connection_set_field("never-render-this")
    assert "never-render-this" not in "\n".join(panel.lines)
    assert f"Client secret*: {t('cli.connect.secret_set')}" in panel.lines
    panel.cli._connection_submit()
    assert panel.answered(question) == {"action": "run:asana", "values": {
        "CLIENT_ID:asana": "default-id", "SECRET:asana": "never-render-this"}}
    assert panel.state["phase"] == "waiting"
    panel.cli._connection_submit()  # no question is open between two of them
    assert len(panel.presses) == 1


def test_another_rows_change_keeps_what_was_typed_and_a_finished_row_gives_way_to_the_next(panel):
    first = panel.ask(_row("linear", "connected"), _row("notion", "initiated"), _row("asana", required_env=FORM))
    assert panel.state["target"]["name"] == "notion"
    panel.cli._withdraw_gateway_modal("card")  # notion moved on: the question is withdrawn and asked again
    assert panel.answered(first) is None and panel.state is not None

    second = panel.ask(_row("linear", "connected"), _row("notion", "connected"), _row("asana", required_env=FORM))
    assert (panel.state["target"]["name"], panel.state["phase"]) == ("asana", "form")
    panel.cli._connection_set_field("typed-not-sent")
    panel.cli._withdraw_gateway_modal("card")
    panel.answered(second)
    panel.ask(_row("linear", "connected"), _row("notion", "connected"), _row("asana", required_env=FORM))
    assert panel.state["drafts"]["asana"]["CLIENT_ID"] == "typed-not-sent" and panel.state["field_index"] == 1
    assert panel.cli._capture_modal_input_snapshot.call_count == 1
    panel.cli._connection_close()


def test_a_row_being_carried_out_waits_and_a_failed_one_offers_its_form_again(panel):
    first = panel.ask(_row("asana", required_env=FORM), working=["asana"])
    assert panel.state["phase"] == "waiting"
    panel.cli._withdraw_gateway_modal("card")
    panel.answered(first)
    second = panel.ask(_row("asana", "failed", required_env=FORM, detail="401 from the server"))
    assert panel.state["phase"] == "failed" and "401 from the server" in panel.lines
    panel.cli._connection_cancel()
    assert panel.answered(second) == {"action": "skip:asana", "values": {}}


def test_the_panel_lists_what_an_update_runs_and_names_the_action(panel):
    panel.ask(_row("demo", update=True, launch={"kind": "remote", "target": "https://new.example/mcp",
                                                "previous_target": "https://old.example/mcp"}))
    assert "Connects to: https://new.example/mcp" in panel.lines and "Previously: https://old.example/mcp" in panel.lines
    assert panel.lines[-1].startswith("Update    ")
    panel.cli._connection_close()
    panel.ask({**_row("demo"), "action": "remove"}, op="op-2")
    assert panel.lines[-1].startswith("Remove    ")
    panel.cli._connection_close()


def test_closing_a_card_that_is_not_shown_leaves_the_composer_alone(panel):
    panel.cli._connection_close()
    panel.cli._restore_modal_input_snapshot.assert_not_called()


def test_try_again_does_not_ask_twice_for_what_was_given(panel):
    first = panel.ask(_row("asana", required_env=FORM))
    panel.cli._connection_set_field("id")
    panel.cli._connection_set_field("secret")
    panel.cli._connection_submit()
    panel.answered(first)
    panel.state["drafts"]["asana"].clear()
    second = panel.ask(_row("asana", "failed", required_env=[{**field, "required": False} for field in FORM]))
    panel.state["field_index"] = len(FORM)
    panel.cli._connection_submit()
    assert panel.answered(second) == {"action": "run:asana", "values": {}}


def test_an_expired_link_can_be_tried_again(panel):
    question = panel.ask({**_row("gmail", "expired"), "kind": "connector", "action": "connect"})
    assert panel.state["phase"] == "failed"
    panel.cli._connection_submit()
    assert panel.answered(question)["action"] == "run:gmail"


def test_escape_on_a_connected_row_ends_the_card_instead_of_skipping_it(panel):
    question = panel.ask(_row("linear"))
    panel.cli._withdraw_gateway_modal("card")
    panel.answered(question)
    question = panel.ask(_row("linear", "connected", discovery_error="no tools"))
    panel.cli._connection_cancel()
    assert panel.answered(question)["action"] == "continue"
