"""What the Connect card offers for each row, and what each press may carry."""

import pytest

from tools.cards.connect import CONNECT, ConnectData
from tools.cards.model import CardAnswer, InvalidAnswer, check_answer

TOKEN = {"name": "TOKEN", "prompt": "Token", "required": True, "secret": True, "default": "saved-secret"}
REGION = {"name": "REGION", "prompt": "Region", "required": False, "secret": False, "default": "eu"}


def _row(name, state="pending", *, kind="mcp", action="install", **more):
    return {"name": name, "kind": kind, "action": action, "state": state, **more}


def _data(*rows, working=()):
    return ConnectData.model_validate({"op_id": "op-1", "targets": list(rows), "working": list(working)})


def _offered(row, working=()):
    return [action.id.partition(":")[0] for action in CONNECT.view(_data(row, working=working)).actions if ":" in action.id]


@pytest.mark.parametrize("row, offered", [
    (_row("linear"), ["run", "skip"]),
    (_row("linear", "failed"), ["run", "skip"]),
    (_row("linear", "initiated"), ["skip"]),
    (_row("linear", "connected"), []),
    (_row("linear", "skipped"), []),
    (_row("gmail", kind="connector", action="connect"), ["skip"]),
    (_row("gmail", "expired", kind="connector", action="connect"), ["run", "skip"]),
    (_row("linear", action="authorize"), ["skip"]),
    (_row("linear", action="authorize", required_env=[TOKEN]), ["run", "skip"]),
], ids=["install", "failed", "started", "connected", "skipped", "an app whose link is being made", "an expired link",
        "a sign-in whose link is being made", "new credentials"])
def test_a_row_offers_only_what_it_can_do_now(row, offered):
    assert _offered(row) == offered


def test_a_row_being_carried_out_is_not_run_again():
    assert _offered(_row("linear"), working=["linear"]) == ["skip"]


def test_a_saved_secret_stays_off_the_screen_and_a_plain_default_is_filled_in():
    data = _data(_row("linear", required_env=[TOKEN, REGION]))
    fields = {field.id: (field.kind, field.value) for field in CONNECT.view(data).fields}
    assert fields == {"TOKEN:linear": ("secret", None), "REGION:linear": ("text", "eu")}


def test_a_press_carries_the_fields_of_its_own_row_and_needs_only_those():
    view = CONNECT.view(_data(_row("linear", required_env=[TOKEN]), _row("notion", required_env=[TOKEN])))
    check_answer(view, 1, CardAnswer(rev=1, action="run:linear", values={"TOKEN:linear": "x"}))
    for action, values in (("run:linear", {"TOKEN:linear": "x", "TOKEN:notion": "y"}), ("run:notion", {"TOKEN:linear": "x"}),
                           ("skip:linear", {"TOKEN:linear": "x"})):
        with pytest.raises(InvalidAnswer):
            check_answer(view, 1, CardAnswer(rev=1, action=action, values=values))


def test_installing_from_the_catalog_replaces_nothing_unless_asked():
    values = {field.id: field.value for field in CONNECT.view(_data(_row("notes", kind="plugin"))).fields}
    assert (values["enable:notes"], values["force:notes"]) == (True, False)
