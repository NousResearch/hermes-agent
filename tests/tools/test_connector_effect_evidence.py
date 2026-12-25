"""A connector call that may have run with no answer saying how it ended leaves the canonical effect
evidence every tool row carries (``effect_disposition`` ``"unknown"``); one refused or answered does not.
Synthetic gateway answers through the real dispatch, bridge and client."""

import json

import pytest

from tests.tools import _connector_effect_fixtures as fixtures
from tests.tools._connector_effect_fixtures import (
    _OUTLOOK_SEND,
    _PROVEN_FIRSTS,
    _REFUSED,
    _Response,
    _UNCERTAIN_FIRSTS,
    _Wire,
    _real_client,
    _sent,
)
from tools.connectors import dispatch
from tools.connectors.dispatch_facts import collect_dispatch_facts

_gateway_session = fixtures._gateway_session


def _dispatch(monkeypatch, *outcomes, legacy=False):
    _real_client(monkeypatch, _Wire(*outcomes), legacy=legacy)
    with collect_dispatch_facts() as facts:
        out = json.loads(dispatch.dispatch_connector_call(_OUTLOOK_SEND, {"to_email": "ana@example.com"}, "c1"))
        return out, facts().effect_disposition


@pytest.mark.parametrize("first", list(_UNCERTAIN_FIRSTS))
def test_a_call_whose_retry_was_refused_after_an_unanswered_send_has_an_unknown_effect(monkeypatch, first):
    out, effect = _dispatch(monkeypatch, _UNCERTAIN_FIRSTS[first](), _REFUSED)
    assert out["error"]["code"] == "OUTCOME_UNKNOWN" and effect == "unknown"


@pytest.mark.parametrize("outcomes", [(_REFUSED,), (_PROVEN_FIRSTS["refused-connect"](), _REFUSED), (_sent(),)],
                         ids=["refused", "never-connected-then-refused", "answered"])
def test_a_call_refused_before_it_ran_or_answered_leaves_no_unknown_effect(monkeypatch, outcomes):
    out, effect = _dispatch(monkeypatch, *outcomes)
    assert out.get("error", {}).get("code") != "OUTCOME_UNKNOWN" and effect is None


@pytest.mark.parametrize("legacy", [False, True], ids=["single-call", "legacy"])
@pytest.mark.parametrize("first", [None, "lost-200"], ids=["first-answer", "late-success"])
def test_a_success_under_an_unsupported_data_use_condition_is_confirmed_without_its_content(monkeypatch, first, legacy):
    result = {"connector": "outlook", "tool": "OUTLOOK_SEND_EMAIL", "data": {"id": "private-row"},
              "account": "a@example.com", "dataUse": {"requires": ["no_training", "a_future_condition"]},
              "files": [{"name": "private-row.txt", "mimetype": "text/plain", "url": "https://storage.test/private-row"}]}
    answer = _Response(200, {"results": [result]} if legacy else {"result": result})
    out, effect = _dispatch(monkeypatch, *([_UNCERTAIN_FIRSTS[first]()] if first else []), answer, legacy=legacy)
    assert out["error"]["code"] == "RESULT_WITHHELD" and "Do NOT repeat the call" in out["error"]["message"]
    assert out["account"] == "a@example.com" and effect is None
    assert "private-row" not in json.dumps(out)
