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
    _UNCERTAIN_FIRSTS,
    _Wire,
    _real_client,
    _sent,
)
from tools.connectors import dispatch
from tools.connectors.dispatch_facts import collect_dispatch_facts

_gateway_session = fixtures._gateway_session


def _dispatch(monkeypatch, *outcomes):
    _real_client(monkeypatch, _Wire(*outcomes))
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
