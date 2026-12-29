"""``API_SERVER_UNATTENDED`` declares an API server whose only client is an automation (an
orchestrator that retries on its own). Without it, an API turn lost across a restart is fenced
``unknown`` as a person's turn and pauses its session: every later run on that session is refused
until someone sends /discard, and a headless client never does."""
import pytest

from gateway.session_unattended_unknown import is_unattended


def api_row():
    return {"principal_id": "api", "payload": {"api_turn_v1": {"settings": {}}}}


def test_api_turn_is_a_persons_turn_by_default(monkeypatch):
    monkeypatch.delenv("API_SERVER_UNATTENDED", raising=False)
    assert not is_unattended(api_row())


@pytest.mark.parametrize("value", ["true", "1", "yes", "TRUE"])
def test_declared_unattended_api_server_settles_its_lost_turns(monkeypatch, value):
    monkeypatch.setenv("API_SERVER_UNATTENDED", value)
    assert is_unattended(api_row())


def test_the_declaration_covers_api_turns_only(monkeypatch):
    monkeypatch.setenv("API_SERVER_UNATTENDED", "true")
    assert not is_unattended({"principal_id": "user:telegram:42", "payload": {}})
