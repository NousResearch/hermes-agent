"""A model pick on a busy session is queued by the owner: /model must say so, not claim a switch.

``session.mutate model`` answers ``deferred`` while a turn runs; the owner keeps the pick durably
and commits it at the next turn boundary. The turn keeps its route, so the CLI summary has to name
the pick as queued instead of "Model switched".
"""
from types import SimpleNamespace

from hermes_cli.model_switch import ModelSwitchResult
from tests.hermes_cli.test_cli_gateway_model_route import RecordingConnection, _agent
from tests.hermes_cli.test_cli_model_once import _StubCLI


class DeferringConnection(RecordingConnection):
    """The owner queues a model pick behind the running turn."""

    def call(self, method, *, timeout=None, **params):
        if method == "session.mutate" and params.get("operation") == "model":
            self.calls.append((method, params))
            return {"session_id": "s", "operation": "model", "status": "deferred",
                    "model": params["payload"]["model"],
                    "provider": params["payload"].get("provider", ""),
                    "revision": 7, "execution_generation": 3}
        return super().call(method, timeout=timeout, **params)


def _cli(monkeypatch, conn):
    import cli as cli_mod
    stub = _StubCLI()
    stub.agent = _agent(conn, model="old/model", provider="openrouter")
    stub._snapshot_model_runtime = cli_mod.HermesCLI._snapshot_model_runtime.__get__(stub)
    stub._session_db = None
    stub.session_id = "s"
    printed = []
    monkeypatch.setattr(cli_mod, "_cprint", lambda s, *a, **k: printed.append(str(s)))
    monkeypatch.setattr(cli_mod, "save_config_value", lambda *a, **k: None)
    monkeypatch.setattr("hermes_cli.inventory.load_picker_context", lambda: SimpleNamespace(
        user_providers=None, custom_providers=None,
        with_overrides=lambda **_: SimpleNamespace(user_providers=None, custom_providers=None)))
    monkeypatch.setattr("hermes_cli.model_switch.switch_model", lambda **_: ModelSwitchResult(
        success=True, new_model="claude-sonnet-4.6", target_provider="anthropic", api_key="sk-ant",
        base_url="https://api.anthropic.com", api_mode="anthropic_messages", provider_label="Anthropic"))
    monkeypatch.setattr("hermes_cli.model_switch.resolve_display_context_length", lambda *a, **k: None)
    return cli_mod, stub, printed


def test_a_pick_queued_behind_the_running_turn_is_reported_as_queued(monkeypatch):
    conn = DeferringConnection({"model": "old/model", "provider": "openrouter"})
    cli_mod, stub, printed = _cli(monkeypatch, conn)

    cli_mod.HermesCLI._handle_model_switch(stub, "/model claude-sonnet-4.6 --provider anthropic")

    text = "\n".join(printed)
    assert "queued" in text.lower(), printed
    assert "Model switched" not in text, printed


def test_a_committed_pick_still_reports_the_switch(monkeypatch):
    conn = RecordingConnection({"model": "old/model", "provider": "openrouter"})
    cli_mod, stub, printed = _cli(monkeypatch, conn)

    cli_mod.HermesCLI._handle_model_switch(stub, "/model claude-sonnet-4.6 --provider anthropic")

    text = "\n".join(printed)
    assert "Model switched" in text, printed
    assert "queued" not in text.lower(), printed


def test_gateway_agent_records_whether_the_owner_deferred(monkeypatch):
    deferred = _agent(DeferringConnection({"model": "old/model", "provider": "openrouter"}),
                      model="old/model", provider="openrouter")
    assert deferred.switch_model("claude-sonnet-4.6", "anthropic") is True
    assert deferred.deferred_model_switch is True

    committed = _agent(RecordingConnection({"model": "old/model", "provider": "openrouter"}),
                       model="old/model", provider="openrouter")
    assert committed.switch_model("claude-sonnet-4.6", "anthropic") is True
    assert committed.deferred_model_switch is False
