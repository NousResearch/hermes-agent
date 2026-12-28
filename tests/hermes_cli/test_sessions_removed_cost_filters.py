"""The retired cost bounds select sessions to delete: a caller that still sends one is refused before any
session is read, never answered with a wider match. Unused ones (an older client's nulls) stay harmless."""

import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.mark.parametrize("sub", ["prune", "archive", "export"])
@pytest.mark.parametrize("flag", [["--max-cost", "0.01"], ["--min-cost=5"], ["--max-cos", "1"]])
def test_cli_stops_on_a_removed_cost_flag(monkeypatch, capsys, sub, flag):
    import hermes_cli.main as main_mod
    from hermes_cli import sessions_cmd
    ran = []
    monkeypatch.setattr(sessions_cmd, "cmd_sessions", lambda *a, **k: ran.append(a))
    monkeypatch.setattr(sys, "argv", ["hermes", "sessions", sub, "--source", "cli", *flag, "--yes"])
    with pytest.raises(SystemExit) as exited:
        main_mod.main()
    assert exited.value.code == 2 and not ran
    assert "was removed because" in capsys.readouterr().err


def test_script_args_with_a_removed_cost_bound_are_refused():
    from types import SimpleNamespace

    from hermes_cli.session_filters import build_prune_filters
    from hermes_cli.sessions_cmd import _any_filter_args
    for name in ("min_cost", "max_cost"):
        args = SimpleNamespace(**{name: 0.0})
        assert _any_filter_args(args)
        with pytest.raises(ValueError, match=f"{name} was removed because"):
            build_prune_filters(args)
    assert build_prune_filters(SimpleNamespace(source="cli", max_cost=None))["source"] == "cli"


def test_http_prune_refuses_a_removed_cost_field():
    from hermes_cli.web_models import SessionPrune
    app, ran = FastAPI(), []

    @app.post("/api/sessions/prune")
    async def prune(body: SessionPrune):
        ran.append(body)
    client = TestClient(app)
    for field in ("min_cost", "max_cost"):
        refused = client.post("/api/sessions/prune", json={"source": "cli", field: 0})
        assert refused.status_code == 422 and f"{field} was removed because" in refused.text
    assert not ran
    assert client.post("/api/sessions/prune", json={"source": "cli", "max_cost": None}).status_code == 200


def test_gateway_prune_refuses_a_removed_cost_filter():
    from gateway.session_prune import _filters
    from persistence.core.errors import AuthorityRefusal
    with pytest.raises(AuthorityRefusal) as refused:
        _filters({"source": "cli", "max_cost": 0.01})
    assert refused.value.field == "max_cost" and "was removed because" in refused.value.detail
    assert _filters({"source": "cli", "min_cost": None, "max_cost": None}) == {"source": "cli"}
