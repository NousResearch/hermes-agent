"""Classic-CLI launch route picks without `-m` (`--provider <entry>`, a `model.default` alias) as they reach
gateway ``session.create`` (scripted gateway from test_gateway_session_store, no live one)."""
import types
from contextlib import asynccontextmanager

import pytest

from hermes_cli.gateway_connection import GatewayConnection
from hermes_cli.gateway_session_store import GatewaySessionStore
from tests.hermes_cli.test_gateway_session_store import FakeClient, _frozen_launch


@pytest.fixture
def store():  # same scripted store as test_gateway_session_store / test_cli_profile_toolsets
    client = FakeClient()

    @asynccontextmanager
    async def connect():
        yield client
    conn = GatewayConnection(connect=connect)
    conn.start(5)
    yield GatewaySessionStore(conn), client
    conn.close()


def test_explicit_provider_without_model_survives_launch_policy(store):
    """`--provider <entry>` without `-m` reaches session.create as a provider-only pick: the owner fills the
    entry's default model, so the CLI's resolved default is never sent as a typed `-m` (which the owner would
    decode as a same-named alias, onto that alias's endpoint)."""
    from hermes_cli.cli_init_mixin import CLIInitMixin

    db, client = store
    host = types.SimpleNamespace(
        session_id="local-old",
        _resumed=False,
        enabled_toolsets=["file"],
        _session_db=GatewaySessionStore(db.connection),
        model="cfg-model",
        _explicit_model_override=False,
        _explicit_provider="custom:opencode-go",
        _typed_provider="custom:opencode-go",
        requested_provider="custom:opencode-go"
    )
    CLIInitMixin._ensure_gateway_session(host)

    created = [p for m, p in client.calls if m == "session.create"][-1]
    assert created["provider"] == "custom:opencode-go", created
    assert "model" not in created, created


def test_config_default_alias_provider_is_not_a_launch_pick(store):
    """No `--provider` and no `-m`: a provider the CLI derived from its own config default (an alias) is not
    launch policy, so a (remote) gateway runs its own profile default route."""
    from hermes_cli.cli_init_mixin import CLIInitMixin

    db, client = store
    host = types.SimpleNamespace(session_id="local-old", _resumed=False, enabled_toolsets=["file"],
                                 _session_db=GatewaySessionStore(db.connection), model="alias-model",
                                 _explicit_model_override=False, _explicit_provider="custom",
                                 _typed_provider=None, requested_provider="custom")
    CLIInitMixin._ensure_gateway_session(host)
    created = [p for m, p in client.calls if m == "session.create"][-1]
    assert "model" not in created and "provider" not in created, created


def test_url_bearing_default_alias_sends_its_model_with_its_endpoint(store, monkeypatch):
    """No flags, `model.default` a URL-bearing alias: the alias's endpoint and key ride session.create, so its
    model and provider go with them (the owner never decodes a model beside an explicit endpoint)."""
    import json
    import cli
    from hermes_cli import model_switch
    from hermes_cli.cli_init_mixin import CLIInitMixin
    from hermes_constants import get_hermes_home

    cfg = {"model": {"provider": "custom", "default": "localqwen", "base_url": "http://profile.invalid/v1",
                     "aliases": {"localqwen": {"model": "qwen3.5:4b", "provider": "custom",
                                               "base_url": "http://alias.invalid/v1", "api_key": "sk-alias"}}}}
    (get_hermes_home() / "config.yaml").write_text(json.dumps(cfg), encoding="utf-8")  # JSON is YAML
    monkeypatch.setattr(cli, "CLI_CONFIG", cfg)
    monkeypatch.setattr(model_switch, "DIRECT_ALIASES", {})
    db, client = store
    host = types.SimpleNamespace(session_id="local-old", _resumed=False, enabled_toolsets=["file"],
                                 _session_db=GatewaySessionStore(db.connection))
    CLIInitMixin._init_model_and_provider(host, None, None, None, None)
    CLIInitMixin._ensure_gateway_session(host)
    created = [p for m, p in client.calls if m == "session.create"][-1]
    assert (created.get("model"), created.get("base_url"), created.get("api_key")) == (
        "qwen3.5:4b", "http://alias.invalid/v1", "sk-alias"), created


def test_provider_only_resume_keeps_the_frozen_route(store):
    """`-r <id> --provider <the session's entry>` without `-m` resumes on the session's frozen model: the
    provider-only pick (and the model it resolves to) is for a NEW session, never a refused `-m` change."""
    from hermes_cli.cli_init_mixin import CLIInitMixin

    db, client = store
    _frozen_launch(client, {"model": "other-b", "provider": "custom:opencode-go"})
    host = types.SimpleNamespace(session_id="local-old", _resumed=True, enabled_toolsets=["file"],
                                 _session_db=GatewaySessionStore(db.connection), model="cfg-model",
                                 _explicit_model_override=False, _explicit_provider="custom:opencode-go",
                                 _typed_provider="custom:opencode-go", requested_provider="custom:opencode-go")
    CLIInitMixin._ensure_gateway_session(host)
    assert host.session_id == "local-old" and "session.create" not in [m for m, _ in client.calls]
