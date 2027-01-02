"""A /model switch's preflight probes (context length, pricing) send the session's current key only to the
session's current endpoint: a keyless switch to another host probes it keyless (#161848)."""

from types import SimpleNamespace

import pytest

from hermes_cli.runtime_provider_missing_key import switch_probe_key

A, B = "https://gateway-a.example/v1", "https://gateway-b.example/v1"


@pytest.mark.parametrize("new_key,new_url,expected", [
    ("", B, ""),                  # keyless switch to another host: never the old key
    ("", A + "/", "old-key"),     # same endpoint: the session's key still belongs there
    ("", None, "old-key"),        # no endpoint in the result: the probe goes to the current one
    ("new-key", B, "new-key"),    # the switch's own key always wins
])
def test_switch_probe_key(new_key, new_url, expected):
    assert switch_probe_key(SimpleNamespace(api_key=new_key, base_url=new_url), "old-key", A) == expected


def test_gateway_preflight_probe_never_sends_the_old_key_to_the_new_host(monkeypatch):
    from hermes_cli import context_switch_guard as guard
    seen = {}

    def _ctx(model, provider, *, base_url, api_key, **_kw):
        seen.update(base_url=base_url, api_key=api_key)
        return 100_000

    monkeypatch.setattr(guard, "resolve_display_context_length", _ctx)
    agent = SimpleNamespace(compression_enabled=True, api_key="old-key", base_url=A, _custom_providers=None,
                            context_compressor=SimpleNamespace(context_length=200_000))
    result = SimpleNamespace(success=True, new_model="mb", target_provider="custom", base_url=B, api_key="",
                             model_info=None, warning_message="")
    guard.merge_preflight_compression_warning(result, agent=agent, messages=[])
    assert seen == {"base_url": B, "api_key": ""}


def test_cli_switch_summary_probe_never_sends_the_old_key_to_the_new_host(monkeypatch):
    """The CLI summary probe runs after staging, which moves cli.base_url to the new host even when the
    switch carries no key: it must use the key chosen before staging, not the old key left on the CLI."""
    import json
    from hermes_constants import get_hermes_home
    monkeypatch.setenv("MYEP_KEY", "saved-a-key")
    (get_hermes_home() / "config.yaml").write_text(json.dumps(
        {"model": {"provider": "custom", "base_url": A, "default": "old-model", "api_key": "old-key"},
         "providers": {"myep": {"name": "myep", "base_url": "https://saved-a.example/v1", "key_env": "MYEP_KEY",
                                "discover_models": False, "models": {"b-model": {}}}}}))
    from hermes_cli.model_switch import switch_model
    edited = {"myep": {"name": "myep", "base_url": B, "discover_models": False, "models": {"b-model": {}}}}
    result = switch_model(raw_input="b-model", current_provider="custom", current_model="old-model",
                          current_base_url=A, current_api_key="old-key", is_global=False, explicit_provider="myep",
                          user_providers=edited, custom_providers=[])
    assert (result.success, result.base_url.rstrip("/"), result.api_key) == (True, B, "")

    import cli as climod
    from hermes_cli import cli_model_switch_mixin as mixin

    class FakeCLI(mixin.CLIModelSwitchMixin):
        pass
    fake = FakeCLI()
    for k, v in dict(model="old-model", provider="custom", requested_provider="custom", api_key="old-key",
                     base_url=A, api_mode="chat_completions", agent=None, config={}, _explicit_api_key=None,
                     _explicit_base_url=None, _model_is_default=False, reasoning_config=None, acp_command=None,
                     acp_args=[], _credential_pool=None, _provider_source=None, service_tier=None,
                     is_slash_worker=True).items():
        setattr(fake, k, v)
    seen = []

    def _ctx(model, provider, *, base_url, api_key, **_kw):
        seen.append((base_url.rstrip("/"), api_key))
        return 100_000

    from hermes_cli import model_switch
    monkeypatch.setattr(model_switch, "resolve_display_context_length", _ctx)
    monkeypatch.setattr(climod, "_cprint", lambda *a, **k: None)
    monkeypatch.setattr(FakeCLI, "_persist_model_switch", lambda *a, **k: None, raising=False)
    mixin._commit_model_switch(fake, result, persist_global=False)
    assert seen and all(key != "old-key" for _, key in seen), seen
