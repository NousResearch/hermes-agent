"""Keep-alives honour a route's per-model ``prompt_caching: false`` capability."""
from types import SimpleNamespace

from agent.prompt_cache_lifecycle import warmer


def _agent(model="qwen4-512k", base_url="http://127.0.0.1:18190/v1"):
    return SimpleNamespace(model=model, base_url=base_url, _custom_providers=None)


def test_declared_false_refuses(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.get_custom_provider_model_capability", lambda **kw: False)
    assert warmer._route_declares_no_prompt_caching(_agent()) is True


def test_unset_or_true_does_not_refuse(monkeypatch):
    for value in (None, True):
        monkeypatch.setattr("hermes_cli.config.get_custom_provider_model_capability", lambda value=value, **kw: value)
        assert warmer._route_declares_no_prompt_caching(_agent()) is False


def test_config_error_never_refuses(monkeypatch):
    def boom(**kw):
        raise RuntimeError("bad config")
    monkeypatch.setattr("hermes_cli.config.get_custom_provider_model_capability", boom)
    assert warmer._route_declares_no_prompt_caching(_agent()) is False
