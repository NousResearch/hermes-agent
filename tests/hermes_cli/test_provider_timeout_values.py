import sys
import threading
from types import SimpleNamespace

import pytest

from hermes_cli.timeouts import get_provider_request_timeout, get_provider_stale_timeout


@pytest.mark.parametrize("value", [True, ".inf", float("inf"), 10**400, 1e300])
def test_invalid_model_timeout_falls_back_to_provider(monkeypatch, value):
    provider = {
        "request_timeout_seconds": 60,
        "stale_timeout_seconds": 45,
        "models": {"model": {"timeout_seconds": value, "stale_timeout_seconds": value}},
    }
    config = {"providers": {"local": provider}}
    monkeypatch.setitem(sys.modules, "hermes_cli.config", SimpleNamespace(load_config_readonly=lambda: config))

    assert get_provider_request_timeout("local", "model") == 60
    assert get_provider_stale_timeout("local", "model") == 45
    provider["models"]["model"]["timeout_seconds"] = "2.5"
    assert get_provider_request_timeout("local", "model") == 2.5


def test_timeout_max_boundary(monkeypatch):
    provider = {
        "request_timeout_seconds": 60,
        "models": {"model": {"timeout_seconds": threading.TIMEOUT_MAX}},
    }
    config = {"providers": {"local": provider}}
    monkeypatch.setitem(sys.modules, "hermes_cli.config", SimpleNamespace(load_config_readonly=lambda: config))

    assert get_provider_request_timeout("local", "model") == threading.TIMEOUT_MAX
    provider["models"]["model"]["timeout_seconds"] = threading.TIMEOUT_MAX + 1
    assert get_provider_request_timeout("local", "model") == 60
