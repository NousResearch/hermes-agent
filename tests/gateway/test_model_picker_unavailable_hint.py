"""Bare ``/model`` on an adapter without a native picker explains why the list is text (#161478).

Relay-hosted instances have no ``send_model_picker``, so the reply used to be a bare text list that
read as "I can't select a model". The hint appears only where the picker is unsupported by the
adapter type; a picker-capable adapter whose send failed keeps the plain list.
"""

import asyncio
import os

import pytest

HINT = "The interactive model picker isn't available on this platform."


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for key in [k for k in os.environ if k.endswith("_API_KEY")]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-not-real")
    (home / "config.yaml").write_text("model:\n  default: deepseek-v4-flash\n", encoding="utf-8")
    return home


def _listing(home, adapter):
    from gateway.slash_commands_model import GatewayModelCommandsMixin, _ModelSwitchContext

    class Host(GatewayModelCommandsMixin):
        def _delivery_adapter_for(self, source):
            return adapter

    ctx = _ModelSwitchContext(session_key="s", source=None, config_path=home / "config.yaml", persist_global=False)
    ctx.read_config()
    return asyncio.run(Host()._model_listing_reply(None, ctx, None)) or ""


class _RelayLikeAdapter:
    """Stands in for RelayAdapter: no ``send_model_picker`` on the type."""


class _PickerAdapter:
    async def send_model_picker(self, **kwargs):
        raise AssertionError("not reached: _send_model_picker is stubbed in these tests")


def test_relay_adapter_gets_hint_before_usage_lines(home):
    reply = _listing(home, _RelayLikeAdapter())
    lines = reply.splitlines()
    assert lines[0].lower() == "current: `deepseek-v4-flash` on deepseek", reply
    hint_at = next(i for i, line in enumerate(lines) if HINT in line)
    usage_at = next(i for i, line in enumerate(lines) if "switch model" in line)
    assert hint_at < usage_at, reply


def test_no_delivery_adapter_gets_no_hint(home):
    assert HINT not in _listing(home, None)


def test_picker_capable_adapter_whose_send_failed_gets_no_hint(home, monkeypatch):
    from gateway.slash_commands_model import GatewayModelCommandsMixin

    async def _send_fails(self, *args, **kwargs):
        return False

    monkeypatch.setattr(GatewayModelCommandsMixin, "_send_model_picker", _send_fails)
    assert HINT not in _listing(home, _PickerAdapter())
