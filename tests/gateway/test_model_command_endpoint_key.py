"""Gateway ``/model`` on a keyed ``model.provider: custom`` endpoint (#161921).

A picker tap or ``/model <name> --provider custom`` keeps the session on its endpoint and
validates the name against that endpoint's ``/models``. The gateway builds the current route from
config.yaml, so the key the config declares for ``model.base_url`` has to ride with it — and with
that URL only: an override that moved the session, or a pick on another provider, must not carry
it to their host.

Real config.yaml under the temp ``HERMES_HOME``, the real switch pipeline, loopback ``/models``
servers that answer 401 without a bearer they accept and record what each request carried.
"""

from __future__ import annotations

import http.server
import json
import threading

import pytest

from gateway.run import GatewayRunner
from gateway.slash_commands_model import _ModelSwitchContext
from hermes_cli.config import get_config_path

CONFIG_KEY = "sk-configured-endpoint-key"
SESSION_KEY = "sk-session-override-key"


class _KeyedEndpoint:
    """An OpenAI-compatible ``/models`` listing behind bearer auth."""

    def __init__(self, *accepted: str):
        self.seen: list[str | None] = []
        endpoint = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                auth = self.headers.get("Authorization")
                endpoint.seen.append(auth)
                ok = auth in {f"Bearer {key}" for key in accepted}
                body = json.dumps({"data": [{"id": "model-a"}, {"id": "model-b"}]} if ok else {"error": "401"}).encode()
                self.send_response(200 if ok else 401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"

    def close(self):
        self._server.shutdown()
        self._server.server_close()

    def saw(self, key: str) -> bool:
        return any(key in (auth or "") for auth in self.seen)


@pytest.fixture
def configured_endpoint():
    endpoint = _KeyedEndpoint(CONFIG_KEY, SESSION_KEY)
    yield endpoint
    endpoint.close()


@pytest.fixture
def other_endpoint():
    endpoint = _KeyedEndpoint("sk-other-endpoint-key")
    yield endpoint
    endpoint.close()


_KEY_SHAPES = {"api_key": "api_key: ${PROXY_TOKEN}", "key_env": "key_env: PROXY_TOKEN"}


def _write_config(monkeypatch, url: str, key_shape: str = "api_key", extra: str = "") -> None:
    monkeypatch.setenv("PROXY_URL", url.removesuffix("/v1"))
    monkeypatch.setenv("PROXY_TOKEN", CONFIG_KEY)
    for var in ("CUSTOM_BASE_URL", "CUSTOM_API_KEY", "OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    get_config_path().write_text(
        "model:\n  provider: custom\n  default: model-a\n  base_url: ${PROXY_URL}/v1\n"
        f"  {_KEY_SHAPES[key_shape]}\n{extra}", encoding="utf-8")


async def _switch(target: str, provider: str, override: dict | None = None):
    """``/model <target> --provider <provider>`` up to the resolved switch, as the handler runs it."""
    runner = object.__new__(GatewayRunner)
    runner.adapters = {}
    ctx = _ModelSwitchContext(session_key="k", source=None, config_path=get_config_path(), persist_global=False)
    ctx.read_config()
    ctx.apply_override(override or {})
    result, error = await runner._perform_model_switch(ctx, target, provider, None)
    assert error is None, error
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("key_shape", sorted(_KEY_SHAPES))
async def test_pick_on_the_configured_endpoint_probes_with_its_key(monkeypatch, configured_endpoint, key_shape):
    _write_config(monkeypatch, configured_endpoint.url, key_shape)

    result = await _switch("model-b", "custom")

    assert configured_endpoint.seen and set(configured_endpoint.seen) == {f"Bearer {CONFIG_KEY}"}
    # The session override is built from this result: the next turn runs on the same pair.
    assert (result.base_url, result.api_key) == (configured_endpoint.url, CONFIG_KEY)


@pytest.mark.asyncio
async def test_session_overrides_own_key_wins_on_the_configured_endpoint(monkeypatch, configured_endpoint):
    _write_config(monkeypatch, configured_endpoint.url)

    result = await _switch("model-b", "custom", override={
        "model": "model-a", "provider": "custom", "base_url": configured_endpoint.url, "api_key": SESSION_KEY})

    assert configured_endpoint.seen and set(configured_endpoint.seen) == {f"Bearer {SESSION_KEY}"}
    assert result.api_key == SESSION_KEY


@pytest.mark.asyncio
@pytest.mark.parametrize("override_key", [{}, {"api_key": None}, {"api_key": ""}],
                         ids=["no key recorded", "rehydrated without a key", "empty key"])
async def test_configured_key_does_not_follow_an_override_to_another_host(
        monkeypatch, configured_endpoint, other_endpoint, override_key):
    _write_config(monkeypatch, configured_endpoint.url)

    result = await _switch("model-b", "custom", override={
        "model": "model-a", "provider": "custom", "base_url": other_endpoint.url, **override_key})

    assert other_endpoint.seen, "the session's own endpoint was never probed"
    assert not other_endpoint.saw(CONFIG_KEY)
    assert result.base_url == other_endpoint.url and result.api_key != CONFIG_KEY


_ELSEWHERE = {
    "providers entry": ("providers:\n  lab-b:\n    name: Lab B\n    base_url: {url}\n    models:\n      model-b: {{}}\n",
                        "model-b", "lab-b"),
    "model alias": ("model_aliases:\n  theta:\n    model: model-b\n    provider: custom\n    base_url: {url}\n",
                    "theta", ""),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", sorted(_ELSEWHERE))
async def test_configured_key_does_not_follow_a_pick_on_another_endpoint(
        monkeypatch, configured_endpoint, other_endpoint, route):
    extra, target, provider = _ELSEWHERE[route]
    _write_config(monkeypatch, configured_endpoint.url, extra=extra.format(url=other_endpoint.url))

    result = await _switch(target, provider)

    assert other_endpoint.seen, "the picked endpoint was never probed"
    assert not other_endpoint.saw(CONFIG_KEY)
    assert result.base_url == other_endpoint.url and result.api_key != CONFIG_KEY
