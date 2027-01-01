"""GET /metrics: the SQLite telemetry scrape, wired to the gateway API port only when the operator
asked for it (``database.telemetry``), behind the same Bearer check as ``/health/detailed``."""

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

import sqlite_telemetry
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter


@pytest.fixture(autouse=True)
def _fresh_telemetry(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_SQLITE_TELEMETRY", raising=False)
    sqlite_telemetry.reset()
    yield
    sqlite_telemetry.reset()


def _adapter(api_key: str | None = None) -> APIServerAdapter:
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    if api_key is not None:
        adapter._expected_api_key = lambda: api_key  # type: ignore[method-assign]
    return adapter


def _metrics_route(adapter: APIServerAdapter) -> list[tuple]:
    return [row for row in adapter._http_route_table() if row[1] == "/metrics"]


def _app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app.router.add_get("/metrics", adapter._handle_metrics)
    return app


def test_route_is_absent_until_telemetry_is_enabled():
    assert _metrics_route(_adapter()) == []

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HERMES_SQLITE_TELEMETRY", "1")
        sqlite_telemetry.reset()
        adapter = _adapter()
        routes = _metrics_route(adapter)
        assert [(method, path) for method, path, _ in routes] == [("GET", "/metrics")]
        assert routes[0][2].__func__ is adapter._handle_metrics.__func__


@pytest.mark.asyncio
async def test_metrics_requires_the_api_key_and_serves_prometheus_text():
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HERMES_SQLITE_TELEMETRY", "1")
        sqlite_telemetry.reset()
        sqlite_telemetry.record_busy("kanban.db", "begin_immediate", journal_mode="delete")
        adapter = _adapter(api_key="sk-metrics-test-key")

        async with TestClient(TestServer(_app(adapter))) as client:
            unauthorized = await client.get("/metrics")
            assert unauthorized.status == 401

            response = await client.get("/metrics", headers={"Authorization": "Bearer sk-metrics-test-key"})
            assert response.status == 200
            assert response.headers["Content-Type"].startswith("text/plain")
            body = await response.text()
            assert "# TYPE sqlite_busy_timeout_total counter" in body
            assert 'sqlite_busy_timeout_total{db_label="kanban.db",journal_mode="delete",op="begin_immediate"} 1' in body
