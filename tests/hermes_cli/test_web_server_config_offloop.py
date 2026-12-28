"""GET /api/config must not block the event loop while it reads.

Regression for a captured 1.044s gateway stall: the endpoint entered its
profile scope and ran ``load_config()`` directly on the asyncio event loop, so
a slow read froze every request and WebSocket in the gateway. The handler now
runs both in ``asyncio.to_thread``. (It takes no process-wide lock either:
``test_web_reads_skip_profile_lock.py``.)
"""

import asyncio
import threading
import time

import pytest
import hermes_cli.config as _cfg_mod


def _loop_answers_during_config_read(monkeypatch, routes, path: str) -> list[bool]:
    """GET *path*; for each ``load_config`` of *routes*, did the event loop run a callback before it returned?"""
    httpx = pytest.importorskip("httpx")
    from hermes_cli import web_server
    read, answers = routes.load_config, []

    async def _scenario():
        loop = asyncio.get_running_loop()

        def _load_config_once_the_loop_answers():
            answered = threading.Event()
            loop.call_soon_threadsafe(answered.set)
            answers.append(answered.wait(5))  # a loop busy in this very call never answers
            return read()

        monkeypatch.setattr(routes, "load_config", _load_config_once_the_loop_answers)
        async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=web_server.app), base_url="http://testserver",
                headers={web_server._SESSION_HEADER_NAME: web_server._SESSION_TOKEN}) as client:
            assert (await client.get(path)).status_code == 200

    asyncio.run(_scenario())
    return answers


class TestGetConfigOffLoop:
    @pytest.fixture(autouse=True)
    def _home(self, _isolate_hermes_home):
        pass

    def test_get_config_returns_data(self):
        """The threaded path still returns the normalized, filtered config."""
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")
        from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

        client = TestClient(app)
        client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN
        resp = client.get("/api/config")
        assert resp.status_code == 200
        body = resp.json()
        assert isinstance(body, dict)
        assert not any(k.startswith("_") for k in body)

    def test_loop_stays_responsive_while_config_is_read(self, monkeypatch):
        """The request's event loop must keep running callbacks while /api/config reads the config.
        Before the fix the handler read it on the loop; now only a worker thread waits."""
        from hermes_cli.web_routers import config_env
        answers = _loop_answers_during_config_read(monkeypatch, config_env, "/api/config")
        assert answers and all(answers), "/api/config is blocking the loop again"


class TestRouterOffLoop:
    """Mounted routers (skills/mcp/tools) hold the same locks — they must not
    do it on the event loop either (same bug class as /api/config)."""

    @pytest.fixture(autouse=True)
    def _home(self, _isolate_hermes_home):
        pass

    def test_get_skills_loop_stays_responsive_while_config_is_read(self, monkeypatch):
        from hermes_cli.web_routers import skills
        answers = _loop_answers_during_config_read(monkeypatch, skills, "/api/skills")
        assert answers and all(answers), "GET /api/skills is blocking the loop"


class TestConfigMutationLock:
    """Off-loop read-modify-write handlers must not lose concurrent updates.

    config.py's _CONFIG_LOCK covers each load/save individually; the span
    between them is serialized by config_backend.CONFIG_MUTATION_LOCK. Two
    concurrent writers touching DIFFERENT keys must both survive."""

    @pytest.fixture(autouse=True)
    def _home(self, _isolate_hermes_home):
        pass

    def test_concurrent_distinct_updates_both_survive(self):
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")
        from hermes_cli import web_server
        from hermes_cli.config import load_config

        client = TestClient(web_server.app)
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN

        # Race the two handlers' load→mutate→save spans. This is probabilistic,
        # not deterministically gated: the slow save_config below widens the
        # unserialized race window to ~150ms so a lost update is near-certain
        # without CONFIG_MUTATION_LOCK, while remaining impossible with it.
        results = []

        def _put_theme():
            resp = client.put("/api/dashboard/theme", json={"name": "midnight"})
            results.append(("theme", resp.status_code))

        def _put_font():
            resp = client.put("/api/dashboard/font", json={"font": "jetbrains-mono"})
            results.append(("font", resp.status_code))

        # Widen the race window: make save_config slow so an unserialized
        # interleave is near-certain, not just possible.
        real_save = _cfg_mod.save_config

        def _slow_save(cfg, **kwargs):
            time.sleep(0.15)
            return real_save(cfg, **kwargs)

        threads = []
        try:
            _cfg_mod.save_config = _slow_save
            threads = [
                threading.Thread(target=_put_theme),
                threading.Thread(target=_put_font),
            ]
            for t in threads:
                t.start()
        finally:
            for t in threads:
                t.join()
            _cfg_mod.save_config = real_save

        assert all(code == 200 for _, code in results), results
        cfg = load_config()
        dashboard = cfg.get("dashboard") or {}
        # Both writes must be present — a lost update drops exactly one.
        assert dashboard.get("theme") == "midnight", (
            "theme write lost to a concurrent font write — "
            "read-modify-write span is not serialized"
        )
        assert dashboard.get("font") == "jetbrains-mono", (
            "font write lost to a concurrent theme write — "
            "read-modify-write span is not serialized"
        )

    def test_plugin_providers_put_serialized_against_other_writers(self):
        """PUT /api/dashboard/plugin-providers does config RMW through
        plugins_cmd._save_context_engine — it must hold the same
        CONFIG_MUTATION_LOCK as every other config writer, or a concurrent
        locked writer's update gets erased by its stale save."""
        try:
            from starlette.testclient import TestClient
        except ImportError:
            pytest.skip("fastapi/starlette not installed")
        from hermes_cli import config as config_mod
        from hermes_cli import web_server
        from hermes_cli.config import load_config

        client = TestClient(web_server.app)
        client.headers[web_server._SESSION_HEADER_NAME] = web_server._SESSION_TOKEN

        results = []

        def _put_engine():
            resp = client.put(
                "/api/dashboard/plugin-providers", json={"context_engine": "builtin"}
            )
            results.append(("engine", resp.status_code))

        def _put_theme():
            resp = client.put("/api/dashboard/theme", json={"name": "midnight"})
            results.append(("theme", resp.status_code))

        # Slow down the engine writer's save (resolved at call time from
        # hermes_cli.config by _save_context_engine's function-local import)
        # so an unserialized theme write can land inside its RMW span and be
        # erased by the stale save. With the mutation lock the whole span is
        # serialized and both writes survive.
        real_save = config_mod.save_config

        def _slow_save(cfg, **kwargs):
            time.sleep(0.15)
            return real_save(cfg, **kwargs)

        threads = []
        try:
            config_mod.save_config = _slow_save
            t_engine = threading.Thread(target=_put_engine)
            t_theme = threading.Thread(target=_put_theme)
            threads = [t_engine, t_theme]
            t_engine.start()
            time.sleep(0.05)  # let the engine writer enter its RMW span first
            t_theme.start()
        finally:
            for t in threads:
                t.join()
            config_mod.save_config = real_save

        assert all(code == 200 for _, code in results), results
        cfg = load_config()
        assert (cfg.get("context") or {}).get("engine") == "builtin", (
            "context.engine write lost — plugin-providers RMW not serialized"
        )
        assert (cfg.get("dashboard") or {}).get("theme") == "midnight", (
            "theme write lost to a concurrent plugin-providers write — "
            "PUT /api/dashboard/plugin-providers is not holding "
            "CONFIG_MUTATION_LOCK around its read-modify-write span"
        )
