import asyncio
from contextlib import contextmanager
import threading

from hermes_cli.web_routers import status


def test_get_logs_yields_while_reading_and_filtering(tmp_path, monkeypatch):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "agent.log").write_text("fixture\n", encoding="utf-8")
    monkeypatch.setattr(status, "get_hermes_home", lambda: tmp_path)

    loop_ran = threading.Event()

    @contextmanager
    def blocking_scope(_profile):
        assert loop_ran.wait(2), "profile-scope preparation blocked the event loop"
        yield

    from hermes_cli import web_server_profiles
    monkeypatch.setattr(web_server_profiles, "_config_profile_scope", blocking_scope)

    def blocking_read(*args, **kwargs):
        assert loop_ran.wait(2), "log reading blocked the event loop"
        return ["fixture"]

    import hermes_cli.logs
    monkeypatch.setattr(hermes_cli.logs, "_read_tail", blocking_read)

    async def exercise():
        asyncio.get_running_loop().call_soon(loop_ran.set)
        return await status.get_logs(file="agent", lines=100)

    assert asyncio.run(exercise()) == {"file": "agent", "lines": ["fixture"]}
