import asyncio
import threading

from hermes_cli.web_routers import status


def test_get_logs_yields_while_reading_and_filtering(tmp_path, monkeypatch):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    (logs_dir / "agent.log").write_text("fixture\n", encoding="utf-8")
    monkeypatch.setattr(status, "get_hermes_home", lambda: tmp_path)

    loop_ran = threading.Event()

    def blocking_read(*args, **kwargs):
        assert loop_ran.wait(2), "log reading blocked the event loop"
        return ["fixture"]

    import hermes_cli.logs
    monkeypatch.setattr(hermes_cli.logs, "_read_tail", blocking_read)

    async def exercise():
        asyncio.get_running_loop().call_soon(loop_ran.set)
        return await status.get_logs(file="agent", lines=100)

    assert asyncio.run(exercise()) == {"file": "agent", "lines": ["fixture"]}


def test_search_finds_older_matches_before_limiting_lines(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    logs.mkdir()
    hit = "2026-01-01 00:00:00 ERROR gateway.run: Needle\n"
    noise = "2026-01-01 00:00:01 ERROR gateway.run: ordinary\n"
    ignored = "2026-01-01 00:00:02 INFO gateway.run: needle\n"
    (logs / "agent.log").write_text(hit + noise * 2100 + ignored, encoding="utf-8")
    monkeypatch.setattr(status, "get_hermes_home", lambda: tmp_path)

    result = asyncio.run(status.get_logs(lines=1, level="ERROR", search="needle"))
    assert result["lines"] == [hit]
