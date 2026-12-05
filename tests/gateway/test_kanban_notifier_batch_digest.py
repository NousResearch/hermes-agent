"""Батч-дайджест: N карточек в одном тике → одно человеческое сообщение.

Инцидент: четыре воркера стартовали и завершились одновременно, и в живой
чат прилетели четыре почти одинаковых сообщения со служебными деталями
(SHELL_PID, workspace-пути, TASK=, «Шаг 1/Шаг 2»). Теперь это один дайджест
с человеческим текстом, а полный handoff уходит в «Логи».
"""

import asyncio
from pathlib import Path

import pytest

from gateway.config import Platform
from gateway.kanban_watchers_notifier import _human_essence
from gateway.run import GatewayRunner
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_notify as kbn

_SESSION = "agent:main:telegram:dm:chat-1"


class RecordingAdapter:
    def __init__(self):
        self.sent = []
        self.handled = []

    async def send(self, chat_id, text, metadata=None):
        self.sent.append({"chat_id": chat_id, "text": text, "metadata": metadata or {}})

    async def handle_message(self, event):
        self.handled.append(event)
        event._gateway_accepted = True


async def _run_one_notifier_tick(monkeypatch, runner):
    real_sleep = asyncio.sleep

    async def fake_sleep(delay):
        if delay == 5:
            return
        runner._running = False
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    await runner._kanban_notifier_watcher(interval=1)


def _make_runner(adapter):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._kanban_sub_fail_counts = {}
    runner._kanban_dispatcher_lock_handle = object()
    return runner


def _subscribe_and_complete(count, *, summary):
    """``count`` cards, each with its own sub to the same chat, all completed in one tick."""
    conn = kbc.connect()
    try:
        tids = []
        for i in range(count):
            tid = kb.create_task(
                conn, title=f"парсер отчётов {i}", assignee="worker", session_id=_SESSION,
            )
            kbn.add_notify_sub(
                conn, task_id=tid, platform="telegram", chat_id="chat-1",
                delivery_mode="notify+wake",
            )
            kb.complete_task(conn, tid, summary=summary)
            tids.append(tid)
        return tids
    finally:
        conn.close()


def test_batch_of_cards_in_one_tick_is_one_human_digest(tmp_path, monkeypatch):
    """4 карточки в одном тике → ровно ОДНО сообщение, а не четыре."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "batch.db"))
    kb.init_db()
    tids = _subscribe_and_complete(4, summary="Парсер готов, тесты зелёные, PR #123")

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1, [m["text"] for m in adapter.sent]
    text = adapter.sent[0]["text"]
    assert text.startswith("Kanban update (4):")
    # Заголовок + по одной строке на карточку.
    assert text.count("\n") == 4
    for i in range(4):
        assert f"парсер отчётов {i}" in text
    # Ни одного идентификатора карточки в живом чате.
    for tid in tids:
        assert tid not in text
    # Один wake на батч, а не по одному на карточку.
    assert len(adapter.handled) == 1


def test_service_envelope_never_reaches_the_live_chat(tmp_path, monkeypatch):
    """Результат-конверт (SHELL_PID, WS=, «Шаг 1») не попадает в живой чат.

    ``task_events`` хранит только ПЕРВУЮ строку summary, поэтому конверт
    первым делом — это ровно тот инцидент: раньше он уходил в чат как есть.
    """
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "envelope.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="сборка отчёта", assignee="worker", session_id=_SESSION)
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1", delivery_mode="notify+wake",
        )
        kb.complete_task(conn, tid, summary=(
            "Шаг 1 (2026-12-02T21:06:53Z): SHELL_PID=3995403, TASK= (пусто), "
            "WS=/home/hermes/.hermes/kanban/workspaces/t_deadbeef, "
            "pwd=/home/hermes/.hermes/hermes-agent, hostname=box"
        ))
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1
    text = adapter.sent[0]["text"]
    # Human text survives: status + title.
    assert "done" in text
    assert "сборка отчёта" in text
    # …and not one byte of the envelope.
    for token in ("SHELL_PID", "WS=", "TASK=", "pwd=", "hostname", "Шаг 1", "/home/hermes"):
        assert token not in text, token
    assert tid not in text


def test_human_result_line_reaches_the_live_chat(tmp_path, monkeypatch):
    """Когда первая строка summary — человеческая, её суть уходит в чат."""
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "human.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="сборка отчёта", assignee="worker", session_id=_SESSION)
        kbn.add_notify_sub(
            conn, task_id=tid, platform="telegram", chat_id="chat-1", delivery_mode="notify+wake",
        )
        kb.complete_task(conn, tid, summary=(
            "Готово: парсер переписан, тесты зелёные, PR #123\n"
            "Шаг 2 (2026-12-02T21:06:53Z): exit_code=0, stdout=0, stderr=0"
        ))
    finally:
        conn.close()

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 1
    text = adapter.sent[0]["text"]
    assert "Готово: парсер переписан, тесты зелёные, PR #123" in text
    assert "exit_code" not in text
    assert tid not in text


def test_service_details_go_to_the_log_topic(tmp_path, monkeypatch):
    """Полный handoff и id карточки — в «Логи», не в живой чат."""
    from gateway.kanban_watchers_notifier import _KanbanNotification

    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "detail.db"))
    kb.init_db()
    conn = kbc.connect()
    try:
        tid = kb.create_task(conn, title="сборка отчёта", assignee="worker")
        kbn.add_notify_sub(conn, task_id=tid, platform="telegram", chat_id="chat-1")
        kb.complete_task(conn, tid, summary="Готово: парсер переписан.")
    finally:
        conn.close()

    monkeypatch.setattr(
        _KanbanNotification,
        "_profile_env",
        lambda self: {
            "TELEGRAM_HOME_CHANNEL": "-100500",
            "TELEGRAM_HOME_CHANNEL_THREAD_ID": "999",
        },
    )

    adapter = RecordingAdapter()
    runner = _make_runner(adapter)
    asyncio.run(_run_one_notifier_tick(monkeypatch, runner))

    assert len(adapter.sent) == 2, [m["text"] for m in adapter.sent]
    logs = next(m for m in adapter.sent if m["metadata"].get("thread_id") == "999")
    live = next(m for m in adapter.sent if m["metadata"].get("thread_id") != "999")
    assert logs["chat_id"] == "-100500"
    # В «Логах» — всё: id карточки и полный handoff.
    assert tid in logs["text"]
    assert "Готово: парсер переписан." in logs["text"]
    # В живом чате — только человеческая суть.
    assert tid not in live["text"]
    assert "Готово: парсер переписан." in live["text"]


def test_human_essence_skips_service_envelopes():
    assert _human_essence("$ pytest -q\n3 passed") == "3 passed"
    assert _human_essence('{"total_lines": 12, "file_size": 400}') == ""
    assert _human_essence("exit_code: 0\nstdout: ok") == ""
    assert _human_essence("Шаг 1 (2026-12-02T21:06:53Z): SHELL_PID=1, WS=/home/x") == ""
    assert _human_essence("Готово: тесты зелёные.") == "Готово: тесты зелёные."
    assert _human_essence(None) == ""


def test_human_essence_redacts_paths_and_card_ids():
    assert _human_essence("логи в /home/hermes/.hermes/kanban/logs/t_deadbeef.log") == "логи в [path]"
    assert _human_essence("закрыл t_deadbeef и посмотрел s_cafebabe") == (
        "закрыл [card] и посмотрел [card]"
    )
    # URL и относительные пути не трогаем.
    assert _human_essence("PR: https://github.com/x/y/pull/12") == "PR: https://github.com/x/y/pull/12"
    assert _human_essence("см. gateway/kanban_watchers_notifier.py") == (
        "см. gateway/kanban_watchers_notifier.py"
    )


def test_agents_chat_leaves_lifecycle_notifications_to_the_notifier():
    """Готово/застрял шлёт только канбан-нотификатор — плагин их не подписывает.

    Раньше воркер постил «Готово» из собственного процесса, и на одно событие
    приходилось два уведомления. «Взял в работу» остаётся у плагина: это его
    единственный статус, нотификатор шлёт только терминальные события.
    """
    root = Path(__file__).resolve().parents[3] / "plugins" / "agents-chat"
    if not (root / "__init__.py").exists():
        pytest.skip("agents-chat plugin is not installed next to this checkout")
    init_src = (root / "__init__.py").read_text(encoding="utf-8")
    handoff_src = (root / "handoff.py").read_text(encoding="utf-8")

    assert 'register_hook("kanban_task_completed"' not in init_src
    assert 'register_hook("kanban_task_blocked"' not in init_src
    assert "def on_completed" not in handoff_src
    assert "def on_blocked" not in handoff_src
    assert 'register_hook("on_kanban_worker_spawned"' in init_src
    assert "def on_spawned" in handoff_src
