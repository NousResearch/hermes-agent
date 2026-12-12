"""End-to-end behaviour of the plugin through its hooks and slash command."""

from __future__ import annotations

import json

import pytest

from plugins.memagent import MemAgentRuntime, register
from plugins.memagent import store
from plugins.memagent.commands import Commands
from plugins.memagent.workspace import (
    find_project_root,
    global_book_path,
    project_book_path,
    project_key,
    session_task_path,
)
from tests.plugins.memagent._support import FakeCtx, FakeLlm, curation_reply, make_project


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    """A temp Hermes home plus a workspace whose cwd is the project root."""
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    monkeypatch.chdir(make_project(tmp_path / "proj"))
    return tmp_path / "proj", home


def runtime_for(setup, *, reply: str = "{}", settings: dict | None = None, redact=None):
    """Runtime with curation thresholds relaxed; the thresholds get their own test."""
    merged = {"min_turn_chars": 0, **(settings or {})}
    ctx = FakeCtx(settings=merged, llm=FakeLlm(reply), redact=redact)
    return MemAgentRuntime(ctx), ctx


def test_register_wires_the_public_surface() -> None:
    ctx = FakeCtx()

    register(ctx)

    assert set(ctx.hooks) == {"pre_llm_call", "post_llm_call", "on_session_open"}
    assert "memagent" in ctx.commands
    assert ctx.aux_tasks["memagent"]["display_name"] == "Memory sub-agent"
    assert ctx.unload


def test_inactive_project_injects_nothing_and_writes_nothing(setup) -> None:
    runtime, _ = runtime_for(setup)
    project, home = setup

    assert runtime.on_pre_llm_call(session_id="s1", user_message="hello") is None

    key = project_key(find_project_root(project))
    assert not session_task_path(home, key, "s1").exists()


def test_disabled_shared_book_stays_off_the_packet_but_keeps_its_entries(setup) -> None:
    """``include_global: false`` trims the packet only; a distill pass must not wipe the book."""
    runtime, _ = runtime_for(
        setup, reply=curation_reply(),
        settings={"include_global": False, "distill_every": 1})
    _project, home = setup
    path = global_book_path(home)
    shared = store.empty_book(kind="global")
    store.add_entries(
        shared, [{"kind": "pitfall", "text": "Clear the build cache after upgrading pydantic."}],
        now=store.now_epoch(), max_chars=320, source_session="", limit=40)
    store.save_book(path, shared, char_limit=3000, limit=40)

    runtime.activate(True)
    runtime.on_pre_llm_call(session_id="s1", user_message="where do we run tests?")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="turn-1",
        user_message="where do we run tests?",
        assistant_response="scripts/run_tests.sh",
        conversation_history=[],
    )
    runtime.drain()

    kept = store.load_book(path, kind="global")
    assert any("build cache" in entry["text"] for entry in kept["entries"])
    runtime, _ = runtime_for(setup, settings={"auto_enable_projects": True})
    project, home = setup

    runtime.on_pre_llm_call(session_id="s1", user_message="hello")

    key = project_key(find_project_root(project))
    assert session_task_path(home, key, "s1").exists()


def test_explicit_off_wins_over_auto_enable_projects(setup) -> None:
    runtime, _ = runtime_for(setup, settings={"auto_enable_projects": True})
    project, home = setup

    runtime.activate(False)
    assert runtime.on_pre_llm_call(session_id="s1", user_message="hello") is None

    key = project_key(find_project_root(project))
    assert not session_task_path(home, key, "s1").exists()


def test_activate_then_recall_injects_a_bounded_packet(setup) -> None:
    runtime, _ = runtime_for(setup, reply=curation_reply())

    assert "enabled" in runtime.activate(True)
    runtime.on_pre_llm_call(session_id="s1", user_message="where do we run tests?")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="turn-1",
        user_message="where do we run tests?",
        assistant_response="scripts/run_tests.sh",
        conversation_history=[],
    )
    runtime.drain()

    packet = runtime.on_pre_llm_call(session_id="s1", user_message="how do I run the tests?")

    assert packet is not None
    assert packet["context"].startswith("<memagent-memory")
    assert "run_tests" in packet["context"]


def test_curation_records_thoughts_and_project_entries(setup) -> None:
    runtime, ctx = runtime_for(setup, reply=curation_reply())
    project, home = setup

    runtime.activate(True)
    runtime.on_pre_llm_call(session_id="s1", user_message="fix the parser")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="turn-1", user_message="fix the parser",
        assistant_response="done", conversation_history=[],
    )
    runtime.drain()

    from plugins.memagent.workspace import find_project_root, project_key

    key = project_key(find_project_root(project))
    task = store.load_task(session_task_path(home, key, "s1"), session_id="s1")
    book = store.load_book(project_book_path(home, key), root=str(project))

    assert task["goal"] == "Ship the parser"
    assert len(task["thoughts"]) == 1
    assert task["thoughts"][0]["outcome"] == "All parser tests pass"
    assert [entry["text"] for entry in book["entries"]] == [
        "Run scripts/run_tests.sh, never bare pytest."
    ]
    assert ctx.llm.calls[0]["task"] == "memagent"


def test_curation_falls_back_when_the_sub_agent_fails(setup) -> None:
    runtime, ctx = runtime_for(setup)
    ctx.llm.error = RuntimeError("endpoint down")
    project, home = setup

    runtime.activate(True)
    runtime.on_pre_llm_call(session_id="s1", user_message="fix the flaky test")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="t1", user_message="fix the flaky test",
        assistant_response="Pinned the clock.", conversation_history=[],
    )
    runtime.drain()

    from plugins.memagent.workspace import find_project_root, project_key

    key = project_key(find_project_root(project))
    task = store.load_task(session_task_path(home, key, "s1"), session_id="s1")

    assert len(task["thoughts"]) == 1
    assert task["thoughts"][0]["subproblem"] == "fix the flaky test"


def test_a_duplicate_post_hook_does_not_curate_twice(setup) -> None:
    runtime, ctx = runtime_for(setup, reply=curation_reply())

    runtime.activate(True)
    runtime.on_pre_llm_call(session_id="s1", user_message="go")
    for _ in range(2):
        runtime.on_post_llm_call(
            session_id="s1", turn_id="turn-1", user_message="go",
            assistant_response="went", conversation_history=[],
        )
    runtime.drain()

    assert len(ctx.llm.calls) == 1


def test_short_turns_are_not_sent_to_the_sub_agent(setup) -> None:
    runtime, ctx = runtime_for(setup, reply=curation_reply(), settings={"min_turn_chars": 500})

    runtime.activate(True)
    runtime.on_pre_llm_call(session_id="s1", user_message="go")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="t1", user_message="go", assistant_response="went",
        conversation_history=[],
    )
    runtime.drain()

    assert ctx.llm.calls == []


def test_curate_every_turns_throttles_calls(setup) -> None:
    runtime, ctx = runtime_for(setup, reply=curation_reply(), settings={"curate_every_turns": 2})

    runtime.activate(True)
    for turn in (1, 2, 3):
        runtime.on_pre_llm_call(session_id="s1", user_message=f"step {turn}")
        runtime.on_post_llm_call(
            session_id="s1", turn_id=f"t{turn}", user_message=f"step {turn}",
            assistant_response="ok", conversation_history=[],
        )
    runtime.drain()

    assert len(ctx.llm.calls) == 1


def test_curation_is_skipped_when_inactive(setup) -> None:
    runtime, ctx = runtime_for(setup, reply=curation_reply())

    runtime.on_pre_llm_call(session_id="s1", user_message="go")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="t1", user_message="go", assistant_response="went",
        conversation_history=[],
    )
    runtime.drain()

    assert ctx.llm.calls == []


def test_a_new_conversation_inherits_the_previous_task(setup) -> None:
    runtime, _ = runtime_for(setup, reply=curation_reply())
    project, home = setup

    runtime.activate(True)
    runtime.on_pre_llm_call(session_id="s1", user_message="fix the parser")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="t1", user_message="fix the parser",
        assistant_response="done", conversation_history=[],
    )
    runtime.drain()

    runtime.on_session_open(session_id="s2")

    from plugins.memagent.workspace import find_project_root, project_key

    key = project_key(find_project_root(project))
    task = store.load_task(session_task_path(home, key, "s2"), session_id="s2")

    assert task["carried_from"] == "s1"
    assert [item["subproblem"] for item in task["thoughts"]] == ["Parser drops trailing commas"]


def test_secrets_never_reach_the_store(setup) -> None:
    reply = json.dumps({
        "project": [{"kind": "fact", "text": "The staging password is hunter2"}],
        "global": [],
    })
    runtime, _ = runtime_for(setup, reply=reply, redact=lambda text: text.replace("hunter2", "«redacted»"))

    runtime.activate(True)
    runtime.on_pre_llm_call(session_id="s1", user_message="deploy")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="t1", user_message="deploy",
        assistant_response="deployed", conversation_history=[],
    )
    runtime.drain()

    runtime.distill()
    shown = runtime.preview("s1")

    assert "hunter2" not in shown
    assert "«redacted»" in shown


def test_command_surface_status_show_and_forget(setup) -> None:
    runtime, _ = runtime_for(setup, reply=curation_reply())
    commands = Commands(runtime)

    assert "inactive" in commands("status", session_id="s1")
    assert "enabled" in commands("", session_id="s1")
    assert "ACTIVE" in commands("status", session_id="s1")

    runtime.on_pre_llm_call(session_id="s1", user_message="fix the parser")
    runtime.on_post_llm_call(
        session_id="s1", turn_id="t1", user_message="fix the parser",
        assistant_response="done", conversation_history=[],
    )
    runtime.drain()

    assert "run_tests" in commands("show", session_id="s1")
    assert "unknown" in commands("wat", session_id="s1")

    from plugins.memagent.workspace import find_project_root, project_key

    project, home = setup
    key = project_key(find_project_root(project))
    book = store.load_book(project_book_path(home, key), root=str(project))
    entry_id = book["entries"][0]["id"]

    assert "forgot 1 project entry" in commands(f"forget {entry_id}", session_id="s1")


def test_list_surfaces_ids_and_forget_accepts_text(setup) -> None:
    runtime, _ = runtime_for(setup, reply=curation_reply())
    commands = Commands(runtime)
    runtime.activate(True)
    project, home = setup

    from plugins.memagent.workspace import find_project_root, project_key

    key = project_key(find_project_root(project))
    path = project_book_path(home, key)
    book = store.load_book(path, root=str(project))
    store.add_entries(
        book,
        [
            {"kind": "fact", "text": "run_tests uses the venv at .venv-test"},
            {"kind": "convention", "text": "commit messages are english"},
        ],
        now=store.now_epoch(), max_chars=4000, limit=60,
    )
    store.save_book(path, book, char_limit=6000)

    listing = commands("list", session_id="s1")
    assert "1.  [fact]" in listing
    assert "2.  [convention]" in listing
    assert "run_tests uses the venv" in listing
    assert "commit messages are english" in listing

    # show() refers to the same numbers, so an entry seen there can be deleted straight away.
    assert "1. [fact] run_tests uses the venv" in commands("show", session_id="s1")
    assert "/memagent forget <number>" in commands("show", session_id="s1")

    # A number deletes exactly that entry.
    assert "forgot 1 project entry" in commands("forget 1", session_id="s1")
    left = store.load_book(path, root=str(project))["entries"]
    assert [item["text"] for item in left] == ["commit messages are english"]

    assert "no project entry number 9" in commands("forget 9", session_id="s1")

    # A fragment of the text also resolves to exactly one entry.
    book = store.load_book(path, root=str(project))
    store.add_entries(
        book,
        [{"kind": "fact", "text": "run_tests uses the venv at .venv-test"}],
        now=store.now_epoch(), max_chars=4000, limit=60,
    )
    store.save_book(path, book, char_limit=6000)
    assert "forgot 1 project entry" in commands("forget venv at .venv-test", session_id="s1")

    # An ambiguous fragment deletes nothing and points at the numbers.
    book = store.load_book(path, root=str(project))
    store.add_entries(
        book, [{"kind": "fact", "text": "commit hook runs ruff"}],
        now=store.now_epoch(), max_chars=4000, limit=60,
    )
    store.save_book(path, book, char_limit=6000)
    refused = commands("forget commit", session_id="s1")
    assert "2 project entries match" in refused
    assert "use the number instead" in refused
    assert len(store.load_book(path, root=str(project))["entries"]) == 2

    assert "no project entry matches" in commands("forget nothing-like-this", session_id="s1")


def test_forget_reports_unknown_id_instead_of_silently_succeeding(setup) -> None:
    runtime, _ = runtime_for(setup)
    commands = Commands(runtime)

    assert "no shared entry matches" in commands("forget global p-0000000000", session_id="s1")


def test_budget_setting_reaches_the_packet(setup) -> None:
    runtime, _ = runtime_for(setup, reply=curation_reply(), settings={"budget_chars": 260})
    project, home = setup
    runtime.activate(True)

    from plugins.memagent.workspace import find_project_root, project_key

    key = project_key(find_project_root(project))
    project_path = project_book_path(home, key)
    book = store.load_book(project_path, root=str(project))
    store.add_entries(
        book,
        [{"kind": "fact", "text": f"long fact {i} " + "z" * 120} for i in range(10)],
        now=store.now_epoch(), max_chars=320, limit=60,
    )
    store.save_book(project_path, book, char_limit=6000)

    packet = runtime.on_pre_llm_call(session_id="s1", user_message="long fact")

    assert packet is not None
    assert len(packet["context"]) <= 260


def test_settings_are_read_from_the_plugin_section(setup) -> None:
    runtime, ctx = runtime_for(setup, settings={"max_thoughts": 7})

    assert runtime.settings().max_thoughts == 7
    assert runtime.settings().budget_chars == 1200
    assert ctx.get_config("max_thoughts", 40) == 7


def test_bad_settings_are_clamped(setup) -> None:
    runtime, _ = runtime_for(setup, settings={"budget_chars": "not a number", "max_thoughts": 100000})

    settings = runtime.settings()

    assert settings.budget_chars == 1200
    assert settings.max_thoughts == 200
