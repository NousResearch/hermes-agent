"""Bare paths distinguish Hermes state from files produced for the chat."""

from types import SimpleNamespace

import pytest

from gateway.kanban_watchers import GatewayKanbanWatchersMixin
from gateway.platforms import base
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.config import Platform
from hermes_cli import kanban_db as kb
from tests.gateway.test_bare_path_credential_delivery import _Adapter
from tests.gateway.test_kanban_member_files import _Chat


@pytest.fixture
def root(tmp_path, monkeypatch):
    root = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(root))
    monkeypatch.setattr(base, "_HERMES_HOME", root)
    monkeypatch.setattr(base, "_HERMES_ROOT", root)
    monkeypatch.setattr("gateway.media_policy.media_delivery_strict", lambda: False)
    return root


def _file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("example", encoding="utf-8")
    return str(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [".skills_prompt_snapshot.json", "skills/x/SKILL.md"])
async def test_internal_file_needs_explicit_tag(root, name):
    adapter = _Adapter()
    event = MessageEvent(text="x", source=SessionSource(platform=Platform.DISCORD, chat_id="c"))
    path = _file(root / name)
    tagged = await adapter._extract_response_content(f"MEDIA:{path}", event, "", is_ephemeral_response=False)
    assert tagged.media_files == [(path, False)]
    reply = await adapter._extract_response_content(f"See {path}", event, "", is_ephemeral_response=False)
    assert reply.local_files == []
    assert reply.text_content == f"See {path}"


@pytest.mark.parametrize(("internal", "output"), [
    ("cache/model_catalog.json", "cache/scratch/report.pdf"),
    ("plans/a.md", "workspace/a.csv"),
    ("SOUL.md", "home/a.pdf"),
    ("logs/a.json", "sandboxes/docker/default/out.pdf"),
    ("kanban/notes.md", "kanban/workspaces/t1/out.pdf"),
    ("kanban/boards/b1/notes.md", "kanban/boards/b1/workspaces/t1/out.pdf"),
    ("profiles/work/notes.md", "profiles/work/cache/scratch/r.pdf"),
    ("profiles/work/SOUL.md", "profiles/work/image_cache/chart.png"),
    ("memories/a.md", "audio_cache/a.mp3"),
    ("cron/jobs.json", "video_cache/a.mp4"),
    ("hooks/a.py", "document_cache/a.pdf"),
    ("gateway_state.json", "browser_screenshots/a.png"),
    ("kanban/boardsx/b1/workspaces/t1/out.pdf", "downloads/a.pdf"),
    ("wikis/demo/.codewiki-state.json", "wikis/demo/modules/architecture.md"),
    ("profiles/work/plans/a.md", "profile-exports/work-20261229.tar.gz"),
    ("sessions/a.json", "session-exports/chat.md"),
    ("cache/delegation/subagent-summary-0.txt", "cache/my-skill/chart.png"),
    ("cache/spillover/call_1.txt", "cache/browser-use/workspace/a.csv"),
    ("cache/web/example-0123456789.md", "cache/terminal/out.csv"),
    ("sandboxes/docker/default/home/.hermes/memories/MEMORY.md", "sandboxes/docker/default/home/out.pdf"),
    ("sandboxes/docker/default/home/.hermes/cache/web/a.md",
     "sandboxes/docker/default/home/.hermes/cache/scratch/r.pdf"),
])
def test_task_summary_attaches_outputs_but_keeps_internal_names(root, internal, output):
    state = _file(root / internal)
    report = _file(root / output)
    outside = _file(root.parent / "ordinary.pdf")
    files, text = _Adapter().extract_local_files(f"See {state}\n{report}\n{outside}")
    assert files == [report, outside]
    assert text == f"See {state}"


@pytest.mark.parametrize("folder", [
    "attachment-names", "citations", "library_items", "partials", "piper-voices", "plugin-pending-delete", "pnpm",
    "uv", "video", "vision", "wakewords", "whisper.cpp",
])
def test_cache_folder_with_downloads_or_state_stays_text(root, folder):
    cited = f"See {_file(root / 'cache' / folder / 'x/a.json')}"
    report = _file(root / "cache/scratch/r.pdf")
    assert _Adapter().extract_local_files(f"{cited}\n{report}") == ([report], cited)


@pytest.mark.platforms("posix")
def test_link_to_internal_file_respects_operator_allow_dirs(root, monkeypatch):
    path = _file(root / "plans/notes.md")
    link = root.parent / "notes.md"
    link.symlink_to(path)
    extract = _Adapter().extract_local_files
    summary = f"See {link}"
    assert extract(summary) == ([], summary)
    monkeypatch.setenv("HERMES_MEDIA_ALLOW_DIRS", str(root / "plans"))
    assert extract(summary) == ([str(link)], "See")


@pytest.mark.platforms("posix")
def test_home_reached_through_a_link_is_judged_like_the_home(root, monkeypatch):
    state, report = _file(root / "plans/a.md"), _file(root / "cache/scratch/r.pdf")
    link = root.parent / "linked-home"
    link.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("HERMES_HOME", str(link))
    monkeypatch.setattr(base, "_HERMES_ROOT", link)
    files, text = _Adapter().extract_local_files(f"See {state}\n{report}")
    assert files == [report] and text == f"See {state}"


@pytest.mark.platforms("posix")
def test_file_linked_out_of_the_home_is_still_the_homes(root):
    elsewhere = root.parent / "dotfiles"
    for name in ("skills/x/SKILL.md", "memories/MEMORY.md", "SOUL.md", "scratch/r.pdf"):
        _file(elsewhere / name)
    (root / "skills").mkdir(parents=True)
    (root / "cache").mkdir()
    for link, target in (("skills/x", "skills/x"), ("memories", "memories"), ("SOUL.md", "SOUL.md"),
                         ("cache/scratch", "scratch")):
        (root / link).symlink_to(elsewhere / target)
    cited = f"See {root}/skills/x/SKILL.md {root}/memories/MEMORY.md {root}/SOUL.md"
    report = str(root / "cache/scratch/r.pdf")
    assert _Adapter().extract_local_files(f"{cited}\n{report}") == ([report], cited)


async def _notify(monkeypatch, summary, workspace, result=None):
    adapter, sent = _Adapter(), []

    async def send_document(chat_id, file_path, metadata=None, **_kw):
        sent.append(file_path)
    monkeypatch.setattr(adapter, "send_document", send_document)
    await GatewayKanbanWatchersMixin._deliver_kanban_artifacts(
        None, adapter=adapter, chat_id="c", metadata={}, event_payload={"summary": summary},
        task=result and SimpleNamespace(result=result), workspace=str(workspace))
    return sent


@pytest.mark.asyncio
async def test_finished_card_attaches_reports_from_its_own_workspace(root, monkeypatch):
    report, table = _file(root / "projects/team/report.pdf"), _file(root / "projects/team/table.csv")
    other = _file(root / "projects/other/notes.md")
    assert await _notify(monkeypatch, f"Done: {report} {other}", root / "projects/team", result=table) == [report, table]
    # A chat reply has no workspace, and a workspace that is or holds a whole home does not open the home.
    assert _Adapter().extract_local_files(f"Done: {report}")[0] == []
    assert await _notify(monkeypatch, f"Done: {other}", root) == []
    persona = _file(root / "profiles/work/SOUL.md")
    assert await _notify(monkeypatch, f"Done: {persona}", root / "profiles") == []


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace", ["~no-such-user-here/x", "bad\0path"])
async def test_unusable_card_workspace_keeps_the_other_attachments(root, monkeypatch, workspace):
    report, outside = _file(root / "cache/scratch/r.pdf"), _file(root.parent / "ordinary.pdf")
    state = _file(root / "plans/a.md")
    assert await _notify(monkeypatch, f"Done: {report} {outside} {state}", workspace) == [report, outside]


@pytest.mark.asyncio
@pytest.mark.platforms("posix")
async def test_card_workspace_reached_through_links(root, monkeypatch):
    report = _file(root / "projects/team/report.pdf")
    linked_home = root.parent / "linked-home"
    linked_home.symlink_to(root, target_is_directory=True)
    monkeypatch.setenv("HERMES_HOME", str(linked_home))
    named = str(linked_home / "projects/team/report.pdf")
    assert await _notify(monkeypatch, f"Done: {named}", root / "projects/team") == [report]
    outside = _file(root.parent / "srv/plan.md")
    (root / "projects/ext").symlink_to(root.parent / "srv")
    named = str(root / "projects/ext/plan.md")
    assert await _notify(monkeypatch, f"Done: {named}", root / "projects/ext") == [outside]
    state = root / "projects/team/link.md"
    state.symlink_to(_file(root / "memories/MEMORY.md"))
    assert await _notify(monkeypatch, f"Done: {state}", root / "projects/team") == []


@pytest.mark.asyncio
async def test_notifier_passes_the_card_workspace_on(root, monkeypatch):
    root.mkdir()
    kb.init_db()
    report, other = _file(root / "projects/team/report.pdf"), _file(root / "projects/other/notes.md")
    chat = _Chat(monkeypatch, {})
    card = await chat.new_card("111", f"card --workspace dir:{root}/projects/team")
    await chat.say(f"/kanban complete {card} --summary 'See {report} {other}'", "111")
    chat.adapter.files.clear()  # the command's own reply is an ordinary chat reply
    await chat.tick()
    assert chat.adapter.files == [report]


def test_citing_a_home_file_is_not_logged_as_a_refused_credential(root, caplog):
    path, config = _file(root / "plans/a.md"), _file(root / "config.yaml")
    with caplog.at_level("INFO", logger="gateway.platforms.base"):
        _Adapter().extract_local_files(f"See {path}")
        _Adapter().extract_local_files(f"See {config}")
    logged = [(r.levelname, "credential" in r.getMessage()) for r in caplog.records if "named in reply" in r.getMessage()]
    assert logged == [("INFO", False), ("WARNING", True)]
