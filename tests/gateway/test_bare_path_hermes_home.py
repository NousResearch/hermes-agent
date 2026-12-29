"""Bare paths distinguish Hermes state from files produced for the chat."""

import pytest

from gateway.platforms import base
from gateway.platforms.event import MessageEvent
from gateway.session import SessionSource
from gateway.config import Platform
from tests.gateway.test_bare_path_credential_delivery import _Adapter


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
])
def test_task_summary_attaches_outputs_but_keeps_internal_names(root, internal, output):
    state = _file(root / internal)
    report = _file(root / output)
    outside = _file(root.parent / "ordinary.pdf")
    files, text = _Adapter().extract_local_files(f"See {state}\n{report}\n{outside}")
    assert files == [report, outside]
    assert text == f"See {state}"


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
