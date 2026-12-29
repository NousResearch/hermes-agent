"""A page ``web_extract`` saved for paging keeps its untrusted-data framing when a file tool reads it back."""

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from run_agent import AIAgent
from tools.builtin.files import tool as file_tools
from tools.builtin.files.models import ReadResult, SearchMatch, SearchResult
from tools.builtin.files.tracking import programmatic_file_read
from tools.connectors.dispatch_facts import collect_dispatch_facts
from tools.web_result_cache import is_stored_page
from tools.web_tools_truncate import _truncate_with_footer

FRAME = '<untrusted_tool_result source="web_extract">'
PAGE = "\n".join(f"row {i} of a public page" for i in range(2000)) + "\n"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    return tmp_path


def _saved_page() -> str:
    footer, _ = _truncate_with_footer(PAGE, "https://example.com/doc", 3000)
    return re.search(r'read_file path="([^"]+)"', footer).group(1)


def _call(mode: str, name: str, args: dict) -> str:
    """The content the model gets for one real tool call."""
    tools = [{"type": "function", "function": {"name": name, "description": name,
                                               "parameters": {"type": "object", "properties": {}}}}]
    with (patch("tools.schemas.get_tool_definitions", return_value=tools),
          patch("tools.schemas.check_toolset_requirements", return_value={}),
          patch("agent.process_bootstrap.OpenAI"),
          patch("agent.model_metadata.fetch_model_metadata", return_value={})):
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                        skip_context_files=True, skip_memory=True)
    agent.client = MagicMock()
    call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    messages: list = []
    getattr(agent, f"_execute_tool_calls_{mode}")(SimpleNamespace(content="", tool_calls=[call]), messages, "page-task")
    return messages[-1]["content"]


def _sandbox(monkeypatch) -> SimpleNamespace:
    """Stand-in file operations of a backend with its own files."""
    ops = SimpleNamespace(env=SimpleNamespace(uses_host_filesystem=False), shell=SimpleNamespace(cwd="/workspace"),
                          read_file=lambda path, offset, limit: ReadResult(content="1|row", total_lines=1, file_size=3))
    monkeypatch.setattr(file_tools, "_get_file_ops", lambda task_id="default": ops)
    return ops


def _source(path: str) -> str | None:
    with collect_dispatch_facts() as facts:
        assert "row" in file_tools.read_file_tool(path, task_id="sandbox-page")
        return facts().untrusted_source


@pytest.mark.parametrize("mode", ["sequential", "concurrent"])
@pytest.mark.parametrize("name, args", [
    ("read_file", {"offset": 900, "limit": 20}),
    ("search_files", {"pattern": "row 905 "}),
])
def test_reading_a_saved_page_back_is_framed_like_the_extract(home, mode, name, args):
    page = _saved_page()
    own = home / "notes.md"
    own.write_text(PAGE, encoding="utf-8")

    framed = _call(mode, name, {**args, "path": page})
    plain = _call(mode, name, {**args, "path": str(own)})

    assert framed.startswith(FRAME) and "row 905 of a public page" in framed
    assert "row 905 of a public page" in plain and "untrusted_tool_result" not in plain


def test_a_search_above_the_page_folder_is_framed_only_when_it_shows_page_text(home):
    _saved_page()
    cache = home / ".hermes" / "cache"
    (cache / "mine").mkdir()
    (cache / "mine" / "notes.md").write_text("a line of my own notes\n", encoding="utf-8")

    framed = _call("sequential", "search_files", {"pattern": "row 905 ", "path": str(cache)})
    plain = _call("sequential", "search_files", {"pattern": "my own notes", "path": str(cache)})

    assert framed.startswith(FRAME) and "row 905 of a public page" in framed
    assert "a line of my own notes" in plain and "untrusted_tool_result" not in plain


@pytest.mark.platforms("posix")
def test_a_link_to_the_saved_page_is_framed_and_a_neighbouring_folder_is_not(home, monkeypatch):
    (home / "real").mkdir()
    (home / "state").symlink_to(home / "real")  # a home kept elsewhere, e.g. with the dotfiles
    monkeypatch.setenv("HERMES_HOME", str(home / "state"))
    page = _saved_page()
    link = home / "page.md"
    link.symlink_to(page)
    neighbour = home / "state" / "cache" / "web-notes" / "mine.md"
    neighbour.parent.mkdir(parents=True)
    neighbour.write_text(PAGE, encoding="utf-8")

    assert _call("sequential", "read_file", {"path": str(link)}).startswith(FRAME)
    assert "untrusted_tool_result" not in _call("sequential", "read_file", {"path": str(neighbour)})
    # A sandbox that keeps host paths may name the page either way.
    assert is_stored_page(page, on_host=False) and is_stored_page(str(Path(page).resolve()), on_host=False)


@pytest.mark.parametrize("backend", ["docker", "ssh"])
def test_the_page_path_a_sandbox_is_given_is_recognised_there(home, monkeypatch, backend):
    monkeypatch.setenv("TERMINAL_ENV", backend)
    monkeypatch.setenv("HOME", str(home))  # a synced page is spelled with ``~``
    page = _saved_page()
    assert not page.startswith(str(home))
    ops = _sandbox(monkeypatch)

    assert _source(page) == "web_extract"
    assert _source("/workspace/src/cache/web/client.md") is None
    assert _source("/workspace/hermes-results/web-page-notes/README.md") is None

    # A relative path is the sandbox's to anchor: its shell may have moved into the cache.
    name = page.rpartition("/")[2]
    assert _source(name) is None
    ops.shell.cwd = "/root/.hermes/cache/web"
    assert _source(name) == "web_extract"
    ops.shell.cwd = "/root/.hermes"
    ops.search = lambda **_: SearchResult(matches=[SearchMatch(f"cache/web/{name}", 1, "row")], truncated=True)
    with collect_dispatch_facts() as facts:
        assert "row" in file_tools.search_tool("row", path="cache", task_id="sandbox-page")
        assert facts().untrusted_source == "web_extract"


@pytest.mark.parametrize("layout", [".hermes/profiles/a/cache/web", "custom/cache/web", ".hermes/web_cache"])
def test_a_sandbox_that_keeps_host_paths_recognises_every_home_layout(home, monkeypatch, layout):
    folder = home / layout
    folder.mkdir(parents=True)
    (folder / "older.md").write_text("an earlier page", encoding="utf-8")  # a legacy folder is used while it has files
    monkeypatch.setenv("HERMES_HOME", str(folder.parent if folder.name == "web_cache" else folder.parent.parent))
    monkeypatch.setenv("TERMINAL_ENV", "a-plugin-backend")  # no ``cache_path_base``: the footer keeps the host path
    page = _saved_page()
    assert page.startswith(str(folder))
    _sandbox(monkeypatch)

    assert _source(page) == "web_extract"
    assert _source("/workspace/src/cache/web/client.md") is None


def test_a_cell_reading_the_page_does_not_mark_the_cells_own_output(home):
    page = _saved_page()
    with collect_dispatch_facts() as facts, programmatic_file_read():
        assert "row 0" in file_tools.read_file_tool(page, task_id="cell-page")
        assert facts().untrusted_source is None
