"""A pruned result's stub must name a file the model's own ``read_file`` can open.

``cache/pruned`` is published like ``cache/spillover``: docker bind-mounts it, modal/ssh/daytona/vercel_sandbox
file-sync it. On those backends the archive is written host-side and the stub names the sandbox path; on a
backend that does not publish the folder (a plugin, an unknown name, a hosted scope) the result stays whole.
These tests use the real path translation (``to_agent_visible_cache_path`` is not mocked).
"""

import pytest

from terminal_backends.credential_files import get_cache_directory_mounts
from tools.results import archive_compaction_drops, write_pruned_original

_BODY = "original body " * 200


@pytest.mark.parametrize(("backend", "visible_root"), [
    ("docker", "/root/.hermes/cache/pruned/"), ("modal", "/root/.hermes/cache/pruned/"),
    ("ssh", "~/.hermes/cache/pruned/"), ("daytona", "~/.hermes/cache/pruned/"),
    ("vercel_sandbox", "~/.hermes/cache/pruned/")])
def test_publishing_backend_archives_and_names_the_sandbox_path(tmp_path, monkeypatch, backend, visible_root):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", backend)

    archived = write_pruned_original(_BODY, "s1", "read_file", "call_1")

    assert archived is not None
    host_path, stub_path = archived
    assert open(host_path, encoding="utf-8").read() == _BODY
    assert stub_path.startswith(visible_root) and stub_path.endswith(host_path.rsplit("/", 1)[1])
    assert str(tmp_path) not in stub_path  # never the host-only path


def test_the_folder_is_published_with_the_other_cache_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    mounts = {m["container_path"]: m["host_path"] for m in get_cache_directory_mounts()}
    assert mounts["/root/.hermes/cache/pruned"] == str(tmp_path / "cache" / "pruned")


@pytest.mark.parametrize("backend", ["singularity-plugin", "some_future_backend"])
def test_backend_that_does_not_publish_the_folder_keeps_results_whole(tmp_path, monkeypatch, backend):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", backend)

    assert write_pruned_original(_BODY, "s1", "read_file", "call_1") is None
    original = [{"role": "tool", "content": _BODY}]
    replacement = [{"role": "tool", "content": "shorter"}]
    assert archive_compaction_drops(original, replacement, "s1") == (replacement, [], 0)
    pruned = tmp_path / "cache" / "pruned"
    assert not pruned.exists() or not any(pruned.iterdir())


def test_hosted_scope_keeps_results_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setattr("terminal_backends.hosted_scope.hosted_scope", lambda: object())

    assert write_pruned_original(_BODY, "s1", "read_file", "call_1") is None


def test_local_backend_still_archives_with_the_display_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")

    archived = write_pruned_original(_BODY, "s1", "read_file", "call_1")

    assert archived is not None
    host_path, stub_path = archived
    assert open(host_path, encoding="utf-8").read() == _BODY
    assert stub_path.endswith("/cache/pruned/" + host_path.rsplit("/", 1)[1])


def test_read_file_pushes_a_synced_backend_before_opening_an_archive(tmp_path, monkeypatch):
    """An archive written since the last (rate-limited) sync must reach the sandbox before read_file opens it."""
    import json

    import tools.builtin.files.tool as ft

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    archived = write_pruned_original(_BODY, "s1", "read_file", "call_1")
    assert archived is not None
    forced = []

    class Sync:
        def sync(self, *, force=False):
            forced.append(force)

    real_ops = ft._get_file_ops("sync-task")
    real_env = real_ops.env
    real_env._sync_manager = Sync()  # the local env with a sync manager attached, as a synced backend has
    try:
        out = json.loads(ft.read_file_tool(archived[0], task_id="sync-task"))
    finally:
        del real_env._sync_manager

    assert forced == [True]
    assert "original body" in out.get("content", ""), out


def test_sandbox_archive_is_read_at_the_path_the_sandbox_names(tmp_path, monkeypatch):
    """On daytona the stub names ``~/.hermes/...``: the sandbox's ``~``, not the host's. The byte read must get that
    path, or a one-line JSON archive falls through to the ordinary reader and comes back cut at the per-line cap."""
    import base64
    import json

    import tools.builtin.files.tool as ft
    from tools.builtin.files.operations import ShellFileOperations
    from tools.builtin.files.models import ReadResult
    from tools.results import get_max_line_length

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    monkeypatch.setenv("HOME", str(tmp_path / "host_home"))  # the host's ~ is not the sandbox's
    body = json.dumps({"output": "x" * (get_max_line_length() * 3)})
    archived = write_pruned_original(body, "s1", "terminal", "call_1")
    assert archived is not None
    host_path, stub_path = archived
    assert stub_path.startswith("~/.hermes/")
    raw = open(host_path, "rb").read()
    requested = []

    class SandboxOps:
        env = object()  # no uses_host_filesystem declaration: not the host filesystem
        _add_line_numbers = ShellFileOperations._add_line_numbers

        def read_file_bytes(self, path, max_bytes=None):
            requested.append(path)
            if path != stub_path:
                return ReadResult(error=f"File not found: {path}", not_found=True)
            return ReadResult(base64_content=base64.b64encode(raw).decode(), file_size=len(raw))

        def read_file(self, path, offset=1, limit=2000):  # the ordinary reader: the line cut at the cap
            return ReadResult(content=self._add_line_numbers(body, offset), total_lines=1, file_size=len(raw))

    monkeypatch.setattr(ft, "_get_file_ops", lambda task_id="default": SandboxOps())

    out = json.loads(ft.read_file_tool(stub_path, task_id="sandbox-task"))

    assert requested == [stub_path], out
    assert out.get("long_lines_wrapped_at"), out
    assert "[truncated]" not in out["content"]


def test_archive_list_translates_the_folder_once_and_follows_home_and_backend_changes(tmp_path_factory, monkeypatch):
    from tools import results

    # Keep the host prefix short so 30 paths exercise translation, not the overflow budget.
    tmp_path = tmp_path_factory.mktemp("paths")

    real, calls = results._archive_stub_path, []
    monkeypatch.setattr(results, "_archive_stub_path", lambda path: calls.append(path) or real(path))
    names = [f"cache/pruned/r{i:02d}.txt" for i in range(30)]
    for folder, backend, root in (("one", "docker", "/root/.hermes"), ("two", "ssh", "~/.hermes"),
                                  ("one", "modal", "/root/.hermes"), ("two", "some_future_backend", None)):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / folder))
        monkeypatch.setenv("TERMINAL_ENV", backend)
        calls.clear()
        text = results.archive_list_for_summary(set(names), [])
        root = root or str(tmp_path / folder)  # nothing says where such a backend reads: the host path stands
        assert text.strip().split("\n") == [results.ARCHIVE_LIST_HEADING, *(f"- {root}/{name}" for name in names)]
        assert len(calls) == 1  # not once per archive


def test_a_linked_archive_is_not_named_by_its_neighbours_folder(tmp_path, monkeypatch):
    """A running container cannot read a link that leaves its mounts: the list must keep leaving it out."""
    from types import SimpleNamespace

    from tools import terminal_tool
    from tools.results import archive_list_for_summary

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    folder = tmp_path / "home" / "cache" / "pruned"
    folder.mkdir(parents=True)
    (tmp_path / "elsewhere.txt").write_text("x")
    (folder / "b.txt").symlink_to(tmp_path / "elsewhere.txt")
    env = SimpleNamespace(env_type="docker", cache_mounts={str(folder): "/mnt/pruned"})
    monkeypatch.setattr(terminal_tool, "_active_environments", {terminal_tool._resolve_container_task_id(None): env})
    text = archive_list_for_summary({f"cache/pruned/{name}.txt" for name in "abc"}, [])
    assert text.strip().split("\n")[1:] == ["- /mnt/pruned/a.txt", "- /mnt/pruned/c.txt"]


def test_translating_one_path_looks_up_only_the_folder_that_holds_it(tmp_path, monkeypatch):
    from terminal_backends import credential_files

    real, looked = credential_files.get_hermes_dir, []
    monkeypatch.setattr(credential_files, "get_hermes_dir",
                        lambda new, old, **kwargs: looked.append(new) or real(new, old, **kwargs))
    for name in ("one", "two"):
        home = tmp_path / name
        monkeypatch.setenv("HERMES_HOME", str(home))
        (home / "image_cache").mkdir(parents=True)
        (home / "image_cache" / "old.png").write_bytes(b"x")
        for path, shown in (("cache/pruned/a.txt", "cache/pruned/a.txt"), ("image_cache/old.png", "cache/images/old.png")):
            looked.clear()
            assert credential_files.map_cache_path_to_container(str(home / path)) == f"/root/.hermes/{shown}"
            assert len(looked) == 1

def test_read_file_follows_sandbox_index_to_omitted_original(tmp_path, monkeypatch):
    import base64
    import json
    import re

    import tools.builtin.files.tool as ft
    from tools.builtin.files.models import ReadResult
    from tools.builtin.files.operations import ShellFileOperations
    from tools.results import archive_list_for_summary

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "daytona")
    monkeypatch.setenv("HOME", str(tmp_path / "host_home"))
    refs = [f"cache/pruned/tool_{i:04d}.txt" for i in range(180)]
    folder = tmp_path / "cache/pruned"
    folder.mkdir(parents=True, exist_ok=True)
    (tmp_path / refs[0]).write_text(_BODY, encoding="utf-8")
    block = archive_list_for_summary(refs, [])
    assert refs[0] not in block

    class SandboxOps:
        env = object()
        _add_line_numbers = ShellFileOperations._add_line_numbers

        def read_file(self, path, offset=1, limit=2000):
            assert path.startswith("~/.hermes/cache/pruned/")
            text = (tmp_path / path.removeprefix("~/.hermes/")).read_text(encoding="utf-8")
            return ReadResult(content=self._add_line_numbers(text, offset), total_lines=len(text.splitlines()), file_size=len(text))

        def read_file_bytes(self, path, max_bytes=None):
            assert path.startswith("~/.hermes/cache/pruned/")
            raw = (tmp_path / path.removeprefix("~/.hermes/")).read_bytes()
            return ReadResult(base64_content=base64.b64encode(raw).decode(), file_size=len(raw))

    monkeypatch.setattr(ft, "_get_file_ops", lambda task_id="default": SandboxOps())
    index = block.split("; full index: ")[1]
    result = json.loads(ft.read_file_tool(index, task_id="sandbox-task"))
    assert "content" in result, result
    content = result["content"]
    original = re.search(r"~/.hermes/cache/pruned/tool_0000.txt", content).group(0)
    assert "original body" in json.loads(ft.read_file_tool(original, task_id="sandbox-task"))["content"]
