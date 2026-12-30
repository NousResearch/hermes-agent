"""Regression tests for the TUI gateway's `complete.path` handler.

Reported during the TUI v2 blitz retest:
  - typing `@folder:` (and `@folder` with no colon yet) surfaced files
    alongside directories — the gateway-side completion lives in
    `tui_gateway/server.py` and was never touched by the earlier fix to
    `hermes_cli/commands.py`.
  - typing `@appChrome` required the full `@ui-tui/src/components/app…`
    path to find the file — users expect Cmd-P-style fuzzy basename
    matching across the repo, not a strict directory prefix filter.

Covers:
  - `@folder:` only yields directories
  - `@file:` only yields regular files
  - Bare `@folder` / `@file` (no colon) lists cwd directly
  - Explicit prefix is preserved in the completion text
  - `@<name>` with no slash fuzzy-matches basenames anywhere in the tree
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tui_gateway import server


def _fixture(tmp_path: Path):
    (tmp_path / "readme.md").write_text("x")
    (tmp_path / ".env").write_text("x")
    (tmp_path / "src").mkdir()
    (tmp_path / "docs").mkdir()


def _items(word: str):
    resp = server.handle_request({"id": "1", "method": "complete.path", "params": {"word": word}})

    return [(it["text"], it["display"], it.get("meta", "")) for it in resp["result"]["items"]]


@pytest.fixture(autouse=True)
def _reset_fuzzy_cache(monkeypatch):
    # Each test walks a fresh tmp dir; clear the cached listing so prior
    # roots can't leak through the TTL window.
    server._fuzzy_cache.clear()
    # #70041: _launch_configured_cwd() reads the launch profile's config.yaml
    # via _load_cfg(), which resolves through _hermes_home captured at module
    # import time — before the per-test HERMES_HOME redirect applies. When the
    # developer's real config sets terminal.cwd, _completion_cwd() returns that
    # directory instead of the test's tmp_path (from monkeypatch.chdir). Patch
    # it to None so _completion_cwd falls through to os.getcwd(), which
    # monkeypatch.chdir controls.
    monkeypatch.setattr(server, "_launch_configured_cwd", lambda: None)
    yield
    server._fuzzy_cache.clear()


def test_at_folder_colon_only_dirs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _fixture(tmp_path)

    texts = [t for t, _, _ in _items("@folder:")]

    assert all(t.startswith("@folder:") for t in texts), texts
    assert any(t == "@folder:src/" for t in texts)
    assert any(t == "@folder:docs/" for t in texts)
    assert not any(t == "@folder:readme.md" for t in texts)
    assert not any(t == "@folder:.env" for t in texts)


def test_at_file_colon_only_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _fixture(tmp_path)

    texts = [t for t, _, _ in _items("@file:")]

    assert all(t.startswith("@file:") for t in texts), texts
    assert any(t == "@file:readme.md" for t in texts)
    assert not any(t == "@file:src/" for t in texts)
    assert not any(t == "@file:docs/" for t in texts)


# ── Non-local terminal backend: the popup must show the backend's tree ──


def _fake_remote_backend(monkeypatch, remote_root: Path) -> list:
    """Stand in for an SSH/Docker backend: run the gateway's listing command inside ``remote_root``
    (its ``$HOME`` too) and record what was asked, so the host tree cannot leak into the answer."""
    import json
    import subprocess

    import tools.terminal_tool as terminal_tool_mod

    calls = []

    def fake_terminal_tool(command, **kwargs):
        calls.append((command, kwargs.get("task_id")))
        proc = subprocess.run(  # noqa: S602 -- stands in for the terminal tool, which runs commands through a shell
            command, shell=True, cwd=remote_root, capture_output=True, text=True,
            env={"PATH": os.environ.get("PATH", ""), "HOME": str(remote_root)}, check=False)
        return json.dumps({"output": proc.stdout, "exit_code": proc.returncode})

    monkeypatch.setattr(terminal_tool_mod, "terminal_tool", fake_terminal_tool)
    return calls


def test_remote_backend_completion_lists_the_backend_not_the_host(tmp_path, monkeypatch):
    """With ``terminal.backend: ssh`` the composer listed the gateway host's directory — a same-named
    workspace on both machines made wrong suggestions look right (#112963). The listing must come
    from the session's terminal backend, addressed by the session key."""
    host, remote = tmp_path / "host", tmp_path / "remote"
    for root, name in ((host, "readme-host.txt"), (remote, "remote-only.txt")):
        (root / "ws").mkdir(parents=True)
        (root / "ws" / name).write_text("x")
    (remote / "ws" / "remote-dir").mkdir()
    monkeypatch.chdir(host)
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_CWD", "ws")
    monkeypatch.setitem(server._sessions, "remote-sid", {"session_key": "remote-key"})
    calls = _fake_remote_backend(monkeypatch, remote)

    resp = server.handle_request({
        "id": "1", "method": "complete.path", "params": {"word": "re", "session_id": "remote-sid"}})
    texts = [it["text"] for it in resp["result"]["items"]]

    assert texts == ["remote-dir/", "remote-only.txt"], texts
    assert calls and calls[0][1] == "remote-key"
    # Desktop's composer sends the session cwd; on a non-local backend it names the backend's directory.
    (remote / "elsewhere" / "other-dir").mkdir(parents=True)
    resp = server.handle_request({
        "id": "2", "method": "complete.path",
        "params": {"word": "ot", "session_id": "remote-sid", "cwd": "elsewhere"}})
    assert [it["text"] for it in resp["result"]["items"]] == ["other-dir/"]


def test_remote_backend_completion_expands_tilde_on_the_backend(tmp_path, monkeypatch):
    """``~/`` names the backend user's home, not the gateway host's: the host home must never be
    substituted into the command sent to the backend."""
    remote = tmp_path / "remote"
    (remote / "projects").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.delenv("TERMINAL_CWD", raising=False)
    calls = _fake_remote_backend(monkeypatch, remote)

    texts = [t for t, _, _ in _items("~/pro")]

    assert texts == ["~/projects/"], texts
    assert os.path.expanduser("~") not in calls[0][0]


def test_remote_backend_completion_speaks_posix_from_a_windows_host(tmp_path, monkeypatch):
    """A Windows gateway host (Desktop's in-process gateway) with an ssh/docker backend must still address the
    backend with POSIX paths: ``os.path`` arithmetic there turns ``ws`` + ``sub/`` into ``ws\\sub``, which the
    backend's listing script cannot resolve, so every non-local completion came back empty."""
    import ntpath
    import types

    remote = tmp_path / "remote"
    (remote / "ws" / "sub" / "remote-dir").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    monkeypatch.setenv("TERMINAL_CWD", "ws")
    windows_os = types.ModuleType("os")
    windows_os.__dict__.update(vars(os))
    windows_os.path, windows_os.sep = ntpath, "\\"
    monkeypatch.setattr(server, "os", windows_os)
    calls = _fake_remote_backend(monkeypatch, remote)

    texts = [t for t, _, _ in _items("sub/re")]

    assert texts == ["sub/remote-dir/"], texts
    assert calls[0][0].endswith(" sh ws/sub"), calls[0][0]


def test_bare_at_still_shows_static_refs(tmp_path, monkeypatch):
    """`@` alone should list the static references so users discover the
    available prefixes.  (Unchanged behaviour; regression guard.)
    """
    monkeypatch.chdir(tmp_path)

    texts = [t for t, _, _ in _items("@")]

    for expected in ("@diff", "@staged", "@file:", "@folder:", "@url:", "@git:"):
        assert expected in texts, f"missing static ref {expected!r} in {texts!r}"


# ── Fuzzy basename matching ──────────────────────────────────────────────
# Users shouldn't have to know the full path — typing `@appChrome` should
# find `ui-tui/src/components/appChrome.tsx`.


def _nested_fixture(tmp_path: Path):
    (tmp_path / "readme.md").write_text("x")
    (tmp_path / ".env").write_text("x")
    (tmp_path / "ui-tui/src/components").mkdir(parents=True)
    (tmp_path / "ui-tui/src/components/appChrome.tsx").write_text("x")
    (tmp_path / "ui-tui/src/components/appLayout.tsx").write_text("x")
    (tmp_path / "ui-tui/src/components/thinking.tsx").write_text("x")
    (tmp_path / "ui-tui/src/hooks").mkdir(parents=True)
    (tmp_path / "ui-tui/src/hooks/useCompletion.ts").write_text("x")
    (tmp_path / "tui_gateway").mkdir()
    (tmp_path / "tui_gateway/server.py").write_text("x")


def test_fuzzy_at_finds_file_without_directory_prefix(tmp_path, monkeypatch):
    """`@appChrome` — with no slash — should surface the nested file."""
    monkeypatch.chdir(tmp_path)
    _nested_fixture(tmp_path)

    entries = _items("@appChrome")
    texts = [t for t, _, _ in entries]

    assert "@file:ui-tui/src/components/appChrome.tsx" in texts, texts

    # Display is the basename, meta is the containing directory, so the
    # picker can show `appChrome.tsx  ui-tui/src/components` on one row.
    row = next(r for r in entries if r[0] == "@file:ui-tui/src/components/appChrome.tsx")
    assert row[1] == "appChrome.tsx"
    assert row[2] == "ui-tui/src/components"


def test_fuzzy_paths_relative_to_cwd_inside_subdir(tmp_path, monkeypatch):
    """When the gateway runs from a subdirectory of a git repo, fuzzy
    completion paths must resolve under that cwd — not under the repo root.

    Without this, `@appChrome` from inside `apps/web/` would suggest
    `@file:apps/web/src/foo.tsx` but the agent (resolving from cwd) would
    look for `apps/web/apps/web/src/foo.tsx` and fail. We translate every
    `git ls-files` result back to a `relpath(root)` and drop anything
    outside `root` so the completion contract stays "paths are cwd-relative".
    """
    import subprocess

    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=tmp_path, check=True)

    (tmp_path / "apps" / "web" / "src").mkdir(parents=True)
    (tmp_path / "apps" / "web" / "src" / "appChrome.tsx").write_text("x")
    (tmp_path / "apps" / "api" / "src").mkdir(parents=True)
    (tmp_path / "apps" / "api" / "src" / "server.ts").write_text("x")
    (tmp_path / "README.md").write_text("x")

    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=tmp_path, check=True)

    # Run from `apps/web/` — completions should be relative to here, and
    # files outside this subtree (apps/api, README.md at root) shouldn't
    # appear at all.
    monkeypatch.chdir(tmp_path / "apps" / "web")

    texts = [t for t, _, _ in _items("@appChrome")]

    assert "@file:src/appChrome.tsx" in texts, texts
    assert not any("apps/web/" in t for t in texts), texts

    server._fuzzy_cache.clear()
    other_texts = [t for t, _, _ in _items("@server")]

    assert not any("server.ts" in t for t in other_texts), other_texts

    server._fuzzy_cache.clear()
    readme_texts = [t for t, _, _ in _items("@README")]

    assert not any("README.md" in t for t in readme_texts), readme_texts


# ── Fuzzy DIRECTORY matching ─────────────────────────────────────────────
# `@Desktop` used to return nothing: the fuzzy scanner ranks basenames from
# `_list_repo_files`, which lists FILES only, so a directory whose name no
# file inside it happens to match was unreachable without typing a `/`.


def test_fuzzy_finds_top_level_entries_outside_a_git_repo(tmp_path, monkeypatch):
    """Outside a repo the fallback walk can exhaust its file budget on one
    wide folder before reaching a sibling's files, hiding top-level folders.
    The root listdir seed guarantees immediate children are always candidates.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "_FUZZY_CACHE_MAX_FILES", 5)

    # A wide folder that soaks up the entire (patched) file budget (uppercase so it
    # sorts before "Desktop": the walk lists each level by name)...
    deep = tmp_path / "AAA_hog"
    deep.mkdir()
    for i in range(40):
        (deep / f"f{i:03d}.txt").write_text("x")

    # ...and the folder the user actually wants, sorted after it.
    (tmp_path / "Desktop").mkdir()
    (tmp_path / "Desktop" / "note.txt").write_text("x")

    assert "@folder:Desktop/" in [t for t, _, _ in _items("@Desktop")]


# ── Fallback walk order ──────────────────────────────────────────────────
# The non-git walk is cut at `_FUZZY_CACHE_MAX_FILES`, so its order decides which
# files are searchable at all. Depth-first (`os.walk`), one deep subtree used the
# whole budget and the shallow files of every other folder never reached the index.


def _walk(root: Path) -> list[str]:
    return list(server._walk_repo_files(str(root)))


def test_a_deep_subtree_does_not_hide_shallow_files_in_other_folders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(server, "_FUZZY_CACHE_MAX_FILES", 50)
    # Each folder holds one shallow file and a deep subtree that alone exceeds the budget,
    # so a depth-first walk misses at least one shallow file whatever the listing order.
    for name in ("alpha", "beta"):
        deep = tmp_path / name / "src" / "pkg"
        deep.mkdir(parents=True)
        for i in range(60):
            (deep / f"module_{i}.py").write_text("x")
        (tmp_path / name / f"{name}_report.pdf").write_text("x")

    texts = [t for t, _, _ in _items("@report")]

    assert "@file:alpha/alpha_report.pdf" in texts
    assert "@file:beta/beta_report.pdf" in texts


def test_fallback_walk_lists_each_level_before_the_next_and_keeps_the_skip_rules(tmp_path):
    root = tmp_path / "tree"  # tmp_path also holds the isolated HERMES_HOME
    (root / "a" / "b").mkdir(parents=True)
    (root / "a" / "b" / "deep.txt").write_text("x")
    (root / "a" / "mid.txt").write_text("x")
    (root / "z").mkdir()
    (root / "z" / "shallow.txt").write_text("x")
    (root / "top.txt").write_text("x")
    (root / ".env").write_text("x")
    (root / ".git").mkdir()
    (root / ".git" / "HEAD").write_text("x")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "dep.js").write_text("x")

    assert _walk(root) == [
        ".env", "top.txt", "a/mid.txt", "z/shallow.txt", "a/b/deep.txt"]


@pytest.mark.platforms("macos")
def test_fallback_walk_skips_app_data_but_not_cloud_documents_in_the_home_library_on_macos(tmp_path, monkeypatch):
    above = tmp_path / "users"  # tmp_path also holds the isolated HERMES_HOME
    home = above / "me"
    monkeypatch.setenv("HOME", str(home))
    app_data = ("Application Support", "Caches", "Containers", "Group Containers")
    for rel in (
        *(f"Library/{name}/some.app/state.plist" for name in app_data),
        *(f"Docs/{name}/notes.txt" for name in app_data),  # same names elsewhere: ordinary folders
        "Library/CloudStorage/Drive/shared.txt",
        "Library/Mobile Documents/com~apple~CloudDocs/cloud.txt",
    ):
        (home / rel).parent.mkdir(parents=True)
        (home / rel).write_text("x")

    cloud = ["CloudStorage/Drive/shared.txt", "Mobile Documents/com~apple~CloudDocs/cloud.txt"]
    from_home = [*(f"Docs/{name}/notes.txt" for name in app_data), *(f"Library/{rel}" for rel in cloud)]
    assert _walk(home) == from_home
    assert _walk(above) == [f"me/{rel}" for rel in from_home]  # skipped from above home too
    assert _walk(home / "Library") == cloud
    if (home / "library").exists():  # case-insensitive volume: the same folder under another spelling
        assert _walk(home / "library") == cloud
    for name in app_data:
        assert _walk(home / "Library" / name) == ["some.app/state.plist"]  # walked when it is the root


@pytest.mark.platforms("macos")
def test_fallback_walk_keeps_documents_an_app_data_folder_links_to(tmp_path, monkeypatch):
    home = tmp_path / "me"
    monkeypatch.setenv("HOME", str(home))
    (home / "Docs" / "Caches").mkdir(parents=True)
    (home / "Docs" / "Caches" / "notes.txt").write_text("x")
    (home / "Library").mkdir()
    (home / "Library" / "Caches").symlink_to(home / "Docs" / "Caches", target_is_directory=True)

    assert _walk(home) == ["Docs/Caches/notes.txt"]
    assert _walk(home / "Docs") == ["Caches/notes.txt"]


@pytest.mark.platforms("posix")
def test_fallback_walk_lists_file_symlinks_but_neither_lists_nor_enters_directory_symlinks(tmp_path):
    root = tmp_path / "tree"
    (root / "real").mkdir(parents=True)
    (root / "real" / "inner.txt").write_text("x")
    (root / "note.txt").write_text("x")
    os.symlink(root / "real", root / "linked-dir")
    os.symlink(root / "note.txt", root / "linked-note.txt")

    # Same set as os.walk(followlinks=False); sorted because os.walk lists in directory order.
    assert sorted(_walk(root)) == ["linked-note.txt", "note.txt", "real/inner.txt"]


# ── Leading slash is a separator, not necessarily an absolute path ───────
# `@/Desktop` used to dead-end: it was read as the absolute `/Desktop`,
# which doesn't exist. People type the slash out of habit — the `@` already
# announced "this is a path" — so it should mean the same as `@Desktop`
# unless a real absolute path is there.


def test_leading_slash_matches_the_bare_form(tmp_path, monkeypatch):
    """`@/foo` and `@foo` return the same thing when `/foo` doesn't exist."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Desktop").mkdir()
    (tmp_path / "Desktop" / "note.txt").write_text("x")

    server._fuzzy_cache.clear()
    bare = [t for t, _, _ in _items("@Desktop")]
    server._fuzzy_cache.clear()
    slashed = [t for t, _, _ in _items("@/Desktop")]

    assert "@folder:Desktop/" in bare
    assert slashed == bare


@pytest.mark.platforms("linux")
def test_leading_slash_prefers_a_real_absolute_path(tmp_path, monkeypatch):
    """When the absolute reading resolves, it wins — no silent rewrite.

    A cwd-relative `usr/` must not shadow the real `/usr`, or typing an
    absolute path in a repo that happens to mirror those names breaks.
    """
    monkeypatch.chdir(tmp_path)
    # A decoy that would win if the slash were stripped unconditionally.
    (tmp_path / "etc").mkdir()
    (tmp_path / "etc" / "decoy.conf").write_text("x")

    texts = [t for t, _, _ in _items("@/etc/")]

    # `/etc` exists on any POSIX box, so the absolute reading must hold.
    assert not any("decoy.conf" in t for t in texts), texts


def test_completion_ignores_real_terminal_cwd(tmp_path, monkeypatch):
    """#70041: _completion_cwd must not read the developer's real config.yaml
    terminal.cwd when running under hermetic tests.

    The autouse _reset_fuzzy_cache fixture patches _launch_configured_cwd
    to None so _completion_cwd falls through to os.getcwd() (controlled
    by monkeypatch.chdir). This test verifies the fixture holds: with the
    patch in place, a configured terminal.cwd from the launch profile's
    real config can never leak into completion resolution.
    """
    _fixture(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TERMINAL_CWD", raising=False)

    # _completion_cwd should resolve to tmp_path (via os.getcwd),
    # not to any configured terminal.cwd from the real config.
    resolved = server._completion_cwd({})
    assert resolved == str(tmp_path), (
        f"_completion_cwd resolved to {resolved} instead of {tmp_path} — "
        f"the autouse fixture may not be patching _launch_configured_cwd"
    )


