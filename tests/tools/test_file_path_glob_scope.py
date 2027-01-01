"""Path-aware globs retain roots, pagination and explicit ordering."""
import os
import shutil

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


@pytest.mark.parametrize("order", ["discovery", "modified"])
@pytest.mark.parametrize("multiple_roots", [False, True])
def test_path_glob_preserves_scope_and_pagination(tmp_path, order, multiple_roots):
    roots = [tmp_path / "first", tmp_path / "second"]
    wanted = []
    for i, root in enumerate(roots):
        for name in ("reference/a.txt", "reference/b.txt", "other/a.txt", ".hidden/reference/a.txt"):
            file = root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text("fixture", encoding="utf-8")
            os.utime(file, (100 + len(wanted), 100 + len(wanted)))
            if name.startswith("reference/"):
                wanted.append(str(file))
    assert shutil.which("rg"), "This integration regression requires ripgrep"
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    scope = [str(r) for r in roots] if multiple_roots else str(roots[0])
    expected = wanted if multiple_roots else wanted[:2]
    full = ops.searcher._search_files("**/reference/**", scope, limit=50, offset=0, order=order)
    assert full.error is None
    assert set(full.files) == set(expected)
    if order == "modified":
        assert full.files == list(reversed(expected))
        page = ops.searcher._search_files("**/reference/**", scope, limit=1, offset=1, order=order)
        assert page.error is None
        assert page.files == full.files[1:2]
    basename = ops.searcher._search_files("*.txt", scope, limit=50, offset=0, order=order)
    assert basename.error is None
    assert set(expected) < set(basename.files)


def test_recursive_basename_glob_without_ripgrep(tmp_path, monkeypatch):
    """``**/`` before a basename needs no path-aware matching: find still serves it."""
    wanted = [tmp_path / "root.py", tmp_path / "nested" / "child.py"]
    wanted[1].parent.mkdir()
    for file in wanted:
        file.write_text("fixture", encoding="utf-8")
    (tmp_path / "nested" / "other.txt").write_text("not Python", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    monkeypatch.setattr(ops.shell, "has_command", lambda command, cwd=None: command == "find")
    result = ops.search("**/*.py", path=str(tmp_path), target="files")
    assert result.error is None
    assert set(result.files) == {str(file) for file in wanted}
    refused = ops.search("**/nested/**", path=str(tmp_path), target="files")
    assert refused.error and "Set `path`" in refused.error
    assert not refused.files


@pytest.mark.platforms("macos")
def test_directory_supplement_never_lists_pruned_hidden_dirs(tmp_path):
    """BSD find needs explicit -print or it also prints pruned hidden directories."""
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.txt").mkdir()
    ops = ShellFileOperations(LocalEnvironment("/"))
    dirs, _reason = ops.searcher._search_directories_with_find("*.txt", str(tmp_path), 50)
    assert dirs == [str(tmp_path / "notes.txt")]


def test_shell_anchor_ignores_cdpath(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
    for name in ("repo/src/local.js", "other/repo/src/foreign.js"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("hello\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    run = ops.shell.run

    def with_cdpath(command, *args, **kwargs):
        return run(f"export CDPATH={ops.shell.quote(str(tmp_path / 'other'))}; {command}", *args, **kwargs)

    monkeypatch.setattr(ops.shell, "run", with_cdpath)
    result = ops.search("hello", path="repo", file_glob="src/*.js")
    assert [m.path for m in result.matches] == ["repo/src/local.js"]
    assert ops.searcher.hidden_match_counts("hello", "repo", "src/*.js") == {"repo/src/local.js": 1}
    assert ops.search("src/*.js", path="repo", target="files").files == ["repo/src/local.js"]


@pytest.mark.parametrize("native", ["1", "0"])
def test_folder_glob_matches_from_the_search_root_not_the_cwd(tmp_path, monkeypatch, native):
    """rg matches a glob naming folders against paths relative to ITS cwd; a search
    rooted elsewhere found nothing (content) or matched outside the folder (files)."""
    assert shutil.which("rg"), "This integration regression requires ripgrep"
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    for name in ("repo/migrations/main/a.js", "repo/lib/b.js", "repo/main/c.js"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("hello\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    content = ops.search("hello", path="repo", file_glob="migrations/main/*.js")
    assert [m.path for m in content.matches] == ["repo/migrations/main/a.js"]
    listed = ops.search("hello", path="repo", file_glob="migrations/main/*.js", output_mode="files_only")
    assert listed.files == ["repo/migrations/main/a.js"]
    files = ops.search("main/*.js", path="repo", target="files")
    assert files.files == ["repo/main/c.js"]
    assert ops.shell.run("pwd").stdout.strip() == str(tmp_path)


@pytest.mark.parametrize("native", ["1", "0"])
@pytest.mark.parametrize("absolute", [True, False])
def test_content_probes_use_the_primary_folder_glob_scope(tmp_path, monkeypatch, native, absolute):
    assert shutil.which("rg"), "This integration regression requires ripgrep"
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    (tmp_path / "repo/repo").mkdir(parents=True)
    (tmp_path / "repo/a.js").write_text("hello outside\n", encoding="utf-8")
    (tmp_path / "repo/repo/b.js").write_text("hello\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    root = str(tmp_path / "repo") if absolute else "repo"
    expected = f"{root}/repo/b.js"
    glob = "repo/*.js"
    assert [m.path for m in ops.search("hello", path=root, file_glob=glob).matches] == [expected]
    assert ops.searcher.hidden_match_counts("hello", root, glob) == {expected: 1}
    hint = ops.searcher._zero_match_probe("HELLO", root, glob)
    assert hint and [p for p, _n in hint.hits] == [expected]
    assert ops.searcher._zero_match_probe("OUTSIDE", root, glob) is None
    assert ops.shell.run("pwd").stdout.strip() == str(tmp_path)


@pytest.mark.parametrize("order", ["discovery", "modified"])
@pytest.mark.parametrize("absolute", [True, False])
def test_folder_glob_is_relative_to_each_supplied_root(tmp_path, order, absolute):
    roots = ["one [test]", "two"]
    expected = []
    for i, root in enumerate(roots):
        for folder in ("reference", "nested/reference", "other"):
            file = tmp_path / root / folder / "match.txt"
            file.parent.mkdir(parents=True)
            file.write_text("fixture", encoding="utf-8")
            os.utime(file, (100 + i, 100 + i))
            if folder == "reference":
                expected.append(str(file if absolute else file.relative_to(tmp_path)))
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    scope = ",".join(str(tmp_path / root) if absolute else root for root in roots)
    full = ops.search("reference/*.txt", path=scope, target="files", order=order)
    assert full.error is None
    assert sorted(full.files) == sorted(expected)
    if order == "modified":
        assert full.files == expected[::-1]
        page = ops.search("reference/*.txt", path=scope, target="files", order=order, limit=1, offset=1)
        assert page.files == full.files[1:]


@pytest.mark.parametrize(("pattern", "expected"), [
    ("**/reference/*.txt", {"reference/notes.txt", "nested/reference/notes.txt"}),
    ("reference/*.txt", {"reference/notes.txt"}),
])
def test_path_glob_includes_scoped_empty_dirs(tmp_path, pattern, expected):
    root = tmp_path / "repo"
    for name in ("reference/notes.txt", "nested/reference/notes.txt",
                 ".hidden/reference/notes.txt", "other/notes.txt", "reference/child/notes.txt"):
        (root / name).mkdir(parents=True)
    (root / "reference/page.txt").touch()
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    result = ops.search(pattern, path="repo", target="files")
    assert result.error is None
    assert set(result.files) == {"repo/" + p for p in expected | {"reference/page.txt"}}


def test_recursive_basename_includes_matching_directories(tmp_path):
    for folder in ("notes.txt", "nested/notes.txt", ".hidden/notes.txt"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "plain.txt").touch()
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    result = ops.search("**/*.txt", path=str(tmp_path), target="files")
    assert result.error is None
    assert set(result.files) == {str(tmp_path / p) for p in ("notes.txt", "nested/notes.txt", "plain.txt")}


@pytest.mark.parametrize("path", [".", "repo"])
def test_absolute_glob_inside_the_root_finds_its_files(tmp_path, path):
    for name in ("repo/src/a.py", "repo/lib/b.py", "repo/src/deep/c.py"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("hello\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    glob = str(tmp_path / "repo/src/*.py")
    listed = ops.search(glob, path=path, target="files").files
    matched = [m.path for m in ops.search("hello", path=path, file_glob=glob).matches]
    assert [os.path.normpath(f) for f in listed] == ["repo/src/a.py"]
    assert [os.path.normpath(f) for f in matched] == ["repo/src/a.py"]


@pytest.mark.parametrize("native", ["1", "0"])
@pytest.mark.parametrize(("path", "glob", "expected"), [
    ("src", "src/**/*.ts", {"src/top.ts", "src/ui/a.ts"}),
    ("src", "**/src/**/*.ts", {"src/top.ts", "src/ui/a.ts"}),
    ("src", "{src,lib}/ui/*.ts", {"src/ui/a.ts"}),
    ("src", "src/", {"src/top.ts", "src/ui/a.ts"}),
    ("src", "ui/*.ts", {"src/ui/a.ts"}),
    ("src/ui", "src/**/*.ts", {"src/ui/a.ts"}),
    ("src/ui", "lib/**/*.ts", set()),
    (".", "src/**/*.ts", {"src/top.ts", "src/ui/a.ts"}),
    ("src,lib", "src/**/*.ts", {"src/top.ts", "src/ui/a.ts"}),
    ("src,lib", "{cwd}/src/ui/*.ts", {"src/ui/a.ts"}),
    ("../other", "../other/*.ts", {"../other/x.ts"}),
    ("app", "app/**/*.ts", {"app/app/in.ts"}),
    ("app", "**/app/**/*.ts", {"app/app/in.ts"}),
])
def test_glob_repeating_the_search_path_finds_its_files_and_no_ignored_ones(
        tmp_path, monkeypatch, native, path, glob, expected):
    """Results are printed from the session folder, so callers write globs from there too."""
    monkeypatch.setenv("HERMES_NATIVE_FILE_READ", native)
    cwd = tmp_path / "proj"
    for name in ("src/top.ts", "src/ui/a.ts", "src/ui/gen.ts", "lib/ui/b.ts", "app/out.ts", "app/app/in.ts",
                 "../other/x.ts"):
        (cwd / name).parent.mkdir(parents=True, exist_ok=True)
        (cwd / name).write_text("needle\n", encoding="utf-8")
    (cwd / ".ignore").write_text("gen.ts\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(cwd)))
    glob = glob.replace("{cwd}", str(cwd))
    found = {os.path.relpath(cwd / m.path, cwd) for m in ops.search("needle", path=path, file_glob=glob).matches}
    assert found - {"src/ui/gen.ts"} == expected  # as on main, a folder glob can reach ignored text
    listed = {os.path.relpath(cwd / f, cwd) for f in ops.search(glob, path=path, target="files").files}
    assert {f for f in listed if (cwd / f).is_file()} == expected
    if "," not in path:
        assert expected <= {os.path.relpath(cwd / p, cwd) for p in ops.searcher.hidden_match_counts("needle", path, glob)}


def test_repeated_search_path_covers_folders_and_exclusions(tmp_path):
    for name in ("src/ui/notes.ts", "src/gen/notes.ts"):
        (tmp_path / name).mkdir(parents=True)
    for name in ("src/a.ts", "src/gen/b.ts"):
        (tmp_path / name).write_text("needle\n", encoding="utf-8")
    ops = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    assert ops.search("src/ui/*.ts", path="src", target="files").files == ["src/ui/notes.ts"]
    assert ops.search("!src/gen/**", path="src", target="files").files == ["src/a.ts"]
    assert [m.path for m in ops.search("needle", path="src", file_glob="!src/gen/**").matches] == ["src/a.ts"]
