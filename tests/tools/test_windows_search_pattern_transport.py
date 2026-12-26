"""Native Windows search transport contracts; related upstream PR #92267."""

from pathlib import Path

import pytest

from terminal_backends.local import LocalEnvironment
from tools.builtin.files.operations import ShellFileOperations


@pytest.fixture
def ops(tmp_path, monkeypatch, engine):
    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        instance = ShellFileOperations(env)
        if engine == "rg":
            if not instance.shell.has_command("rg"):
                pytest.skip("native Windows ripgrep is required")
        else:
            monkeypatch.setattr(instance.shell, "resolve_command", lambda command: None)
        yield instance
    finally:
        env.cleanup()


@pytest.fixture
def engine():
    return "rg"


SEARCHES = [("content", "rg"), ("files", "rg"), ("content", "grep"), ("files", "find")]


@pytest.mark.platforms("windows")
@pytest.mark.parametrize(("target", "engine"), SEARCHES)
def test_windows_search_keeps_escaped_glob_and_native_root(tmp_path, ops, target, engine):
    root = tmp_path / "root with spaces"
    root.mkdir()
    (root / "sample[1].txt").write_text("needle\n", encoding="utf-8", newline="\n")
    (root / "sample1.txt").write_text("needle\n", encoding="utf-8", newline="\n")
    if (target, engine) == ("content", "rg"):  # a hidden copy the default search skips
        (root / ".hidden").mkdir()
        (root / ".hidden" / "sample[1].txt").write_text("needle\n", encoding="utf-8", newline="\n")
    if target == "content":
        result = ops.search("needle", path=str(root), file_glob=r"*\[1\].txt")
        paths = [match.path for match in result.matches]
    else:
        result = ops.search(r"*\[1\].txt", path=str(root), target="files")
        paths = result.files

    assert result.error is None
    assert result.total_count == 1
    assert len(paths) == 1
    assert paths[0].endswith("sample[1].txt")
    if (target, engine) == ("content", "rg"):
        hidden = ops.hidden_match_counts("needle", str(root), r"sample\[1\].txt")
        assert any(p.replace("\\", "/").endswith(".hidden/sample[1].txt") for p in hidden or {})
        miss = ops.search("NEEDLE", path=str(root), file_glob=r"sample\[1\].txt")
        assert "case-insensitive" in (miss.warning or "")


@pytest.mark.platforms("windows")
@pytest.mark.parametrize(
    ("glob", "expected"),
    [
        (r"src\*.txt", None),
        ("src/*.txt", None),
        (r"pkg\src\*.txt", None),
        (r"pkg\src\*\[1\].txt", {"sample[1].txt"}),
        (r"src\[s]ample\(test\).txt", {"sample(test).txt"}),
    ],
)
@pytest.mark.parametrize(("target", "engine"), SEARCHES)
def test_windows_glob_separators(tmp_path, ops, glob, expected, target, engine):
    src = tmp_path / "pkg" / "src" if glob.startswith("pkg") else tmp_path / "src"
    src.mkdir(parents=True)
    names = {"sample[1].txt", "sample1.txt", "sample(test).txt"}
    for name in names:
        (src / name).write_text("needle\n", encoding="utf-8")
    if target == "content":
        (tmp_path / "outside.txt").write_text("needle\n", encoding="utf-8")
        (src / "sub").mkdir()
        (src / "sub" / "nested[1].txt").write_text("needle\n", encoding="utf-8")
        result = ops.search("needle", path=str(tmp_path), file_glob=glob)
        paths = [match.path for match in result.matches]
    else:
        result = ops.search(glob, target="files")
        paths = result.files
    assert result.error is None
    assert {Path(path).name for path in paths} == (expected or names)
    if (target, engine) == ("content", "rg"):
        counts = ops.hidden_match_counts("needle", str(tmp_path), glob)
        assert {Path(path).name for path in counts or {}} == (expected or names)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("engine", ["rg", "grep"])
def test_windows_recursive_content_glob_includes_direct_and_nested_files(tmp_path, ops, engine):
    src = tmp_path / "src"
    (src / "sub" / "deep").mkdir(parents=True)
    for name in ("direct.txt", "sub/deep/nested.txt", "sub/other.md"):
        (src / name).write_text("needle\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("needle\n", encoding="utf-8")

    result = ops.search("needle", path=str(tmp_path), file_glob=r"src\**\*.txt")

    assert result.error is None
    assert {Path(match.path).name for match in result.matches} == {"direct.txt", "nested.txt"}


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("engine", ["rg", "grep"])
@pytest.mark.parametrize("glob", [r"src\**\lib\*.txt", r"s*c\**\l?b\*.txt"])
def test_windows_interior_globstar_matches_whole_directories(tmp_path, ops, engine, glob):
    for name in (
        "src/lib/direct.txt",
        "src/sub/lib/nested.txt",
        "src/sub/lib/child/outside.txt",
        "s/rc/sub/lib/wrong-prefix.txt",
        "src/sub/l/b/wrong-directory.txt",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("needle\n", encoding="utf-8")

    result = ops.search("needle", path=str(tmp_path), file_glob=glob)

    assert result.error is None
    assert {Path(match.path).name for match in result.matches} == {"direct.txt", "nested.txt"}


@pytest.mark.platforms("windows")
@pytest.mark.parametrize(
    ("pattern", "content"),
    [
        (r"\d+", "value 42\n"),
        (r"call\(", "call()\n"),
        (r"a\\nb", "a\\nb\n"),
        ("alpha\nbeta", "alpha\nbeta\n"),
        ("(?x)alpha # comment\n/beta", "alpha/beta\n"),
    ],
    ids=["digit-class", "escaped-paren", "literal-backslash-n", "actual-newline", "extended-comment"],
)
def test_windows_regex_controls_keep_native_semantics(tmp_path, ops, pattern, content):
    (tmp_path / "sample.txt").write_text(content, encoding="utf-8", newline="\n")

    result = ops.search(pattern, path=str(tmp_path), file_glob="*.txt")

    assert result.error is None
    assert result.total_count >= 1
