"""scripts/check_no_tmp_literals.py: literal /tmp paths are flagged; idioms, comments, markers and tests are not."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_no_tmp_literals.py"

def _load():
    spec = importlib.util.spec_from_file_location("check_no_tmp_literals", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def _hits(text: str, suffix: str = ".py") -> list[int]:
    return [lineno for lineno, _ in _load()._iter_lines_with_hits(text, suffix)]


def test_python_scan_only_parses_files_with_possible_hits(tmp_path, monkeypatch):
    mod = _load()
    clean = tmp_path / "clean.py"
    candidate = tmp_path / "candidate.py"
    clean.write_text("value = 42\n", encoding="utf-8")
    candidate.write_text('# /tmp/comment\nvalue = "/tmp/data"\n', encoding="utf-8")
    parsed = []
    spans = mod._python_comment_and_docstring_spans

    def record_parse(text):
        parsed.append(text)
        return spans(text)

    monkeypatch.setattr(mod, "_python_comment_and_docstring_spans", record_parse)
    assert mod.scan([clean, candidate], root=tmp_path) == {"candidate.py": [(2, 'value = "/tmp/data"')]}
    assert parsed == [candidate.read_text(encoding="utf-8")]


@pytest.mark.parametrize(
    "line",
    [
        'STORAGE_DIR = "/tmp/hermes-results"',
        'return "/tmp"',
        "LOG=/tmp/pinggy.log",
        'cwd="/tmp"',
        "Save the file to `/tmp/report.pdf` and return it.",
        'workdir="/tmp/issue-78"',
        "--output=/tmp/x.json",
        "Auto-allow workspace and /tmp edits",
    ],
)
def test_literal_tmp_paths_are_flagged(line):
    assert _hits(line, ".md") == [1]

@pytest.mark.parametrize(
    "line",
    [
        'SOCKET_DIR="${TMPDIR:-/tmp}/hermes"',  # shell fallback idiom
        'Path("/var/tmp")',
        'Path("/private/tmp")',
        "mounted as tmpfs",
        "tmp_path / 'x'",
        "~/tmp/scratch",
        "cd ./tmp && ls",
        "C:\\\\Users\\\\x\\\\tmp",
        "a/tmp/b",
        "the tmp dir",
    ],
)
def test_non_tmp_tokens_are_not_flagged(line):
    assert _hits(line, ".md") == []

def test_python_comments_and_docstrings_are_exempt_but_strings_are_not():
    src = (
        '"""Module docstring mentions /tmp on purpose.\n'
        "\n"
        "More /tmp here too.\n"
        '"""\n'
        "# a comment about /tmp\n"
        'PROMPT = "write scratch files to /tmp/out"  # trailing comment: /tmp\n'
        "def f():\n"
        '    """Function docstring: /tmp"""\n'
        '    return "/tmp"\n'
        'HASH_IN_STRING = "not a comment # /tmp"\n'
    )
    assert _hits(src, ".py") == [6, 9, 10]

def test_js_and_shell_comments_are_exempt():
    assert _hits("// world-shared /tmp dir\nconst p = '/tmp/x'\n", ".ts") == [2]
    assert _hits("const p = 1 // see /tmp\n", ".ts") == []
    assert _hits("#!/bin/sh\n# stage under /tmp\nLOG=/tmp/x.log\n", ".sh") == [3]

def test_markdown_prose_is_not_exempt():
    assert _hits("Frames are written to `/tmp` during capture.\n", ".md") == [1]

def test_inline_marker_on_same_or_previous_line_allows_one_hit():
    mod = _load()
    src = (
        f'Path("/tmp").resolve()  # {mod.MARKER} — macOS alias check\n'
        f"<!-- {mod.MARKER} — explains the anti-pattern -->\n"
        "Never write to /tmp on Termux.\n"
        'STILL = "/tmp/bad"\n'
    )
    assert _hits(src, ".md") == [4]

def test_scan_skips_tests_lockfiles_ci_and_translations(tmp_path):
    mod = _load()
    files = {
        "tools/a.py": 'X = "/tmp/a"\n',
        "skills/x/SKILL.md": "save to /tmp/out\n",
        "apps/docs/content/en/guide.md": "cd /tmp\n",
        "apps/docs/content/zh-Hans/guide.md": "cd /tmp\n",
        "tests/test_a.py": 'X = "/tmp/a"\n',
        "tools/test_inline.py": 'X = "/tmp/a"\n',
        "tools/conftest.py": 'X = "/tmp/a"\n',
        "app/src/__tests__/a.ts": "const p = '/tmp'\n",
        "app/src/a.test.ts": "const p = '/tmp'\n",
        "app/src/a.ts": "const p = '/tmp'\n",
        ".github/workflows/ci.yml": "run: echo > /tmp/x\n",
        "Dockerfile": "RUN tar -C /tmp\n",
        "package-lock.json": '"resolved": "/tmp"\n',
        "node_modules/x/index.js": "'/tmp'\n",
        "evals/e.py": '"/tmp"\n',
        "vendor.rs": 'let p = "/tmp";\n',
    }
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    hits = mod.scan(root=tmp_path)
    assert sorted(hits) == ["app/src/a.ts", "apps/docs/content/en/guide.md", "skills/x/SKILL.md", "tools/a.py"]
    assert all(len(v) == 1 for v in hits.values())

def test_baseline_entries_are_burned_down_not_grown(tmp_path, monkeypatch, capsys):
    mod = _load()
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "a.py").write_text('X = "/tmp/a"\nY = "/tmp/b"\n', encoding="utf-8")
    (tmp_path / "tools" / "clean.py").write_text("X = 1\n", encoding="utf-8")
    monkeypatch.setattr(mod, "ROOT", tmp_path)

    monkeypatch.setattr(mod, "_BASELINE", {"tools/a.py": 2})
    assert mod.main([]) == 0

    monkeypatch.setattr(mod, "_BASELINE", {"tools/a.py": 1})  # grew: the new line is reported
    assert mod.main([]) == 1
    assert "tools/a.py:1" in capsys.readouterr().out

    monkeypatch.setattr(mod, "_BASELINE", {"tools/a.py": 3})  # shrank: advisory only, strict fails
    assert mod.main([]) == 0
    assert "stale" in capsys.readouterr().out
    assert mod.main(["--strict-baseline"]) == 1

    monkeypatch.setattr(mod, "_BASELINE", {"tools/a.py": 2, "tools/clean.py": 1})  # stale entry
    assert mod.main([]) == 0
    assert "tools/clean.py: listed in _BASELINE but clean" in capsys.readouterr().out
    assert mod.main(["--strict-baseline"]) == 1

    monkeypatch.setattr(mod, "_BASELINE", {"tools/a.py": 2})
    assert mod.main(["--all"]) == 1  # burn-down view ignores the baseline


def _init_git_repo(tmp_path: Path):
    import os
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(
        GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
        GIT_AUTHOR_NAME="Test", GIT_AUTHOR_EMAIL="test@example.com",
        GIT_COMMITTER_NAME="Test", GIT_COMMITTER_EMAIL="test@example.com",
    )

    def git(*args: str) -> str:
        proc = subprocess.run(["git", *args], cwd=repo, env=env, capture_output=True, text=True, check=True)
        return proc.stdout.strip()

    git("init", "-q", "-b", "main")
    return repo, git


def test_base_scopes_scan_to_changed_files_and_fails_open_on_guard_edit(tmp_path, monkeypatch, capsys):
    mod = _load()
    repo, git = _init_git_repo(tmp_path)
    (repo / "plugin-catalog").mkdir()
    (repo / "plugin-catalog" / "drift.yaml").write_text("description: caches /tmp left behind\n", encoding="utf-8")
    (repo / "tools").mkdir()
    (repo / "tools" / "clean.py").write_text("X = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "base with pre-existing drift")
    base = git("rev-parse", "HEAD")

    # Unrelated PR change passes under --base despite pre-existing catalog drift on main.
    (repo / "tools" / "clean.py").write_text("X = 2\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_ok.py").write_text('P = "/tmp/ok-in-test"\n', encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "unrelated PR change")

    monkeypatch.setattr(mod, "ROOT", repo)
    monkeypatch.setattr(mod, "_BASELINE", {})
    assert mod.main(["--base", base]) == 0
    assert mod.main([]) == 1  # full scan still catches pre-existing drift
    capsys.readouterr()

    # A PR that introduces a /tmp literal in a changed file still fails under --base.
    (repo / "tools" / "clean.py").write_text('X = "/tmp/bad"\n', encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "PR introduces /tmp")
    assert mod.main(["--base", base]) == 1
    out = capsys.readouterr().out
    assert "tools/clean.py:1" in out
    assert "plugin-catalog/drift.yaml" not in out

    # Editing the guard itself fails open to a full-repo scan.
    (repo / "tools" / "clean.py").write_text("X = 3\n", encoding="utf-8")
    (repo / "scripts").mkdir()
    (repo / "scripts" / "check_no_tmp_literals.py").write_text("# edited\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "guard edit")
    assert mod.main(["--base", base]) == 1
    assert "plugin-catalog/drift.yaml:1" in capsys.readouterr().out


@pytest.mark.require_symlinks
def test_base_checks_symlink_replaced_with_regular_file(tmp_path, monkeypatch, capsys):
    mod = _load()
    repo, git = _init_git_repo(tmp_path)
    (repo / "tools").mkdir()
    (repo / "tools" / "clean.py").write_text("X = 2\n", encoding="utf-8")
    (repo / "tools" / "link.py").symlink_to("clean.py")
    git("add", "-A")
    git("commit", "-q", "-m", "add symlink")
    link_base = git("rev-parse", "HEAD")

    (repo / "tools" / "link.py").unlink()
    (repo / "tools" / "link.py").write_text('Y = "/tmp/replaced"\n', encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "replace symlink with regular file")

    monkeypatch.setattr(mod, "ROOT", repo)
    monkeypatch.setattr(mod, "_BASELINE", {})
    assert mod.main(["--base", link_base]) == 1
    assert "tools/link.py:1" in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_base_checks_changed_file_whose_name_contains_carriage_return(tmp_path, monkeypatch, capsys):
    # git -z output is raw bytes; universal-newline decoding would turn the CR into LF and the
    # scoped scan would silently miss a file the full scan rejects.
    mod = _load()
    repo, git = _init_git_repo(tmp_path)
    (repo / "tools").mkdir()
    (repo / "tools" / "clean.py").write_text("X = 1\n", encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")

    (repo / "tools" / "odd\rname.py").write_text('X = "/tmp/bad"\n', encoding="utf-8")
    git("add", "-A")
    git("commit", "-q", "-m", "PR adds a CR-named file")

    monkeypatch.setattr(mod, "ROOT", repo)
    monkeypatch.setattr(mod, "_BASELINE", {})
    assert mod.main([]) == 1
    capsys.readouterr()
    assert mod.main(["--base", base]) == 1
    assert "odd\rname.py:1" in capsys.readouterr().out


@pytest.mark.platforms("posix")
def test_full_scan_skips_ignored_file_whose_name_contains_carriage_return(tmp_path, monkeypatch):
    mod = _load()
    repo, git = _init_git_repo(tmp_path)
    (repo / ".gitignore").write_text("artifacts/\n", encoding="utf-8")
    (repo / "artifacts").mkdir()
    (repo / "artifacts" / "run\rlog.md").write_text("wrote /tmp/out\n", encoding="utf-8")
    git("add", ".gitignore")
    git("commit", "-q", "-m", "base")

    monkeypatch.setattr(mod, "ROOT", repo)
    monkeypatch.setattr(mod, "_BASELINE", {})
    assert mod.main([]) == 0
