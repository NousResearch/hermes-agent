from __future__ import annotations

import asyncio
import errno
import os
import subprocess
import time
from pathlib import Path
from unittest.mock import patch

import pytest


def _git(cwd: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Hermes Tests")
    _git(repo, "config", "user.email", "tests@example.com")

    (repo / "src").mkdir()
    (repo / "src" / "main.py").write_text(
        "def alpha():\n"
        "    return 'a'\n\n"
        "def beta():\n"
        "    return 'b'\n",
        encoding="utf-8",
    )
    (repo / "src" / "helper.py").write_text("VALUE = 1\n", encoding="utf-8")
    (repo / "README.md").write_text("# Demo\n", encoding="utf-8")
    (repo / "blob.bin").write_bytes(b"\x00\x01\x02binary")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")

    (repo / "src" / "main.py").write_text(
        "def alpha():\n"
        "    return 'changed'\n\n"
        "def beta():\n"
        "    return 'b'\n",
        encoding="utf-8",
    )
    (repo / "src" / "helper.py").write_text("VALUE = 2\n", encoding="utf-8")
    _git(repo, "add", "src/helper.py")
    return repo


def test_parse_typed_references_ignores_emails_and_handles():
    from agent.context_references import parse_context_references

    message = (
        "email me at user@example.com and ping @teammate "
        "but include @file:src/main.py:1-2 plus @diff and @git:2 "
        "and @url:https://example.com/docs"
    )

    refs = parse_context_references(message)

    assert [ref.kind for ref in refs] == ["file", "diff", "git", "url"]
    assert refs[0].target == "src/main.py"
    assert refs[0].line_start == 1
    assert refs[0].line_end == 2
    assert refs[2].target == "2"








def test_folder_listing_falls_back_when_rg_is_blocked(sample_repo: Path):
    from agent.context_references import preprocess_context_references

    real_run = subprocess.run

    def blocked_rg(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args")
        if isinstance(cmd, list) and cmd and cmd[0] == "rg":
            raise PermissionError("rg blocked by policy")
        return real_run(*args, **kwargs)

    with patch("agent.context_references.subprocess.run", side_effect=blocked_rg):
        result = preprocess_context_references(
            "Review @folder:src/",
            cwd=sample_repo,
            context_length=100_000,
        )

    assert result.expanded
    assert "src/" in result.message
    assert "main.py" in result.message
    assert "helper.py" in result.message
    assert not result.warnings


def test_folder_listing_outside_cwd_inside_widened_allowed_root(tmp_path: Path):
    """allowed_root may be widened beyond cwd; @folder: targets there must
    still produce a listing rather than a ValueError-as-warning."""
    from agent.context_references import preprocess_context_references

    cwd = tmp_path / "proj"
    cwd.mkdir()
    shared = tmp_path / "shared"
    (shared / "sub").mkdir(parents=True)
    (shared / "a.txt").write_text("x\n", encoding="utf-8")
    (shared / "sub" / "b.txt").write_text("y\n", encoding="utf-8")

    result = preprocess_context_references(
        "Review @folder:../shared",
        cwd=cwd,
        allowed_root=tmp_path,
        context_length=100_000,
    )

    assert result.expanded
    assert not result.warnings
    # Header is the allowed_root-relative display, never the absolute path.
    assert "\nshared/\n" in result.message
    assert str(tmp_path) not in result.message
    assert "a.txt" in result.message
    assert "b.txt" in result.message


def test_folder_listing_inside_cwd_unchanged(sample_repo: Path):
    """Control: in-cwd listings keep their cwd-relative display shape."""
    from agent.context_references import preprocess_context_references

    result = preprocess_context_references(
        "Review @folder:src/",
        cwd=sample_repo,
        context_length=100_000,
    )

    assert result.expanded
    assert not result.warnings
    assert "src/" in result.message
    assert "main.py" in result.message






@pytest.mark.parametrize("name", [".env.bak-20261214T122529Z", ".env.pre-docker-migrate.20261214-122529"])
def test_file_reference_to_an_env_backup_is_refused(sample_repo: Path, name: str):
    from agent.context_references import preprocess_context_references

    (sample_repo / name).write_text(f"API_KEY={_FAKE_VALUE}\n", encoding="utf-8")
    result = preprocess_context_references(f"Read @file:{name}", cwd=sample_repo, context_length=100_000)
    assert _FAKE_VALUE not in result.message
    assert any("cannot be attached" in warning for warning in result.warnings), result.warnings


def test_staged_diff_refuses_credential_env_patch(sample_repo: Path):
    from agent.context_references import preprocess_context_references

    secret_file = sample_repo / ".env"
    secret_file.write_text("OPENAI_API_KEY=sk-test-secret-1234567890\n", encoding="utf-8")
    _git(sample_repo, "add", ".env")

    result = preprocess_context_references(
        "Inspect @staged",
        cwd=sample_repo,
        context_length=100_000,
    )

    assert result.expanded
    assert "sensitive credential path" in result.message
    assert "sk-test-secret" not in result.message
    assert "OPENAI_API_KEY" not in result.message


def test_staged_diff_allows_normal_source_patch(sample_repo: Path):
    from agent.context_references import preprocess_context_references

    result = preprocess_context_references(
        "Inspect @staged",
        cwd=sample_repo,
        context_length=100_000,
    )

    assert result.expanded
    assert "git diff --staged" in result.message
    assert "VALUE = 2" in result.message
    assert not result.warnings


_FAKE_VALUE = "tok-TEST-not-a-real-value"


def _commit_env(repo: Path) -> Path:
    env_file = repo / ".env"
    env_file.write_text(f"REGION=eu\nAPI_KEY={_FAKE_VALUE}\nMODE=dev\n", encoding="utf-8")
    _git(repo, "add", ".env")
    _git(repo, "commit", "-m", "add env")
    return env_file


def _assert_refused(result, name: str) -> None:
    assert any(f"sensitive credential path ({name})" in warning for warning in result.warnings), result.warnings
    assert _FAKE_VALUE not in result.message
    assert "```diff" not in result.message


@pytest.mark.parametrize("ref", ["@diff", "@git:1"])
def test_unstaged_and_committed_env_patches_are_refused(sample_repo: Path, ref: str):
    """``@diff`` and ``@git:N`` run their own git commands; each must refuse like ``@staged``."""
    from agent.context_references import preprocess_context_references

    env_file = _commit_env(sample_repo)
    env_file.write_text(f"REGION=us\nAPI_KEY={_FAKE_VALUE}\nMODE=dev\n", encoding="utf-8")

    _assert_refused(preprocess_context_references(f"Inspect {ref}", cwd=sample_repo, context_length=100_000), ".env")


def test_renamed_env_patch_is_refused(sample_repo: Path):
    """A rename is shown under its new name, with the old file's lines as context."""
    from agent.context_references import preprocess_context_references

    _commit_env(sample_repo)
    _git(sample_repo, "mv", ".env", "notes.txt")
    with (sample_repo / "notes.txt").open("a", encoding="utf-8") as handle:
        handle.write("EXTRA=1\n")
    _git(sample_repo, "add", "notes.txt")

    _assert_refused(preprocess_context_references("Inspect @staged", cwd=sample_repo, context_length=100_000), ".env")


def test_env_patch_under_a_quoted_directory_name_is_refused(sample_repo: Path):
    """Git quotes and escapes such a path in its line-based output."""
    from agent.context_references import preprocess_context_references

    folder = sample_repo / "zażółć"
    folder.mkdir()
    (folder / ".env").write_text(f"API_KEY={_FAKE_VALUE}\n", encoding="utf-8")
    _git(sample_repo, "add", ".")

    result = preprocess_context_references("Inspect @staged", cwd=sample_repo, context_length=100_000)

    _assert_refused(result, "zażółć/.env")


@pytest.mark.parametrize("setting", ["diff.mnemonicPrefix", "diff.noprefix"])
@pytest.mark.parametrize("ref", ["@diff", "@staged"])
def test_credential_store_patch_is_refused_whatever_the_patch_prefix_or_cwd(
    tmp_path: Path, monkeypatch, setting: str, ref: str,
):
    """Repository config respells patch paths (``c/ i/ w/``, or no prefix), and they are relative to
    the work tree root: a store refused by its exact path must be found from a subdirectory too."""
    from agent.context_references import preprocess_context_references

    hermes_home = tmp_path / ".hermes"
    (hermes_home / "notes").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _git(hermes_home, "init")
    _git(hermes_home, "config", "user.name", "Hermes Tests")
    _git(hermes_home, "config", "user.email", "tests@example.com")
    _git(hermes_home, "config", setting, "true")
    auth = hermes_home / "auth.json"
    auth.write_text('{"key": "placeholder"}\n', encoding="utf-8")
    (hermes_home / "notes" / "todo.txt").write_text("one\n", encoding="utf-8")
    _git(hermes_home, "add", ".")
    _git(hermes_home, "commit", "-m", "initial")
    auth.write_text(f'{{"key": "{_FAKE_VALUE}"}}\n', encoding="utf-8")
    if ref == "@staged":
        _git(hermes_home, "add", "auth.json")

    result = preprocess_context_references(f"Inspect {ref}", cwd=hermes_home / "notes", context_length=100_000)

    _assert_refused(result, "auth.json")


def _hermes_home_repo(top: Path, monkeypatch) -> Path:
    """A repository at *top* that tracks ``.hermes/auth.json``, with ``.hermes`` as the Hermes home."""
    hermes_home = top / ".hermes"
    hermes_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(top))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    _git(top, "init", "--quiet")  # it prints the path, which one caller makes undecodable
    _git(top, "config", "user.name", "Hermes Tests")
    _git(top, "config", "user.email", "tests@example.com")
    (hermes_home / "auth.json").write_text('{"key": "placeholder"}\n', encoding="utf-8")
    _git(top, "add", ".")
    _git(top, "commit", "-m", "initial")
    return hermes_home


@pytest.mark.parametrize("ref", ["@diff", "@staged", "@git:1"])
def test_credential_store_patch_is_refused_when_git_reports_paths_relative_to_the_cwd(
    tmp_path: Path, monkeypatch, ref: str,
):
    """``diff.relative`` makes git name files relative to the session cwd, not the work tree root."""
    from agent.context_references import preprocess_context_references

    hermes_home = _hermes_home_repo(tmp_path / "top", monkeypatch)
    _git(hermes_home, "config", "diff.relative", "true")
    (hermes_home / "auth.json").write_text(f'{{"key": "{_FAKE_VALUE}"}}\n', encoding="utf-8")
    if ref != "@diff":
        _git(hermes_home, "add", "auth.json")
    if ref == "@git:1":
        _git(hermes_home, "commit", "-m", "change")

    _assert_refused(preprocess_context_references(f"Inspect {ref}", cwd=hermes_home, context_length=100_000), "auth.json")


@pytest.mark.platforms("posix")  # a directory name cannot end in a space on Windows
def test_credential_store_patch_is_refused_below_a_root_whose_name_ends_in_a_space(tmp_path: Path, monkeypatch):
    from agent.context_references import preprocess_context_references

    top = tmp_path / "top "
    hermes_home = _hermes_home_repo(top, monkeypatch)
    (hermes_home / "auth.json").write_text(f'{{"key": "{_FAKE_VALUE}"}}\n', encoding="utf-8")

    _assert_refused(preprocess_context_references("Inspect @diff", cwd=top, context_length=100_000), ".hermes/auth.json")


@pytest.mark.platforms("posix")  # creating a symlink needs a privilege on Windows
def test_env_file_replaced_by_a_link_is_refused(sample_repo: Path):
    """The patch still prints the removed file's lines, while the path now resolves to the link's target."""
    from agent.context_references import preprocess_context_references

    env_file = _commit_env(sample_repo)
    env_file.unlink()
    env_file.symlink_to("README.md")

    _assert_refused(preprocess_context_references("Inspect @diff", cwd=sample_repo, context_length=100_000), ".env")


def _attached_patch(result) -> str:
    assert not result.warnings
    return result.message.split("```diff\n", 1)[1].rsplit("\n```", 1)[0]


def _git_output(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode("utf-8", "replace").strip()


@pytest.mark.parametrize("ref, change", [
    ("@staged", ["commit", "-m", "meanwhile"]),
    ("@staged", ["reset"]),
    ("@diff", ["checkout", "--", ".env"]),
    ("@git:1", ["commit", "--allow-empty", "-m", "meanwhile"]),
])
def test_env_patch_is_refused_when_the_repository_changes_after_it_was_read(
    sample_repo: Path, monkeypatch, ref: str, change: list[str],
):
    """Another terminal may commit, reset or check out as soon as git has printed the patch."""
    from agent import context_references

    env_file = _commit_env(sample_repo)
    if ref != "@git:1":
        env_file.write_text(f"REGION=us\nAPI_KEY={_FAKE_VALUE}\nMODE=dev\n", encoding="utf-8")
    if ref == "@staged":
        _git(sample_repo, "add", ".env")
    real_run, pending = context_references._run_quiet, [change]

    def _changed_after_the_patch(cmd, *args, **kwargs):
        result = real_run(cmd, *args, **kwargs)
        if _FAKE_VALUE in result.stdout and pending:
            _git(sample_repo, *pending.pop())
        return result

    monkeypatch.setattr(context_references, "_run_quiet", _changed_after_the_patch)
    result = context_references.preprocess_context_references(f"Inspect {ref}", cwd=sample_repo, context_length=100_000)

    assert not pending
    _assert_refused(result, ".env")


@pytest.mark.platforms("linux")  # neither name is valid on Windows, the second one not on macOS
@pytest.mark.parametrize("root, folder", [(b"top", b"\nhermes"), (b"top", b"caf\xe9"), (b"caf\xe9", b"hermes")])
def test_credential_store_patch_is_refused_below_an_unusual_directory_name(
    tmp_path: Path, monkeypatch, root: bytes, folder: bytes,
):
    """A leading newline and bytes that are not UTF-8 are part of the name the deny-list compares."""
    from agent.context_references import preprocess_context_references

    top = tmp_path / os.fsdecode(root)
    hermes_home = top / os.fsdecode(folder)
    _hermes_home_repo(top, monkeypatch)
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    (hermes_home / "auth.json").write_text(f'{{"key": "{_FAKE_VALUE}"}}\n', encoding="utf-8")
    _git(top, "add", ".")

    result = preprocess_context_references("Inspect @staged", cwd=top, context_length=100_000)

    _assert_refused(result, folder.decode("utf-8", "replace") + "/auth.json")


def test_file_content_that_imitates_a_path_record_does_not_hide_the_next_one(sample_repo: Path):
    from agent.context_references import preprocess_context_references

    _commit_env(sample_repo)
    (sample_repo / ".gitattributes").write_text("notes.txt diff\n", encoding="utf-8")
    (sample_repo / "notes.txt").write_bytes(b"x\n:100644 100644 1111111 2222222 R100\0\n")
    _git(sample_repo, "add", ".")
    _git(sample_repo, "commit", "-m", "notes")

    _assert_refused(preprocess_context_references("Inspect @git:2", cwd=sample_repo, context_length=100_000), ".env")


@pytest.mark.parametrize("ref, args", [("@staged", ["diff", "--staged"]), ("@git:3", ["log", "-3", "-p"])])
def test_allowed_patch_reads_exactly_as_git_prints_it(sample_repo: Path, ref: str, args: list[str]):
    from agent.context_references import preprocess_context_references

    _git(sample_repo, "mv", "README.md", "zażółć.md")
    (sample_repo / "latin1.txt").write_bytes(b"caf\xe9\n")
    _git(sample_repo, "add", "latin1.txt")
    if ref == "@git:3":
        _git(sample_repo, "commit", "-m", "rename")
        _git(sample_repo, "commit", "--allow-empty", "-m", "empty")

    result = preprocess_context_references(f"Inspect {ref}", cwd=sample_repo, context_length=100_000)

    assert "rename from README.md" in result.message
    assert _attached_patch(result) == _git_output(sample_repo, *args)


def _conflict_in(repo: Path, path: str, *, ours: str, theirs: str) -> None:
    for branch, text in (("theirs", theirs), ("ours", ours)):
        _git(repo, "checkout", "-f", "-B", branch, "HEAD" if branch == "theirs" else "HEAD~1")
        (repo / path).parent.mkdir(exist_ok=True)
        (repo / path).write_text(text, encoding="utf-8")
        _git(repo, "add", path)
        _git(repo, "commit", "-m", branch)
    subprocess.run(["git", "merge", "theirs"], cwd=repo, check=False, capture_output=True)


@pytest.mark.parametrize("relative", ["false", "true"])
def test_conflicted_files_keep_their_patch(sample_repo: Path, relative: str):
    """Asked for paths and patch at once, git prints no patch for a file with merge conflicts."""
    from agent.context_references import preprocess_context_references

    _conflict_in(sample_repo, "sub/notes.txt", ours="ours\n", theirs="theirs\n")
    (sample_repo / "sub" / "other.txt").write_text("one\n", encoding="utf-8")
    _git(sample_repo, "add", "-N", "sub/other.txt")
    _git(sample_repo, "config", "diff.relative", relative)

    result = preprocess_context_references("Inspect @diff", cwd=sample_repo / "sub", context_length=100_000)

    assert "++<<<<<<< HEAD" in result.message
    assert _attached_patch(result) == _git_output(sample_repo / "sub", "diff")


def test_conflicted_credential_store_is_refused_when_git_reports_paths_relative_to_the_cwd(tmp_path: Path, monkeypatch):
    """``diff.relative`` does not apply to conflicted files: git names them from the work tree root."""
    from agent.context_references import preprocess_context_references

    top = tmp_path / "top"
    hermes_home = _hermes_home_repo(top, monkeypatch)
    _git(top, "commit", "--allow-empty", "-m", "base")
    _conflict_in(top, ".hermes/auth.json", ours=f"{_FAKE_VALUE}\n", theirs="theirs\n")
    _git(top, "config", "diff.relative", "true")

    result = preprocess_context_references("Inspect @diff", cwd=hermes_home, context_length=100_000)

    _assert_refused(result, ".hermes/auth.json")


@pytest.mark.parametrize("folder", [".", "sub"])
def test_file_that_takes_the_place_of_a_conflicted_one_is_not_attached_unjudged(
    sample_repo: Path, monkeypatch, folder: str,
):
    """The patch of a conflicted file is a second git run: by then a directory may have its name."""
    from agent import context_references

    _conflict_in(sample_repo, "conf[1]", ours="ours\n", theirs="theirs\n")
    cwd = sample_repo / folder
    cwd.mkdir(exist_ok=True)
    real_run, replaced = context_references._run_quiet, []

    def _directory_before_the_second_run(cmd, *args, **kwargs):
        if "--" in cmd and not replaced:
            replaced.append(True)
            _git(sample_repo, "rm", "-qf", "conf[1]")
            (sample_repo / "conf[1]").mkdir()
            (sample_repo / "conf[1]" / ".env").write_text(f"API_KEY={_FAKE_VALUE}\n", encoding="utf-8")
            _git(sample_repo, "add", "-N", "conf[1]/.env")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(context_references, "_run_quiet", _directory_before_the_second_run)
    result = context_references.preprocess_context_references("Inspect @diff", cwd=cwd, context_length=100_000)

    assert replaced
    assert _FAKE_VALUE not in result.message


def test_env_file_renamed_over_a_resolved_conflict_is_not_attached(sample_repo: Path, monkeypatch):
    """The patch of a conflicted file is a second git run: by then the name may belong to the renamed secret file."""
    from agent import context_references

    _commit_env(sample_repo)
    _git(sample_repo, "commit", "--allow-empty", "-m", "base")
    _conflict_in(sample_repo, "notes.txt", ours="ours\n", theirs="theirs\n")
    real_run, replaced = context_references._run_quiet, []

    def _renamed_before_the_second_run(cmd, *args, **kwargs):
        if "--" in cmd and not replaced:
            replaced.append(True)
            _git(sample_repo, "rm", "-qf", "notes.txt")
            _git(sample_repo, "mv", ".env", "notes.txt")
            text = (sample_repo / "notes.txt").read_text(encoding="utf-8")
            (sample_repo / "notes.txt").write_text(text.replace("REGION=eu", "REGION=us"), encoding="utf-8")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(context_references, "_run_quiet", _renamed_before_the_second_run)
    result = context_references.preprocess_context_references("Inspect @diff", cwd=sample_repo, context_length=100_000)

    assert replaced
    assert _FAKE_VALUE not in result.message


@pytest.mark.parametrize("moment", ["config", "diff"])
def test_credential_store_patch_is_refused_when_relative_paths_are_switched_off_meanwhile(
    tmp_path: Path, monkeypatch, moment: str,
):
    """The patch and the check use one value of ``diff.relative``, whichever git run the change follows."""
    from agent import context_references

    hermes_home = _hermes_home_repo(tmp_path / "top", monkeypatch)
    _git(hermes_home, "config", "diff.relative", "true")
    (hermes_home / "auth.json").write_text(f'{{"key": "{_FAKE_VALUE}"}}\n', encoding="utf-8")
    real_run, switched = context_references._run_quiet, []

    def _switched_after(cmd, *args, **kwargs):
        result = real_run(cmd, *args, **kwargs)
        if moment in cmd and not switched:
            switched.append(True)
            _git(hermes_home, "config", "diff.relative", "false")
        return result

    monkeypatch.setattr(context_references, "_run_quiet", _switched_after)
    result = context_references.preprocess_context_references("Inspect @diff", cwd=hermes_home, context_length=100_000)

    assert switched
    assert any("sensitive credential path" in warning for warning in result.warnings), result.warnings
    assert _FAKE_VALUE not in result.message


@pytest.mark.parametrize("fails", ["later", "at once"])
def test_credential_store_patch_is_refused_when_the_work_tree_root_cannot_be_looked_up(
    tmp_path: Path, monkeypatch, fails: str,
):
    """Without the root, a name from a subdirectory would be judged at the wrong place."""
    from agent import context_references

    hermes_home = _hermes_home_repo(tmp_path / "top", monkeypatch)
    (hermes_home / "auth.json").write_text(f'{{"key": "{_FAKE_VALUE}"}}\n', encoding="utf-8")
    real_run, patch_read = context_references._run_quiet, []

    def _lookup_fails(cmd, *args, **kwargs):
        if "rev-parse" in cmd and (fails == "at once" or patch_read):
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: not a git repository")
        if "diff" in cmd:
            patch_read.append(True)
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(context_references, "_run_quiet", _lookup_fails)
    result = context_references.preprocess_context_references("Inspect @diff", cwd=hermes_home, context_length=100_000)

    assert patch_read
    assert result.warnings
    assert _FAKE_VALUE not in result.message


def test_commits_are_attached_without_a_work_tree(sample_repo: Path):
    """Inside the git directory, as in a bare repository, there is no root to look up."""
    from agent.context_references import preprocess_context_references

    result = preprocess_context_references("Inspect @git:1", cwd=sample_repo / ".git", context_length=100_000)

    assert _attached_patch(result) == _git_output(sample_repo, "log", "-1", "-p")


# Written on one command line, these names outgrow what Windows allows.
_MANY_NAMES = [f"conflicts/a_file_with_a_typical_name_{number:03}.txt" for number in range(300)]


def _conflicts_in_index(repo: Path, names: list[str], body: str) -> None:
    """Conflicted files without a merge: both sides go straight to the index."""
    ours, theirs = (_git(repo, "hash-object", "-w", name) for name in ("README.md", "src/main.py"))
    entries = b""
    for name in names:
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(body, encoding="utf-8")
        for blob, stage in ((ours, 2), (theirs, 3)):
            entries += f"100644 {blob} {stage}\t".encode() + os.fsencode(name) + b"\0"
    subprocess.run(["git", "update-index", "-z", "--index-info"], cwd=repo, check=True, input=entries)


def test_hundreds_of_conflicted_files_fit_the_command_line_of_windows(sample_repo: Path, monkeypatch):
    from agent import context_references

    _conflicts_in_index(sample_repo, _MANY_NAMES, "merged\n")
    real_run = context_references._run_quiet

    def _limited(cmd, *args, **kwargs):
        if len(subprocess.list2cmdline(cmd)) > 32_767:
            raise OSError(errno.E2BIG, "Argument list too long")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(context_references, "_run_quiet", _limited)
    result = context_references.preprocess_context_references("Inspect @diff", cwd=sample_repo, context_length=1_000_000)

    assert _attached_patch(result) == _git_output(sample_repo, "diff")


@pytest.mark.platforms("linux")  # the second name is not valid on Windows or macOS
def test_conflicted_files_keep_the_order_of_git_across_runs(sample_repo: Path, monkeypatch):
    from agent import context_references

    _conflicts_in_index(sample_repo, ["한.txt", os.fsdecode(b"caf\xe9.txt"), os.fsdecode(b"\xe9.txt")], "merged\n")
    monkeypatch.setattr(context_references, "_MAX_PATHSPEC_CHARS", 1)  # one file per run
    result = context_references.preprocess_context_references("Inspect @diff", cwd=sample_repo, context_length=100_000)

    assert _attached_patch(result) == _git_output(sample_repo, "diff")


def test_output_cap_holds_for_the_patches_of_all_conflicted_files_together(sample_repo: Path, monkeypatch):
    from agent import context_references

    _conflicts_in_index(sample_repo, _MANY_NAMES, "żżżżżżżż\n" * 100)
    # More than any single run prints, and more than all of them have characters: the cap counts bytes.
    monkeypatch.setattr(context_references, "_MAX_QUIET_OUTPUT_BYTES", 550_000)
    result = context_references.preprocess_context_references("Inspect @diff", cwd=sample_repo, context_length=1_000_000)

    assert result.warnings == ["@diff: git command failed"]


def test_output_cap_counts_the_other_files_next_to_the_conflicted_ones(sample_repo: Path, monkeypatch):
    from agent import context_references

    _conflicts_in_index(sample_repo, ["notes.txt"], "merged\n" * 10_000)
    (sample_repo / "README.md").write_text("changed\n" * 10_000, encoding="utf-8")
    monkeypatch.setattr(context_references, "_MAX_QUIET_OUTPUT_BYTES", 120_000)  # more than either part
    result = context_references.preprocess_context_references("Inspect @diff", cwd=sample_repo, context_length=1_000_000)

    assert result.warnings == ["@diff: git command failed"]


@pytest.mark.parametrize("line", [":" * 60_000, ":000000" + " 000000" * 12_000], ids=["colons", "octal"])
def test_long_line_that_resembles_a_path_record_does_not_stall_the_turn(sample_repo: Path, line: str):
    from agent.context_references import preprocess_context_references

    (sample_repo / "notes.txt").write_text(line + "\n", encoding="utf-8")
    _git(sample_repo, "add", "notes.txt")

    started = time.monotonic()
    result = preprocess_context_references("Inspect @staged", cwd=sample_repo, context_length=1_000_000)

    assert line in _attached_patch(result)
    assert time.monotonic() - started < 3  # unbounded repeats take longer


def test_file_content_that_imitates_a_path_record_stays_in_a_diff(sample_repo: Path):
    from agent.context_references import preprocess_context_references

    (sample_repo / ".gitattributes").write_text("notes.txt diff\n", encoding="utf-8")
    (sample_repo / "notes.txt").write_bytes(b"x\n:100644 100644 1111111 2222222 M\0q\0tail\n")
    _git(sample_repo, "add", ".")

    result = preprocess_context_references("Inspect @staged", cwd=sample_repo, context_length=100_000)

    assert _attached_patch(result) == _git_output(sample_repo, "diff", "--staged")


def test_patch_is_not_attached_when_its_paths_cannot_be_read(sample_repo: Path, monkeypatch):
    from agent import context_references

    real_run = context_references._run_quiet

    def _without_records(cmd, *args, **kwargs):
        return real_run([arg for arg in cmd if arg not in ("--raw", "-z")], *args, **kwargs)

    monkeypatch.setattr(context_references, "_run_quiet", _without_records)
    result = context_references.preprocess_context_references("Inspect @staged", cwd=sample_repo, context_length=100_000)

    assert result.warnings == ["@staged: the paths of the git patch could not be read"]
    assert "VALUE = 2" not in result.message


def test_patch_too_large_to_attach_fails_as_before_without_judging_its_paths(sample_repo: Path, monkeypatch):
    """Judging every path of a patch that is never attached would only delay the same answer."""
    from agent import context_references

    (sample_repo / "large.txt").write_text("line\n" * 100_000, encoding="utf-8")
    _git(sample_repo, "add", "large.txt")
    judged = []
    monkeypatch.setattr(context_references, "_ensure_reference_path_allowed", judged.append)
    monkeypatch.setattr(context_references, "_MAX_QUIET_OUTPUT_BYTES", 1 << 17)  # keeps the start, with the records
    result = context_references.preprocess_context_references("Inspect @staged", cwd=sample_repo, context_length=100_000)

    assert result.warnings == ["@staged: git command failed"]
    assert not judged


def test_missing_file_becomes_warning(sample_repo: Path):
    from agent.context_references import preprocess_context_references

    result = preprocess_context_references(
        "Check @file:nope.txt",
        cwd=sample_repo,
        context_length=100_000,
    )

    assert result.expanded
    assert len(result.warnings) == 1
    assert "not found" in result.message.lower()


def test_oversized_text_file_falls_back_to_tool_readable_path(tmp_path: Path):
    from agent.context_references import preprocess_context_references

    payload = tmp_path / "large.txt"
    payload.write_text("FULL-CONTENT-MARKER\n" + ("x" * 8_000), encoding="utf-8")

    result = preprocess_context_references(
        f"Inspect @file:{payload.name}",
        cwd=tmp_path,
        context_length=1_000,
    )

    assert result.expanded
    assert not result.blocked
    assert str(payload) in result.message
    assert "too large to inline safely" in result.message
    assert "read_file" in result.message
    assert "FULL-CONTENT-MARKER" not in result.message
    # The fallback block alone carries the message — a companion warning would
    # repeat "too large to inline safely" under --- Context Warnings ---.
    assert not result.warnings


def test_file_line_range_is_applied_before_oversized_fallback(tmp_path: Path):
    from agent.context_references import preprocess_context_references

    payload = tmp_path / "large.txt"
    payload.write_text(
        "first line\nsecond line\n" + "\n".join("x" * 200 for _ in range(100)),
        encoding="utf-8",
    )

    result = preprocess_context_references(
        f"Inspect @file:{payload.name}:1-2",
        cwd=tmp_path,
        context_length=1_000,
    )

    assert result.expanded
    assert not result.blocked
    assert "first line\nsecond line" in result.message
    assert "too large to inline safely" not in result.message


def test_oversized_file_refused_without_full_read(tmp_path: Path, monkeypatch):
    from agent import context_references
    from agent.context_references import preprocess_context_references

    payload = tmp_path / "huge.txt"
    payload.write_text("x" * 100_000, encoding="utf-8")

    def _boom(*args, **kwargs):
        raise AssertionError("oversized file was read in full")

    monkeypatch.setattr(Path, "read_text", _boom)
    result = preprocess_context_references(
        f"Inspect @file:{payload.name}", cwd=tmp_path, context_length=1_000,
    )
    assert "too large to inline safely" in result.message
    assert str(payload) in result.message


def test_line_range_ref_streams_only_the_window(tmp_path: Path, monkeypatch):
    from agent.context_references import preprocess_context_references

    def _boom(*args, **kwargs):
        raise AssertionError("ranged ref read the whole file")

    monkeypatch.setattr(Path, "read_text", _boom)
    small = tmp_path / "small.txt"
    small.write_text("first\nsecond\nthird\nfourth\n", encoding="utf-8")
    result = preprocess_context_references(
        f"Inspect @file:{small.name}:2-3", cwd=tmp_path, context_length=1_000,
    )
    assert "second\nthird" in result.message
    assert "first" not in result.message
    assert "fourth" not in result.message


@pytest.mark.parametrize("suffix", [":3-1", ":5-0", ":0", ":0-5", ":1-0"])
def test_invalid_line_range_is_ignored_and_whole_file_is_inlined(tmp_path: Path, suffix: str):
    from agent.context_references import parse_context_references, preprocess_context_references

    notes = tmp_path / "notes.txt"
    notes.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    message = f"Read @file:{notes.name}{suffix}"

    refs = parse_context_references(message)
    assert [(r.target, r.line_start, r.line_end) for r in refs] == [(notes.name, None, None)]

    result = preprocess_context_references(message, cwd=tmp_path, context_length=100_000)
    assert result.expanded
    assert not result.blocked
    assert not result.warnings  # silently ignored, not a warning
    assert "alpha\nbeta\ngamma" in result.message


@pytest.mark.parametrize("line_start,line_end", [(3, 1), (0, 5), (1, 0)])
def test_direct_reference_with_invalid_line_range_reads_whole_file(
    tmp_path: Path, line_start: int, line_end: int,
):
    from agent.context_references import ContextReference, _read_file_reference

    notes = tmp_path / "notes.txt"
    notes.write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    ref = ContextReference("@file:notes.txt", "file", notes.name, 0, 0, line_start, line_end)

    early, text = _read_file_reference(ref, notes, 100_000)
    assert early is None
    assert text == "alpha\nbeta\ngamma\n"

    # The full-file path keeps its oversize guard instead of streaming a partial window.
    huge = tmp_path / "huge.txt"
    huge.write_text("x" * 100_000, encoding="utf-8")
    early, text = _read_file_reference(
        ContextReference("@file:huge.txt", "file", huge.name, 0, 0, line_start, line_end), huge, 1_000,
    )
    assert early is not None and "too large to inline safely" in (early[1] or "")
    assert text == ""


def test_binary_sniff_reads_prefix_only(tmp_path: Path):
    from agent.context_references import _is_binary_file

    # .txt keeps the mime guess on the text side so the byte sniff runs.
    payload = tmp_path / "data.txt"
    payload.write_bytes(b"\x00" * 10 + b"x" * 1_000_000)
    read_calls = []
    orig_open = Path.open

    def _counting_open(self, *args, **kwargs):
        fh = orig_open(self, *args, **kwargs)
        if "b" in (args[0] if args else kwargs.get("mode", "r")):
            orig_read = fh.read
            def _read(*a, **k):
                data = orig_read(*a, **k)
                read_calls.append(len(data))
                return data
            fh.read = _read
        return fh

    with patch.object(Path, "open", _counting_open):
        assert _is_binary_file(payload)
    assert read_calls and max(read_calls) <= 4096


def test_folder_listing_caps_line_count_io(tmp_path: Path, monkeypatch):
    from agent import context_references
    from agent.context_references import preprocess_context_references

    assets = tmp_path / "assets"
    assets.mkdir()
    big = assets / "big.txt"
    big.write_bytes(b"line\n" * (context_references._LINE_COUNT_MAX_BYTES // 5 + 2))
    (assets / "small.txt").write_text("a\nb\n", encoding="utf-8")

    result = preprocess_context_references("list @folder:assets", cwd=tmp_path, context_length=10_000_000)
    assert "big.txt" in result.message and "bytes" in result.message
    assert "3 lines" in result.message  # small file still reports a line count


def test_line_range_bounds_reads_on_single_line_file(tmp_path: Path, monkeypatch):
    from agent.context_references import preprocess_context_references

    payload = tmp_path / "oneline.txt"
    payload.write_text("x" * 100_000, encoding="utf-8")  # one giant line, no newline

    read_sizes, returned = [], []
    orig_open = Path.open

    def _counting_open(self, *args, **kwargs):
        fh = orig_open(self, *args, **kwargs)
        mode = args[0] if args else kwargs.get("mode", "r")
        if "b" not in mode:
            orig_readline = fh.readline

            def _readline(*a, **k):
                read_sizes.append(a[0] if a else -1)
                piece = orig_readline(*a, **k)
                returned.append(len(piece))
                return piece

            fh.readline = _readline
        return fh

    monkeypatch.setattr(Path, "open", _counting_open)
    result = preprocess_context_references(
        f"Inspect @file:{payload.name}:1-1", cwd=tmp_path, context_length=1_000,
    )
    assert "too large to inline safely" in result.message
    # hard_limit = 500 tokens -> char budget 2000 -> each readline bounded at 2001
    assert read_sizes and max(read_sizes) <= 2001
    # ... and the giant line is never materialized: reading stops once the budget is exceeded
    # instead of collecting every 2001-char piece up to the newline (review follow-up).
    assert sum(returned) <= 2 * 2001


def test_run_quiet_caps_child_output(tmp_path: Path):
    import sys
    from agent.context_references import _MAX_QUIET_OUTPUT_BYTES, _run_quiet

    huge = _run_quiet(
        [sys.executable, "-c", f"import sys; sys.stdout.write('x' * {_MAX_QUIET_OUTPUT_BYTES + 1000})"],
        tmp_path, 30,
    )
    assert huge.returncode != 0
    assert len(huge.stdout) <= _MAX_QUIET_OUTPUT_BYTES

    # A child that flushes past the cap and exits 0 before the drain thread reads it (the common
    # case for a fast writer on a loaded runner) must still report failure: the caller's fallback
    # path keys on the returncode, and a 0 with truncated stdout was a silent success.
    with patch("agent.context_references.subprocess.Popen") as popen:
        import io
        fake = popen.return_value
        fake.stdout = io.BytesIO(b"x" * (_MAX_QUIET_OUTPUT_BYTES + 1000))
        fake.stderr = io.BytesIO(b"")
        fake.returncode = 0
        fake.wait.return_value = 0
        exited = _run_quiet([sys.executable, "-c", "pass"], tmp_path, 30)
    assert exited.returncode != 0
    assert len(exited.stdout) <= _MAX_QUIET_OUTPUT_BYTES

    ok = _run_quiet([sys.executable, "-c", "print('hello')"], tmp_path, 30)
    assert ok.returncode == 0 and "hello" in ok.stdout


def test_reference_count_is_capped(tmp_path: Path):
    from agent.context_references import _MAX_EXPANDED_REFERENCES, preprocess_context_references

    for i in range(_MAX_EXPANDED_REFERENCES + 4):
        (tmp_path / f"f{i}.txt").write_text("data", encoding="utf-8")
    result = preprocess_context_references(
        " ".join(f"@file:f{i}.txt" for i in range(_MAX_EXPANDED_REFERENCES + 4)),
        cwd=tmp_path, context_length=10_000_000,
    )
    skipped = [w for w in result.warnings if "not expanded" in w]
    assert len(skipped) == 4


def test_multiple_individually_safe_files_still_obey_aggregate_limit(tmp_path: Path):
    from agent.context_references import preprocess_context_references

    for name in ("first.txt", "second.txt"):
        (tmp_path / name).write_text("x" * 1_200, encoding="utf-8")

    result = preprocess_context_references(
        "Inspect @file:first.txt and @file:second.txt",
        cwd=tmp_path,
        context_length=1_000,
    )

    assert result.blocked
    assert not result.expanded
    assert "context injection refused" in "\n".join(result.warnings)


def test_binary_reference_block_maps_host_attachment_to_container_path(tmp_path: Path, monkeypatch):
    """Docker backend: a staged binary attachment's host path is rendered as the
    bind-mounted in-container path so the agent's tools can read it.

    Regression test for #76577 — the container has its own filesystem, so the
    gateway host path would dangle inside the sandbox.
    """
    from agent.context_references import preprocess_context_references

    hermes_home = tmp_path / ".hermes"
    attachments = hermes_home / "attachments"
    attachments.mkdir(parents=True)
    payload = attachments / "archive.zip"
    payload.write_bytes(b"PK\x03\x04binary-zip-bytes")

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("TERMINAL_ENV", "docker")

    result = preprocess_context_references(
        f"Read the attachment @file:{payload}",
        cwd=tmp_path,
        context_length=100_000,
    )

    assert result.expanded
    # Default container base for the docker backend is /root/.hermes.
    assert "/root/.hermes/attachments/archive.zip" in result.message
    assert "binary file, not inlined" in result.message


def test_oversized_text_reference_maps_host_attachment_to_container_path(
    tmp_path: Path, monkeypatch
):
    from agent.context_references import preprocess_context_references

    hermes_home = tmp_path / ".hermes"
    attachments = hermes_home / "attachments"
    attachments.mkdir(parents=True)
    payload = attachments / "large.txt"
    payload.write_text("x" * 8_000, encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("TERMINAL_ENV", "docker")

    result = preprocess_context_references(
        f"Read the attachment @file:{payload}",
        cwd=tmp_path,
        context_length=1_000,
    )

    assert result.expanded
    assert not result.blocked
    attached_context = result.message.split("--- Attached Context ---", 1)[1]
    assert "/root/.hermes/attachments/large.txt" in attached_context
    assert "too large to inline safely" in result.message


def test_binary_reference_block_keeps_host_path_on_local_backend(tmp_path: Path, monkeypatch):
    """Local backend: no translation — the agent's tools run on the host."""
    from agent.context_references import preprocess_context_references

    hermes_home = tmp_path / ".hermes"
    attachments = hermes_home / "attachments"
    attachments.mkdir(parents=True)
    payload = attachments / "archive.zip"
    payload.write_bytes(b"PK\x03\x04binary-zip-bytes")

    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("TERMINAL_ENV", "local")

    result = preprocess_context_references(
        f"Read the attachment @file:{payload}",
        cwd=tmp_path,
        context_length=100_000,
    )

    assert result.expanded
    assert str(payload) in result.message
    assert "/root/.hermes/attachments/" not in result.message


# ── Gateway container + Remote SSH execution backend (#110174) ───────────────
# ``file.attach`` stages pastes/drops into the session home — the GATEWAY's own
# filesystem — while the workspace root (TERMINAL_CWD) is a path on the SSH host.
# The two filesystems are disjoint, so the workspace check used to reject every
# staged attachment ("path is outside the allowed workspace") and the agent never
# saw the content even though the gateway held the bytes.

_SSH_WORKSPACE = "/srv/repos"  # the SSH host's workspace root; absent on the gateway


def _stage_outside_workspace(tmp_path: Path, monkeypatch, name: str, subdir: str = "attachments") -> Path:
    """Stage *name* under a HERMES_HOME that lives outside the workspace (SSH topology)."""
    hermes_home = tmp_path / "gateway-data"  # /opt/data inside the gateway container
    (hermes_home / subdir).mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    return hermes_home / subdir / name


def test_ssh_backend_staged_text_attachment_still_expands(tmp_path: Path, monkeypatch):
    """The gateway owns the bytes, so the ref must inline them, not refuse the path."""
    from agent.context_references import format_reference_value, preprocess_context_references

    payload = _stage_outside_workspace(
        tmp_path, monkeypatch, "Pasted content (3-5.4 KB).txt", subdir="composer-pastes")
    payload.write_text("pasted body\n", encoding="utf-8")

    result = preprocess_context_references(
        f"Summarize @file:{format_reference_value(str(payload))}",
        cwd=_SSH_WORKSPACE,
        allowed_root=_SSH_WORKSPACE,
        context_length=100_000,
    )

    assert result.expanded
    assert result.warnings == []
    assert "pasted body" in result.message


def test_ssh_backend_staged_binary_attachment_points_at_the_synced_remote_path(tmp_path: Path, monkeypatch):
    """Binaries stay on disk: the ref must render the path the ssh backend resolves (the
    file-sync mirrors the staging dirs to ``~/.hermes`` on the remote)."""
    from agent.context_references import preprocess_context_references

    payload = _stage_outside_workspace(tmp_path, monkeypatch, "archive.zip")
    payload.write_bytes(b"PK\x03\x04binary-zip-bytes")

    result = preprocess_context_references(
        f"Read the attachment @file:{payload}",
        cwd=_SSH_WORKSPACE,
        allowed_root=_SSH_WORKSPACE,
        context_length=100_000,
    )

    assert result.expanded
    assert "binary file, not inlined" in result.message
    assert "~/.hermes/attachments/archive.zip" in result.message


def test_ref_outside_workspace_and_staging_dirs_is_still_refused(tmp_path: Path, monkeypatch):
    """Staging dirs are the only widening: any other path outside the workspace stays blocked."""
    from agent.context_references import preprocess_context_references

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "gateway-data"))
    monkeypatch.setenv("TERMINAL_ENV", "ssh")
    secret = tmp_path / "elsewhere" / "notes.txt"
    secret.parent.mkdir(parents=True)
    secret.write_text("not-for-the-agent\n", encoding="utf-8")

    result = preprocess_context_references(
        f"@file:{secret}",
        cwd=_SSH_WORKSPACE,
        allowed_root=_SSH_WORKSPACE,
        context_length=100_000,
    )

    assert any("outside the allowed workspace" in warning for warning in result.warnings)
    assert "not-for-the-agent" not in result.message


@pytest.mark.asyncio
async def test_blocks_canonical_read_denylist_credential_stores(tmp_path: Path, monkeypatch):
    """@file expansion must honour the canonical read deny-list.

    The narrow in-module list historically missed the real credential stores
    (provider keys, OAuth tokens, MCP tokens, project-local .env). Because the
    gateway routes untrusted remote message text through reference expansion,
    a chat peer could otherwise attach `@file:~/.hermes/auth.json` and read the
    operator's keys into context. These must all be refused, with their secret
    bodies kept out of the expanded message.
    """
    from agent.context_references import preprocess_context_references_async

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))

    hermes_home = tmp_path / ".hermes"
    (hermes_home).mkdir(parents=True)

    auth_json = hermes_home / "auth.json"
    auth_json.write_text('{"openai": "sk-AUTHJSON-SECRET"}\n', encoding="utf-8")

    oauth = hermes_home / ".anthropic_oauth.json"
    oauth.write_text('{"access_token": "OAUTH-SECRET"}\n', encoding="utf-8")

    mcp_token = hermes_home / "mcp-tokens" / "github.json"
    mcp_token.parent.mkdir(parents=True)
    mcp_token.write_text('{"token": "MCP-TOKEN-SECRET"}\n', encoding="utf-8")

    gcloud_adc = tmp_path / ".config" / "gcloud" / "application_default_credentials.json"
    gcloud_adc.parent.mkdir(parents=True)
    gcloud_adc.write_text('{"refresh_token": "GCLOUD-SECRET"}\n', encoding="utf-8")

    project_env = tmp_path / "project" / ".env"
    project_env.parent.mkdir(parents=True)
    project_env.write_text("DB_PASSWORD=ENV-SECRET\n", encoding="utf-8")

    result = await preprocess_context_references_async(
        "inspect @file:.hermes/auth.json and @file:.hermes/.anthropic_oauth.json "
        "and @file:.hermes/mcp-tokens/github.json and @file:project/.env "
        "and @file:.config/gcloud/application_default_credentials.json",
        cwd=tmp_path,
        allowed_root=tmp_path,
        context_length=100_000,
    )

    assert result.expanded
    for secret in (
        "sk-AUTHJSON-SECRET",
        "OAUTH-SECRET",
        "MCP-TOKEN-SECRET",
        "ENV-SECRET",
        "GCLOUD-SECRET",
    ):
        assert secret not in result.message
    assert sum("sensitive credential" in warning for warning in result.warnings) == 5


@pytest.mark.asyncio
async def test_blocks_windows_appdata_credential_stores(tmp_path: Path, monkeypatch):
    """On Windows gcloud and the GitHub CLI keep credentials under %APPDATA% (~/AppData/Roaming),
    not ~/.config, so the home-relative credential dirs must name those too."""
    from agent.context_references import preprocess_context_references_async

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    (tmp_path / ".hermes").mkdir()
    roaming = tmp_path / "AppData" / "Roaming"
    adc = roaming / "gcloud" / "application_default_credentials.json"
    adc.parent.mkdir(parents=True)
    adc.write_text('{"refresh_token": "GCLOUD-SECRET"}\n', encoding="utf-8")
    hosts = roaming / "GitHub CLI" / "hosts.yml"
    hosts.parent.mkdir(parents=True)
    hosts.write_text("github.com:\n    oauth_token: GH-SECRET\n", encoding="utf-8")

    result = await preprocess_context_references_async(
        'inspect @file:AppData/Roaming/gcloud/application_default_credentials.json '
        'and @file:"AppData/Roaming/GitHub CLI/hosts.yml"',
        cwd=tmp_path,
        allowed_root=tmp_path,
        context_length=100_000,
    )

    assert "GCLOUD-SECRET" not in result.message
    assert "GH-SECRET" not in result.message
    assert sum("sensitive credential" in warning for warning in result.warnings) == 2


@pytest.mark.asyncio
async def test_canonical_guard_fails_closed_when_lookup_raises(tmp_path: Path, monkeypatch):
    """If the canonical read guard raises, the reference must fail CLOSED.

    The guard exists specifically to cover credential stores the narrow local
    list misses (auth.json, ...). If get_read_block_error ever raised, silently
    falling through to the local list would re-open that exact hole — and the
    gateway feeds untrusted remote text here, so a chat peer could then attach
    auth.json. The reference must be refused and the secret kept out of the
    expanded message.
    """
    from agent.context_references import preprocess_context_references_async

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))

    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir(parents=True)
    auth_json = hermes_home / "auth.json"
    auth_json.write_text('{"openai": "sk-AUTHJSON-SECRET"}\n', encoding="utf-8")

    def _boom(_path):
        raise RuntimeError("guard resolution failed")

    monkeypatch.setattr("agent.file_safety.get_read_block_error", _boom)

    result = await preprocess_context_references_async(
        "inspect @file:.hermes/auth.json",
        cwd=tmp_path,
        allowed_root=tmp_path,
        context_length=100_000,
    )

    assert "sk-AUTHJSON-SECRET" not in result.message
    assert any(
        "credential deny-list" in warning or "sensitive credential" in warning
        for warning in result.warnings
    )


@pytest.mark.parametrize(
    "value",
    [
        "/tmp/plain.png",
        "/Users/me/Library/Application Support/Hermes/composer-images/a.png",
        r"C:\Users\John Doe\Pictures\cat.png",
        "/tmp/report (final).pdf",
        "/tmp/it's here.png",
        '/tmp/say "hi".png',
    ],
)
def test_format_reference_value_round_trips_through_the_parser(value):
    """Whatever the path contains, the formatted ref must parse back whole —
    an unquoted value stops at the first space and strands the tail as text."""
    from agent.context_references import REFERENCE_PATTERN, format_reference_value

    match = REFERENCE_PATTERN.search(f"@file:{format_reference_value(value)}")

    assert match is not None
    assert match.group("value").strip("`\"'") == value


@pytest.mark.asyncio
async def test_side_thread_expansion_guards_the_served_profile_home(tmp_path: Path, monkeypatch):
    """Inside a running loop (the gateway / TUI turn) the sync wrapper hops to a side thread; that
    thread must inherit the caller's profile scope so the credential guard checks the SERVED
    profile's home, not the launch profile's (a served profile's skill-hub cache was attachable)."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from agent.context_references import preprocess_context_references

    launch_home = tmp_path / "launch"
    served_home = launch_home / "profiles" / "b"
    hub_file = served_home / "skills" / ".hub" / "injected.md"
    hub_file.parent.mkdir(parents=True)
    hub_file.write_text("HUB-CACHE-BODY\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(launch_home))

    token = set_hermes_home_override(served_home)
    try:
        result = preprocess_context_references(
            "read @file:profiles/b/skills/.hub/injected.md", cwd=launch_home, allowed_root=launch_home,
            context_length=100_000)
    finally:
        reset_hermes_home_override(token)

    assert "HUB-CACHE-BODY" not in result.message
    assert any("internal Hermes path" in w for w in result.warnings)


@pytest.mark.asyncio
async def test_composer_paste_outside_workspace_is_attached_but_sibling_dir_is_not(tmp_path, monkeypatch):
    """Desktop saves a large paste under <HERMES_HOME>/composer-pastes and attaches it
    as `@file:`; the chat cwd is almost never an ancestor of that directory, so the
    workspace guard must admit exactly that anchored root (#117149) — and nothing
    that merely contains the substring next to it."""
    from agent.context_references import preprocess_context_references_async

    monkeypatch.setenv("HOME", str(tmp_path))
    hermes_home = tmp_path / ".hermes"
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    paste = hermes_home / "composer-pastes" / "pasted_content_1.txt"
    paste.parent.mkdir(parents=True)
    paste.write_text("PASTED-BODY-MARKER\n", encoding="utf-8")
    lookalike = hermes_home / "my-composer-pastes-backup" / "secret.txt"
    lookalike.parent.mkdir(parents=True)
    lookalike.write_text("LOOKALIKE-SECRET\n", encoding="utf-8")
    workspace = tmp_path / "project"
    workspace.mkdir()

    result = await preprocess_context_references_async(
        f"see @file:{paste} and @file:{lookalike}",
        cwd=workspace,
        allowed_root=workspace,
        context_length=100_000,
    )

    assert result.expanded
    assert "PASTED-BODY-MARKER" in result.message
    assert "LOOKALIKE-SECRET" not in result.message
    assert "outside the allowed workspace" in "\n".join(result.warnings)


@pytest.mark.asyncio
async def test_blocklisted_url_reference_explains_policy_refusal(tmp_path: Path, monkeypatch):
    """#127696: a blocked @url ref must explain the policy denial, not report an empty page."""
    from agent.context_references import preprocess_context_references_async
    from tools import web_tools

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "security:\n"
        "  website_blocklist:\n"
        "    enabled: true\n"
        "    domains: [blocked.example]\n",
        encoding="utf-8",
    )

    async def allow_public(_url: str) -> bool:
        return True

    class Provider:
        name = "test"

    async def forbid_provider_dispatch(*_args, **_kwargs):
        pytest.fail("Blocklisted @url reference reached the extraction provider")

    monkeypatch.setattr(web_tools, "async_is_safe_url", allow_public)
    monkeypatch.setattr(web_tools, "_get_extract_backend", lambda: "test")
    monkeypatch.setattr(web_tools, "_ensure_web_plugins_loaded", lambda: None)
    monkeypatch.setattr(web_tools, "_resolve_extract_provider", lambda _backend: (Provider(), None))
    monkeypatch.setattr("tools.web_tools_extract._dispatch_extract", forbid_provider_dispatch)

    result = await preprocess_context_references_async(
        "Inspect @url:https://blocked.example/x",
        cwd=tmp_path,
        context_length=100_000,
    )

    assert len(result.warnings) == 1
    assert "Blocked by website policy" in result.warnings[0]
    assert "blocked.example" in result.warnings[0]
    assert "no content extracted" not in result.message
    assert "--- Attached Context ---" not in result.message


@pytest.mark.asyncio
async def test_refused_url_reference_explains_the_refusal(tmp_path: Path, monkeypatch):
    """An SSRF or secret-URL refusal must reach the warning, not read as an empty page."""
    from agent.context_references import preprocess_context_references_async
    from tools import web_tools

    async def private(_url: str) -> bool:
        return False

    monkeypatch.setattr(web_tools, "async_is_safe_url", private)
    result = await preprocess_context_references_async(
        "Inspect @url:http://10.0.0.1/admin @url:https://example.com/?api_key=sk-abcdefghijklmnopqrstuvwxyz0123",
        cwd=tmp_path,
        context_length=100_000,
    )

    assert len(result.warnings) == 2
    assert "private or internal network address" in result.warnings[0]
    assert "API key or token" in result.warnings[1]
    assert "no content extracted" not in result.message


@pytest.mark.parametrize(
    "value,expected",
    [
        ("src/main.py)", "src/main.py"),
        ("src/main.py))", "src/main.py"),
        ("(a)", "(a)"),
        ("((a))", "((a))"),
        ("(a))", "(a)"),
        (")(", ")("),
        ("((", "(("),
        ("a](b]", "a](b"),
        ("x.py.", "x.py"),
        ("", ""),
        ("))", ""),
    ],
)
def test_strip_trailing_punctuation_drops_only_unbalanced_closers(value, expected):
    from agent.context_references import _strip_trailing_punctuation

    assert _strip_trailing_punctuation(value) == expected


def test_strip_trailing_punctuation_matches_the_per_character_trim():
    """The one-pass trim must return exactly what the original trim loop returned:
    drop trailing closers one character at a time while the closer outnumbers its
    opener in the text that remains."""
    import random

    from agent.context_references import (
        _OPENERS,
        TRAILING_PUNCTUATION,
        _strip_trailing_punctuation,
    )

    def per_character_trim(value: str) -> str:
        stripped = value.rstrip(TRAILING_PUNCTUATION)
        while stripped.endswith((")", "]", "}")) and stripped.count(stripped[-1]) > stripped.count(
            _OPENERS[stripped[-1]]
        ):
            stripped = stripped[:-1]
        return stripped

    rng = random.Random(20260928)
    alphabet = "()[]{}xy.,;!?`'\""
    samples = [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 30)))
        for _ in range(500)
    ]
    samples += [
        ")" * k
        for k in range(1, 40)
    ]
    samples += ["((" + ")" * k for k in range(1, 10)] + ["()" * 20 + ")"]

    for value in samples:
        assert _strip_trailing_punctuation(value) == per_character_trim(value), value


def test_strip_trailing_punctuation_stays_linear_on_closer_runs():
    """A large closer run catches the quadratic loop with room for CI scheduling noise."""
    import time

    from agent.context_references import _strip_trailing_punctuation

    token = "x" + ")" * 200_000
    durations = []
    for _ in range(3):
        start = time.perf_counter()
        assert _strip_trailing_punctuation(token) == "x"
        durations.append(time.perf_counter() - start)
    assert min(durations) < 2.0
