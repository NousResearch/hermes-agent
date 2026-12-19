import json
import os
from datetime import UTC, datetime
from pathlib import Path
import subprocess
import tempfile

from hypothesis import example, given, settings, strategies as st
import pytest

from hermes_cli import version_info
from hermes_cli.update_channel import STABLE_TAG_RE
from hermes_cli.version_info import (
    VersionInfo,
    _calver_release_version,
    _derived_version,
    _git_version_info,
    _reset_version_info_cache,
    _resolve_stamp_file,
    _stamp_version_info,
    get_version_info,
)


def setup_function():
    _reset_version_info_cache()


def test_derived_version_shows_plus_question_for_dirty_unknown_distance():
    assert _derived_version("0.19.0", None, dirty=True) == "0.19.0+?"
    assert _derived_version("0.19.0", None, dirty=False) == "0.19.0"
    assert _derived_version("0.19.0", 5, dirty=True) == "0.19.0+5"
    assert _derived_version("0.19.0", 0, dirty=True) == "0.19.0"


def test_display_version_names_the_distance_without_the_commit():
    """Labels say how far past the release an install is; the commit is shown
    beside them where there is room (`hermes --version` keeps `.g<sha>`)."""
    ahead = VersionInfo("0.21.5", "0.21.5+1913.gf83a9e9", 1913, "f83a9e9" + "0" * 33, "main", "git")
    assert ahead.display_version == "0.21.5+1913"
    assert VersionInfo("0.21.5", "0.21.5", 0, None, None, "git").display_version == "0.21.5"


def test_display_version_keeps_tagless_stamp_identity(tmp_path, monkeypatch):
    stamp = {
        "commit": "a" * 40,
        "baseVersion": "unknown",
        "displayVersion": "git.aaaaaaa",
        "source": "git",
        "payload": "bootstrap",
        "updateMechanism": "self",
    }
    stamp_file = tmp_path / "install-stamp.json"
    stamp_file.write_text(json.dumps(stamp), encoding="utf-8")
    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: stamp_file)

    info = get_version_info()

    assert info.base_version == "unknown"
    assert info.display_version == stamp["displayVersion"]
    assert info.commit == stamp["commit"]


def test_display_version_keeps_unknown_when_no_identity():
    info = VersionInfo("unknown", "unknown", None, None, None, "unknown")
    assert info.display_version == "unknown"


def test_stamp_version_info_reads_nix_stamp(tmp_path, monkeypatch):
    stamp = {
        "schemaVersion": 2,
        "commit": "a" * 40,
        "branch": "feature/version",
        "baseVersion": "0.19.0",
        "displayVersion": "0.19.0+3",
        "distance": 3,
        "dirty": False,
        "source": "nix",
        "distribution": "nix",
        "updateMechanism": "external",
    }
    stamp_file = tmp_path / "install-stamp.json"
    stamp_file.write_text(json.dumps(stamp))
    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: stamp_file)

    info = get_version_info()

    assert info == VersionInfo("0.19.0", "0.19.0+3", 3, "a" * 40, "feature/version", "nix", distribution="nix")


def test_stamp_version_info_preserves_ci_provenance_and_docker_distribution(tmp_path, monkeypatch):
    stamp = {"commit": "d" * 40, "source": "ci", "distribution": "docker", "updateMechanism": "external"}
    stamp_file = tmp_path / "install-stamp.json"
    stamp_file.write_text(json.dumps(stamp))
    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: stamp_file)

    info = get_version_info()

    assert info.source == "ci"
    assert info.distribution == "docker"


def test_stamp_version_info_preserves_missing_branch(tmp_path, monkeypatch):
    stamp = {
        "schemaVersion": 2,
        "commit": "b" * 40,
        "branch": None,
        "baseVersion": "0.19.0",
        "displayVersion": "0.19.0+?",
        "distance": None,
        "dirty": True,
        "source": "docker",
        "updateMechanism": "external",
    }
    stamp_file = tmp_path / "install-stamp.json"
    stamp_file.write_text(json.dumps(stamp))
    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: stamp_file)

    info = get_version_info()

    assert info == VersionInfo("0.19.0", "0.19.0+?", None, "b" * 40, None, "docker", True)


def test_stamp_version_info_ignores_fallback_commit(tmp_path, monkeypatch):
    """All-zero commit means the stamp has no real SHA — skip it."""
    stamp = {
        "schemaVersion": 2,
        "commit": "0" * 40,
        "branch": "main",
        "source": "fallback",
        "updateMechanism": "self",
    }
    stamp_file = tmp_path / "install-stamp.json"
    stamp_file.write_text(json.dumps(stamp))
    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: stamp_file)
    monkeypatch.setattr("hermes_cli.version_info._resolve_repo_dir", lambda: None)

    info = get_version_info()

    assert info.source == "unknown"
    assert info.commit is None


def test_stamp_version_info_returns_none_when_file_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: None)
    assert _stamp_version_info() is None


def test_get_version_info_unknown_when_no_stamp_and_no_git(monkeypatch):
    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: None)
    monkeypatch.setattr("hermes_cli.version_info._resolve_repo_dir", lambda: None)

    info = get_version_info()

    assert info.base_version == "unknown"
    assert info.derived_version == "unknown"
    assert info.distance is None
    assert info.commit is None
    assert info.source == "unknown"


def test_get_version_info_derives_identity_from_reachable_release_tag(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=repo, text=True, capture_output=True, check=True,
            env={"HOME": str(tmp_path), "PATH": __import__("os").environ["PATH"]},
        )
        return result.stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Hermes Test")
    git("config", "user.email", "hermes@example.invalid")
    (repo / "tracked").write_text("release\n", encoding="utf-8")
    git("add", "tracked")
    git("commit", "-qm", "release")
    git("tag", "v0.21.4")
    git("tag", "v2026.9.21")
    (repo / "tracked").write_text("next\n", encoding="utf-8")
    git("commit", "-qam", "next")

    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: None)
    monkeypatch.setattr("hermes_cli.version_info._resolve_repo_dir", lambda: repo)

    info = get_version_info()

    assert info.base_version == "0.21.4"
    assert info.derived_version == f"0.21.4+1.g{git('rev-parse', '--short=7', 'HEAD')}"
    assert info.distance == 1
    assert info.commit == git("rev-parse", "HEAD")
    assert info.source == "git"


def test_get_version_info_takes_the_version_a_calver_only_release_shipped(tmp_path, monkeypatch):
    """Releases tagged only vYYYY.M.D resolve to their pyproject version, not "unknown"."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=repo, text=True, capture_output=True, check=True,
            env={"HOME": str(tmp_path), "PATH": __import__("os").environ["PATH"]},
        )
        return result.stdout.strip()

    git("init", "-q")
    git("config", "user.name", "Hermes Test")
    git("config", "user.email", "hermes@example.invalid")
    (repo / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "0.21.4"\n', encoding="utf-8")
    git("add", "pyproject.toml")
    git("commit", "-qm", "release")
    git("tag", "v2026.9.21")
    (repo / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "0.0.0"\n', encoding="utf-8")
    git("commit", "-qam", "next")

    monkeypatch.setattr("hermes_cli.version_info._resolve_stamp_file", lambda: None)
    monkeypatch.setattr("hermes_cli.version_info._resolve_repo_dir", lambda: repo)

    info = get_version_info()

    assert info.base_version == "0.21.4"
    assert info.distance == 1
    assert info.derived_version == f"0.21.4+1.g{git('rev-parse', '--short=7', 'HEAD')}"


def test_resolve_stamp_file_honors_install_root(tmp_path, monkeypatch):
    """Sealed installs (the Nix wrapper) point HERMES_INSTALL_ROOT at the stamp dir."""
    stamp = {"commit": "e" * 40, "source": "nix", "distribution": "nix", "updateMechanism": "external"}
    (tmp_path / "install-stamp.json").write_text(json.dumps(stamp))
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(tmp_path))

    assert _resolve_stamp_file() == tmp_path / "install-stamp.json"

    info = get_version_info()
    assert info.commit == "e" * 40
    assert info.source == "nix"
    assert info.distribution == "nix"


def test_resolve_stamp_file_install_root_without_stamp_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_INSTALL_ROOT", str(tmp_path))
    assert _resolve_stamp_file() is None


def test_resolve_stamp_file_falls_back_to_code_root_when_env_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("HERMES_INSTALL_ROOT", raising=False)
    stamp = {"commit": "f" * 40, "source": "docker", "updateMechanism": "external"}
    (tmp_path / "install-stamp.json").write_text(json.dumps(stamp))
    monkeypatch.setattr("pm.paths.repo_root", lambda: tmp_path)

    assert _resolve_stamp_file() == tmp_path / "install-stamp.json"


def test_old_updater_version_stub_reads_the_same_stamp_as_version_info(tmp_path):
    """``hermes_cli.__version__`` exists only for shipped updaters that import it after the
    checkout swap (tests/compat/old_updater_surface.json). It must report the stamp's base
    version exactly as get_version_info() does, and the pre-stamp placeholder without one.
    A fresh interpreter, since the stub is evaluated when the package is imported."""
    import os
    import sys

    repo = Path(__file__).resolve().parents[2]
    probe = (
        f"import sys; sys.path.insert(0, {str(repo)!r}); import hermes_cli; "
        "from hermes_cli.version_info import get_version_info; "
        "print(hermes_cli.__version__, get_version_info().base_version)"
    )

    def read(install_root: Path) -> list[str]:
        env = {**os.environ, "HERMES_INSTALL_ROOT": str(install_root)}
        return subprocess.run(
            [sys.executable, "-c", probe], env=env, capture_output=True, text=True, check=True
        ).stdout.split()

    stamped = tmp_path / "stamped"
    stamped.mkdir()
    stamp = {"commit": "c" * 40, "baseVersion": "9.8.7", "source": "ci", "updateMechanism": "external"}
    (stamped / "install-stamp.json").write_text(json.dumps(stamp))
    compat, identity = read(stamped)
    assert compat == identity == stamp["baseVersion"]

    unstamped = tmp_path / "unstamped"
    unstamped.mkdir()
    assert read(unstamped)[0] == "0.0.0"


def test_release_date_reads_the_stamp_commit_date(tmp_path):
    """``hermes_cli.__release_date__`` dates the running build from the stamp's
    commitDate (the tagged commit for a release) instead of the checked-in literal
    that the tag-based release flow never bumps (#135217). A fresh interpreter,
    since the attribute is resolved when the package is imported."""
    import sys

    repo = Path(__file__).resolve().parents[2]
    probe = (
        f"import sys; sys.path.insert(0, {str(repo)!r}); import hermes_cli; "
        "print(hermes_cli.__release_date__)"
    )

    def read(install_root: Path) -> str:
        env = {**os.environ, "HERMES_INSTALL_ROOT": str(install_root)}
        return subprocess.run(
            [sys.executable, "-c", probe],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    def stamp_dir(name: str, **extra) -> Path:
        root = tmp_path / name
        root.mkdir()
        stamp = {
            "commit": "8" * 40,
            "baseVersion": "0.21.6",
            "source": "ci",
            "updateMechanism": "external",
        }
        stamp.update(extra)
        (root / "install-stamp.json").write_text(json.dumps(stamp))
        return root

    dated = stamp_dir(
        "dated", commitDate=int(datetime(2026, 10, 8, tzinfo=UTC).timestamp())
    )
    assert read(dated) == "2026.10.8"

    # Single-digit month and day must not gain zero padding.
    jan = stamp_dir(
        "jan", commitDate=int(datetime(2026, 1, 5, tzinfo=UTC).timestamp())
    )
    assert read(jan) == "2026.1.5"

    undated = stamp_dir("undated")
    assert read(undated) == "2026.9.24"

    # No stamp: version_info falls through to live git for the executing
    # checkout (the probe imports hermes_cli from it), so the banner dates
    # the running HEAD instead of a literal from another build.
    unstamped = tmp_path / "unstamped"
    unstamped.mkdir()
    head_epoch = subprocess.run(
        ["git", "-C", str(repo), "log", "-1", "--format=%ct", "HEAD"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    moment = datetime.fromtimestamp(int(head_epoch), tz=UTC)
    assert read(unstamped) == f"{moment.year}.{moment.month}.{moment.day}"


def test_release_date_uses_the_git_commit_date_when_no_stamp_has_a_date(monkeypatch):
    """An unstamped source/git install resolves its date from live git through
    version_info (process-cached), formatting like the stamp path does."""
    import hermes_cli

    monkeypatch.setattr(hermes_cli, "_release_date_cached", None)
    monkeypatch.setattr(hermes_cli, "_read_release_stamp", dict)
    monkeypatch.setattr(
        "hermes_cli.version_info.get_version_info",
        lambda: VersionInfo(
            "0.22.1", "0.22.1", 0, "f" * 40, "main", "git",
            False, int(datetime(2026, 10, 14, 21, 56, 35, tzinfo=UTC).timestamp()),
        ),
    )
    assert hermes_cli._release_date() == "2026.10.14"


def test_release_date_keeps_the_placeholder_when_no_source_has_a_date(monkeypatch):
    """A tree with no stamp date and no git provenance reports no date rather
    than a wrong one from another build."""
    import hermes_cli

    monkeypatch.setattr(hermes_cli, "_release_date_cached", None)
    monkeypatch.setattr(hermes_cli, "_read_release_stamp", dict)
    monkeypatch.setattr(
        "hermes_cli.version_info.get_version_info",
        lambda: VersionInfo("unknown", "unknown", None, None, None, "unknown"),
    )
    assert hermes_cli._release_date() == "2026.9.24"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="the blocking untracked scan uses a FIFO")
def test_a_timed_out_status_probe_never_strands_index_lock(tmp_path):
    """The update opens its receipt with this probe; killed by its 3 s timeout while refreshing
    the index, it used to leave .git/index.lock for the same run's merge to die on (#132089)."""
    def git(*args):
        subprocess.run(["git", "-c", "user.email=t@example.invalid", "-c", "user.name=t", *args],
                       cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    git("add", "a.txt")
    git("commit", "-qm", "a")
    (tmp_path / "junk").mkdir()
    os.mkfifo(tmp_path / "junk" / ".gitignore")  # the untracked scan blocks reading it
    (tmp_path / "junk" / "x").touch()
    (tmp_path / "a.txt").touch()  # stat-dirty: a locking status would refresh the index

    _git_version_info(tmp_path, include_untracked=True)

    assert not (tmp_path / ".git" / "index.lock").exists()


_HISTORY_TAGS = ("v0.21.4", "v0.21.5", "v1.0.0", "v1.0.6", "v1.1.0", "v0.21.4+canary.20260925T065930Z", "v2026.9.24")


@st.composite
def _tagged_histories(draw) -> tuple[list[tuple[tuple[int, ...], int]], dict[str, int], int]:
    """(parents, committer date) per commit, tag -> commit, and the HEAD commit. Dates are drawn
    out of order on purpose: describe's walk is date-ordered, the merged-tag walk is not."""
    size = draw(st.integers(1, 8))
    commits = []
    for index in range(size):
        parents = () if index == 0 else tuple(draw(st.sets(st.integers(0, index - 1), min_size=1, max_size=2)))
        commits.append((parents, draw(st.integers(0, 10 * 86400))))
    tags = draw(st.dictionaries(st.sampled_from(_HISTORY_TAGS), st.integers(0, size - 1)))
    return commits, tags, draw(st.integers(0, size - 1))


def test_described_name_can_point_to_an_unmerged_release(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                       cwd=tmp_path, check=True, capture_output=True, stdin=subprocess.DEVNULL,
                       env={**os.environ, "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"})

    git("init", "-q")
    git("commit", "--allow-empty", "-qm", "release")
    git("tag", "-a", "v2.0.0", "-m", "release")
    git("tag", "v1.1.0", "v2.0.0")
    git("commit", "--allow-empty", "-qm", "later")
    git("tag", "-f", "v2.0.0")
    git("checkout", "--detach", "HEAD~1")

    assert _git_version_info(tmp_path).display_version == "1.1.0"


@pytest.mark.parametrize("failed_check", [None, subprocess.CompletedProcess([], 128)])
def test_an_unanswered_ancestry_check_falls_back_to_the_full_walk(tmp_path, monkeypatch, failed_check):
    """A newer release whose check cannot answer must not be read as unmerged: an older reachable
    candidate would then win over it."""
    def git(*args):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                              cwd=tmp_path, check=True, capture_output=True, stdin=subprocess.DEVNULL, text=True,
                              env={**os.environ, "HOME": str(tmp_path), "GIT_CONFIG_NOSYSTEM": "1"}).stdout

    git("init", "-q")
    git("commit", "--allow-empty", "-qm", "older")
    git("tag", "v1.0.0")
    git("commit", "--allow-empty", "-qm", "newer")
    git("tag", "v1.0.1")
    real_git = version_info._git

    def unanswered_for_newer(repo_dir, *args):
        if args[:2] == ("merge-base", "--is-ancestor") and args[2] == "refs/tags/v1.0.1":
            return failed_check
        return real_git(repo_dir, *args)

    monkeypatch.setattr(version_info, "_git", unanswered_for_newer)

    tags = git("tag", "--list", "v[0-9]*")
    assert version_info._merged_release(tmp_path, tags, "v1.0.0-1-gdeadbee") == ("1.0.1", 0)


@given(history=_tagged_histories())
@example(history=([((), 2), ((0,), 1), ((0,), 3), ((1, 2), 4)], {"v1.0.0": 1}, 3))
@settings(max_examples=40)
def test_the_release_lookup_names_the_newest_merged_stable_tag_on_any_history(history):
    """Whatever path answers, the release is the newest stable tag merged into HEAD and the
    distance is the commits since it: the full merged-tag walk is the reference."""
    commits, tags, head = history
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        env = {**os.environ, "HOME": tmp, "GIT_CONFIG_NOSYSTEM": "1", "GIT_AUTHOR_NAME": "t",
               "GIT_AUTHOR_EMAIL": "t@example.invalid", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@example.invalid"}

        def git(*args: str, **extra: str) -> str:
            return subprocess.run(["git", *args], cwd=repo, env={**env, **extra}, text=True,
                                  stdin=subprocess.DEVNULL, capture_output=True, check=True).stdout.strip()

        git("init", "-q")
        tree = git("hash-object", "-t", "tree", "-w", "--stdin")
        shas: list[str] = []
        for index, (parents, date) in enumerate(commits):
            parent_args = [arg for parent in parents for arg in ("-p", shas[parent])]
            stamp = f"@{1_700_000_000 + date} +0000"
            shas.append(git("commit-tree", tree, "-m", f"c{index}", *parent_args,
                            GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp))
        for tag, index in tags.items():
            git("tag", tag, shas[index])
        git("update-ref", "--no-deref", "HEAD", shas[head])

        merged = [tag[1:] for tag in git("tag", "--merged", "HEAD", "--list", "v[0-9]*").splitlines()
                  if STABLE_TAG_RE.fullmatch(tag)]
        if merged:
            newest = max(merged, key=lambda version: tuple(map(int, version.split("."))))
            expected = (newest, int(git("rev-list", "--count", f"v{newest}..HEAD")))
        else:
            expected = _calver_release_version(repo) or ("unknown", None)

        info = _git_version_info(repo)

    assert (info.base_version, info.distance) == expected
