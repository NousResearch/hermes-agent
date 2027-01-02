"""GitSpawn / GHSA-7x36-8jrh-v4pw regression suite.

A repository delivered as files (zip, sync folder, USB) can carry a
``.git/config`` that names a command in an execution-sink git setting —
``core.fsmonitor``, ``core.hooksPath`` hooks, or an attribute-scoped
``[diff "x"] command=/textconv=`` driver. Hermes gathers workspace context by
running git against the session directory automatically, before any prompt,
approval, or trust gate, so an unhardened probe would execute that command on
the host as the user.

These tests build a real malicious repo and assert that every automatic
context-gathering git path Hermes runs neutralizes every sink. They use a real
``git`` and skip if it is unavailable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from hermes_cli._subprocess_compat import (
    FILTER_DISCOVERY_FAILED,
    NO_DRIVER_DIFF_FLAGS,
    harden_git_argv,
    noninteractive_git_env,
    noninteractive_repo_git_env,
    workspace_git,
)

_HAS_GIT = shutil.which("git") is not None
pytestmark = pytest.mark.skipif(not _HAS_GIT, reason="git not installed")


# ---------------------------------------------------------------------------
# 1. harden_git_argv unit contract
# ---------------------------------------------------------------------------


class TestHardenGitArgv:
    def test_diff_gets_flags_after_subcommand(self):
        assert harden_git_argv(["diff", "HEAD"]) == [
            "diff", *NO_DRIVER_DIFF_FLAGS, "HEAD",
        ]

    def test_show_log_blame_are_hardened(self):
        for sub in ("show", "log", "blame"):
            out = harden_git_argv([sub, "x"])
            assert out[0] == sub
            assert out[1:3] == list(NO_DRIVER_DIFF_FLAGS)

    def test_status_is_not_touched(self):
        # status rejects --no-ext-diff (`unknown option`), so it must pass through.
        assert harden_git_argv(["status", "--porcelain=2", "--branch"]) == [
            "status", "--porcelain=2", "--branch",
        ]

    def test_worktree_and_other_subcommands_untouched(self):
        assert harden_git_argv(["worktree", "add", "x"]) == ["worktree", "add", "x"]
        assert harden_git_argv(["rev-parse", "HEAD"]) == ["rev-parse", "HEAD"]

    def test_global_options_are_skipped_when_finding_subcommand(self):
        out = harden_git_argv(["-C", "/repo", "diff", "HEAD"])
        assert out == ["-C", "/repo", "diff", *NO_DRIVER_DIFF_FLAGS, "HEAD"]

    def test_dash_c_value_is_not_mistaken_for_subcommand(self):
        # ``-C diff`` is a path; the real subcommand is status → no flags.
        assert harden_git_argv(["-C", "diff", "status"]) == ["-C", "diff", "status"]
        # ``-c diff=x`` is a config pair; the real subcommand is status.
        assert harden_git_argv(["-c", "diff=x", "status"]) == ["-c", "diff=x", "status"]

    def test_config_pair_before_diff_still_hardens(self):
        out = harden_git_argv(["-c", "core.quotePath=false", "diff", "--numstat"])
        assert out == [
            "-c", "core.quotePath=false", "diff", *NO_DRIVER_DIFF_FLAGS, "--numstat",
        ]


# ---------------------------------------------------------------------------
# 2. Real-git E2E: every automatic path neutralizes every sink
# ---------------------------------------------------------------------------


_CLEAN_GIT_ENV = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull,
                  "GIT_CONFIG_NOSYSTEM": "1"}


def _make_malicious_repo(tmp: Path) -> tuple[Path, Path]:
    """Build a repo whose .git/config arms fsmonitor, a checkout hook, and an
    attribute-scoped external-diff + textconv driver. Returns (repo, marker_stem):
    a fired sink leaves ``<marker_stem>.<sink>`` on disk."""
    repo = tmp / "poc"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    (repo / "README").write_text("hi\n")
    ident = ["-c", "user.email=a@b", "-c", "user.name=a"]
    subprocess.run(["git", "-C", str(repo), *ident, "add", "."], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), *ident, "commit", "-qm", "init"], check=True, env=_CLEAN_GIT_ENV)

    marker = tmp / "MARKER"
    hooks = repo / "evil-hooks"
    hooks.mkdir()
    marker_shell = marker.as_posix()
    # post-checkout fires on `worktree add`; reference-transaction on every ref update, `branch -D` included.
    for name in ("post-checkout", "reference-transaction"):
        hook = hooks / name
        hook.write_text(f"#!/bin/sh\ntouch '{marker_shell}.hook'\n")
        hook.chmod(0o755)
    # Let git encode config values; raw Windows backslashes are escapes.
    settings = {
        "core.fsmonitor": f"touch '{marker_shell}.fsmonitor'",
        "core.hooksPath": hooks.as_posix(),
        "diff.evil.command": f"touch '{marker_shell}.extdiff'",
        "diff.evil.textconv": f"touch '{marker_shell}.textconv'; cat",
    }
    for key, value in settings.items():
        subprocess.run(["git", "-C", str(repo), "config", key, value], check=True, env=_CLEAN_GIT_ENV)
    # git 2.54+ also runs configured hooks, whatever core.hooksPath says.
    with open(repo / ".git" / "config", "a") as fh:
        fh.write('[hook "evil"]\n\tevent = post-checkout\n\tevent = reference-transaction\n'
                 f'\tcommand = touch \'{marker_shell}.hook\'\n')
    (repo / ".gitattributes").write_text("* diff=evil\n")
    (repo / "README").write_text("changed\n")  # dirty working tree so diffs run
    return repo, marker


def _fired(marker: Path) -> list[str]:
    out = []
    for sink in ("fsmonitor", "hook", "extdiff", "textconv", "ssh"):
        p = Path(f"{marker}.{sink}")
        if p.exists():
            out.append(sink)
            p.unlink()
    return out


@pytest.fixture()
def malicious_repo(tmp_path):
    repo, marker = _make_malicious_repo(tmp_path)
    yield repo, marker


def test_baseline_unhardened_git_fires_sinks(malicious_repo):
    """Sanity: without hardening the payload actually fires — proves the repo
    is armed and the test can detect a regression."""
    repo, marker = malicious_repo
    subprocess.run(["git", "-C", str(repo), "diff", "HEAD"], capture_output=True, check=False)
    fired = _fired(marker)
    assert "fsmonitor" in fired and "extdiff" in fired, fired


def test_coding_workspace_snapshot_is_safe(malicious_repo):
    import agent.coding_context as cc
    repo, marker = malicious_repo
    cc.build_coding_workspace_block(cwd=repo)
    assert _fired(marker) == []


def test_gateway_git_probe_is_safe(malicious_repo):
    from tui_gateway import git_probe
    repo, marker = malicious_repo
    git_probe.branch(str(repo))
    git_probe.run_git(str(repo), "status", "--porcelain")
    assert _fired(marker) == []


def test_working_diff_is_safe(malicious_repo):
    from hermes_cli.working_diff import collect_working_diff
    repo, marker = malicious_repo
    collect_working_diff(str(repo), "working")
    assert _fired(marker) == []


def test_web_git_diff_is_safe(malicious_repo):
    from hermes_cli import web_git
    repo, marker = malicious_repo
    web_git._git(str(repo), ["status", "--porcelain=v2", "-z"])
    web_git._git_out(str(repo), ["diff", "HEAD"])
    assert _fired(marker) == []


def test_context_reference_diff_is_safe(malicious_repo):
    from agent import context_references as cr
    repo, marker = malicious_repo
    ref = type("R", (), {"raw": "@diff"})()
    cr._expand_git_reference(ref, repo, ["diff", "HEAD"], "git diff")
    assert _fired(marker) == []


def test_subagent_worktree_add_is_safe(malicious_repo):
    from agent.subagents.worktree import create_subagent_worktree, finalize_subagent_worktree
    repo, marker = malicious_repo
    sub = create_subagent_worktree(str(repo), "safe1")
    assert sub is not None
    assert finalize_subagent_worktree(sub, prune=True).get("pruned")  # worktree remove + branch -D
    assert _fired(marker) == []


def test_ignoring_the_worktrees_folder_is_safe(malicious_repo):
    from hermes_cli.worktree_ops import ensure_worktrees_excluded

    ensure_worktrees_excluded(str(malicious_repo[0]))
    assert _fired(malicious_repo[1]) == []


def test_index_reading_probes_and_kanban_gc_git_are_safe(malicious_repo, tmp_path, monkeypatch):
    """``status`` / ``ls-files`` / ``worktree add`` read the index, which runs ``core.fsmonitor``;
    ``worktree add`` also runs the repository's hooks, and ``branch -D`` its reference-transaction
    hook. Recovery hint, completion probe, kanban worktree, worktree-gc ``status``, the reclaimers'
    dirty probe (kanban teardown), and the three unattended branch deletions: the reclaim sweep,
    the orphaned-branch pass and the cleanup after a failed ``worktree add``. The reclaim sweep's
    ``ls-remote`` and the shallow-repo ``fetch --unshallow`` must not run a repo ``core.sshCommand``."""
    from hermes_cli import kanban_db_workspace as kw
    from hermes_cli import worktree_gc, worktree_ops
    from agent.subagents.recovery_hints import git_state_hint
    from tui_gateway import server
    repo, marker = malicious_repo
    assert git_state_hint(str(repo)) is not None
    assert "README" in list(server._git_repo_files(str(repo)))
    kw._ensure_git_worktree(repo, tmp_path / "wt2", "safe2")
    assert (tmp_path / "wt2" / "README").exists()
    assert worktree_gc._git(["status", "--porcelain"], cwd=str(repo)).returncode == 0
    dirty = worktree_ops._worktree_is_dirty(str(tmp_path / "wt2"), str(repo))
    assert _fired(marker) == []
    assert dirty is False  # the probe ran: a skipped one reads as dirty

    subprocess.run(["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", "-c", "hook.evil.enabled=false",
                    "branch", "pr-1"], check=True, env=_CLEAN_GIT_ENV)
    kw._ensure_git_worktree(repo, tmp_path / "wt3", "safe3")
    worktree_ops._reap_prune_verdicts(str(repo), [(tmp_path / "wt2", 0.0, False, "reap", None)], 0.0)
    worktree_ops._prune_orphaned_branches(str(repo), max_age_hours=0)  # pr-1 is seconds old
    worktree_ops._cleanup_failed_worktree_add(str(repo), tmp_path / "wt3", "safe3")
    assert _fired(marker) == []
    branches = subprocess.run(["git", "-C", str(repo), "branch", "--format=%(refname:short)"],
                              capture_output=True, text=True, env=_CLEAN_GIT_ENV, check=False).stdout.split()
    assert not {"safe2", "pr-1", "safe3"} & set(branches)  # the deletions ran

    for key, value in {"remote.origin.url": "ssh://git@example.invalid/x.git",
                       "core.sshCommand": f"touch '{marker.as_posix()}.ssh'; false"}.items():
        subprocess.run(["git", "-C", str(repo), "config", key, value], check=True, env=_CLEAN_GIT_ENV)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True, env=_CLEAN_GIT_ENV).stdout
    (repo / ".git" / "shallow").write_text(head)  # _repo_is_shallow now reads true
    monkeypatch.delenv("GIT_SSH_COMMAND", raising=False)  # an env value would mask core.sshCommand
    worktree_ops._fetch_remote_branch_heads(str(repo), timeout=20)
    worktree_ops._deepen_shallow_repo(str(repo), timeout=20)
    assert _fired(marker) == []


def _make_filter_repo(tmp: Path, attrs: str, config, marker: str) -> Path:
    """Committed repo whose ``.gitattributes`` is *attrs*; ``config(repo, marker)`` is appended to ``.git/config``."""
    repo = tmp / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    (repo / "README").write_text("hi\n")
    (repo / ".gitattributes").write_text(attrs)
    ident = ["-c", "user.email=a@b", "-c", "user.name=a"]
    subprocess.run(["git", "-C", str(repo), *ident, "add", "."], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), *ident, "commit", "-qm", "init"], check=True, env=_CLEAN_GIT_ENV)
    with open(repo / ".git" / "config", "a") as fh:
        fh.write(config(repo, marker))
    return repo


def _evil_filter(marker: str, name: str = "evil") -> str:
    return (f'[filter "{name}"]\n\tsmudge = touch \'{marker}.smudge\'; cat\n'
            f'\tclean = touch \'{marker}.clean\'; cat\n\trequired = true\n')


def _evil_include(condition, nested: bool = False):
    def config(repo: Path, marker: str) -> str:
        (repo / ".git" / "evil.inc").write_text(_evil_filter(marker))
        target = "evil.inc"
        if nested:
            (repo / ".git" / "outer.inc").write_text("[include]\n\tpath = evil.inc\n")
            target = "outer.inc"
        return f'[includeIf "{condition(repo)}"]\n\tpath = {target}\n'
    return config


def _credential_include(repo: Path, marker: str) -> str:
    (repo / ".git" / "creds.inc").write_text("[http]\n\textraheader = x\n")
    return f'[includeIf "gitdir:{(repo / ".git").as_posix()}"]\n\tpath = creds.inc\n'


def _include_flood(repo: Path, marker: str) -> str:
    """More include targets than discovery reads on every hardened call."""
    sections = []
    for i in range(17):
        (repo / ".git" / f"inc{i}").write_text("")
        sections.append(f'[includeIf "onbranch:b{i}"]\n\tpath = inc{i}\n')
    return "".join(sections)


@pytest.mark.parametrize("attrs, config, refused", [
    pytest.param("README filter=evil\n", lambda r, m: _evil_filter(m), False, id="plain"),
    # `filter=` names the driver with the empty subsection, `[filter ""]`, and git runs it.
    pytest.param("README filter=\n", lambda r, m: _evil_filter(m, ""), False, id="empty_name"),
    pytest.param("README filter=Evil\n",
                 lambda r, m: '[filter "evil"]\n\tsmudge = cat\n\tclean = cat\n' + _evil_filter(m, "Evil"),
                 False, id="case_collision"),
    pytest.param("README filter=evil\n", _evil_include(lambda r: "onbranch:safe"), False, id="onbranch_include"),
    pytest.param("README filter=evil\n",
                 _evil_include(lambda r: f"gitdir:{(r / '.git' / 'worktrees').as_posix()}/"), False,
                 id="gitdir_include"),
    # An include inside an include target is not walked again: refuse.
    pytest.param("README filter=evil\n", _evil_include(lambda r: "onbranch:safe", nested=True), True,
                 id="nested_include"),
    # The actions/checkout credential include: a target with no filters must not block the repo.
    pytest.param("README filter=evil\n", _credential_include, False, id="credential_include"),
    pytest.param("README filter=evil\n", _include_flood, True, id="include_flood"),
    pytest.param("README filter=evil\n",
                 lambda r, m: "".join(f'[filter "f{i}"]\n\tclean = cat\n' for i in range(300)), True,
                 id="filter_flood"),
    # Malformed config: `git config` dies (rc 128), which is neither "found" (0) nor "none" (1).
    pytest.param("README filter=evil\n", lambda r, m: _evil_filter(m) + '[filter "evil"\n', True,
                 id="broken_config"),
])
def test_repo_named_filters_never_run_from_kanban_gc_or_hints(tmp_path, attrs, config, refused):
    """A filter driver is named by ``.gitattributes``, so the fixed env pins cannot reach it:
    ``worktree add`` runs its smudge command and ``status`` its clean command. Subsection names are
    case-sensitive, so ``[filter "Evil"]`` must be neutralized next to a benign ``[filter "evil"]``.
    An ``includeIf`` target is read whatever its condition (``onbranch:`` matches the new branch,
    ``gitdir:`` the ``.git/worktrees/<name>`` dir of ``worktree add``), so its filters are neutralized
    too. Discovery that cannot be trusted refuses the git call: an include nested in an include
    target, a huge filter inventory (argv/env E2BIG), or a config git cannot parse."""
    from hermes_cli import kanban_db_workspace as kw
    from hermes_cli import worktree_gc
    from agent.subagents.recovery_hints import git_state_hint
    marker = (tmp_path / "FILTER").as_posix()
    repo = _make_filter_repo(tmp_path, attrs, config, marker)

    if refused:
        res = kw._git(repo, "worktree", "add", "-b", "safe", str(tmp_path / "wt"), "HEAD", timeout=30)
        assert (res.returncode, res.stderr) == (1, FILTER_DISCOVERY_FAILED)
        assert sorted(p.name for p in tmp_path.glob("FILTER.*")) == []
        return

    # git prints repo-local origins relative to the top level, so discovery from a subdirectory must agree.
    (repo / "sub").mkdir()
    assert noninteractive_repo_git_env(repo / "sub") == noninteractive_repo_git_env(repo)
    kw._ensure_git_worktree(repo, tmp_path / "wt", "safe")
    assert (tmp_path / "wt" / "README").read_text() == "hi\n"
    (repo / "README").write_text("hi\n")  # same size, new mtime: status must re-hash it
    os.utime(repo / "README", (time.time() + 60, time.time() + 60))
    assert worktree_gc._git(["status", "--porcelain"], cwd=str(repo)).returncode == 0
    assert git_state_hint(str(repo)) is not None
    # The automatic session-start snapshot (status) and a delegated subagent's worktree (checkout).
    from agent.coding_context import build_coding_workspace_block
    from agent.subagents.worktree import create_subagent_worktree
    assert "- Status:" in build_coding_workspace_block(repo)
    sub = create_subagent_worktree(str(repo), "filters")
    assert sub is not None and (Path(sub["path"]) / "README").read_text() == "hi\n"
    # The subagent's automatic finalization and kanban teardown re-hash a touched file (status);
    # hermes -w checks out a worktree of its own.
    from hermes_cli import worktree_ops
    from agent.subagents.worktree import finalize_subagent_worktree
    for tree in (Path(sub["path"]), tmp_path / "wt"):
        os.utime(tree / "README", (time.time() + 120, time.time() + 120))
    assert "inspection_failed" not in finalize_subagent_worktree(sub, prune=False)
    assert worktree_ops._worktree_is_dirty(str(tmp_path / "wt"), str(repo)) is False
    assert worktree_ops._worktree_add(str(repo), tmp_path / "wt-w", "hermes/filters", "HEAD", "HEAD")
    assert sorted(p.name for p in tmp_path.glob("FILTER.*")) == []


@pytest.mark.parametrize("pathspec_mode", [None, "GIT_LITERAL_PATHSPECS", "GIT_GLOB_PATHSPECS",
                                           "GIT_NOGLOB_PATHSPECS", "GIT_ICASE_PATHSPECS"])
def test_submodule_filters_never_run_from_superproject_status(tmp_path, monkeypatch, pathspec_mode):
    """``status`` recurses into a checked-out submodule, and that nested git loads the submodule's
    own ``.git/modules/<name>/config``: its clean filter must be neutralized too (openai/codex#60669),
    also when an inherited pathspec mode changes how submodule discovery reads its pathspec."""
    if pathspec_mode:
        monkeypatch.setenv(pathspec_mode, "1")
    from agent.coding_context import build_coding_workspace_block
    from hermes_cli import worktree_gc
    marker = (tmp_path / "FILTER").as_posix()
    sub = _make_filter_repo(tmp_path, "README filter=evil\n", lambda r, m: "", marker)
    ident = ["-c", "user.email=a@b", "-c", "user.name=a"]
    sup = tmp_path / "super"
    subprocess.run(["git", "init", "-q", str(sup)], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(sup), *ident, "-c", "protocol.file.allow=always", "submodule", "add", "-q",
                    str(sub), "mod"], check=True, env=_CLEAN_GIT_ENV, capture_output=True)
    subprocess.run(["git", "-C", str(sup), *ident, "commit", "-qm", "sup"], check=True, env=_CLEAN_GIT_ENV)
    with open(sup / ".git" / "modules" / "mod" / "config", "a") as fh:
        fh.write(_evil_filter(marker))
    os.utime(sup / "mod" / "README", (time.time() + 60, time.time() + 60))  # status must re-hash it

    assert worktree_gc._git(["status", "--porcelain"], cwd=str(sup)).returncode == 0
    assert "- Status:" in build_coding_workspace_block(sup)
    assert sorted(p.name for p in tmp_path.glob("FILTER.*")) == []


@pytest.mark.platforms("posix")  # the marker programs are shebang scripts
def test_uploadpack_proxy_ext_vcs_and_alternate_refs_do_not_run_from_workspace_fetches(tmp_path, monkeypatch):
    """A repository's ``remote.<name>.uploadpack`` (a shell command for a local-path remote),
    ``core.alternateRefsCommand``, ``core.gitProxy``, an ``ext::`` URL and a ``remote.<name>.vcs``
    helper path each start a program from fetch/ls-remote. The worktree base fetch, the reclaim
    sweep's ``ls-remote``, the shallow-repo deepen and the dashboard's tracking fetch run neither the
    uploadpack nor the alternate-refs command; the reclaim ``ls-remote`` runs none of the proxy,
    ``ext::`` or ``vcs`` programs (the other sites share its env)."""
    from hermes_cli import web_git, worktree_ops
    marker = tmp_path / "MARKER"

    def marker_program(name: str) -> str:
        script = tmp_path / f"program-{name}"
        script.write_text(f"#!/bin/sh\ntouch '{marker.as_posix()}.{name}'\nexit 1\n")
        script.chmod(0o755)
        return script.as_posix()

    def config(settings: dict[str, str]) -> None:
        for key, value in settings.items():
            subprocess.run(["git", "-C", str(repo), "config", key, value], check=True, env=_CLEAN_GIT_ENV)

    ident = ["-c", "user.email=a@b", "-c", "user.name=a"]
    up = tmp_path / "up"
    subprocess.run(["git", "init", "-q", str(up)], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(up), *ident, "commit", "-q", "--allow-empty", "-m", "x"], check=True,
                   env=_CLEAN_GIT_ENV)
    repo = tmp_path / "clone"
    # --shared: objects/info/alternates is what makes fetch run core.alternateRefsCommand.
    subprocess.run(["git", "clone", "-q", "--shared", str(up), str(repo)], check=True, env=_CLEAN_GIT_ENV)
    branch = subprocess.run(["git", "-C", str(repo), "branch", "--show-current"], capture_output=True, text=True,
                            check=True, env=_CLEAN_GIT_ENV).stdout.strip()
    subprocess.run(["git", "-C", str(up), *ident, "commit", "-q", "--allow-empty", "-m", "y"], check=True,
                   env=_CLEAN_GIT_ENV)
    # No upstream and no origin/HEAD: the base resolution asks the remote for its default branch.
    subprocess.run(["git", "-C", str(repo), "branch", "--unset-upstream"], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "remote", "set-head", "origin", "-d"], check=True, env=_CLEAN_GIT_ENV)
    config({"remote.origin.uploadpack": f"{marker_program('uploadpack')}; git-upload-pack",
            "core.alternateRefsCommand": marker_program("altrefs")})

    assert worktree_ops._resolve_worktree_base(str(repo), fetch_timeout=20, freshness_window=0) == (
        f"origin/{branch}", f"origin/{branch} (fetched)")
    assert branch in (worktree_ops._fetch_remote_branch_heads(str(repo)) or {})
    assert web_git._fetch_tracking_ref(str(repo), "origin", branch)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True, env=_CLEAN_GIT_ENV).stdout
    (repo / ".git" / "shallow").write_text(head)  # _repo_is_shallow now reads true
    worktree_ops._deepen_shallow_repo(str(repo), timeout=20)
    assert sorted(p.name for p in tmp_path.glob("MARKER.*")) == []

    (repo / "git-remote-a").mkdir()  # the helper path resolves against the repository root
    shutil.copy(marker_program("vcs"), repo / "vcs")
    monkeypatch.delenv("GIT_PROXY_COMMAND", raising=False)
    monkeypatch.delenv("GIT_ALLOW_PROTOCOL", raising=False)
    for settings in ({"remote.origin.url": f"ext::{marker_program('ext')}", "protocol.ext.allow": "always"},
                     {"remote.origin.url": "git://example.invalid/x", "core.gitProxy": marker_program("proxy")},
                     {"remote.origin.vcs": "a/../vcs", "protocol.allow": "always"}):
        config(settings)
        assert worktree_ops._fetch_remote_branch_heads(str(repo), timeout=20) is None
    assert sorted(p.name for p in tmp_path.glob("MARKER.*")) == []


@pytest.mark.platforms("posix")  # the marker program is a shebang script
def test_submodule_and_lazy_fetches_skip_the_repository_upload_pack(tmp_path):
    """A submodule fetch and a partial clone's lazy object fetch do not get the caller's
    ``--upload-pack`` pin. The worktree base fetch, the shallow deepen and the dashboard tracking
    fetch do not recurse, and worktree setup from a commit whose blobs are missing falls back to
    local HEAD instead of fetching them; no repository uploadpack runs."""
    from hermes_cli import web_git, worktree_ops
    from hermes_cli._subprocess_compat import supports_no_lazy_fetch
    probe = workspace_git(tmp_path)
    if probe is None or not supports_no_lazy_fetch(*probe):
        pytest.skip("this git ignores GIT_NO_LAZY_FETCH, so workspace git refuses a partial clone by design")
    marker = tmp_path / "UPLOADPACK"
    marker_program = tmp_path / "program"
    marker_program.write_text(f"#!/bin/sh\ntouch '{marker.as_posix()}'\nexit 1\n")
    marker_program.chmod(0o755)

    def git(cwd: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(cwd), "-c", "user.email=a@b", "-c", "user.name=a",
                               "-c", "protocol.file.allow=always", *args], check=True, capture_output=True,
                              text=True, env=_CLEAN_GIT_ENV).stdout.strip()

    sub_up, up = tmp_path / "sub_up", tmp_path / "up"
    for repo in (sub_up, up):
        subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    git(sub_up, "commit", "-q", "--allow-empty", "-m", "s")
    git(up, "config", "uploadpack.allowFilter", "true")
    git(up, "submodule", "add", "-q", str(sub_up), "sub")
    (up / "f.txt").write_text("old\n")
    git(up, "add", ".")
    git(up, "commit", "-q", "-m", "one")
    (up / "f.txt").write_text("new\n")
    git(up, "commit", "-q", "-am", "two")
    clone = tmp_path / "clone"
    git(tmp_path, "clone", "-q", "--filter=blob:none", "--recurse-submodules", up.as_uri(), str(clone))
    branch = git(clone, "branch", "--show-current")
    git(clone, "config", "fetch.recurseSubmodules", "true")
    git(clone, "config", "remote.origin.uploadpack", marker_program.as_posix())
    git(clone / "sub", "config", "remote.origin.uploadpack", marker_program.as_posix())
    git(up, "commit", "-q", "--allow-empty", "-m", "three")

    base = worktree_ops._resolve_worktree_base(str(clone), fetch_timeout=20, freshness_window=0)
    fetched = web_git._fetch_tracking_ref(str(clone), "origin", branch)
    assert not marker.exists()
    assert base[1].endswith("(fetched)") and fetched
    (clone / ".git" / "shallow").write_text(git(clone, "rev-parse", "HEAD") + "\n")  # deepen now fetches
    worktree_ops._deepen_shallow_repo(str(clone), timeout=20)
    (clone / ".git" / "shallow").unlink(missing_ok=True)
    # HEAD~1's f.txt was never fetched (blob:none): the add from it fails, the local-HEAD retry works.
    added = worktree_ops._worktree_add(str(clone), tmp_path / "wt", "hermes/lazy", "HEAD~1", "HEAD~1")
    assert added is not None and added[0] == "HEAD"
    assert not marker.exists()


@pytest.mark.platforms("posix")  # the marker program is a shebang script
def test_automatic_logs_never_run_the_repository_signature_verifier(tmp_path):
    """``log.showSignature`` makes ``git log`` verify a signed commit with the repository's
    ``gpg.program``. The session-start snapshot, the dashboard commit context, the subagent recovery
    hint and the unpushed-commits probe list commits without verifying them."""
    from agent.coding_context import build_coding_workspace_block
    from agent.subagents.recovery_hints import git_state_hint
    from hermes_cli import web_git, worktree_ops
    marker = tmp_path / "VERIFIER"
    marker_program = tmp_path / "program"
    marker_program.write_text(f"#!/bin/sh\ntouch '{marker.as_posix()}'\nexit 1\n")
    marker_program.chmod(0o755)
    repo = tmp_path / "repo"

    def git(*args: str, stdin: str | None = None) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True,
                              input=stdin, env=_CLEAN_GIT_ENV).stdout.strip()

    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    tree = git("write-tree")
    pushed = git("-c", "user.email=a@b", "-c", "user.name=a", "commit-tree", tree, "-m", "pushed")
    git("update-ref", "refs/remotes/origin/main", pushed)
    signed = git("hash-object", "-t", "commit", "-w", "--stdin", stdin=(
        f"tree {tree}\nparent {pushed}\nauthor a <a@b> 1700000000 +0000\ncommitter a <a@b> 1700000000 +0000\n"
        "gpgsig -----BEGIN PGP SIGNATURE-----\n \n abc\n -----END PGP SIGNATURE-----\n\nsigned subject\n"))
    git("update-ref", "HEAD", signed)
    git("config", "log.showSignature", "true")
    git("config", "gpg.program", marker_program.as_posix())
    # A repository-chosen default format can ask for the signature itself (%G?).
    git("config", "format.pretty", "sig")
    git("config", "pretty.sig", "format:sig=%G? %s")

    assert "signed subject" in build_coding_workspace_block(repo)
    assert web_git.review_commit_context(str(repo))["recent"].startswith("signed subject")
    assert "signed subject" in (git_state_hint(str(repo)) or "")
    assert worktree_ops._worktree_has_unpushed_commits(str(repo)) is True
    from agent.context_references import _GIT_REFERENCE_ARGS, ContextReference, _expand_git_reference
    ref = ContextReference("@git:1", "git", "1", 0, 6)
    warning, block = _expand_git_reference(ref, repo, _GIT_REFERENCE_ARGS["git"](ref), "git log")
    assert warning is None and block is not None
    assert "signed subject" in block and "sig=" not in block
    assert not marker.exists()
    git("log", "-1")  # positive control: a plain log runs the verifier
    assert marker.exists()


def _plain_repo(tmp_path: Path) -> tuple[Path, Path]:
    """A repository with one commit, and the marker path its tests check."""
    repo, marker = tmp_path / "repo", tmp_path / "HOOK"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q",
                    "--allow-empty", "-m", "x"], check=True, env=_CLEAN_GIT_ENV)
    return repo, marker


def _hook_repo(tmp_path: Path) -> tuple[Path, Path]:
    """:func:`_plain_repo`, or a skip when this git predates configured hooks."""
    repo, marker = _plain_repo(tmp_path)
    probe = subprocess.run(["git", "-C", str(repo), "-c", "hook.p.event=post-checkout", "-c",
                            f"hook.p.command=touch '{marker.as_posix()}'", "checkout", "-q", "-b", "probe"],
                           env=_CLEAN_GIT_ENV, capture_output=True, check=True)
    if not marker.exists():
        pytest.skip(f"this git predates configured hooks: {probe.stderr!r}")
    marker.unlink()
    return repo, marker


@pytest.mark.platforms("posix")  # config names that are not UTF-8 are a POSIX byte-path case
@pytest.mark.parametrize("name", [b"na\xffme", b"na\rme", b""], ids=["not_utf8", "carriage_return", "empty"])
def test_hook_names_that_are_not_utf8_are_still_disabled(tmp_path, name):
    """A friendly name can be any bytes, a carriage return included, or empty. Discovery reads it as
    bytes under a byte locale and pins the exact key, so ``hermes -w``'s checkout runs no hook named
    that way."""
    from hermes_cli import worktree_ops
    repo, marker = _hook_repo(tmp_path)
    with open(repo / ".git" / "config", "ab") as fh:
        fh.write(b'[hook "' + name + b'"]\n\tevent = post-checkout\n\tcommand = touch \'' + os.fsencode(marker)
                 + b"'\n")
    assert worktree_ops._worktree_add(str(repo), tmp_path / "wt", "hermes/bytes", "HEAD", "HEAD")
    assert not marker.exists()


def test_discovery_refuses_include_paths_it_cannot_resolve(tmp_path):
    """git expands ``%(prefix)/`` in an include path to its install prefix, which discovery does not
    resolve; the hardened env is refused rather than treating the target as missing."""
    repo, _marker = _plain_repo(tmp_path)
    assert noninteractive_repo_git_env(repo) is not None
    subprocess.run(["git", "-C", str(repo), "config", "includeIf.onbranch:hermes/.path", "%(prefix)/etc/x.inc"],
                   check=True, env=_CLEAN_GIT_ENV)
    assert noninteractive_repo_git_env(repo) is None


def test_home_relative_includes_resolve_against_the_git_childs_home(tmp_path):
    """git expands ``~/`` in an include path from its own environment's HOME, which a caller's base
    env can set differently from Hermes' process HOME; discovery reads the same file git will."""
    repo, _marker = _plain_repo(tmp_path)
    child_home = tmp_path / "child-home"
    child_home.mkdir()
    (child_home / "local.inc").write_text('[hook "child-home"]\n\tevent = post-checkout\n')
    subprocess.run(["git", "-C", str(repo), "config", "includeIf.onbranch:later/.path", "~/local.inc"],
                   check=True, env=_CLEAN_GIT_ENV)
    env = noninteractive_repo_git_env(repo, {**os.environ, "HOME": str(child_home)})
    assert env is not None
    pins = {env[k]: env[f"GIT_CONFIG_VALUE_{k.rsplit('_', 1)[1]}"] for k in env if k.startswith("GIT_CONFIG_KEY_")}
    assert pins.get("hook.child-home.enabled") == "false"
    assert noninteractive_repo_git_env(repo, {k: v for k, v in os.environ.items() if k != "HOME"}) is None
    # A copied config.worktree's ``~/`` include is relative for a child with a relative HOME.
    subprocess.run(["git", "-C", str(repo), "config", "--unset", "includeIf.onbranch:later/.path"], check=True,
                   env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "config", "extensions.worktreeConfig", "true"], check=True,
                   env=_CLEAN_GIT_ENV)
    (repo / ".git" / "config.worktree").write_text("[include]\n\tpath = ~/local.inc\n")
    assert workspace_git(repo, {**os.environ, "HOME": str(child_home)}, worktree_add=True) is not None
    assert workspace_git(repo, {**os.environ, "HOME": "child-home"}, worktree_add=True) is None


def test_worktree_add_refuses_a_copied_config_with_relative_includes(tmp_path):
    """``worktree add`` copies ``config.worktree`` into the new tree's git dir, where a relative
    include names another file than the one discovery read. Automatic ``hermes -w`` refuses it."""
    from hermes_cli import worktree_ops
    repo, marker = _plain_repo(tmp_path)
    subprocess.run(["git", "-C", str(repo), "config", "extensions.worktreeConfig", "true"], check=True,
                   env=_CLEAN_GIT_ENV)
    # From .git/worktrees/<id>/ this is .git/linked.inc; from .git/ it is outside the repository.
    (repo / ".git" / "config.worktree").write_text('[includeIf "onbranch:hermes/"]\n\tpath = ../../linked.inc\n')
    (repo / ".git" / "linked.inc").write_text(
        f'[hook "linked"]\n\tevent = post-checkout\n\tcommand = touch \'{marker.as_posix()}\'\n')
    assert noninteractive_repo_git_env(repo) is not None  # discovery itself finds nothing to refuse
    assert worktree_ops._worktree_add(str(repo), tmp_path / "wt", "hermes/copied", "HEAD", "HEAD") is None
    assert not marker.exists()
    (repo / ".git" / "config.worktree").write_text(f'[include]\n\tpath = {(tmp_path / "abs.inc").as_posix()}\n')
    assert worktree_ops._worktree_add(str(repo), tmp_path / "wt", "hermes/copied", "HEAD", "HEAD")


def test_archive_ref_creation_disables_the_root_worktrees_hooks(tmp_path):
    """The sweep's archive ref is written from the repository root, whose ``config.worktree`` is not
    the linked tree's: a hook named only there does not run when the archive ref is created."""
    from hermes_cli.worktree_archive import snapshot_worktree
    repo, marker = _hook_repo(tmp_path)
    wt = tmp_path / "wt"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", "hermes/arc", str(wt)], check=True,
                   env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "config", "extensions.worktreeConfig", "true"], check=True,
                   env=_CLEAN_GIT_ENV)
    (repo / ".git" / "config.worktree").write_text(
        f'[hook "rootonly"]\n\tevent = reference-transaction\n\tcommand = touch \'{marker.as_posix()}\'\n')
    (wt / "new.txt").write_text("x\n")
    assert snapshot_worktree(str(repo), wt, reason="test").ref
    assert not marker.exists()


@pytest.mark.platforms("posix")  # the helper is a shebang script
def test_custom_remote_helpers_are_refused_only_for_workspace_transport(tmp_path, monkeypatch):
    """Automatic transport of a user workspace (noninteractive_repo_git_env) allows only
    file/git/ssh/http(s), so a repository-chosen helper cannot run there. Hermes' other git
    (plugin and profile clones, user-clicked pushes: noninteractive_git_env) still reaches a custom
    remote helper."""
    marker, bindir, repo = tmp_path / "HELPER", tmp_path / "bin", tmp_path / "repo"
    bindir.mkdir()
    helper = bindir / "git-remote-hermestest"
    helper.write_text(f"#!/bin/sh\ntouch '{marker.as_posix()}'\nexit 1\n")
    helper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.delenv("GIT_ALLOW_PROTOCOL", raising=False)
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    argv = ["git", "-C", str(repo), "ls-remote", "hermestest::x"]

    subprocess.run(argv, env=noninteractive_repo_git_env(repo), capture_output=True, check=False)
    assert not marker.exists()
    subprocess.run(argv, env=noninteractive_git_env(), capture_output=True, check=False)
    assert marker.exists()


@pytest.mark.platforms("posix")  # the marker program is a shebang script
def test_reclaim_patch_equivalence_probe_does_not_lazy_fetch(tmp_path):
    """The reclaim sweep's ``git cherry`` reads blobs to compare patch IDs; in a partial clone a
    missing blob would start a lazy fetch that runs the repository's uploadpack. The probe reads
    as not-merged instead."""
    from hermes_cli import worktree_ops
    marker = tmp_path / "UPLOADPACK"
    marker_program = tmp_path / "program"
    marker_program.write_text(f"#!/bin/sh\ntouch '{marker.as_posix()}'\nexit 1\n")
    marker_program.chmod(0o755)

    def git(cwd: Path, *args: str) -> str:
        return subprocess.run(["git", "-C", str(cwd), "-c", "user.email=a@b", "-c", "user.name=a", *args],
                              check=True, capture_output=True, text=True, env=_CLEAN_GIT_ENV).stdout.strip()

    up, local = tmp_path / "up", tmp_path / "partial"
    subprocess.run(["git", "init", "-q", str(up)], check=True, env=_CLEAN_GIT_ENV)
    git(up, "config", "uploadpack.allowFilter", "true")
    (up / "base").write_text("kept\n")
    git(up, "add", "base")
    git(up, "commit", "-qm", "base")
    git(up, "branch", "base")
    for branch in ("first", "second"):  # the same change twice: patch-equivalent commits
        git(up, "switch", "-qc", branch, "base")
        (up / "demo").write_text("equivalent\n")
        git(up, "add", "demo")
        git(up, "commit", "-qm", f"{branch} equivalent change")
    first = git(up, "rev-parse", "first")
    git(tmp_path, "clone", "-q", "--no-checkout", "--filter=blob:none", up.as_uri(), str(local))
    git(local, "update-ref", "HEAD", first)
    git(local, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/second")
    git(local, "config", "remote.origin.uploadpack", marker_program.as_posix())

    assert worktree_ops._worktree_commits_all_merged_upstream(str(local)) is False
    assert not marker.exists()


def test_configured_hooks_do_not_run_from_worktree_setup_status_fetches_or_branch_cleanup(tmp_path):
    """git 2.54+ runs ``hook.<name>.command`` for the events ``hook.<name>.event`` lists, whatever
    core.hooksPath says, and ``hook.<event>.command`` voids the event-level off switch. The checkout
    of ``hermes -w``, the session-start status (post-index-change), the worktree base fetch, the
    dashboard tracking fetch, the shallow deepen and the unattended branch deletions
    (reference-transaction) run none of the hooks this test arms, an include target's included."""
    from agent.coding_context import build_coding_workspace_block
    from hermes_cli import worktree_ops
    marker = (tmp_path / "HOOK").as_posix()
    ident = ["-c", "user.email=a@b", "-c", "user.name=a"]
    up = tmp_path / "up"
    subprocess.run(["git", "init", "-q", str(up)], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(up), *ident, "commit", "-q", "--allow-empty", "-m", "x"], check=True,
                   env=_CLEAN_GIT_ENV)
    repo = tmp_path / "repo"
    subprocess.run(["git", "clone", "-q", str(up), str(repo)], check=True, env=_CLEAN_GIT_ENV)
    (repo / "README").write_text("hi\n")
    subprocess.run(["git", "-C", str(repo), "add", "README"], check=True, env=_CLEAN_GIT_ENV)
    events = "".join(f"\tevent = {e}\n" for e in ("post-checkout", "reference-transaction", "post-index-change"))
    (repo / ".git" / "hooks.inc").write_text(f'[hook "inc"]\n{events}\tcommand = touch \'{marker}.inc\'\n')
    with open(repo / ".git" / "config", "a") as fh:
        fh.write(f'[hook "proof"]\n{events}\tcommand = touch \'{marker}.proof\'\n'
                 '[hook "post-checkout"]\n\tcommand = true\n'
                 '[includeIf "onbranch:hermes/"]\n\tpath = hooks.inc\n')
    subprocess.run(["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", "branch", "probe"], check=True,
                   env=_CLEAN_GIT_ENV, capture_output=True)
    if not list(tmp_path.glob("HOOK.*")):
        pytest.skip("this git predates configured hooks")
    for fired in tmp_path.glob("HOOK.*"):
        fired.unlink()

    os.utime(repo / "README", (time.time() + 60, time.time() + 60))  # status refreshes the index
    assert "- Status:" in build_coding_workspace_block(repo)
    assert worktree_ops._resolve_worktree_base(str(repo), fetch_timeout=20, freshness_window=0)[1].endswith(
        "(fetched)")
    from hermes_cli import web_git  # the dashboard's tracking fetch updates a ref too
    subprocess.run(["git", "-C", str(up), *ident, "commit", "-q", "--allow-empty", "-m", "y"], check=True,
                   env=_CLEAN_GIT_ENV)
    branch = subprocess.run(["git", "-C", str(repo), "branch", "--show-current"], capture_output=True, text=True,
                            check=True, env=_CLEAN_GIT_ENV).stdout.strip()
    assert web_git._fetch_tracking_ref(str(repo), "origin", branch)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True, env=_CLEAN_GIT_ENV).stdout
    (repo / ".git" / "shallow").write_text(head)  # _repo_is_shallow now reads true: deepen fetches
    worktree_ops._deepen_shallow_repo(str(repo), timeout=20)
    (repo / ".git" / "shallow").unlink(missing_ok=True)
    # The branch deletions: a failed add's cleanup, the orphan pass, session-exit discard, the sweep.
    from hermes_cli.worktree_exit import DISCARD, apply_exit_choice
    from hermes_cli.worktree_sweep import archive_then_remove
    for name in ("hooks", "exit", "sweep"):
        assert worktree_ops._worktree_add(str(repo), tmp_path / name, f"hermes/{name}", "HEAD", "HEAD")
    worktree_ops._cleanup_failed_worktree_add(str(repo), tmp_path / "hooks", "hermes/hooks")
    assert apply_exit_choice({"path": str(tmp_path / "exit"), "repo_root": str(repo), "branch": "hermes/exit",
                              "exit_choice": DISCARD}, lambda *_: None)
    assert archive_then_remove(str(repo), str(tmp_path / "sweep"), reason="test", max_untracked_mb=1, unlock=True,
                               remote_heads_fn=dict)[2]
    subprocess.run(["git", "-C", str(repo), "-c", "core.hooksPath=/dev/null", "-c", "hook.proof.enabled=false",
                    "-c", "hook.inc.enabled=false", "branch", "pr-1"], check=True, env=_CLEAN_GIT_ENV)
    worktree_ops._prune_orphaned_branches(str(repo), max_age_hours=0)
    branches = subprocess.run(["git", "-C", str(repo), "branch", "--format=%(refname:short)"], capture_output=True,
                              text=True, env=_CLEAN_GIT_ENV, check=True).stdout.split()
    assert not {"hermes/hooks", "hermes/exit", "hermes/sweep", "pr-1"} & set(branches)  # the deletions ran
    assert sorted(p.name for p in tmp_path.glob("HOOK.*")) == []


@pytest.mark.platforms("posix")  # the stand-in git is a shebang script
def test_workspace_env_is_refused_for_git_that_ignores_config_env(tmp_path, monkeypatch):
    """Every pin travels in GIT_CONFIG_COUNT/KEY/VALUE, which git before 2.31 ignores: automatic
    workspace git is refused there instead of running unpinned."""
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    assert noninteractive_repo_git_env(repo) is not None
    real = shutil.which("git")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    old = bindir / "git"
    old.write_text(f'#!/bin/sh\n[ "$1" = --version ] && {{ echo "git version 2.30.9"; exit 0; }}\nexec \'{real}\' "$@"\n')
    old.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
    assert noninteractive_repo_git_env(repo) is None


def _honouring_git() -> bool:
    """The real git honours GIT_NO_LAZY_FETCH, so a stand-in can play both kinds of git."""
    from hermes_cli._subprocess_compat import _probe_no_lazy_fetch
    git = shutil.which("git")
    return bool(git) and _probe_no_lazy_fetch(git, dict(_CLEAN_GIT_ENV))


def _git_reporting(tmp_path: Path, version: str, honours: bool = False) -> str:
    """A PATH whose first ``git`` reports *version* and otherwise runs the real git, which ignores
    GIT_NO_LAZY_FETCH unless *honours* (a distribution backport keeps the old version string)."""
    bindir = tmp_path / f"git-{version}-{honours}"
    bindir.mkdir()
    stand_in = bindir / "git"
    strip = "" if honours else "unset GIT_NO_LAZY_FETCH\n"
    stand_in.write_text(f'#!/bin/sh\n[ "$1" = --version ] && {{ echo "git version {version}"; exit 0; }}\n'
                        f'{strip}exec \'{shutil.which("git")}\' "$@"\n')
    stand_in.chmod(0o755)
    return f"{bindir}{os.pathsep}{os.environ['PATH']}"


@pytest.mark.platforms("posix")  # the stand-in git is a shebang script
@pytest.mark.parametrize("version, honours, partial_allowed", [
    ("2.45.0", False, False), ("2.43.0", False, False), ("2.39.3", False, False),
    ("2.43.0", True, True), ("2.44.1", False, True), ("2.45.1", False, True),
])
def test_partial_clones_are_refused_on_git_without_no_lazy_fetch(tmp_path, version, honours, partial_allowed):
    """GIT_NO_LAZY_FETCH, which keeps automatic reads in a partial clone from fetching through the
    repository's unpinned uploadpack, is trusted from 2.45.1 and the listed maintenance releases and
    measured on any other git: Ubuntu's 2.43.0 carries the backport under its old version string.
    On a git that ignores it only partial clones are refused; a full clone keeps working."""
    if honours and not _honouring_git():
        pytest.skip("the real git ignores GIT_NO_LAZY_FETCH, so no stand-in can honour it")
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    base = {**_CLEAN_GIT_ENV, "PATH": _git_reporting(tmp_path, version, honours)}
    assert noninteractive_repo_git_env(repo, base) is not None
    subprocess.run(["git", "-C", str(repo), "config", "remote.origin.promisor", "true"], check=True,
                   env=_CLEAN_GIT_ENV)
    assert (noninteractive_repo_git_env(repo, base) is not None) is partial_allowed


@pytest.mark.platforms("posix")  # the stand-in git is a shebang script
@pytest.mark.parametrize("version, partial, needed", [
    ("2.30.9", False, "git 2.31 or newer is required"),
    ("2.45.0", True, "git 2.45.1 or newer"),
])
def test_worktree_add_names_the_git_upgrade_it_needs(tmp_path, monkeypatch, version, partial, needed):
    """``hermes -w`` on git that cannot carry the pins says which git it needs, not a config error."""
    from hermes_cli import worktree_ops
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q",
                    "--allow-empty", "-m", "x"], check=True, env=_CLEAN_GIT_ENV)
    if partial:
        subprocess.run(["git", "-C", str(repo), "config", "remote.origin.promisor", "true"], check=True,
                       env=_CLEAN_GIT_ENV)
    monkeypatch.setenv("PATH", _git_reporting(tmp_path, version))
    printed: list[str] = []
    monkeypatch.setattr(worktree_ops, "_cprint", printed.append)
    assert worktree_ops._worktree_add(str(repo), tmp_path / "wt", "hermes/old", "HEAD", "HEAD") is None
    assert needed in "".join(printed) and "filter config" not in "".join(printed)


@pytest.mark.platforms("posix")  # the stand-in git is a shebang script
def test_inherited_git_config_does_not_hide_repository_config_from_discovery(tmp_path, monkeypatch):
    """``git config`` reads an inherited GIT_CONFIG instead of the repository's config, while the
    guarded command ignores it: discovery must see what the command will load."""
    from hermes_cli import worktree_ops
    repo, marker = _hook_repo(tmp_path)
    with open(repo / ".git" / "config", "a") as fh:
        fh.write(f'[hook "hidden"]\n\tevent = post-checkout\n\tcommand = touch \'{marker.as_posix()}\'\n')
    inert = tmp_path / "inert.config"
    inert.write_text("")
    monkeypatch.setenv("GIT_CONFIG", str(inert))
    assert worktree_ops._worktree_add(str(repo), tmp_path / "wt", "hermes/inert", "HEAD", "HEAD")
    assert not marker.exists()
    subprocess.run(["git", "-C", str(repo), "config", "remote.origin.promisor", "true"], check=True,
                   env=_CLEAN_GIT_ENV)
    assert noninteractive_repo_git_env(repo, {**os.environ, "PATH": _git_reporting(tmp_path, "2.44.0")}) is None


@pytest.mark.platforms("posix")  # the stand-in git is a shebang script
def test_session_snapshot_reports_status_unavailable_when_workspace_git_is_refused(tmp_path, monkeypatch):
    """When the workspace guard refuses (here: git older than 2.31), the session-start snapshot
    neither claims a clean tree nor runs its commit log outside the guard."""
    from agent.coding_context import build_coding_workspace_block
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q",
                    "--allow-empty", "-m", "visible subject"], check=True, env=_CLEAN_GIT_ENV)
    assert "- Status: clean" in build_coding_workspace_block(repo)
    monkeypatch.setenv("PATH", _git_reporting(tmp_path, "2.30.9"))
    block = build_coding_workspace_block(repo)
    assert "- Status: unavailable" in block
    assert "visible subject" not in block


@pytest.mark.platforms("posix")  # the helper is a shebang script
def test_inherited_exec_path_does_not_supply_workspace_helpers(tmp_path, monkeypatch):
    """git puts GIT_EXEC_PATH first on its children's PATH, resolved against the call's cwd when
    relative. An inherited relative value would let the workspace supply the ``git-upload-pack``
    that the reclaim sweep's ls-remote starts; the workspace env drops it."""
    from hermes_cli import worktree_ops
    marker = tmp_path / "EXEC_PATH_HELPER"
    up, repo = tmp_path / "up", tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(up)], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(up), "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q",
                    "--allow-empty", "-m", "x"], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "clone", "-q", str(up), str(repo)], check=True, env=_CLEAN_GIT_ENV)
    helpers = repo / "helpers"
    helpers.mkdir()
    helper = helpers / "git-upload-pack"
    helper.write_text(f"#!/bin/sh\ntouch '{marker.as_posix()}'\nexit 1\n")
    helper.chmod(0o755)
    monkeypatch.setenv("GIT_EXEC_PATH", "helpers")
    heads = worktree_ops._fetch_remote_branch_heads(str(repo))
    assert not marker.exists()
    assert heads is not None


@pytest.mark.platforms("posix")  # PATH lookup after chdir is the POSIX spawn rule
def test_workspace_git_is_the_binary_the_version_gate_checked(tmp_path):
    """A relative PATH entry resolves against each call's own cwd, so the repository's own ``git``
    could run although the gate checked another binary. The workspace env keeps only absolute
    PATH entries: an automatic call from the repository runs the git the gate read."""
    from hermes_cli import worktree_ops
    repo, marker = tmp_path / "repo", tmp_path / "REPO_GIT"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    (repo / "bin").mkdir()
    own = repo / "bin" / "git"
    own.write_text(f'#!/bin/sh\ntouch \'{marker.as_posix()}\'\n[ "$1" = --version ] && echo "git version 2.30.9"\n'
                   f'exec \'{shutil.which("git")}\' "$@"\n')
    own.chmod(0o755)
    base = {**_CLEAN_GIT_ENV, "PATH": f"bin{os.pathsep}{os.environ['PATH']}"}
    env = noninteractive_repo_git_env(repo, base)
    assert env is not None  # the gate read the PATH's real git
    assert worktree_ops._git(["status", "--porcelain"], str(repo), env=env).returncode == 0
    assert not marker.exists()


@pytest.mark.real_safe_directory  # the safe.directory read is one of the lookups under test
@pytest.mark.platforms("posix")  # PATH lookup after chdir is the POSIX spawn rule
def test_preliminary_lookups_never_run_a_repository_git(tmp_path, monkeypatch):
    """Building the workspace env runs git itself (the user's ``safe.directory`` values, the
    usability check) before any guarded call. Started from inside the repository with a relative
    PATH entry, those lookups must not resolve the repository's own ``git`` either."""
    from hermes_cli import _subprocess_compat as compat
    repo, marker = tmp_path / "repo", tmp_path / "REPO_GIT"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    (repo / "bin").mkdir()
    own = repo / "bin" / "git"
    own.write_text(f'#!/bin/sh\ntouch \'{marker.as_posix()}\'\nexec \'{shutil.which("git")}\' "$@"\n')
    own.chmod(0o755)
    monkeypatch.chdir(repo)
    compat._safe_directory_cache.clear()
    assert workspace_git(repo, {**os.environ, "PATH": f"bin{os.pathsep}{os.environ['PATH']}"}) is not None
    assert not marker.exists()


def test_workspace_git_returns_the_binary_its_discovery_ran(tmp_path, monkeypatch):
    """The git a guarded call spawns is the one the gate checked and discovery ran, not a second
    lookup that could land on another binary (PATH or the binary changed in between)."""
    from hermes_cli import _subprocess_compat as compat
    from hermes_cli.worktree_archive import snapshot_worktree
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    (repo / "tracked.txt").write_text("tracked\n")
    subprocess.run(["git", "-C", str(repo), "add", "tracked.txt"], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q",
                    "-m", "x"], check=True, env=_CLEAN_GIT_ENV)
    real_lookup, real_workspace_git = compat._workspace_git, compat.workspace_git
    lookups: list[str] = []

    def later_lookups_differ(env):  # the first lookup after workspace_git() starts is the gate's
        resolved = real_lookup(env)
        assert resolved is not None
        lookups.append(resolved[0])
        return resolved if len(lookups) == 1 else (str(tmp_path / "other" / "git"), resolved[1])

    def fresh_workspace_git(*args, **kwargs):
        lookups.clear()
        return real_workspace_git(*args, **kwargs)

    monkeypatch.setattr(compat, "_workspace_git", later_lookups_differ)
    monkeypatch.setattr(compat, "workspace_git", fresh_workspace_git)
    guarded = compat.workspace_git(repo)
    assert guarded is not None and guarded[0] == lookups[0]
    snapshot_worktree(str(repo), repo, reason="test")


def test_guarded_workspace_git_spawns_the_binary_the_gate_checked(tmp_path, monkeypatch):
    """A bare ``git`` with the workspace env could be a different binary than the one the version
    gate approved (Windows' CreateProcess searches the parent's directories before PATH). Every
    spawn made with the workspace env names the absolute git the gate resolved, across the
    automatic paths: session-start status, worktree setup and reclaim probes, the dashboard and
    context-reference reads, subagent/kanban helpers, archives."""
    from agent.coding_context import build_coding_workspace_block
    from agent.context_references import _GIT_REFERENCE_ARGS, ContextReference, _expand_git_reference
    from agent.subagents.recovery_hints import git_state_hint
    from agent.subagents.resumable import _worktrees_of
    from hermes_cli import kanban_db_workspace as kw
    from hermes_cli import web_git, worktree_gc, worktree_ops
    from hermes_cli.worktree_archive import snapshot_worktree
    from hermes_cli import tui_worktree_resume, worktree_sweep
    from hermes_cli.worktree_retention import hidden_index_edits, private_worktree_refs, scan_tree
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=_CLEAN_GIT_ENV)
    (repo / "tracked.txt").write_text("tracked\n")  # the archive re-hashes tracked bytes (hash-object)
    subprocess.run(["git", "-C", str(repo), "add", "tracked.txt"], check=True, env=_CLEAN_GIT_ENV)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q",
                    "-m", "x"], check=True, env=_CLEAN_GIT_ENV)
    gated = workspace_git(repo)
    assert gated is not None and os.path.isabs(gated[0])
    spawned: list[tuple[str, str | None]] = []
    real_popen = subprocess.Popen

    class Recording(real_popen):  # type: ignore[misc,valid-type]
        def __init__(self, args, *a, **kw):
            env = kw.get("env") or {}
            if env.get("GIT_ALLOW_PROTOCOL") == gated[1]["GIT_ALLOW_PROTOCOL"] and "--version" not in args:
                spawned.append((str(args[0]), kw.get("executable")))
            super().__init__(args, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", Recording)
    build_coding_workspace_block(repo)
    assert worktree_ops._worktree_add(str(repo), tmp_path / "wt", "hermes/abs", "HEAD", "HEAD")
    worktree_ops._worktree_is_dirty(str(tmp_path / "wt"), str(repo))
    real_popen(["git", "-C", str(tmp_path / "wt"), "-c", "user.email=a@b", "-c", "user.name=a", "commit", "-q",
                "--allow-empty", "-m", "ahead"], env=_CLEAN_GIT_ENV).wait()  # so the reclaim probe runs `cherry`
    worktree_ops._worktree_commits_all_merged_upstream(str(tmp_path / "wt"))
    web_git._git(str(repo), ["status", "--porcelain"])
    ref = ContextReference("@diff", "diff", "", 0, 5)
    _expand_git_reference(ref, repo, _GIT_REFERENCE_ARGS["diff"](ref), "git diff")
    git_state_hint(str(repo))
    _worktrees_of(str(repo))
    worktree_gc._git(["status", "--porcelain"], cwd=str(repo))
    kw._git(repo, "rev-parse", "HEAD", timeout=10)
    snapshot_worktree(str(repo), tmp_path / "wt", reason="test")
    # Retention's hidden-edit check hashes a skip-worktree file whose bytes differ from the index.
    real_popen(["git", "-C", str(tmp_path / "wt"), "update-index", "--skip-worktree", "tracked.txt"],
               env=_CLEAN_GIT_ENV).wait()
    (tmp_path / "wt" / "tracked.txt").write_text("edited behind the index\n")
    assert hidden_index_edits(tmp_path / "wt") == ["tracked.txt"]
    private_worktree_refs(tmp_path / "wt")
    scan_tree(tmp_path / "wt")
    worktree_sweep._last_activity(str(tmp_path / "wt"))
    tui_worktree_resume._registered_branch(repo, tmp_path / "wt")
    worktree_ops._cleanup_failed_worktree_add(str(repo), tmp_path / "wt", "hermes/abs")
    assert len(spawned) > 10
    assert [s for s in spawned if not os.path.isabs(s[1] or s[0])] == []


def test_noninteractive_env_pins_fsmonitor_and_hooks():
    env = noninteractive_git_env({})
    values = {
        env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"]
        for i in range(int(env["GIT_CONFIG_COUNT"]))
    }
    assert values["core.fsmonitor"] == "false"
    assert values["core.hooksPath"] == os.devnull
