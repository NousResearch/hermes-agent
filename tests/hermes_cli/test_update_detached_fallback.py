"""Regression tests for preserving compatible detached HEAD on incompatible-behind branch fallback."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import main as hermes_main
from hermes_cli import (
    update_cmd,
    update_cmd_commit,
    update_downgrade_guard,
    update_receipt,
    update_state_compat as compat,
    venv_sync,
)
from hermes_cli._early_recovery import interrupted_pull_marker
from persistence_assembly import open_persistence, profile_scope
from session_rules.state_compat import FEATURE_MARKER_PREFIX, STATE_FEATURES

_COMPAT_REL = Path("session_rules/state_compat.py")
_DDL_REL = Path("persistence/sqlite/_schema_ddl.py")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.strip()


def _init_repo(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _git(root, "init", "-b", "main")
    _git(root, "config", "user.email", "t@example.invalid")
    _git(root, "config", "user.name", "T")
    _git(root, "config", "commit.gpgsign", "false")
    return root


def _write_compat_tree(
    root: Path,
    *,
    schema_version: int = 35,
    features: set[str] | frozenset[str] = STATE_FEATURES,
) -> None:
    (_compat := root / _COMPAT_REL).parent.mkdir(parents=True, exist_ok=True)
    (_ddl := root / _DDL_REL).parent.mkdir(parents=True, exist_ok=True)
    items = ", ".join(repr(item) for item in sorted(features))
    _compat.write_text(f"STATE_FEATURES = frozenset({{{items}}})\n", encoding="utf-8")
    _ddl.write_text(f"SCHEMA_VERSION = {schema_version}\n", encoding="utf-8")


def _seed_store(home: Path, *, markers: tuple[str, ...] = ()) -> None:
    home.mkdir(parents=True, exist_ok=True)
    with open_persistence(profile_scope(home=home), eager=True) as store:
        store.runtime.begin_epoch(instance_id="owner-0")
    with closing(sqlite3.connect(home / "state.db")) as conn:
        for name in markers:
            conn.execute(
                "INSERT OR REPLACE INTO state_meta(key, value) VALUES (?, '{}')",
                (FEATURE_MARKER_PREFIX + name,),
            )
        conn.commit()


def _setup_fork_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    fake_home = tmp_path / "userhome"
    hermes_home = tmp_path / "hermes-home"
    fake_home.mkdir()
    hermes_home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("HERMES_MANAGED", raising=False)
    monkeypatch.delenv("HERMES_ACTION_ID", raising=False)
    _seed_store(hermes_home, markers=("viewer_close",))

    origin_work = _init_repo(tmp_path / "origin-work")
    _write_compat_tree(origin_work, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    (origin_work / "note.txt").write_text("v1\n", encoding="utf-8")
    _git(origin_work, "add", ".")
    _git(origin_work, "commit", "-m", "v1 incompatible")
    v1 = _git(origin_work, "rev-parse", "HEAD")

    _write_compat_tree(origin_work)
    (origin_work / "note.txt").write_text("v2\n", encoding="utf-8")
    _git(origin_work, "commit", "-am", "v2 compatible")
    v2 = _git(origin_work, "rev-parse", "HEAD")

    (origin_work / "note.txt").write_text("v3\n", encoding="utf-8")
    _git(origin_work, "commit", "-am", "v3 compatible")
    v3 = _git(origin_work, "rev-parse", "HEAD")

    bare_origin = tmp_path / "origin.git"
    _git(tmp_path, "clone", "-q", "--bare", str(origin_work), str(bare_origin))

    upstream = tmp_path / "upstream"
    _git(tmp_path, "clone", "-q", str(origin_work), str(upstream))
    _git(upstream, "config", "user.email", "t@example.invalid")
    _git(upstream, "config", "user.name", "T")
    _git(upstream, "config", "commit.gpgsign", "false")
    (upstream / "note.txt").write_text("v4\n", encoding="utf-8")
    _git(upstream, "commit", "-am", "v4 compatible upstream")
    v4 = _git(upstream, "rev-parse", "HEAD")

    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", str(bare_origin), str(clone))
    _git(clone, "config", "user.email", "t@example.invalid")
    _git(clone, "config", "user.name", "T")
    _git(clone, "config", "commit.gpgsign", "false")
    _git(clone, "remote", "add", "upstream", str(upstream))
    _git(clone, "checkout", "-q", "--detach", v2)
    _git(clone, "branch", "-f", "main", v1)

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", clone)
    monkeypatch.setattr(update_cmd_commit, "_owns_live_checkout", lambda _r: False)
    monkeypatch.setattr(update_cmd_commit, "_armed_snapshot", None)
    monkeypatch.setattr(update_cmd_commit, "_armed_bytes", {})
    monkeypatch.setattr(update_cmd_commit, "_run_start", None)
    monkeypatch.setattr(update_cmd_commit, "_obligation_root", None)
    monkeypatch.setattr(update_cmd_commit, "_owner", "")
    return SimpleNamespace(
        origin=bare_origin, upstream=upstream, clone=clone, v1=v1, v2=v2, v3=v3, v4=v4,
        marker=interrupted_pull_marker(clone), pending=venv_sync.completion_pending_path(clone),
    )


def _patch_cmd_update_harness(monkeypatch: pytest.MonkeyPatch, *, is_fork: bool = True):
    completed: list[dict] = []
    plans: list[object] = []
    monkeypatch.setattr(update_cmd, "_begin_update_receipt_and_plan", lambda _a: None)
    monkeypatch.setattr(hermes_main, "_run_pre_update_backup", lambda _a: None)
    monkeypatch.setattr(update_cmd, "_record_pre_update_backup_outcome", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd, "_record_snapshot_stage", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd, "_pause_gateways_for_update", lambda _o: None)
    monkeypatch.setattr(hermes_main, "_resume_windows_gateways_after_update", lambda _t: None)
    monkeypatch.setattr(update_cmd, "_resume_paused_gateways_at_exit", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_k: (False, ["git"], is_fork))
    monkeypatch.setattr(hermes_main, "_resolve_update_branch", lambda _a: "main")
    monkeypatch.setattr(update_cmd._check, "select_apply_target", lambda *_a, **_k: ("origin/main", None, False, None))
    monkeypatch.setattr(update_cmd._check, "report_pack_tidy", lambda _r: None)
    monkeypatch.setattr(update_cmd._check, "clear_git_debris", lambda _r: None)
    monkeypatch.setattr(update_cmd._check, "fetch_release_tag", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd, "_heal_stale_shallow_checkout", lambda *_a, **_k: None)
    monkeypatch.setattr(hermes_main, "_warn_orphaned_update_autostashes", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd_commit, "preflight_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd_commit, "target_syntax_error", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd_commit, "tree_syntax_error", lambda *_a, **_k: None)
    monkeypatch.setattr(update_downgrade_guard, "downgrade_refusal", lambda *_a, **_k: None)
    monkeypatch.setattr(update_cmd, "_complete_source_update", completed.append)
    real_prepare = update_cmd._prepare_checkout_for_update
    monkeypatch.setattr(
        update_cmd, "_prepare_checkout_for_update",
        lambda *a, **k: (plans.append(p := real_prepare(*a, **k)), p)[1],
    )
    return completed, plans


def _run_update(capsys: pytest.CaptureFixture[str]) -> tuple[int | str | None, dict, str]:
    capsys.readouterr()
    with update_receipt.update_receipt_scope():
        update_receipt.begin_update_receipt()
        code: int | str | None = 0
        try:
            update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), gateway_mode=False)
        except SystemExit as exc:
            code = exc.code
        rpath = update_receipt.finalize_pending_update_receipt(0 if code == 0 else 1, f"exit {code}")
    receipt = json.loads(rpath.read_text(encoding="utf-8")) if rpath else {}
    return code, receipt, capsys.readouterr().out


def test_consecutive_fork_updates_preserve_detached_head(tmp_path, monkeypatch, capsys):
    env = _setup_fork_fixture(tmp_path, monkeypatch)
    completed, plans = _patch_cmd_update_harness(monkeypatch, is_fork=True)

    # Run 1: starts detached at v2, main=v1 (incompatible), origin/main=v3, upstream/main=v4.
    code1, _r1, _out1 = _run_update(capsys)
    assert code1 == 0
    assert _git(env.clone, "rev-parse", "HEAD") == env.v4
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git(env.origin, "rev-parse", "refs/heads/main") == env.v3
    assert _git(env.clone, "rev-parse", "refs/heads/main") == env.v1
    assert completed[-1]["expected_sha"] == env.v4

    # Run 2: unchanged remotes -> preserves detached v4 without arming/checking out v3,
    # keeps commit_count == 0, exits 0, and never advises `checkout main`.
    completed.clear()
    plans.clear()
    real_arm = update_cmd_commit.arm_commit_point
    real_git_run = update_cmd._git_run
    real_switch = update_cmd._switch_branch_at_commit_point
    in_switch = False
    switch_arms: list[str] = []
    switch_cmds: list[list[str]] = []

    def _spy_switch(*a, **k):
        nonlocal in_switch
        in_switch = True
        try:
            return real_switch(*a, **k)
        finally:
            in_switch = False

    def _spy_arm(gc, r, tgt, **kw):
        if in_switch:
            switch_arms.append(tgt)
        return real_arm(gc, r, tgt, **kw)

    def _spy_git(gc, a, *r, **k):
        if in_switch:
            switch_cmds.append(list(a))
        return real_git_run(gc, a, *r, **k)

    with monkeypatch.context() as mp:
        mp.setattr(update_cmd, "_switch_branch_at_commit_point", _spy_switch)
        mp.setattr(update_cmd_commit, "arm_commit_point", _spy_arm)
        mp.setattr(update_cmd, "_git_run", _spy_git)
        code2, _r2, out2 = _run_update(capsys)
    assert code2 == 0, out2
    assert plans[-1].commit_count == 0 and not plans[-1].switched_without_new_commits
    assert switch_arms == []
    assert not any(cmd[:2] == ["checkout", "--detach"] for cmd in switch_cmds), switch_cmds
    assert "checkout main" not in out2
    assert "kept checkout detached" in out2
    assert _git(env.clone, "rev-parse", "HEAD") == env.v4
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git(env.origin, "rev-parse", "refs/heads/main") == env.v3
    assert _git(env.clone, "rev-parse", "refs/heads/main") == env.v1
    assert completed[-1]["expected_sha"] == env.v4
    assert "Already up to date" in completed[-1]["completion_message"]

    # Run 3: upstream fetch fails -> stays detached at v4 (does not regress to v3), never arms.
    completed.clear()
    plans.clear()
    all_arms: list[str] = []
    _git(env.clone, "remote", "set-url", "upstream", str(tmp_path / "missing-upstream.git"))
    with monkeypatch.context() as mp:
        mp.setattr(update_cmd_commit, "arm_commit_point", lambda gc, r, tgt, **kw: all_arms.append(tgt) or real_arm(gc, r, tgt, **kw))
        code3, _r3, out3 = _run_update(capsys)
    assert code3 == 0, out3
    assert plans[-1].commit_count == 0 and not plans[-1].upstream_checked
    assert all_arms == []
    assert "checkout main" not in out3
    assert _git(env.clone, "rev-parse", "HEAD") == env.v4
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git(env.origin, "rev-parse", "refs/heads/main") == env.v3
    assert _git(env.clone, "rev-parse", "refs/heads/main") == env.v1
    assert completed[-1]["expected_sha"] == env.v4
    assert "official repo not checked" in completed[-1]["completion_message"]

    # Run 4: upstream advances to v5 -> advances detached HEAD to v5; origin/main stays v3, main stays v1.
    completed.clear()
    plans.clear()
    _git(env.clone, "remote", "set-url", "upstream", str(env.upstream))
    (env.upstream / "note.txt").write_text("v5\n", encoding="utf-8")
    _git(env.upstream, "commit", "-am", "v5 compatible upstream")
    v5 = _git(env.upstream, "rev-parse", "HEAD")
    code4, _r4, out4 = _run_update(capsys)
    assert code4 == 0, out4
    assert plans[-1].commit_count == 1
    assert _git(env.clone, "rev-parse", "HEAD") == v5
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git(env.origin, "rev-parse", "refs/heads/main") == env.v3
    assert _git(env.clone, "rev-parse", "refs/heads/main") == env.v1
    assert completed[-1]["expected_sha"] == v5

    # Run 5: if preserved HEAD fails _refuse_incompatible_no_move_head before completion, exit 1.
    completed.clear()
    _git(env.clone, "remote", "set-url", "upstream", str(tmp_path / "missing-upstream.git"))
    real_refusal = compat.state_compat_refusal_for_git_ref
    v5_calls = 0

    def _refuse_on_second_v5_check(gc, r, ref, **k):
        nonlocal v5_calls
        if ref == v5:
            v5_calls += 1
            if v5_calls >= 2:
                return ("incompatible_saved_state", "v5 became incompatible")
        return real_refusal(gc, r, ref, **k)

    with monkeypatch.context() as mp:
        mp.setattr(compat, "state_compat_refusal_for_git_ref", _refuse_on_second_v5_check)
        code5, r5, out5 = _run_update(capsys)
    assert code5 == 1 and r5.get("stop_class") == "incompatible_saved_state"
    assert "v5 became incompatible" in out5 and completed == []


def test_detached_fallback_switches_to_pinned_when_preserve_checks_fail(tmp_path, monkeypatch):
    env = _setup_fork_fixture(tmp_path, monkeypatch)
    _git(env.clone, "fetch", "-q", "upstream", "main")
    v4_compat = env.v4

    # Build incompatible detached v4 containing v3.
    _git(env.clone, "checkout", "-q", "--detach", v4_compat)
    _write_compat_tree(env.clone, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    _git(env.clone, "commit", "-am", "v4 incompatible")
    v4_incompat = _git(env.clone, "rev-parse", "HEAD")

    # Build compatible detached v4 diverged from v2 (does NOT contain v3).
    _git(env.clone, "checkout", "-q", "--detach", env.v2)
    (env.clone / "diverged.txt").write_text("side\n", encoding="utf-8")
    _git(env.clone, "add", "diverged.txt")
    _git(env.clone, "commit", "-m", "v4 diverged")
    v4_diverged = _git(env.clone, "rev-parse", "HEAD")

    # Build non-target branch at v4_compat (contains v3, but symbolic-ref exits 0).
    _git(env.clone, "branch", "-f", "feature", v4_compat)

    real_arm = update_cmd_commit.arm_commit_point
    real_git_run = update_cmd._git_run

    def _run_switch(start_ref: str, *, detach: bool = True, git_override=None, compat_override=None):
        env.marker.unlink(missing_ok=True)
        env.pending.unlink(missing_ok=True)
        if detach:
            _git(env.clone, "checkout", "-q", "--detach", start_ref)
        else:
            _git(env.clone, "checkout", "-q", start_ref)
        _git(env.clone, "branch", "-f", "main", env.v1)
        update_cmd_commit.begin_update_attempt()
        update_cmd_commit.record_run_start(["git"], env.clone)
        pre = _git(env.clone, "rev-parse", "HEAD")
        armed: list[str] = []
        cmds: list[list[str]] = []
        with monkeypatch.context() as mp:
            mp.setattr(update_cmd_commit, "arm_commit_point", lambda gc, r, tgt, **kw: armed.append(tgt) or real_arm(gc, r, tgt, **kw))
            def _wrapped_git(gc, a, *r, **k):
                cmds.append(list(a))
                if git_override is not None:
                    override = git_override(list(a))
                    if isinstance(override, BaseException):
                        raise override
                    if override is not None:
                        return override
                return real_git_run(gc, a, *r, **k)
            mp.setattr(update_cmd, "_git_run", _wrapped_git)
            if compat_override is not None:
                mp.setattr(compat, "state_compat_refusal_for_git_ref", compat_override)
            res = update_cmd._switch_branch_at_commit_point(["git"], "main", env.v3, pre=pre, stash=None)
        return res, armed, cmds

    # Control: compatible detached v4 containing v3 is preserved without arming or checkout.
    res, armed, cmds = _run_switch(v4_compat)
    assert res.returncode == 0 and armed == [] and not env.pending.exists()
    assert not any(c[:1] == ["checkout"] for c in cmds), cmds
    assert _git(env.clone, "rev-parse", "HEAD") == v4_compat
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"

    # Control: compatible detached HEAD already equal to pinned v3 is also preserved without arming.
    res, armed, cmds = _run_switch(env.v3)
    assert res.returncode == 0 and armed == [] and not env.pending.exists()
    assert not any(c[:1] == ["checkout"] for c in cmds), cmds
    assert _git(env.clone, "rev-parse", "HEAD") == env.v3

    # 1) Incompatible detached v4 still switches to v3.
    res, armed, cmds = _run_switch(v4_incompat)
    assert res.returncode == 0 and armed == [env.v3]
    assert _git(env.clone, "rev-parse", "HEAD") == env.v3 and _git(env.clone, "rev-parse", "refs/heads/main") == env.v1

    # 2) Fail-closed state_compat_refusal_for_git_ref (unverified or raising) still switches to v3.
    real_refusal = compat.state_compat_refusal_for_git_ref
    for err in (("state_compat_unverified", "unreadable"), OSError("compat boom"), subprocess.TimeoutExpired(["git"], 1)):
        def _fail_v4(gc, r, ref, _err=err, **k):
            if ref == v4_compat:
                if isinstance(_err, BaseException):
                    raise _err
                return _err
            return real_refusal(gc, r, ref, **k)
        res, armed, _ = _run_switch(v4_compat, compat_override=_fail_v4)
        assert res.returncode == 0 and armed == [env.v3] and _git(env.clone, "rev-parse", "HEAD") == env.v3

    # 3) Detached v4 NOT containing v3 (diverged) still switches to v3.
    res, armed, _ = _run_switch(v4_diverged)
    assert res.returncode == 0 and armed == [env.v3] and _git(env.clone, "rev-parse", "HEAD") == env.v3

    # 4) Attached non-target branch (symbolic-ref rc=0) at v4 does NOT skip checkout; leaves feature intact.
    res, armed, _ = _run_switch("feature", detach=False)
    assert res.returncode == 0 and armed == [env.v3]
    assert _git(env.clone, "rev-parse", "HEAD") == env.v3
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git(env.clone, "rev-parse", "refs/heads/feature") == v4_compat

    # 5) Non-(0, 1) symbolic-ref exit, OSError, failing/non-OID rev-parse, and merge-base rc=128 do NOT skip checkout.
    for override in (
        lambda a: subprocess.CompletedProcess(a, 128, "", "fatal") if a == ["symbolic-ref", "-q", "HEAD"] else None,
        lambda a: OSError("symref boom") if a == ["symbolic-ref", "-q", "HEAD"] else None,
        lambda a: subprocess.CompletedProcess(a, 1, f"{v4_compat}\n", "") if a == ["rev-parse", "-q", "--verify", "HEAD^{commit}"] else None,
        lambda a: subprocess.CompletedProcess(a, 0, "not-an-oid\n", "") if a == ["rev-parse", "-q", "--verify", "HEAD^{commit}"] else None,
        lambda a: subprocess.CompletedProcess(a, 128, "", "shallow") if a == ["merge-base", "--is-ancestor", env.v3, v4_compat] else None,
    ):
        res, armed, _ = _run_switch(v4_compat, git_override=override)
        assert res.returncode == 0 and armed == [env.v3] and _git(env.clone, "rev-parse", "HEAD") == env.v3


def test_preserved_detached_head_refuses_incompatible_upstream_without_reset(tmp_path, monkeypatch, capsys):
    env = _setup_fork_fixture(tmp_path, monkeypatch)
    _patch_cmd_update_harness(monkeypatch, is_fork=True)
    token = {"resume_needed": True}
    resumed: list[tuple[object, object]] = []
    monkeypatch.setattr(update_cmd, "_pause_gateways_for_update", lambda _o: token)
    monkeypatch.setattr(update_cmd, "_resume_paused_gateways_at_exit", lambda tok, req: resumed.append((tok, req)))

    # Run 1 advances detached HEAD to compatible upstream v4 (main stays v1 incompatible, origin stays v3).
    assert _run_update(capsys)[0] == 0
    assert _git(env.clone, "rev-parse", "HEAD") == env.v4

    # Upstream advances to incompatible v5 (drops viewer_close).
    _write_compat_tree(env.upstream, schema_version=34, features=STATE_FEATURES - {"viewer_close"})
    (env.upstream / "note.txt").write_text("v5-bad\n", encoding="utf-8")
    _git(env.upstream, "commit", "-am", "v5 incompatible")

    (env.clone / "note.txt").write_text("stashed-edit\n", encoding="utf-8")
    _git(env.clone, "stash", "push", "-m", "pre-update-detached")
    stash_ref = _git(env.clone, "rev-parse", "stash@{0}")
    real_git_run = update_cmd._git_run
    real_sync = hermes_main._sync_with_upstream_if_needed

    def _run_with_spy(*, edit_during_fetch: bool, stash: str | None, extra_patch=None):
        resumed.clear()
        env.pending.unlink(missing_ok=True)
        cmds: list[list[str]] = []

        def _spy_git(gc, a, *r, **k):
            cmds.append(list(a))
            return real_git_run(gc, a, *r, **k)

        def _sync_wrap(*a, **k):
            if edit_during_fetch:
                (env.clone / "note.txt").write_text("intervening-edit\n", encoding="utf-8")
            return real_sync(*a, **k)

        with monkeypatch.context() as mp:
            mp.setattr(update_cmd, "_git_run", _spy_git)
            mp.setattr(hermes_main, "_sync_with_upstream_if_needed", _sync_wrap)
            mp.setattr(hermes_main, "_stash_local_changes_if_needed", lambda *_a, **_k: stash)
            if extra_patch is not None:
                extra_patch(mp)
            code, receipt, out = _run_update(capsys)
        return code, receipt, out, cmds

    # 1) Intervening tracked edit during fetch: no reset --hard, edit preserved, autostash parked.
    code, receipt, out, cmds = _run_with_spy(edit_during_fetch=True, stash=stash_ref)
    assert code == 1 and receipt.get("stop_class") == "incompatible_saved_state"
    assert "viewer_close" in out and resumed == [(token, None)] and not env.pending.exists()
    assert not any(c[:1] == ["reset"] for c in cmds), cmds
    assert (env.clone / "note.txt").read_text(encoding="utf-8") == "intervening-edit\n"
    assert _git(env.clone, "show", f"{stash_ref}:note.txt") == "stashed-edit"
    assert "pre-update-detached" in _git(env.clone, "stash", "list")
    assert _git(env.clone, "rev-parse", "HEAD") == env.v4
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert _git(env.clone, "rev-parse", "refs/heads/main") == env.v1
    assert _git(env.origin, "rev-parse", "refs/heads/main") == env.v3

    # 2) Clean tracked tree: autostash is restored and dropped without running reset --hard.
    _git(env.clone, "checkout", "--", "note.txt")
    code, receipt, _out, cmds = _run_with_spy(edit_during_fetch=False, stash=stash_ref)
    assert code == 1 and receipt.get("stop_class") == "incompatible_saved_state"
    assert resumed == [(token, None)] and not env.pending.exists()
    assert not any(c[:1] == ["reset"] for c in cmds), cmds
    assert (env.clone / "note.txt").read_text(encoding="utf-8") == "stashed-edit\n"
    assert _git(env.clone, "stash", "list") == ""
    _git(env.clone, "checkout", "--", "note.txt")

    # 3) Control: if CP0 armed a same-SHA detach (v3 -> v3 when preserve check transiently fails),
    #    refusing incompatible upstream still skips reset --hard and disarms CP0 obligations.
    _git(env.clone, "checkout", "-q", "--detach", env.v3)
    real_refusal = compat.state_compat_refusal_for_git_ref
    real_arm = update_cmd_commit.arm_commit_point
    v3_checks = 0
    armed: list[str] = []

    def _transient_v3_fail(gc, r, ref, **k):
        nonlocal v3_checks
        if ref == env.v3:
            v3_checks += 1
            if v3_checks == 2:  # 1st is _refuse_before_commit_point, 2nd is _preserved_detached_head
                return ("state_compat_unverified", "transient")
        return real_refusal(gc, r, ref, **k)

    def _patch_control3(mp):
        mp.setattr(compat, "state_compat_refusal_for_git_ref", _transient_v3_fail)
        mp.setattr(update_cmd_commit, "arm_commit_point", lambda gc, r, tgt, **kw: armed.append(tgt) or real_arm(gc, r, tgt, **kw))

    code, receipt, _out, cmds = _run_with_spy(edit_during_fetch=True, stash=None, extra_patch=_patch_control3)
    assert code == 1 and receipt.get("stop_class") == "incompatible_saved_state"
    assert armed == [env.v3] and not env.pending.exists() and not any(c[:1] == ["reset"] for c in cmds), cmds
    assert (env.clone / "note.txt").read_text(encoding="utf-8") == "intervening-edit\n"
    assert _git(env.clone, "rev-parse", "HEAD") == env.v3
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    _git(env.clone, "checkout", "--", "note.txt")

    # 4) Control: if CP0 actually attached HEAD to compatible main at the same SHA (v3),
    #    refusing incompatible upstream still rolls HEAD back to detached v3 (not left on main).
    _git(env.clone, "branch", "-f", "main", env.v3)
    _git(env.clone, "checkout", "-q", "--detach", env.v3)
    code, receipt, _out, _cmds = _run_with_spy(edit_during_fetch=False, stash=None)
    assert code == 1 and receipt.get("stop_class") == "incompatible_saved_state"
    assert _git(env.clone, "rev-parse", "HEAD") == env.v3
    assert _git(env.clone, "rev-parse", "--abbrev-ref", "HEAD") == "HEAD"
    assert not env.pending.exists()
