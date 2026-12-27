"""ZIP completion uses the Git maintenance/fleet path after a real local swap."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from urllib.request import urlretrieve
import zipfile

import pytest

from hermes_cli import main, update_cmd, update_cmd_fleet as fleet, update_cmd_maint as maint
from hermes_cli import update_cmd_fleet_verify as fleet_verify, update_cmd_zip, update_receipt
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.update_inventory import RuntimeRecord, UpdatePlan
import hermes_yaml


def _swap_leftovers(root):
    """Staging/backup siblings and the journal; the swap lock is a stable sidecar that stays (one inode)."""
    return [p for p in root.glob("*.hermes-update-*") if p.name != ".hermes-update-zip-swap.lock"]


@pytest.fixture
def zip_update(tmp_path, monkeypatch, isolated_source_completion):
    home = tmp_path / "home"
    active = home / ".hermes"
    sibling = active / "profiles/other"
    sibling.mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(active))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "store"))
    for profile in (active, sibling):
        (profile / "config.yaml").write_text(
            f"_config_version: {DEFAULT_CONFIG['_config_version'] - 1}\n"
            "model:\n  default: retained-model\n", encoding="utf-8")
    (active / ".env").write_text("EXAMPLE_TOKEN=retained\n", encoding="utf-8")
    jobs = active / "cron/jobs.json"
    jobs.parent.mkdir()
    original_jobs = {"jobs": [{"id": "keep-me", "prompt": "retained schedule"}]}
    jobs.write_text(json.dumps(original_jobs), encoding="utf-8")

    root = tmp_path / "checkout"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nversion="1.0"\n', encoding="utf-8")
    (root / "payload.txt").write_text("old", encoding="utf-8")
    for name in ("tools/code.py", "apps/desktop/source.js", "apps/desktop/release/Hermes.exe",
                 "venv/keep", "node_modules/keep", ".env"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("retained", encoding="utf-8")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("hermes-agent-main/pyproject.toml", '[project]\nversion="2.0"\n')
        out.writestr("hermes-agent-main/payload.txt", "new")
        for name in ("new-entry/data", "tools/code.py", "apps/desktop/source.js",
                     "venv/keep", "node_modules/keep", ".env"):
            out.writestr("hermes-agent-main/" + name, "new")
        out.comment = b"8192da90e0afb20010a1c2f5da83db305d05ac5a"  # git archive's commit identity
    # Only redirect transport: extraction, staging, dirty recheck and swap run.
    monkeypatch.setattr("urllib.request.urlretrieve", lambda url, dst: urlretrieve(archive.as_uri(), dst))
    monkeypatch.setattr(main, "PROJECT_ROOT", root)
    events = []
    token = {"resume_needed": True, "profiles": {}, "unmapped": []}
    plan = UpdatePlan(install_method="git", expected_version="1.0", profiles=["default", "other"],
                      runtimes=[RuntimeRecord(kind="serve", profile="default", pid=99999999,
                                              supervisor="manual-serve")])
    monkeypatch.setattr("hermes_cli.update_inventory.collect_runtime_inventory", lambda: plan)
    monkeypatch.setattr(main, "_pause_windows_gateways_for_update", lambda: token)
    monkeypatch.setattr("atexit.register", lambda *args: None)
    monkeypatch.setattr(main, "_desktop_packaged_executable", lambda root: None)
    monkeypatch.setattr(main, "_desktop_dist_exists", lambda root: False)
    monkeypatch.setattr(update_cmd, "_source_update_channel", lambda args: "main")
    monkeypatch.setattr(update_cmd, "_sweep_bytecode_after_update", lambda branch: None)

    def prepare(selected, *, desktop, after_dependencies=None):
        assert selected == root and desktop is False
        assert (root / "payload.txt").read_text() == "new"
        events.append("prepare")
        # The pre-update snapshot must reach the real cron-loss safety net.
        jobs.write_text('{"jobs": []}', encoding="utf-8")
    monkeypatch.setattr("hermes_cli.source_build.build_update_products", prepare)
    # PM/builds and machine-level repair are independently covered. Keep real
    # config migration, profile env backfill, snapshot recovery and receipts.
    monkeypatch.setattr("hermes_cli.macos_tcc_anchor.ensure_tcc_anchor", lambda: None)
    monkeypatch.setattr(maint, "_print_post_update_notices_and_self_heals", lambda: None)
    monkeypatch.setattr(maint, "_print_bundled_skills_sync_report", lambda: None)
    monkeypatch.setattr("hermes_cli.profiles.seed_profile_skills", lambda *a, **kw: {})
    monkeypatch.setattr(update_cmd, "_reload_config_modules", lambda: None)
    monkeypatch.setattr(update_cmd, "_post_update_sqlite_runtime_status", lambda: (True, None))
    monkeypatch.setattr(fleet_verify, "_print_legacy_units_warning", lambda: None)
    monkeypatch.setattr(maint, "_refresh_dashboard_after_update", lambda **kwargs: None)
    monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [])
    monkeypatch.setattr(fleet_verify, "_collect_fleet_snapshot", lambda *args: [])
    monkeypatch.setattr("hermes_cli.gateway_migrate.maybe_auto_migrate_after_update", lambda: None)

    def resume(received):
        assert received is token
        assert token["resume_needed"], "completion must resume only once"
        token["resume_needed"] = False
        events.append("resume")
    monkeypatch.setattr(main, "_resume_windows_gateways_after_update", resume)
    monkeypatch.setattr(update_cmd, "_write_gateway_update_exit_code", lambda ok: events.append(("marker", ok)))

    def restart(received, gateway_mode):
        assert received.to_dict() == plan.to_dict()
        events.append("restart")
        return fleet._GatewayRestartOutcome(
            incomplete=False, phase_errors=[], pre_restart_gateway_pids=[],
            restarted_services=[], failed_or_stale_units=[], relaunched_profiles=[],
            externally_supervised_profiles=[], killed_pids=set())
    monkeypatch.setattr(update_cmd, "_restart_gateway_fleet_after_update", restart)
    real_finalize = update_receipt.finalize_update_receipt

    def finalize(*args, **kwargs):
        events.append("finalize")
        return real_finalize(*args, **kwargs)
    monkeypatch.setattr(update_receipt, "finalize_update_receipt", finalize)
    yield SimpleNamespace(root=root, active=active, sibling=sibling, jobs=jobs,
                          original_jobs=original_jobs, events=events, token=token, plan=plan)
    update_receipt._current.set(None)


@pytest.mark.parametrize("route", ["direct", "git-failure"])
@pytest.mark.parametrize("gateway_mode", [False, True])
def test_zip_command_migrates_profiles_recovers_snapshot_and_verifies_fleet(
    zip_update, monkeypatch, route, gateway_mode,
):
    state = zip_update
    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_: (route == "direct", ["git"], False))
    monkeypatch.setattr(main, "_warn_orphaned_update_autostashes", lambda *args: None)

    def fail_fetch(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["git", "fetch"])
    monkeypatch.setattr(update_cmd, "_git_run", fail_fetch)
    # Choose the fallback branch without pretending this host is Windows.
    monkeypatch.setattr(update_cmd, "_should_zip_fallback_on_update_error", lambda exc: True)
    update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), gateway_mode)

    for profile in (state.active, state.sibling):
        config = hermes_yaml.safe_load((profile / "config.yaml").read_text())
        assert config["_config_version"] == DEFAULT_CONFIG["_config_version"]
        assert config["model"]["default"] == "retained-model"
    # The backfill seeds the placeholder, never a copy of the default's secrets.
    assert b"EXAMPLE_TOKEN" not in (state.sibling / ".env").read_bytes()
    assert json.loads(state.jobs.read_text()) == state.original_jobs
    assert (state.root / "payload.txt").read_text() == "new"
    for name in ("tools/code.py", "apps/desktop/source.js", "new-entry/data"):
        assert (state.root / name).read_text(encoding="utf-8") == "new"
    for name in ("apps/desktop/release/Hermes.exe", "venv/keep", "node_modules/keep", ".env"):
        assert (state.root / name).read_text(encoding="utf-8") == "retained"
    assert state.events == ["prepare", *([("marker", True)] if gateway_mode else []),
                            "restart", "resume", "finalize"]
    receipt = json.loads((state.active / "logs/update_receipts/latest.json").read_text())
    assert receipt["outcome"] == "success"
    assert receipt["runtime_outcomes"][0]["outcome"] == "restarted"
    assert update_receipt._current.get() is None
    assert state.token["resume_needed"] is False
    assert not _swap_leftovers(state.root)


@pytest.mark.parametrize("verdict", ["healthy", "unsafe-sqlite", "stale-fleet"])
def test_zip_helper_propagates_completion_status_after_real_verification(zip_update, monkeypatch, verdict):
    state = zip_update
    args = SimpleNamespace(branch="main", yes=True, gateway=True)
    plan = update_cmd._begin_update_receipt_and_plan(args)
    snapshot = main._run_pre_update_backup(args)
    if verdict == "unsafe-sqlite":
        monkeypatch.setattr(update_cmd, "_post_update_sqlite_runtime_status", lambda: (
            False, SimpleNamespace(sqlite_version_string="unsafe test runtime")))
    elif verdict == "stale-fleet":
        monkeypatch.setattr(update_cmd, "_surviving_pre_update_serve_runtimes", lambda plan: [
            {"pid": plan.runtimes[0].pid, "profile": "default"}])
    request = update_cmd._source_completion_request(
        update_cmd._resolve_update_options(args, True), plan, snapshot, state.token, False, True)
    # Contract C3: the swapped code is committed, so neither verdict fails the update (was SystemExit(1)).
    assert update_cmd_zip._update_via_zip(args, completion_request=request) is True
    # The gateway watcher hears success for every verdict (was False for unsafe SQLite).
    assert state.events == ["prepare", ("marker", True), "restart", "resume", "finalize"]
    receipt = json.loads((state.active / "logs/update_receipts/latest.json").read_text())
    # Was "partial": a success that names what is still owed.
    assert receipt["outcome"] == "success"
    assert [f["step"] for f in receipt.get("followups", [])] == {
        "healthy": [], "unsafe-sqlite": ["sqlite_runtime"], "stale-fleet": ["gateway_restart"]}[verdict]
    assert receipt["runtime_outcomes"][0]["outcome"] == (
        "unaccounted" if verdict == "stale-fleet" else "restarted")
    assert json.loads(state.jobs.read_text()) == state.original_jobs


@pytest.mark.parametrize("route", ["direct", "git-failure"])
@pytest.mark.parametrize("failure", ["swap", "late-swap", "stage"])
def test_zip_failure_recovers_pause_without_completion_mutations(zip_update, monkeypatch, route, failure):
    import os

    state = zip_update
    before = {profile: (profile / "config.yaml").read_bytes()
              for profile in (state.active, state.sibling)}
    old_project = (state.root / "pyproject.toml").read_bytes()
    original_tree = {p.relative_to(state.root): p.read_bytes()
                     for p in state.root.rglob("*") if p.is_file()}
    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_: (route == "direct", ["git"], False))
    monkeypatch.setattr(main, "_warn_orphaned_update_autostashes", lambda *args: None)
    monkeypatch.setattr(update_cmd, "_should_zip_fallback_on_update_error", lambda exc: True)

    def fail_fetch(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["git", "fetch"])
    monkeypatch.setattr(update_cmd, "_git_run", fail_fetch)
    installed = []
    if failure in {"swap", "late-swap"}:
        def failing_nth_swap(move):  # root files swap by os.replace, directories by os.rename
            def fail_second_swap(src, dst):
                if str(src).endswith(".hermes-update-staging"):
                    installed.append(dst)
                    if len(installed) == (5 if failure == "late-swap" else 2):
                        raise OSError("locked replacement")
                return move(src, dst)
            return fail_second_swap
        monkeypatch.setattr(os, "rename", failing_nth_swap(os.rename))
        monkeypatch.setattr(os, "replace", failing_nth_swap(os.replace))
        expected = SystemExit
    elif failure == "stage":
        import shutil

        copytree = shutil.copytree

        def fail_copy(src, dst, *args, **kwargs):
            if str(dst).endswith(".hermes-update-staging"):
                raise OSError("staging disk full")
            return copytree(src, dst, *args, **kwargs)
        monkeypatch.setattr(shutil, "copytree", fail_copy)
        expected = SystemExit
    with pytest.raises(expected) as raised:
        update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), gateway_mode=True)
    if failure in {"swap", "late-swap"}:
        assert raised.value.code == 1
        assert len(installed) == (5 if failure == "late-swap" else 2)
        assert (state.root / "pyproject.toml").read_bytes() == old_project
        assert (state.root / "payload.txt").read_text() == "old"
    if failure != "preparation":
        assert {p.relative_to(state.root): p.read_bytes() for p in state.root.rglob("*")
                if p.is_file() and p.name != ".hermes-update-zip-swap.lock"} == original_tree
    assert state.events == ["resume"]
    assert state.token["resume_needed"] is False
    assert {profile: (profile / "config.yaml").read_bytes() for profile in before} == before
    assert not (state.sibling / ".env").exists()
    assert json.loads(state.jobs.read_text()) == state.original_jobs
    # The receipt is durable from the start (was: no latest.json at all). This direct
    # ``_cmd_update_impl`` call has no command-boundary finalizer, so it is still the open
    # record of THIS run, never a success.
    latest = state.active / "logs/update_receipts/latest.json"
    assert not latest.exists() or json.loads(latest.read_text())["outcome"] != "success"
    assert not _swap_leftovers(state.root)


@pytest.mark.parametrize("webapp_failed", [True, False])
def test_completion_names_failed_webapp_only_when_it_needs_rebuilding(zip_update, monkeypatch, capsys, webapp_failed):
    from hermes_cli.source_build import ProductBuildError
    from hermes_cli.webapp import WebappBuildError

    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_: (True, ["git"], False))

    def fail_build(*args, **kwargs):
        failures = [("web UI build", RuntimeError("dashboard failed"))]
        if webapp_failed:
            failures.append(("Webapp build", WebappBuildError("renderer failed")))
        raise ProductBuildError(failures)

    monkeypatch.setattr("hermes_cli.source_build.build_update_products", fail_build)
    update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), gateway_mode=True)
    out = capsys.readouterr().out
    lines = out.splitlines()
    at = next(index for index, line in enumerate(lines) if "Update complete!" in line)
    assert "Webapp" not in lines[at]
    if webapp_failed:
        assert lines[at].startswith("⚠")
        assert lines[at - 1].startswith("⚠ Webapp build failed.") and "`hermes webapp`" in lines[at - 1]
        assert out.count("`hermes webapp`") == 1
    else:
        assert lines[at].startswith("✓") and "`hermes webapp`" not in out
    receipt = json.loads((zip_update.active / "logs/update_receipts/latest.json").read_text())
    assert receipt["outcome"] == "success"
    assert [f["step"] for f in receipt["followups"]] == ["build"]


@pytest.mark.parametrize("route", ["direct", "git-failure"])
def test_zip_build_failure_after_swap_is_a_followup(zip_update, monkeypatch, route):
    # Was the "preparation" case above (pm.InstallError propagated): the build runs after the
    # swap committed the new tree, so under contract C3 it is an owed follow-up, not a failure.
    import pm

    state = zip_update
    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_: (route == "direct", ["git"], False))
    monkeypatch.setattr(main, "_warn_orphaned_update_autostashes", lambda *args: None)
    monkeypatch.setattr(update_cmd, "_should_zip_fallback_on_update_error", lambda exc: True)

    def fail_fetch(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["git", "fetch"])
    monkeypatch.setattr(update_cmd, "_git_run", fail_fetch)

    def fail_build(*args, **kwargs):
        assert (state.root / "payload.txt").read_text() == "new"
        raise pm.InstallError("venv", "preparation stopped")
    monkeypatch.setattr("hermes_cli.source_build.build_update_products", fail_build)
    update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), gateway_mode=True)
    assert (state.root / "payload.txt").read_text() == "new"
    receipt = json.loads((state.active / "logs/update_receipts/latest.json").read_text())
    assert receipt["outcome"] == "success"
    assert "build" in [f["step"] for f in receipt["followups"]]
    assert state.token["resume_needed"] is False


@pytest.mark.parametrize("route", ["direct", "git-failure"])
def test_zip_dependency_sync_failure_after_swap_is_a_followup(zip_update, monkeypatch, tmp_path, route):
    # The dropped "preparation" case, restored at the real seam: PM's dependency sync in the
    # completion bootstrap fails AFTER the swap. Was pm.InstallError / exit 1 / no receipt, which
    # the Desktop reads as "still on the previous version" while the tree is new. Contract C3/A6:
    # exit 0, a ``dependencies`` follow-up, the tail obligation armed, nothing of the tail run.
    import pm
    import pm.client
    from hermes_cli import update_completion
    from hermes_cli.venv_sync import completion_pending_path

    state = zip_update
    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_: (route == "direct", ["git"], False))
    monkeypatch.setattr(main, "_warn_orphaned_update_autostashes", lambda *args: None)
    monkeypatch.setattr(update_cmd, "_should_zip_fallback_on_update_error", lambda exc: True)

    def fail_fetch(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["git", "fetch"])
    monkeypatch.setattr(update_cmd, "_git_run", fail_fetch)
    monkeypatch.setattr(pm.client, "ensure_tools_for_sync", lambda: None)

    def fail_sync(*args, **kwargs):
        assert (state.root / "payload.txt").read_text() == "new"
        raise pm.InstallError("venv", "dependency sync stopped")
    monkeypatch.setattr(pm, "sync_venv", fail_sync)

    def bootstrap(request):  # the completion child's first interpreter, in-process
        request = {**request, "bytecode_cache": str(tmp_path / "bytecode")}
        request_path, result_path = tmp_path / "request.json", tmp_path / "result.json"
        update_completion._write_json(request_path, request)
        update_completion._bootstrap(request, request_path, result_path)
        return json.loads(result_path.read_text())
    monkeypatch.setattr(update_cmd, "run_completion", bootstrap)

    update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), gateway_mode=True)

    assert (state.root / "payload.txt").read_text() == "new"
    receipt = json.loads((state.active / "logs/update_receipts/latest.json").read_text())
    assert receipt["outcome"] == "success"
    assert [f["step"] for f in receipt["followups"]] == ["dependencies"]
    assert completion_pending_path(state.root).is_file()  # the next launch syncs and finishes the tail
    assert "prepare" not in state.events  # no build/maintenance ran against stale dependencies
    assert (state.active / ".update_exit_code").read_text() == "0"
    assert "resume" in state.events and state.token["resume_needed"] is False


def test_ctrl_c_after_the_swap_reports_the_new_code_not_a_failure(zip_update, monkeypatch, capsys):
    # Ctrl-C while the completion child runs: run_completion kills the child group and re-raises.
    # The tree is new, so the run is ``interrupted`` (never "failed" / "still on the previous
    # version") and the message says what is owed; a non-zero exit for an interrupt is fine.
    state = zip_update
    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_: (True, ["git"], False))
    monkeypatch.setattr(main, "_warn_orphaned_update_autostashes", lambda *args: None)

    def interrupted(request):
        assert (state.root / "payload.txt").read_text() == "new"
        raise KeyboardInterrupt
    monkeypatch.setattr(update_cmd, "run_completion", interrupted)

    with pytest.raises(SystemExit) as exc:
        update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), gateway_mode=False)

    assert exc.value.code == 130
    assert "Interrupted after the code was updated: the new code is in place" in capsys.readouterr().out
    receipt = json.loads((state.active / "logs/update_receipts/latest.json").read_text())
    assert receipt["outcome"] == "interrupted" and receipt["exit_code"] == 130
    assert (state.root / "payload.txt").read_text() == "new"


@pytest.mark.parametrize("entry", ["payload.txt", "tools"])
def test_zip_recovers_crashed_backup_before_failed_copy_and_retry(zip_update, monkeypatch, entry):
    import shutil

    root = zip_update.root
    target = root / entry
    backup = root / (entry + ".hermes-update-old")
    target.rename(backup)
    leftover = root / (entry + ".hermes-update-staging")
    leftover.write_text("interrupted copy", encoding="utf-8")
    # The file copy is update_cmd_zip's exclusive create (review Z2), no longer shutil.copy2.
    owner, function = (shutil, "copytree") if entry == "tools" else (update_cmd_zip, "_copy_file_exclusive")
    original = getattr(owner, function)

    def fail(src, dst, *args, **kwargs):
        if str(dst) == str(leftover):
            raise OSError("copy refused after crash")
        return original(src, dst, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(owner, function, fail)
        with pytest.raises(SystemExit) as error:
            update_cmd_zip._download_and_swap_zip("main", "local fixture")
        assert error.value.code == 1
    witness = target / "code.py" if entry == "tools" else target
    assert witness.read_text(encoding="utf-8") == ("retained" if entry == "tools" else "old")
    # Nothing journaled the leftover copy: it is kept aside, never deleted (F78).
    kept = root / (leftover.name + ".hermes-update-kept")
    assert _swap_leftovers(root) == [kept] and kept.read_text(encoding="utf-8") == "interrupted copy"
    kept.unlink()
    update_cmd_zip._download_and_swap_zip("main", "local fixture")
    assert witness.read_text(encoding="utf-8") == "new"
    assert not _swap_leftovers(root)


def test_atomic_directory_compat_entrypoint(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    (src / "new").write_text("new", encoding="utf-8")
    (dst / "old").write_text("old", encoding="utf-8")
    update_cmd_zip._atomic_replace_dir(str(src), str(dst))
    assert {p.name for p in dst.iterdir()} == {"new"}
    assert (dst / "new").read_text(encoding="utf-8") == "new"
    assert not _swap_leftovers(tmp_path)


def test_zip_refuses_non_main_before_transport(zip_update, monkeypatch, capsys):
    monkeypatch.setattr('urllib.request.urlretrieve', lambda *_: pytest.fail('unsupported branch downloaded'))
    before = (zip_update.root / 'payload.txt').read_bytes()
    with pytest.raises(SystemExit) as error:
        update_cmd_zip._update_via_zip(SimpleNamespace(branch='feature'), completion_request={})
    assert error.value.code == 1
    assert '--branch=feature is not supported' in capsys.readouterr().out
    assert (zip_update.root / 'payload.txt').read_bytes() == before


@pytest.mark.parametrize("windows,folder,executable", [(True, "Scripts", "python.exe"), (False, "bin", "python")])
def test_venv_layout_explicit_and_native(tmp_path, windows, folder, executable):
    import os
    from pm.environments import venv_bin_dir, venv_python

    assert venv_bin_dir(tmp_path, windows=windows) == tmp_path / folder
    assert venv_python(str(tmp_path), windows=windows) == tmp_path / folder / executable
    if windows == (os.name == "nt"):
        assert venv_python(tmp_path) == tmp_path / folder / executable


@pytest.mark.platforms("macos")
@pytest.mark.parametrize(("mechanism", "rebuilt"), [("self", True), ("electron-updater", False)])
def test_installed_app_without_a_checkout_build_is_still_rebuilt(zip_update, monkeypatch, tmp_path, mechanism, rebuilt):
    """#52339: an installed Hermes.app only ``hermes update`` refreshes needs a Desktop build even
    when release/ is gone, or it never gets newer. A self-updating release is not ours to rebuild."""
    installed = tmp_path / "Applications" / "Hermes.app"
    (installed / "Contents" / "Resources").mkdir(parents=True)
    (installed / "Contents" / "Resources" / "install-stamp.json").write_text(
        json.dumps({"updateMechanism": mechanism}), encoding="utf-8")
    monkeypatch.setattr("hermes_cli.gui_uninstall.packaged_gui_app_paths", lambda: [installed])
    # The checkout under the default Hermes home is the one an installed app runs.
    (tmp_path / "default-home").mkdir()
    (tmp_path / "default-home" / "hermes-agent").symlink_to(zip_update.root)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda **kw: tmp_path / "default-home")
    built = []
    monkeypatch.setattr("hermes_cli.source_build.build_update_products",
                        lambda selected, *, desktop, after_dependencies=None: built.append(desktop))
    monkeypatch.setattr(update_cmd, "_prepare_git_command", lambda **_: (True, ["git"], False))
    monkeypatch.setattr(main, "_warn_orphaned_update_autostashes", lambda *args: None)

    update_cmd._cmd_update_impl(SimpleNamespace(branch="main", yes=True), False)

    assert built == [rebuilt]


def test_unpinned_zip_update_owes_the_restart_for_the_archive_commit(tmp_path, monkeypatch):
    """A branch ZIP (no target SHA) still names its commit: GitHub archives carry it as the ZIP comment
    (``git archive``). The restart debt and the completion are armed for that commit, never for ''."""
    from hermes_cli import update_cmd_commit

    sha = "8192da90e0afb20010a1c2f5da83db305d05ac5a"
    root = tmp_path / "checkout"
    root.mkdir()
    (root / "payload.txt").write_text("old", encoding="utf-8")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("hermes-agent-main/payload.txt", "new")
        out.comment = sha.encode()
    monkeypatch.setattr("urllib.request.urlretrieve", lambda url, dst: urlretrieve(archive.as_uri(), dst))
    monkeypatch.setattr(main, "PROJECT_ROOT", root)
    monkeypatch.setattr(update_cmd_zip, "_abort_zip_update_if_dirty_tree", lambda: None)
    armed, completed = [], []
    monkeypatch.setattr(update_cmd_commit, "arm_commit_obligations", lambda _root, expected: armed.append(expected))
    monkeypatch.setattr(update_cmd, "_complete_source_update", lambda request: completed.append(dict(request)))
    update_cmd_zip._update_via_zip(SimpleNamespace(branch="main"), completion_request={})
    assert (root / "payload.txt").read_text(encoding="utf-8-sig") == "new"
    assert armed == [sha]
    assert [request["expected_sha"] for request in completed] == [sha]


@pytest.mark.parametrize(("comment", "pinned"), [
    (b"", None), (b"main", None), (b"a" * 40, "c" * 40), (b"", "c" * 40)])
def test_a_zip_that_does_not_name_its_commit_is_refused_before_the_swap(tmp_path, monkeypatch, comment, pinned):
    """S4: the installed identity must come from the downloaded bytes (``git archive``'s ZIP comment).
    No comment, a malformed one, or one naming another commit than the pinned target: no live rename,
    no obligation armed, never an empty durable SHA."""
    from hermes_cli import update_cmd_commit

    root = tmp_path / "checkout"
    root.mkdir()
    (root / "payload.txt").write_text("old", encoding="utf-8")
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as out:
        out.writestr("hermes-agent-main/payload.txt", "new")
        out.comment = comment
    monkeypatch.setattr("urllib.request.urlretrieve", lambda url, dst: urlretrieve(archive.as_uri(), dst))
    monkeypatch.setattr(main, "PROJECT_ROOT", root)
    armed = []
    monkeypatch.setattr(update_cmd_commit, "arm_commit_obligations", lambda _root, expected: armed.append(expected))
    with pytest.raises(SystemExit) as error:
        update_cmd_zip._download_and_swap_zip("main", "local fixture", pinned)
    assert error.value.code == 1
    assert (root / "payload.txt").read_text(encoding="utf-8") == "old"
    assert armed == []
