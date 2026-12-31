"""A checkout transition must not finish in the old interpreter's module graph."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

import pytest

from hermes_cli import update_completion


@pytest.fixture
def transition(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    package = root / "hermes_cli"
    package.mkdir()
    (package / "__init__.py").write_text("")
    pm_package = root / "pm"
    pm_package.mkdir()
    (pm_package / "__init__.py").write_text("OLD_API = True\n")

    def git(*args):
        return subprocess.run(["git", *args], cwd=root, text=True, capture_output=True, check=True).stdout.strip()

    git("init", "-b", "main")
    git("config", "user.name", "Completion test")
    git("config", "user.email", "completion@example.invalid")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-m", "old incompatible runtime")
    old = git("rev-parse", "HEAD")
    # Deliberately incompatible: a cached OLD_API-only PM cannot prepare this tree.
    (root / "pm/__init__.py").write_text(
        "from hermes_cli.probe import event\n"
        "def sync_venv(extras, *, explicit, project_root, evict_incompatible_plugins):\n"
        "    assert explicit and evict_incompatible_plugins\n"
        "    event('prepare')\n"
    )
    (root / "pm/receipt.py").write_text(
        "from contextlib import nullcontext\n"
        "worker_context = lambda update_id: nullcontext()\n"
        "last_for_update = lambda update_id: {'update_id': update_id, 'outcome': 'success'}\n"
        "def accept_worker_receipt(data, update_id):\n"
        "    assert data['update_id'] == update_id\n"
    )
    (root / "pm/client.py").write_text(
        "from hermes_cli.probe import event\n"
        "ensure_tools_for_sync = lambda *, verify=False: event('tools')\n"
    )
    # A tree that already has PM facts: nothing to carry from a pre-PM venv.
    (root / "pm/extras.py").write_text("first_generation_selection = lambda root: None\n")
    (package / "probe.py").write_text(
        "import json, os, pathlib, sys\n"
        "def event(name, **values):\n"
        "    with pathlib.Path('events.jsonl').open('a') as f:\n"
        "        f.write(json.dumps(dict(name=name, pid=os.getpid(), python=sys.executable, **values)) + '\\n')\n"
    )
    selected = tmp_path / "selected-python"
    venv.EnvBuilder(with_pip=False).create(selected)
    selected_python = selected / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    (pm_package / "environments.py").write_text(
        "import os, sys\n"
        "from pathlib import Path\n"
        "selected_venv = lambda root: Path(sys.executable).parent.parent\n"
        f"project_python = lambda root: Path({str(selected_python)!r})\n"
        "activation_environment = lambda root: {**os.environ, 'PYTHONPATH': str(root)}\n"
        "def activate_dependencies(root):\n"
        "    from hermes_cli.probe import event\n"
        "    event('activate')\n"
    )
    (root / "hermes_constants.py").write_text(
        # source_completion's update lock resolves the process home through
        # hermes_constants (never a profile override), like the Rust updater does.
        "import os\n"
        "from pathlib import Path\n"
        "def get_process_hermes_home():\n"
        "    return Path(os.environ['HERMES_HOME'])\n"
    )
    (package / "venv_sync.py").write_text(
        "from hermes_cli.probe import event\n"
        "publish_launchers = lambda root: event('launchers')\n"
        "collect_superseded_generations = lambda root: event('collect')\n"
        "record_failed_sync = lambda root: event('sync_failed')\n"
        "refuse_foreign_owned_venv = lambda root: None\n"
        "from pathlib import Path\n"
        "import os\n"
        "def arm_completion(root):\n"
        "    path = Path(os.environ['HERMES_HOME']) / 'completion-pending'\n"
        "    path.write_text('owed')\n"
        "    return path\n"
        "def clear_completion(root):\n"
        "    (Path(os.environ['HERMES_HOME']) / 'completion-pending').unlink()\n"
    )
    (package / "source_build.py").write_text(
        "from hermes_cli.probe import event\n"
        "def build_update_products(root, *, desktop, after_dependencies=None):\n"
        "    after_dependencies()\n"
        "    event('build', desktop=desktop)\n"
    )
    (package / "update_launch_files.py").write_text(
        "from hermes_cli.probe import event\n"
        "def refresh_launch_files(): event('launch_files')\n"
    )
    (package / "source_stamp.py").write_text(
        "from hermes_cli.probe import event\n"
        "write_source_stamp = lambda root: event('stamp')\n"
    )
    # The shared completion tail is part of the NEW tree the child runs from, and so are the
    # modules its imports reach: update_lock (the tail claims the shared update lock) and
    # _subprocess_compat (it exposes PM's git for the builds) — neither exists in the OLD
    # tree, and a bare copy of source_completion.py would die on ModuleNotFoundError.
    shutil.copy2(Path(update_completion.__file__).with_name("source_completion.py"),
                 package / "source_completion.py")
    shutil.copy2(Path(update_completion.__file__).with_name("update_lock.py"),
                 package / "update_lock.py")
    shutil.copy2(Path(update_completion.__file__).with_name("_startup_fast.py"), package / "_startup_fast.py")
    shutil.copy2(Path(update_completion.__file__).with_name("_subprocess_compat.py"),
                 package / "_subprocess_compat.py")
    shutil.copytree(Path(update_completion.__file__).parents[1] / "hermes_agent", root / "hermes_agent",
                    ignore=shutil.ignore_patterns("__pycache__"))
    # The Windows join path (update_lock._pid_alive -> _early_recovery._pid_is_running) runs in
    # the -I -S prepared child, where psutil is unavailable; without this the joiner counts the
    # live owner as exited and refuses its own update tree's tail.
    shutil.copy2(Path(update_completion.__file__).with_name("_early_recovery.py"),
                 package / "_early_recovery.py")
    (package / "gitlock.py").write_text(
        "from hermes_cli.probe import event\n"
        "convert_treeless_checkout_first = lambda root: event('convert')\n"
    )
    (package / "main.py").write_text("")
    (package / "update_cmd_config.py").write_text("_LAST_SIBLING_SNAPSHOTS = {}\n")
    (package / "update_cmd_posix_pause.py").write_text(
        "adopt_left_pending = lambda token: None\n"
        "adopt_kept_live_isolated = lambda token: None\n"
    )
    (package / "update_inventory.py").write_text(
        "from types import SimpleNamespace\nRuntimeRecord = UpdatePlan = SimpleNamespace\n"
    )
    (package / "update_cmd_maint.py").write_text(
        "from hermes_cli.probe import event\n"
        "def _run_post_update_maintenance(**kwargs):\n"
        "    from hermes_cli.update_cmd_config import _LAST_SIBLING_SNAPSHOTS\n"
        "    event('maintenance', snapshots=_LAST_SIBLING_SNAPSHOTS, **kwargs)\n"
        "    return True\n"
    )
    (package / "update_cmd.py").write_text(
        "from hermes_cli.probe import event\n"
        "_invalidate_update_cache = lambda: event('cache')\n"
        "_sweep_bytecode_after_update = lambda branch, *, bytecode_ready=False: event('bytecode', bytecode_ready=bytecode_ready)\n"
        "_write_fleet_restart_pending_marker = lambda **kw: event('pending')\n"
        "_write_gateway_update_exit_code = lambda ok: event('exit_marker', ok=ok)\n"
        "_fleet_restart_skip_reason = lambda plan: None\n"
        "def _restart_gateway_fleet_after_update(plan, gateway_mode):\n"
        "    event('restart', profiles=[r.profile for r in plan.runtimes])\n"
        "    return object()\n"
        "def _resume_windows_gateways_and_merge_outcome(out, token, gateway_mode):\n"
        "    token['resume_needed'] = False\n"
        "    event('resume')\n"
        "def _resume_windows_gateways_after_update(token):\n"
        "    if token and token.get('resume_needed'):\n"
        "        token['resume_needed'] = False\n"
        "        event('emergency_resume')\n"
        "def _verify_fleet_after_update(out, **kw):\n"
        "    from hermes_cli.update_receipt import finalize_pending_update_receipt\n"
        "    event('verify')\n"
        "    finalize_pending_update_receipt(0, 'verified')\n"
    )
    (package / "update_receipt.py").write_text(
        "import contextvars, json, os, pathlib\n"
        "_current = contextvars.ContextVar('receipt', default=None)\n"
        "class UpdateReceipt: pass\n"
        "def record_stage(*args, **kwargs): pass\n"
        "def record_build_stage(*args, **kwargs): pass\n"
        "def record_skip(*args, **kwargs): pass\n"
        "TAIL_FOLLOWUPS = frozenset({'dependencies', 'launchers', 'build', 'maintenance', 'profile_sync',\n"
        "                            'config_migration', 'completion'})\n"
        "finalized_receipt = lambda update_id: None\n"
        "def record_followup(step, reason, **kwargs):\n"
        "    print(f'  ⚠ Update follow-up {step!r} did not finish: {reason}')\n"
        "    r = _current.get()\n"
        "    if r is not None: r.data.setdefault('followups', []).append({'step': step, 'reason': reason})\n"
        "def amend_terminal_followup(*args): pass\n"
        "def record_user_action(*args): pass\n"
        "def _receipt_dir():\n"
        "    return pathlib.Path(os.environ['HERMES_HOME']) / 'logs/update_receipts'\n"
        "def read_run_record(update_id):\n"
        "    for path in _receipt_dir().glob(f'update_*_{update_id}.json'):\n"
        "        return path, json.loads(path.read_text(encoding='utf-8-sig'))\n"
        "def finalize_pending_update_receipt(code, reason):\n"
        "    r = _current.get()\n"
        "    if r is None: return\n"
        "    r.data.update(exit_code=code, outcome='success' if code == 0 else 'failed', finished_at='now')\n"
        "    path = pathlib.Path(os.environ['HERMES_HOME']) / 'logs/update_receipts'\n"
        "    path.mkdir(parents=True, exist_ok=True)\n"
        "    path = path / ('update_test_' + r.correlation_id + '.json')\n"
        "    path.write_text(json.dumps(r.data, ensure_ascii=False), encoding=r.data.get('encoding', 'utf-8'))\n"
        "    _current.set(None)\n"
        "    return path\n"
    )
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-m", "new incompatible runtime")
    new = git("rev-parse", "HEAD")
    request = {
        "schema": 1, "source": str(root), "home": str(home), "branch": "main",
        "desktop": True, "assume_yes": True, "gateway_mode": True,
        "pre_update_version": "old", "snapshot_id": "active-before",
        "sibling_snapshots": {"work": "work-before"},
        "plan": {"runtimes": [{"kind": "gateway", "profile": "work"}]},
        "receipt": {"update_id": "b" * 32, "outcome": "running", "steps": []},
        "windows_resume": {"resume_needed": True, "profiles": {"work": [123]}},
    }
    return root, git, old, new, request


@pytest.mark.parametrize("bom_boundary", [None, "request", "receipt"])
def test_old_process_new_git_tree_completes_in_fresh_python(transition, tmp_path, bom_boundary):
    from hermes_cli import update_completion

    root, git, old, new, request = transition
    request["pre_update_version"] = "日本 café"
    if bom_boundary == "receipt":
        request["receipt"]["encoding"] = "utf-8-sig"
    # Copy executable code, not its text shape: the process exercises the real transport.
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-m", "completion entrypoint")
    new = git("rev-parse", "HEAD")
    git("checkout", old)
    driver = (
        "import importlib.util, json, os, subprocess, sys\n"
        "spec = importlib.util.spec_from_file_location('transport', sys.argv[1])\n"
        "transport = importlib.util.module_from_spec(spec); spec.loader.exec_module(transport)\n"
        f"if {bom_boundary == 'request'!r}:\n"
        "    transport._write_json = lambda path, data: path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8-sig')\n"
        "import pm\nassert pm.OLD_API\n"
        "subprocess.run(['git', 'checkout', sys.argv[2]], check=True)\n"
        "result = transport.run_completion(json.loads(sys.argv[3]))\n"
        "assert pm.OLD_API, 'transport mutated old module graph'\n"
        "print('RESULT=' + json.dumps(result))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", driver, update_completion.__file__, new, json.dumps(request)],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root), "HERMES_HOME": request["home"]},
        capture_output=True, text=True, timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    response = json.loads(result.stdout.split("RESULT=")[1])
    assert response["exit_code"] == 0
    assert response["receipt"]["update_id"] == request["receipt"]["update_id"]
    assert response["windows_resume"]["resume_needed"] is False
    assert not (Path(request["home"]) / "completion-pending").exists()
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    by_name = {event["name"]: event for event in events}
    assert by_name["activate"]["pid"] == by_name["build"]["pid"]
    assert by_name["prepare"]["pid"] != by_name["build"]["pid"]
    # A treeless checkout converts before the dependency work, where a pre-fix Desktop's history
    # walks filled disks (#129514).
    names = [e["name"] for e in events]
    assert by_name["convert"]["pid"] == by_name["prepare"]["pid"] and names.index("convert") < names.index("tools")
    assert Path(by_name["build"]["python"]).is_relative_to(root.parent / "selected-python")
    assert by_name["build"]["pid"] == by_name["maintenance"]["pid"] == by_name["restart"]["pid"]
    assert by_name["maintenance"]["snapshots"] == {"work": "work-before"}
    assert by_name["maintenance"]["pre_update_snapshot_id"] == "active-before"
    assert by_name["maintenance"]["pre_update_version"] == "日本 café"
    assert by_name["restart"]["profiles"] == ["work"]
    assert [e["name"] for e in events].index("exit_marker") < [e["name"] for e in events].index("restart")


def _run_cmd_update(monkeypatch, request, capsys):
    """``hermes update --gateway`` whose impl hands this request to the real post-commit completion."""
    from types import SimpleNamespace
    from hermes_cli import main, update_cmd, update_receipt

    monkeypatch.setenv("HERMES_HOME", request["home"])
    monkeypatch.setattr(main, "_update_preflight_handled", lambda args: False)
    monkeypatch.setattr(main, "_install_hangup_protection", lambda **kw: None)
    monkeypatch.setattr(main, "_finalize_update_output", lambda state: None)

    def complete(args, gateway_mode):
        update_receipt.begin_update_receipt()
        request["receipt"] = update_receipt._current.get().data
        update_cmd._complete_source_update(request)

    monkeypatch.setattr(update_cmd, "_cmd_update_impl", complete)
    try:
        main.cmd_update(SimpleNamespace(gateway=True))
        code = 0
    except SystemExit as exc:
        code = exc.code
    return code, update_receipt.read_latest_receipt(), capsys.readouterr().out


@pytest.mark.parametrize("code", [0, 23, -9])
def test_missing_child_result_is_an_owed_completion_and_releases_lock(transition, monkeypatch, capsys, code):
    """Review P2 (invariant 3): the tree already moved, so a completion that died without a result
    (exit 0/23 with no answer, SIGKILL/OOM) is an owed ``completion`` follow-up, never "Update failed".

    Was exit ``code or 1``, receipt ``failed``, ``.update_exit_code`` 1 and the paused gateways left
    paused: that pinned the failure invariant 3 forbids.
    """
    from hermes_cli import update_lock

    root, _git, _old, _new, request = transition
    die = f"os._exit({code})" if code >= 0 else "os.kill(os.getpid(), 9)"
    (root / "hermes_cli/update_completion.py").write_text(f"import os\n{die}\n", encoding="utf-8")
    exit_code, receipt, out = _run_cmd_update(monkeypatch, request, capsys)
    assert exit_code == 0, out
    assert receipt["update_id"] == request["receipt"]["update_id"]
    assert receipt["outcome"] == "success"
    assert receipt["exit_code"] == 0
    assert [row["step"] for row in receipt["followups"]] == ["completion"]
    assert "Update failed" not in out
    # The Desktop hand-off scripts must not read this as a plain "Update complete." (review P4).
    assert "Desktop app build owed: the update completion did not finish" in out
    # This process resumes what the lost child never did, and the gateway watcher hears success.
    assert request["windows_resume"]["resume_needed"] is False
    assert (Path(request["home"]) / ".update_exit_code").read_text(encoding="utf-8-sig").strip() == "0"
    lock = update_lock.UpdateLock()
    assert lock.acquire()
    lock.release()


def test_completion_spawn_failure_after_commit_is_owed(transition, monkeypatch, capsys):
    """Review P2: an OSError while starting the completion (temporary directory, request file,
    Popen) after the commit point is the same owed ``completion`` follow-up and exit 0."""
    import tempfile

    _root, _git, _old, _new, request = transition

    def no_temporary_directory(*args, **kwargs):
        raise FileNotFoundError(2, "No usable temporary directory found")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", no_temporary_directory)
    exit_code, receipt, out = _run_cmd_update(monkeypatch, request, capsys)
    assert exit_code == 0, out
    assert receipt["outcome"] == "success"
    assert [row["step"] for row in receipt["followups"]] == ["completion"]
    assert "No usable temporary directory" in receipt["followups"][0]["reason"]
    assert (Path(request["home"]) / ".update_exit_code").read_text(encoding="utf-8-sig").strip() == "0"


def test_lost_completion_with_parked_local_changes_stays_partial(transition, monkeypatch, capsys):
    """The one documented exception survives the owed path: parked user changes still exit 1."""
    from hermes_cli import update_cmd

    root, _git, _old, _new, request = transition
    (root / "hermes_cli/update_completion.py").write_text("import os\nos._exit(0)\n", encoding="utf-8")
    notice = "⚠ Your local changes are parked in stash@{0}; re-apply them by hand."
    monkeypatch.setattr(update_cmd, "_unrestored_autostash_notice", lambda: notice)
    exit_code, receipt, out = _run_cmd_update(monkeypatch, request, capsys)
    assert exit_code == 1, out
    assert receipt["outcome"] == "partial"
    assert [row["step"] for row in receipt["followups"]] == ["completion"]
    assert notice in out


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("never_built", ["dependencies", "refused", "died"])
@pytest.mark.parametrize("desktop", [True, False])
def test_desktop_build_that_never_ran_is_named_for_the_handoff(transition, capsys, never_built, desktop):
    """Review P4 (F6): the hand-off scripts read ``Desktop app build owed:`` to tell the user the app is
    stale. The builder prints it only when the build fails; a run whose build never ran (dependency
    sync failed, the tail refused by the update lock, the prepared child died) must print it too."""
    scripts = Path(update_completion.__file__).parents[1] / "scripts/desktop-update"
    for script in ("posix.sh", "windows.ps1"):  # the exact prefix the hand-off scripts match
        assert "Desktop app build owed: " in (scripts / script).read_text(encoding="utf-8-sig")
    assert update_completion.DESKTOP_BUILD_OWED == "Desktop app build owed:"
    root, _git, _old, _new, request = transition
    request["desktop"] = desktop
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    if never_built == "dependencies":
        (root / "pm/__init__.py").write_text("def sync_venv(*a, **kw): raise RuntimeError('dependency refused')\n",
                                            encoding="utf-8")
    elif never_built == "refused":
        (root / "hermes_cli/source_completion.py").write_text(
            "def complete_source_checkout(*args, **kwargs):\n"
            "    raise RuntimeError('an update is still running (pid 1); wait for it to exit')\n", encoding="utf-8")
    else:
        (root / "hermes_cli/source_completion.py").write_text(
            "import os\n"
            "def complete_source_checkout(*args, **kwargs): os.kill(os.getpid(), 9)  # posix-only test\n",
            encoding="utf-8")
    result = update_completion.run_completion(request)
    out = capsys.readouterr().out
    assert result["exit_code"] == 0, out
    owed = [line.strip() for line in out.splitlines() if line.strip().startswith("Desktop app build owed: ")]
    assert len(owed) == (1 if desktop else 0), out


def test_unwritable_gateway_status_never_fails_a_settled_commit(tmp_path, monkeypatch):
    """Review P1: the bootstrap's gateway status write is best effort, like
    ``_write_gateway_update_exit_code``; the committed run still answers its result with exit 0."""
    from hermes_cli import venv_sync

    monkeypatch.setattr(venv_sync, "arm_completion", lambda root: None)
    receipt = {"update_id": "u1", "outcome": "success", "finished_at": "now"}
    monkeypatch.setattr(update_completion, "_read_terminal_receipt", lambda request: receipt)
    home = tmp_path / "home-is-a-file"
    home.write_text("x", encoding="utf-8")
    result = tmp_path / "result.json"
    request = {"source": str(tmp_path), "receipt": {"update_id": "u1"}, "gateway_mode": True,
               "home": str(home), "pm_receipt": None}
    assert update_completion._settle_after_commit(request, result, "dependencies", "pip failed") == 0
    answer = json.loads(result.read_text(encoding="utf-8-sig"))
    assert answer["exit_code"] == 0 and answer["receipt"] == receipt


@pytest.mark.parametrize("cleanup_failure", [None, "kill", "wait"])
def test_interrupt_after_child_success_demotes_gateway_marker_at_boundary(transition, monkeypatch, cleanup_failure):
    import io
    from types import SimpleNamespace
    from hermes_cli import main, update_cmd, update_lock, update_receipt

    root, _git, _old, _new, request = transition
    marker = Path(request["home"]) / ".update_exit_code"
    (root / "hermes_cli/update_completion.py").write_text(
        "import os, pathlib, time\n"
        "(pathlib.Path(os.environ['HERMES_HOME']) / '.update_exit_code').write_text('0\\n')\n"
        "print('SUCCESS_PUBLISHED', flush=True)\n"
        "time.sleep(30)\n"
    )
    monkeypatch.setenv("HERMES_HOME", request["home"])
    monkeypatch.setattr(main, "_update_preflight_handled", lambda args: False)
    monkeypatch.setattr(main, "_install_hangup_protection", lambda **kw: None)
    monkeypatch.setattr(main, "_finalize_update_output", lambda state: None)
    interrupted = False
    cleanup_error = (OSError("retained-handle kill failed") if cleanup_failure == "kill"
                     else subprocess.TimeoutExpired("completion", 5))
    waits = []
    children = []
    popen = subprocess.Popen

    def capture_child(*args, **kwargs):
        proc = popen(*args, **kwargs)
        # Hook the completion child itself: arming the host obligation may probe the checkout
        # identity through git first (#125952), and that probe is not the process under test.
        if not children and str(root / "hermes_cli/update_completion.py") in args[0]:
            children.append(proc)
            wait = proc.wait
            kill = proc.kill

            def cleanup_kill():
                kill()
                if cleanup_failure == "kill":
                    raise cleanup_error

            def cleanup_wait(timeout=None):
                waits.append(timeout)
                # Inject faults after real cleanup so a regression cannot leak the child.
                result = wait(timeout=5)
                if cleanup_failure == "wait":
                    raise cleanup_error
                return result

            monkeypatch.setattr(proc, "kill", cleanup_kill)
            monkeypatch.setattr(proc, "wait", cleanup_wait)
        return proc

    class Interrupt(io.StringIO):
        def write(self, value):
            nonlocal interrupted
            result = super().write(value)
            if not interrupted and "SUCCESS_PUBLISHED" in self.getvalue():
                assert marker.read_text().strip() == "0"
                interrupted = True
                raise KeyboardInterrupt()
            return result

    def complete(args, gateway_mode):
        update_receipt.begin_update_receipt()
        request["receipt"] = update_receipt._current.get().data
        monkeypatch.setattr(subprocess, "Popen", capture_child)
        update_cmd._complete_source_update(request)

    stdout = Interrupt()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(update_cmd, "_cmd_update_impl", complete)
    # Was KeyboardInterrupt + a ``failed`` receipt: Ctrl-C after the commit point is an interrupt
    # (exit 130), and the receipt keeps the truth the child already wrote (C3, item 5).
    with pytest.raises(SystemExit) as error:
        main.cmd_update(SimpleNamespace(gateway=True))
    assert error.value.code == 130
    assert interrupted, "child never published success before cancellation"
    assert children[0].poll() is not None
    assert children[0].stdout.closed
    assert waits and all(timeout is not None and timeout > 0 for timeout in waits)
    assert isinstance(error.value.__cause__, KeyboardInterrupt)
    if cleanup_failure:
        assert error.value.__cause__.__cause__ is cleanup_error
    assert "Interrupted after the code was updated" in stdout.getvalue()
    receipt = update_receipt.read_latest_receipt()
    assert receipt["update_id"] == request["receipt"]["update_id"]
    assert receipt["outcome"] == "interrupted"  # the child was stopped before it closed the run
    assert receipt["exit_code"] == 130
    assert receipt["stop_reason"].startswith("KeyboardInterrupt:")
    # The gateway watcher still hears the interrupt (a non-zero exit is fine for Ctrl-C).
    assert marker.read_text().strip() == "1"
    lock = update_lock.UpdateLock()
    assert lock.acquire()
    lock.release()


@pytest.mark.platforms("posix")
def test_killed_selected_python_returns_signal_exit_status(transition):
    from hermes_cli import update_completion

    root, _git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    (root / "hermes_cli/source_build.py").write_text(
        "import os, signal\n"
        "def build_update_products(*a, **kw): os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    result = update_completion.run_completion(request)
    # Was 137: the tree already moved, so a prepared child that dies without a result is an owed
    # ``completion`` follow-up (C3/A6), the tail obligation armed for the next launch.
    assert result["exit_code"] == 0
    assert result["receipt"]["outcome"] == "success"
    assert [f["step"] for f in result["receipt"]["followups"]] == ["completion"]
    assert "exited 137" in result["receipt"]["followups"][0]["reason"]
    assert result["pm_receipt"]["update_id"] == request["receipt"]["update_id"]


def test_failed_build_after_commit_is_a_followup_and_later_steps_still_run(transition):
    """Contract C3: the code is committed, so a failed product build cannot fail the update."""
    from hermes_cli import update_completion

    root, _git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    (root / "hermes_cli/source_build.py").write_text(
        "import subprocess\n"
        "def build_update_products(*a, **kw): raise subprocess.CalledProcessError(23, ['builder'])\n"
    )
    result = update_completion.run_completion(request)
    # Was 23 / "failed": a post-commit build failure exits 0 with a success receipt.
    assert result["exit_code"] == 0
    assert result["receipt"]["outcome"] == "success"
    # The failure is not silent: it is a named receipt follow-up.
    assert [f["step"] for f in result["receipt"]["followups"]] == ["build"]
    # The tail obligation stays armed so the next launch / `hermes update` rebuilds.
    assert (Path(request["home"]) / "completion-pending").read_text() == "owed"
    events = [json.loads(line)["name"] for line in (root / "events.jsonl").read_text().splitlines()]
    # Was "not in": the failed build no longer skips maintenance (config migration) ...
    assert "maintenance" in events
    # ... nor the gateway restart and its verification.
    assert "restart" in events and "verify" in events
    # The tail was not complete, so the install stamp is not written.
    assert "stamp" not in events
    # The gateway watcher hears success: the code it runs is the committed code.
    assert {"name": "exit_marker", "ok": True}.items() <= next(
        json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()
        if json.loads(line)["name"] == "exit_marker").items()


def test_prepare_failure_preserves_correlated_pm_receipt(transition):
    from hermes_cli import update_completion

    root, _git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    (root / "pm/__init__.py").write_text(
        "def sync_venv(*a, **kw): raise RuntimeError('dependency refused')\n"
    )
    with (root / "pm/receipt.py").open("a") as stream:
        stream.write("last_for_update = lambda update_id: {'update_id': update_id, 'outcome': 'refused', 'refusal': {'reason': 'dependency refused'}}\n")
    result = update_completion.run_completion(request)
    # Was exit 1 / no receipt: the dependency sync runs after the tree moved, so its failure is a
    # ``dependencies`` follow-up (A6) with the tail obligation armed — and the correlated pm
    # refusal still travels back for the receipt.
    assert result["exit_code"] == 0
    assert result["receipt"]["outcome"] == "success"
    assert [f["step"] for f in result["receipt"]["followups"]] == ["dependencies"]
    assert "dependency refused" in result["receipt"]["followups"][0]["reason"]
    assert (Path(request["home"]) / "completion-pending").read_text() == "owed"
    assert result["pm_receipt"] == {"update_id": request["receipt"]["update_id"], "outcome": "refused",
                                    "refusal": {"reason": "dependency refused"}}


def test_bootstrap_does_not_initialize_old_site_packages(transition, tmp_path, monkeypatch):
    from hermes_cli import update_completion

    root, _git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    obsolete = tmp_path / "obsolete-python"
    venv.EnvBuilder(with_pip=False).create(obsolete)
    site = obsolete / ("Lib/site-packages" if os.name == "nt" else
                       f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
    trap = tmp_path / "old-site-loaded"
    (site / "application.pth").write_text(f"import pathlib; pathlib.Path({str(trap)!r}).touch()\n")
    monkeypatch.setattr(sys, "executable", str(obsolete / ("Scripts/python.exe" if os.name == "nt" else "bin/python")))
    result = update_completion.run_completion(request)
    assert result["exit_code"] == 0
    assert not trap.exists(), "preparation initialized the old application's .pth graph"


@pytest.mark.parametrize("stage", ["prepare", "selected"])
def test_progress_is_forwarded_before_held_stage_is_released(transition, monkeypatch, stage):
    import io
    import threading
    from hermes_cli import update_completion

    root, _git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    release = root / "release"
    released = root / "released"
    held_body = (
        "    print('STAGE_READY')\n"  # Deliberately no flush: -I ignores PYTHONUNBUFFERED.
        "    deadline = time.monotonic() + 20\n"
        "    while not Path('release').exists():\n"
        "        if time.monotonic() >= deadline: raise TimeoutError('stage was not released')\n"
        "        time.sleep(0.02)\n"
        "    Path('released').touch()\n"
    )
    module, definition = (
        ("pm/__init__.py", "def sync_venv(*a, **kw):\n") if stage == "prepare" else
        ("hermes_cli/source_build.py", "def build_update_products(*a, **kw):\n")
    )
    (root / module).write_text("import time\nfrom pathlib import Path\n" + definition + held_body)
    observed = threading.Event()

    class Output(io.StringIO):
        def write(self, value):
            result = super().write(value)
            if "STAGE_READY" in self.getvalue():
                observed.set()
            return result

    output = Output()
    monkeypatch.setattr(sys, "stdout", output)
    responses, errors = [], []

    def run():
        try:
            responses.append(update_completion.run_completion(request))
        except BaseException as exc:
            errors.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    try:
        assert observed.wait(10), f"{stage} progress remained buffered: {output.getvalue()}"
        assert worker.is_alive(), "completion finished instead of waiting for release"
        assert not released.exists(), "stage passed its gate before progress was observed"
    finally:
        release.touch()
        worker.join(timeout=30)
    assert not worker.is_alive(), "completion did not stop after release"
    assert not errors
    assert released.exists()
    assert responses[0]["exit_code"] == 0


@pytest.mark.platforms("posix")
def test_interactive_configuration_keeps_terminal_input(transition):
    import pty
    import select
    import signal
    import time
    from hermes_cli import update_completion

    root, _git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    (root / "hermes_cli/update_cmd_maint.py").write_text(
        "import sys\nfrom hermes_cli.probe import event\n"
        "def _run_post_update_maintenance(**kw):\n"
        "    assert sys.stdin.isatty() and sys.stdout.isatty()\n"
        "    event('answer', value=input('CONFIG? '))\n"
        "    return True\n"
    )
    master, slave = pty.openpty()
    driver = "import json,runpy,sys; m=runpy.run_path(sys.argv[1]); raise SystemExit(m['run_completion'](json.loads(sys.argv[2]))['exit_code'])"
    proc = subprocess.Popen([sys.executable, "-c", driver, update_completion.__file__, json.dumps(request)],
                            cwd=root, stdin=slave, stdout=slave, stderr=slave)
    os.close(slave)
    output = b""
    try:
        deadline = time.monotonic() + 20
        while b"CONFIG?" not in output:
            assert time.monotonic() < deadline, output.decode(errors="replace")
            if select.select([master], [], [], 0.1)[0]:
                output += os.read(master, 8192)
        os.write(master, b"yes\n")
        assert proc.wait(timeout=20) == 0
        events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
        assert next(e for e in events if e["name"] == "answer")["value"] == "yes"
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=5)
        os.close(master)


@pytest.mark.platforms("windows")
def test_windows_completion_child_gets_a_non_interactive_stdin(transition):
    """#125437: `hermes update` from a terminal runs the completion tail in a CREATE_NO_WINDOW
    child whose own windowless console supplies the stdin an inherited one points at -- isatty()
    there reports a TTY while no keystroke can ever arrive, so a tail prompt (memory-provider
    dependency consent, config migration) is displayed but never answerable and the update
    wedges with its lock held. The tail child must get a non-interactive stdin so every prompt
    takes its documented non-interactive path."""
    from hermes_cli import update_completion

    root, _git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    # The maintenance step stands in for the tail's prompt sites (the memory-provider consent
    # and the config-migration ask share the sys.stdin/sys.stdout isatty() gate). It records
    # what such a prompt would see and whether a read resolves -- bounded, so that a wedge
    # fails this test instead of hanging it: the watchdog reports the block and exits.
    (root / "hermes_cli/update_cmd_maint.py").write_text(
        "import os, sys, threading\n"
        "from hermes_cli.probe import event\n"
        "\n"
        "def _run_post_update_maintenance(**kwargs):\n"
        "    stdin_isatty = bool(sys.stdin is not None and sys.stdin.isatty())\n"
        "    interactive = stdin_isatty and sys.stdout.isatty()\n"
        "    got = []\n"
        "    def report(value):\n"
        "        event('maintenance', stdin_isatty=stdin_isatty,\n"
        "              interactive=interactive, input=value, **kwargs)\n"
        "    def watchdog():\n"
        "        if not got:\n"
        "            report('blocked')\n"
        "            os._exit(0)  # a console read that never returns cannot be unwound\n"
        "    timer = threading.Timer(5.0, watchdog)\n"
        "    timer.daemon = True\n"
        "    timer.start()\n"
        "    try:\n"
        "        got.append('line:' + input())\n"
        "    except BaseException as exc:\n"
        "        got.append('exc:' + type(exc).__name__)\n"
        "    finally:\n"
        "        timer.cancel()\n"
        "    report(got[0])\n"
        "    return True\n",
        encoding="utf-8",
    )
    request_path = root / "completion-request.json"
    request_path.write_text(json.dumps(request), encoding="utf-8")
    exit_file = root / "driver-exit.txt"
    driver = (
        "import json, runpy, sys\n"
        "try:\n"
        "    transport = runpy.run_path(sys.argv[1])\n"
        "    request = json.loads(open(sys.argv[2], encoding='utf-8').read())\n"
        "    code = transport['run_completion'](request)['exit_code']\n"
        "except BaseException as exc:\n"
        "    code = f'{type(exc).__name__}: {exc}'\n"
        "with open(sys.argv[3], 'w', encoding='utf-8') as fh:\n"
        "    fh.write(str(code))\n"
    )
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = 0  # SW_HIDE: a real console, standing in for the user's terminal
    try:
        # No stdio redirection: with all three streams left to their defaults the driver adopts
        # the new console's, like the terminal that ran `hermes update`.
        driver_proc = subprocess.Popen(
            [sys.executable, "-c", driver, str(Path(update_completion.__file__).resolve()),
             str(request_path), str(exit_file)],
            cwd=root, env={**os.environ, "PYTHONPATH": str(root), "HERMES_HOME": request["home"]},
            creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup,
        )
    except OSError as exc:
        pytest.skip(f"this host cannot create a console for the update driver: {exc}")
    try:
        driver_proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        pytest.fail("the completion driver did not finish within 120s")
    finally:
        if driver_proc.poll() is None:
            driver_proc.kill()
            driver_proc.wait(timeout=10)
    events_path = root / "events.jsonl"
    driver_result = exit_file.read_text(encoding="utf-8") if exit_file.is_file() else "driver died"
    assert events_path.is_file(), driver_result
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    maintenance = [event for event in events if event["name"] == "maintenance"]
    assert maintenance, (driver_result, events)
    maintenance = maintenance[0]
    assert maintenance["stdin_isatty"] is False, (
        "the Windows completion child's stdin claims a TTY: a tail prompt would be displayed "
        f"and never answerable (#125437): {maintenance}"
    )
    assert maintenance["interactive"] is False, maintenance
    assert maintenance["input"].startswith("exc:"), (
        f"a read at the tail's prompt must resolve, not block: {maintenance}"
    )
    assert driver_result == "0", f"the tail must complete on its own: {driver_result}"
    assert not (Path(request["home"]) / "completion-pending").exists()


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass
def test_interrupt_reaps_completion_descendants_before_return(transition, monkeypatch):
    import io
    import time
    from hermes_cli import update_completion
    from tests.waiting import kill_if_alive, pid_gone

    root, _git, _old, _new, request = transition
    (root / "hermes_cli/update_completion.py").write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        "print('READY ' + str(child.pid), flush=True)\n"
        "time.sleep(600)\n"
    )
    pids = []

    class Interrupt(io.StringIO):
        def write(self, value):
            if 'READY ' in value:
                pids.append(int(value.split('READY ')[1].strip()))
                raise KeyboardInterrupt()
            return super().write(value)

    monkeypatch.setattr(sys, "stdout", Interrupt())
    try:
        with pytest.raises(KeyboardInterrupt):
            update_completion.run_completion(request)
        assert pids
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if pid_gone(pids[0]):
                break
            time.sleep(0.02)
        else:
            pytest.fail("completion descendant survived parent cancellation")
    finally:
        for pid in pids:
            kill_if_alive(pid)


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("failure", ["launch", "timeout", "nonzero"])
def test_taskkill_failure_still_reaps_child_and_preserves_interrupt(tmp_path, monkeypatch, failure):
    """Only native Windows exercises taskkill dispatch and retained-handle kill."""
    import io
    from hermes_cli import update_completion

    package = tmp_path / "hermes_cli"
    package.mkdir()
    (package / "update_completion.py").write_text(
        "import time\nprint('READY', flush=True)\ntime.sleep(60)\n"
    )
    request = {"source": str(tmp_path), "home": str(tmp_path), "receipt": {"update_id": "test"}}
    interrupted = KeyboardInterrupt("cancel completion")
    child = None
    waits = []
    popen, run = subprocess.Popen, subprocess.run

    def capture_child(*args, **kwargs):
        nonlocal child
        proc = popen(*args, **kwargs)
        # The nonzero fault uses a real command, but it is not the completion child.
        if child is None:
            child = proc
            wait = proc.wait

            def bounded_wait(timeout=None):
                waits.append(timeout)
                return wait(timeout=timeout)

            monkeypatch.setattr(proc, "wait", bounded_wait)
        return proc

    def failed_taskkill(command, **kwargs):
        assert child is not None
        assert command == ["taskkill", "/T", "/F", "/PID", str(child.pid)]
        if failure == "launch":
            raise FileNotFoundError("taskkill unavailable")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        # Keep subprocess.run's real nonzero/check behavior, without killing a tree.
        return run([sys.executable, "-c", "raise SystemExit(9)"], **kwargs)

    class Interrupt(io.StringIO):
        def write(self, value):
            result = super().write(value)
            if "READY" in self.getvalue():
                raise interrupted
            return result

    monkeypatch.setattr(subprocess, "Popen", capture_child)
    monkeypatch.setattr(subprocess, "run", failed_taskkill)
    monkeypatch.setattr(sys, "stdout", Interrupt())
    try:
        with pytest.raises(KeyboardInterrupt) as error:
            update_completion.run_completion(request)
        assert error.value is interrupted
        expected = {"launch": FileNotFoundError, "timeout": subprocess.TimeoutExpired,
                    "nonzero": subprocess.CalledProcessError}[failure]
        assert isinstance(error.value.__cause__, expected)
        assert child is not None
        assert child.poll() is not None, "retained completion child survived failed taskkill"
        assert child.stdout.closed
        assert waits and all(timeout is not None and timeout > 0 for timeout in waits)
    finally:
        # Only this disposable child is ours; no service or process scan is involved.
        if child is not None:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
@pytest.mark.parametrize("correlated", [False, True])
def test_only_correlated_terminal_receipt_can_acknowledge_success(transition, encoding, correlated):
    from hermes_cli.update_completion import run_completion

    root, _git, _old, _new, request = transition
    receipt = {"update_id": request["receipt"]["update_id"] if correlated else "wrong",
               "outcome": "success", "finished_at": "now", "detail": "日本 café"}
    (root / "hermes_cli/update_completion.py").write_text(
        "import json, pathlib, sys\n"
        "request = json.loads(pathlib.Path(sys.argv[1]).read_text())\n"
        "pathlib.Path(sys.argv[2]).write_text(json.dumps(dict(\n"
        "    schema=1, update_id=request['receipt']['update_id'], exit_code=0,\n"
        f"    windows_resume={{}}, receipt={receipt!r}), ensure_ascii=False), encoding={encoding!r})\n",
        encoding="utf-8",
    )
    response = run_completion(request)
    assert response["exit_code"] == (0 if correlated else 1)
    assert response["receipt"] == (receipt if correlated else None)


@pytest.mark.parametrize("is_conflict", [False, True])
def test_prepare_retries_sync_with_verified_tools_except_on_resolution_conflict(transition, is_conflict):
    """C6: damaged tools under verify=False self-heal via one verify=True retry; ResolutionConflict does not."""
    root, _git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    (root / "pm/workspace.py").write_text("class ResolutionConflict(RuntimeError): pass\n", encoding="utf-8")
    (root / "pm/client.py").write_text(
        "from hermes_cli.probe import event\n"
        "def ensure_tools_for_sync(*, verify=False):\n"
        "    event('tools', verify=verify)\n",
        encoding="utf-8",
    )
    (root / "pm/__init__.py").write_text(
        "from hermes_cli.probe import event\n"
        "from pm.workspace import ResolutionConflict\n"
        "calls = 0\n"
        "def sync_venv(extras, *, explicit, project_root, evict_incompatible_plugins):\n"
        "    global calls\n"
        "    calls += 1\n"
        "    event('sync', attempt=calls)\n"
        f"    if calls == 1:\n"
        f"        raise {'ResolutionConflict' if is_conflict else 'RuntimeError'}('boom')\n",
        encoding="utf-8",
    )

    response = update_completion.run_completion(request)

    assert response["exit_code"] == 0
    events = [json.loads(line) for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    tool_verifies = [e["verify"] for e in events if e["name"] == "tools"]
    sync_attempts = [e["attempt"] for e in events if e["name"] == "sync"]
    if is_conflict:
        assert tool_verifies == [False]
        assert sync_attempts == [1]
        assert any(row["step"] == "dependencies" for row in response["receipt"].get("followups", []))
    else:
        assert tool_verifies == [False, True]
        assert sync_attempts == [1, 2]
        assert not response["receipt"].get("followups")


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("sweep_ok", [True, False])
def test_prepare_precompiles_checkout_and_omits_pycache_prefix_when_sweep_succeeds(transition, sweep_ok):
    """P1: precompiling in _prepare() lets --prepared load warm bytecode without -X pycache_prefix."""
    root, git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    if sweep_ok:
        shutil.copy2(
            Path(update_completion.__file__).with_name("_bytecode_sweep.py"),
            root / "hermes_cli/_bytecode_sweep.py",
        )
    else:
        (root / "hermes_cli/_bytecode_sweep.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    (root / "hermes_cli/source_build.py").write_text(
        "import sys\n"
        "from hermes_cli.probe import event\n"
        "def build_update_products(root, *, desktop, after_dependencies=None):\n"
        "    after_dependencies()\n"
        "    event('build', desktop=desktop, pycache_prefix=sys.pycache_prefix)\n",
        encoding="utf-8",
    )
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-m", "wire bytecode sweep probe")

    response = update_completion.run_completion(request)

    assert response["exit_code"] == 0
    events = [json.loads(line) for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    build_event = next(e for e in events if e["name"] == "build")
    bytecode_event = next(e for e in events if e["name"] == "bytecode")
    if sweep_ok:
        assert build_event["pycache_prefix"] is None
        assert bytecode_event["bytecode_ready"] is True
        assert (root / ".bytecode-compiled").is_file()
        assert list((root / "hermes_cli" / "__pycache__").glob("probe.*.pyc"))
    else:
        assert build_event["pycache_prefix"] is not None
        assert bytecode_event["bytecode_ready"] is False


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("sweep_ok", [True, False])
def test_dirty_tree_compiles_once_when_presweep_succeeds_and_retries_on_failure(transition, sweep_ok):
    """R2-3: dirty ``.py`` trees must not compile twice when pre-sweep succeeds, but still retry if it fails."""
    root, git, _old, _new, request = transition
    shutil.copy2(update_completion.__file__, root / "hermes_cli/update_completion.py")
    if sweep_ok:
        shutil.copy2(
            Path(update_completion.__file__).with_name("_bytecode_sweep.py"),
            root / "hermes_cli/_bytecode_sweep.py",
        )
    else:
        (root / "hermes_cli/_bytecode_sweep.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    # Wire a real _sweep_bytecode_after_update gate that logs whether in-child refresh ran vs bootstrap scripts.
    (root / "hermes_cli/update_cmd.py").write_text(
        (root / "hermes_cli/update_cmd.py").read_text(encoding="utf-8").replace(
            "_sweep_bytecode_after_update = lambda branch, *, bytecode_ready=False: event('bytecode', bytecode_ready=bytecode_ready)",
            "def _sweep_bytecode_after_update(branch, *, bytecode_ready=False):\n"
            "    if not bytecode_ready:\n"
            "        event('in_child_refresh')\n"
            "    event('bootstrap_scripts', branch=branch, bytecode_ready=bytecode_ready)",
        ),
        encoding="utf-8",
    )
    git("add", ".")
    git("-c", "commit.gpgsign=false", "commit", "-m", "wire dirty tree probe")
    # Introduce an uncommitted local .py edit (dirty working tree).
    (root / "hermes_cli" / "local_patch.py").write_text("LOCAL = 1\n", encoding="utf-8")

    response = update_completion.run_completion(request)

    assert response["exit_code"] == 0
    events = [json.loads(line) for line in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    names = [e["name"] for e in events]
    assert "bootstrap_scripts" in names
    if sweep_ok:
        assert "in_child_refresh" not in names
        assert list((root / "hermes_cli" / "__pycache__").glob("local_patch.*.pyc"))
    else:
        assert "in_child_refresh" in names
