"""Cron sessions must not inherit a kanban worker's dispatcher identity.

A cron job can be fired *in-process* from a kanban worker: the worker is a
normal ``hermes chat -q`` CLI agent (its default toolset includes ``cronjob``)
running with ``HERMES_KANBAN_TASK`` legitimately set in its own environment,
and ``cronjob(action="run")`` calls ``run_one_job()`` -> ``run_job()`` in that
same process.

Without isolation the cron ``AIAgent`` is misidentified as that worker: the
kanban toolset is force-added, the kanban-worker protocol is injected into its
system prompt, and ``kanban_complete`` defaults ``task_id`` to
``$HERMES_KANBAN_TASK`` — letting an unrelated cron job close the worker's task
and overwrite real results.

The isolation is a **ContextVar**, deliberately not an ``os.environ`` clear:
``os.environ`` is process-global and shared with

  * the worker's own claim heartbeat (``run_agent._touch_activity`` ->
    ``heartbeat_current_worker_from_env``), which would starve and let the
    dispatcher reclaim a task whose worker is still alive;
  * the gateway's kanban watchers, which do their own board save/restore;
  * concurrent cron jobs on the parallel pool, which take a *shared* read lock
    and can interleave one another's snapshot/restore.

So these tests assert both that the identity is hidden AND that the environment
is left completely untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import threading

import pytest


@pytest.fixture(autouse=True)
def _clear_kanban_detect_cache():
    """`_detect_environment` memoizes per process; kanban is context-dependent."""
    import agent.skill_utils as su

    su._ENV_DETECT_CACHE.pop("kanban", None)
    yield
    su._ENV_DETECT_CACHE.pop("kanban", None)


@pytest.fixture()
def worker_env(monkeypatch):
    """Simulate running inside a dispatcher-spawned kanban worker."""
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker_real_task")
    monkeypatch.setenv("HERMES_KANBAN_WORKSPACE", "/tmp/ws")
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", "42")
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", "lock-abc")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "team-alpha")


# ---------------------------------------------------------------------------
# The predicate itself
# ---------------------------------------------------------------------------

class TestDispatcherOwnedPredicate:

    def test_false_inside_non_dispatcher_context(self):
        from agent.delegation_context import (
            is_dispatcher_owned_worker_context,
            non_dispatcher_owned_context,
        )

        with non_dispatcher_owned_context():
            assert is_dispatcher_owned_worker_context() is False
        assert is_dispatcher_owned_worker_context() is True

    def test_token_form_restores(self):
        from agent.delegation_context import (
            enter_non_dispatcher_owned_context,
            exit_non_dispatcher_owned_context,
            is_dispatcher_owned_worker_context,
        )

        token = enter_non_dispatcher_owned_context()
        assert is_dispatcher_owned_worker_context() is False
        exit_non_dispatcher_owned_context(token)
        assert is_dispatcher_owned_worker_context() is True

    def test_nesting_restores_outer_value(self):
        from agent.delegation_context import (
            is_dispatcher_owned_worker_context,
            non_dispatcher_owned_context,
        )

        with non_dispatcher_owned_context():
            with non_dispatcher_owned_context():
                assert is_dispatcher_owned_worker_context() is False
            assert is_dispatcher_owned_worker_context() is False
        assert is_dispatcher_owned_worker_context() is True

    def test_delegated_child_still_not_dispatcher_owned(self, monkeypatch):
        """The pre-existing delegate_task flag keeps its meaning."""
        import agent.delegation_context as dc

        token = dc._DELEGATED_CHILD_CONTEXT.set(True)
        try:
            assert dc.is_dispatcher_owned_worker_context() is False
        finally:
            dc._DELEGATED_CHILD_CONTEXT.reset(token)

    def test_thread_isolation(self, worker_env):
        """A ContextVar set in one thread must not leak into a sibling thread.

        This is the property an os.environ clear cannot provide, and the reason
        concurrent cron jobs can't corrupt each other.
        """
        from agent.delegation_context import (
            is_dispatcher_owned_worker_context,
            non_dispatcher_owned_context,
        )

        seen = {}
        release = threading.Event()

        def sibling():
            seen["sibling"] = is_dispatcher_owned_worker_context()
            release.set()

        def job():
            with non_dispatcher_owned_context():
                seen["job"] = is_dispatcher_owned_worker_context()
                t = threading.Thread(target=sibling)
                t.start()
                release.wait(5)
                t.join(5)

        t = threading.Thread(target=job)
        t.start()
        t.join(5)

        assert seen["job"] is False, "job thread must be marked non-dispatcher"
        assert seen["sibling"] is True, "sibling thread must be unaffected"


# ---------------------------------------------------------------------------
# The gates that consume it
# ---------------------------------------------------------------------------

class TestKanbanGatesRespectContext:
    def test_task_tools_hidden_from_cron_agent(self, worker_env):
        from agent.delegation_context import non_dispatcher_owned_context
        from tools import kanban_tools

        assert kanban_tools._check_kanban_mode() is True
        with non_dispatcher_owned_context():
            assert kanban_tools._check_kanban_mode() is False

    def test_complete_does_not_default_to_worker_task(self, worker_env):
        """The damage path: kanban_complete must not inherit the task id."""
        from agent.delegation_context import non_dispatcher_owned_context
        from tools import kanban_tools

        assert kanban_tools._default_task_id(None) == "t_worker_real_task"
        with non_dispatcher_owned_context():
            assert kanban_tools._default_task_id(None) is None

    def test_explicit_task_id_still_honoured(self, worker_env):
        """Only the implicit default is suppressed, not an explicit argument."""
        from agent.delegation_context import non_dispatcher_owned_context
        from tools import kanban_tools

        with non_dispatcher_owned_context():
            assert kanban_tools._default_task_id("t_explicit") == "t_explicit"


    def test_kanban_env_verdict_is_not_memoized(self, worker_env):
        """`kanban` must bypass _ENV_DETECT_CACHE: caching it process-wide would
        freeze whichever context asked first and leak it to the others."""
        from agent.delegation_context import non_dispatcher_owned_context
        import agent.skill_utils as su

        su._ENV_DETECT_CACHE.pop("kanban", None)
        assert su._detect_environment("kanban") is True
        with non_dispatcher_owned_context():
            # No manual cache clear here — the production code must not have
            # cached the previous True.
            assert su._detect_environment("kanban") is False
        assert su._detect_environment("kanban") is True

    def test_toolset_force_add_suppressed(self, worker_env):
        from agent.delegation_context import non_dispatcher_owned_context
        from tools import toolsets

        assert toolsets._is_dispatcher_owned_worker() is True
        with non_dispatcher_owned_context():
            assert toolsets._is_dispatcher_owned_worker() is False


# ---------------------------------------------------------------------------
# run_job wiring
# ---------------------------------------------------------------------------

@pytest.mark.usefixtures("cron_owner")
class TestRunJobKanbanIsolation:
    @staticmethod
    def _install_stubs(monkeypatch, observed: dict, agent_cls=None):
        import sys

        import cron.scheduler as sched
        from cron import scheduler_delivery as sched_delivery
        from agent.delegation_context import is_dispatcher_owned_worker_context

        class FakeAgent:
            def __init__(self, **kwargs):
                self.session_id = kwargs["session_id"]
                self.task_id = self.session_id
                observed["dispatcher_owned_during_init"] = (
                    is_dispatcher_owned_worker_context()
                )
                observed["kanban_env_during_init"] = {
                    k: v for k, v in os.environ.items()
                    if k.startswith("HERMES_KANBAN_")
                }

            def run_conversation(self, *_a, **_kw):
                observed["dispatcher_owned_during_run"] = (
                    is_dispatcher_owned_worker_context()
                )
                return {"final_response": "done", "messages": []}

            def get_activity_summary(self):
                return {"seconds_since_activity": 0.0}

        fake_mod = type(sys)("run_agent")
        fake_mod.AIAgent = agent_cls or FakeAgent
        monkeypatch.setitem(sys.modules, "run_agent", fake_mod)

        from hermes_cli import runtime_provider as _rtp

        monkeypatch.setattr(
            _rtp, "resolve_runtime_provider",
            lambda **_kw: {
                "provider": "test", "api_key": "k",
                "base_url": "http://test.local",
                "api_mode": "chat_completions",
            },
        )
        monkeypatch.setattr(
            sched, "_build_job_prompt", lambda job, prerun_script=None, **kw: "hi"
        )
        monkeypatch.setattr(sched_delivery, "_resolve_origin", lambda job: None)
        monkeypatch.setattr(sched, "_resolve_delivery_target", lambda job: None)
        monkeypatch.setattr(
            sched, "_resolve_cron_enabled_toolsets", lambda job, cfg: None
        )
        monkeypatch.setenv("HERMES_CRON_TIMEOUT", "0")

        import dotenv

        monkeypatch.setattr(dotenv, "load_dotenv", lambda *_a, **_kw: True)

    @staticmethod
    def _job(job_id="kanban-iso"):
        return {
            "id": job_id, "name": "kanban-iso-job", "prompt": "hi", "model": "test-model",
            "workdir": None, "schedule_display": "manual",
        }

    def test_agent_runs_as_non_dispatcher(self, monkeypatch, worker_env):
        import cron.scheduler as sched

        observed: dict = {}
        self._install_stubs(monkeypatch, observed)

        success, *_ = sched.run_job(self._job())
        assert success is True
        assert observed["dispatcher_owned_during_init"] is False
        assert observed["dispatcher_owned_during_run"] is False

    def test_environment_is_left_untouched(self, monkeypatch, worker_env):
        """The whole point of the ContextVar: os.environ must not be mutated, so
        the worker's claim heartbeat and the gateway watchers keep working."""
        import cron.scheduler as sched

        before = {
            k: v for k, v in os.environ.items() if k.startswith("HERMES_KANBAN_")
        }
        assert before, "fixture should have populated kanban env"

        observed: dict = {}
        self._install_stubs(monkeypatch, observed)

        success, *_ = sched.run_job(self._job())
        assert success is True

        # Untouched DURING the job (the heartbeat thread reads it concurrently)...
        assert observed["kanban_env_during_init"] == before
        # ...and after.
        after = {
            k: v for k, v in os.environ.items() if k.startswith("HERMES_KANBAN_")
        }
        assert after == before

    def test_cli_cron_run_cannot_complete_inherited_parent_task(
        self, monkeypatch, tmp_path
    ):
        """``hermes cron run`` must not grant the cron agent its caller's card.

        This drives the real CLI parser, cronjob tool, manual-run claim, scheduler,
        and Kanban database. The fake cron agent attempts the exact damaging bare
        ``kanban_complete`` call; the inherited worker task must stay running.
        """
        from cron.jobs import create_job
        from hermes_cli import kanban_db as kb
        from hermes_cli import kanban_db_connect as kbc
        from hermes_cli.cron import cron_command
        from hermes_cli.subcommands.cron import build_cron_parser
        from tools import kanban_tools

        board = tmp_path / "board.db"
        monkeypatch.setenv("HERMES_KANBAN_DB", str(board))
        kb._INITIALIZED_PATHS.clear()
        kb.init_db()
        with kbc.connect(board) as conn:
            parent_id = kb.create_task(
                conn, title="parent worker", assignee="test-worker"
            )
            kb.claim_task(conn, parent_id)
            parent_before = kb.get_task(conn, parent_id)
            assert parent_before is not None

        monkeypatch.setenv("HERMES_KANBAN_TASK", parent_id)
        monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(parent_before.current_run_id))
        monkeypatch.setenv("HERMES_KANBAN_BOARD", "test-board")

        cron_dir = tmp_path / "cron"
        monkeypatch.setattr("cron.jobs.CRON_DIR", cron_dir)
        monkeypatch.setattr("cron.jobs.JOBS_FILE", cron_dir / "jobs.json")
        monkeypatch.setattr("cron.jobs.OUTPUT_DIR", cron_dir / "output")
        job = create_job(prompt="attempt parent completion", schedule="every 1h")

        observed = {}

        class CompletingCronAgent:
            def __init__(self, **_kwargs):
                pass

            def run_conversation(self, *_args, **_kwargs):
                observed["completion"] = json.loads(
                    kanban_tools._handle_complete(
                        {"summary": "cron incorrectly completed its parent"}
                    )
                )
                return {"final_response": "done", "messages": []}

            def get_activity_summary(self):
                return {"seconds_since_activity": 0.0}

        self._install_stubs(
            monkeypatch, observed, agent_cls=CompletingCronAgent
        )

        parser = argparse.ArgumentParser(prog="hermes")
        subparsers = parser.add_subparsers(dest="command")
        build_cron_parser(subparsers, cmd_cron=cron_command)
        args = parser.parse_args(["cron", "run", job["id"]])

        assert args.func(args) == 0
        assert observed["completion"].get("error")
        with kbc.connect(board) as conn:
            parent_after = kb.get_task(conn, parent_id)
            assert parent_after is not None
        assert parent_after.status == "running"
        assert parent_after.current_run_id == parent_before.current_run_id


    def test_context_reset_even_when_job_raises(self, monkeypatch, worker_env):
        import cron.scheduler as sched
        from agent.delegation_context import is_dispatcher_owned_worker_context

        class ExplodingAgent:
            def __init__(self, **kwargs):
                self.session_id = kwargs["session_id"]
                self.task_id = self.session_id

            def run_conversation(self, *_a, **_kw):
                raise RuntimeError("boom")

            def get_activity_summary(self):
                return {"seconds_since_activity": 0.0}

        observed: dict = {}
        self._install_stubs(monkeypatch, observed, agent_cls=ExplodingAgent)

        success, *_ = sched.run_job(self._job("kanban-iso-fail"))
        assert success is False
        assert is_dispatcher_owned_worker_context() is True
        # And the env survived the failure too.
        assert os.environ.get("HERMES_KANBAN_BOARD") == "team-alpha"

    def test_concurrent_jobs_do_not_corrupt_worker_identity(
        self, monkeypatch, worker_env
    ):
        """Two workdir-less jobs run concurrently on the parallel pool and take a
        SHARED read lock, so they interleave. With an os.environ snapshot/clear/
        restore this permanently destroyed the worker's identity; a ContextVar is
        per-thread and cannot."""
        import cron.scheduler as sched

        before = {
            k: v for k, v in os.environ.items() if k.startswith("HERMES_KANBAN_")
        }
        observed: dict = {}
        self._install_stubs(monkeypatch, observed)

        results = {}

        def run(name):
            ok, *_ = sched.run_job(self._job(f"kanban-iso-{name}"))
            results[name] = ok

        threads = [threading.Thread(target=run, args=(n,)) for n in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)

        assert results == {"a": True, "b": True}
        after = {
            k: v for k, v in os.environ.items() if k.startswith("HERMES_KANBAN_")
        }
        assert after == before, "worker identity must survive concurrent cron jobs"


@pytest.mark.platforms("linux")
def test_dispatcher_grants_only_the_assigned_worker_scope(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import sys
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import connect
    from hermes_cli.kanban_db_dispatch import _default_spawn

    monkeypatch.setenv("HOME", str(tmp_path))
    db = tmp_path / "board.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(db))
    conn = connect(db)
    tid = kb.create_task(conn, title="assigned child", assignee="default")
    kb.claim_task(conn, tid)
    task = kb.get_task(conn, tid)
    output = tmp_path / "worker-result.json"
    worker = tmp_path / "fixture-worker"
    root = str(Path(__file__).resolve().parents[2])
    worker.write_text(
        f"#!{sys.executable}\nimport sys, os, json;sys.path.insert(0, {root!r})\n"
        "from tools.kanban_tools import _handle_complete, heartbeat_current_worker_from_env\n"
        "beat=heartbeat_current_worker_from_env()\n"
        f"result=json.loads(_handle_complete({{'summary':'assigned worker'}}));result['beat']=beat\n"
        f"open({str(output)!r}, 'w').write(json.dumps(result))\n"
    )
    worker.chmod(0o700)
    # Observe the real spawn grant without launching an owner or inference.
    monkeypatch.setattr("hermes_cli.kanban_db_dispatch._worker_argv",
                        lambda *_args: [sys.executable, str(worker)])
    # Building a new worker under an existing task must replace, not inherit, its scope.
    monkeypatch.setenv("HERMES_KANBAN_TASK", "prior-task")
    # A dispatcher launched from an agent's shell carries the descendant fence itself; the worker it
    # grants a task to must not (an inherited marker fences the worker's own heartbeat + handoff).
    monkeypatch.setenv("HERMES_DELEGATED_CHILD_CONTEXT", str(tmp_path))
    pid = _default_spawn(task, str(tmp_path), board="default")
    assert pid is not None
    _, status = os.waitpid(pid, 0)  # windows-footgun: ok — Linux-only real dispatcher spawn
    assert os.waitstatus_to_exitcode(status) == 0
    result = json.loads(output.read_text())
    assert result["ok"] and result["beat"] is True, result
    assert kb.get_task(conn, tid).status == "done"
    assert os.environ["HERMES_KANBAN_TASK"] == "prior-task"
    conn.close()
