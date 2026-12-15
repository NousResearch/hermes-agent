"""Tests for monitor-mode cron jobs — cheap source each tick, hash-suppressed agent runs.

A monitor job runs a cheap *monitor source* (``monitor_script`` or
``monitor_url``) on every tick, hashes the exact output bytes, and:

* unchanged output  → suppressed run: NO agent invocation, NO delivery,
  visible in the executions ledger as a silent no-change tick;
* changed output    → a "MONITOR CHANGE DETECTED" block (unified diff of
  old vs new, capped, plus the new output) is injected into the prompt and
  the agent runs normally;
* first run         → always runs the agent (nothing to compare against);
* source failure    → treated as an ERROR (alert delivered), never as a
  change — and the stored hash is NOT updated.

State (`monitor_state.last_output_hash` / `last_changed_at`) lives on the
job record in jobs.json plus a snapshot file, so suppression survives
scheduler restarts.

Inspired by: ChatGPT Work monitor tasks (idea-level, docs-only);
enabler: #80774.
"""

from __future__ import annotations

import json
import sys

import pytest


@pytest.fixture
def hermes_env(tmp_path, monkeypatch, cron_owner):
    """Isolate HERMES_HOME for each test so jobs/scripts/snapshots don't leak."""
    home = tmp_path / ".hermes"
    home.mkdir()
    (home / "scripts").mkdir()
    (home / "cron").mkdir()

    monkeypatch.setenv("HERMES_HOME", str(home))

    # Reload modules that cache get_hermes_home() at import time.
    import importlib
    import cron.jobs
    importlib.reload(cron.jobs)
    import cron.monitor
    importlib.reload(cron.monitor)
    import cron.scheduler
    importlib.reload(cron.scheduler)

    return home


def _write_script(home, name: str, body: str) -> str:
    path = home / "scripts" / name
    path.write_text(body, encoding="utf-8")
    return name


def _install_agent_stubs(monkeypatch, observed: dict):
    """Stub the agent machinery so run_job's LLM path executes without creds.

    ``observed["prompts"]`` collects the prompt each agent run received;
    ``observed["agent_runs"]`` counts real agent invocations.
    """
    import cron.scheduler as sched
    from cron import scheduler_delivery as sched_delivery

    observed.setdefault("prompts", [])
    observed.setdefault("agent_runs", 0)

    class FakeAgent:
        def __init__(self, **kwargs):
            self.session_id = kwargs["session_id"]
            self.task_id = self.session_id

        def run_conversation(self, prompt, *_a, **_kw):
            observed["agent_runs"] += 1
            observed["prompts"].append(prompt)
            return {"final_response": "agent done", "messages": []}

        def get_activity_summary(self):
            return {"seconds_since_activity": 0.0}

    fake_mod = type(sys)("run_agent")
    fake_mod.AIAgent = FakeAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake_mod)

    from hermes_cli import runtime_provider as _rtp
    monkeypatch.setattr(
        _rtp,
        "resolve_runtime_provider",
        lambda **_kw: {
            "provider": "test",
            "api_key": "k",
            "base_url": "http://test.local",
            "api_mode": "chat_completions",
        },
    )

    monkeypatch.setattr(sched_delivery, "_resolve_origin", lambda job: None)
    monkeypatch.setattr(sched, "_resolve_delivery_target", lambda job: None)
    monkeypatch.setattr(sched, "_resolve_cron_enabled_toolsets", lambda job, cfg: None)
    monkeypatch.setenv("HERMES_CRON_TIMEOUT", "0")

    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *_a, **_kw: True)


# ---------------------------------------------------------------------------
# create_job: data-layer semantics for monitor fields
# ---------------------------------------------------------------------------




def test_create_job_monitor_script_and_url_mutually_exclusive(hermes_env):
    from cron.jobs import create_job

    with pytest.raises(ValueError, match="monitor_script and monitor_url"):
        create_job(
            prompt="p",
            schedule="every 5m",
            monitor_script="mon.sh",
            monitor_url="https://example.com/status",
        )


def test_create_job_monitor_rejected_with_no_agent(hermes_env):
    from cron.jobs import create_job

    _write_script(hermes_env, "w.sh", "echo hi\n")
    with pytest.raises(ValueError, match="no_agent"):
        create_job(
            prompt=None,
            schedule="every 5m",
            script="w.sh",
            no_agent=True,
            monitor_script="w.sh",
        )


def test_update_job_rejects_no_agent_on_monitor_job(hermes_env):
    """The create-time monitor×no_agent invariant must hold through the
    update door too — the scheduler's no_agent short-circuit runs before
    the monitor gate, so flipping no_agent=True on a monitor job would
    silently disable the monitor (post-merge audit of #81138)."""
    from cron.jobs import create_job, update_job

    _write_script(hermes_env, "mon.sh", "echo stable\n")
    _write_script(hermes_env, "w.sh", "echo hi\n")
    job = create_job(
        prompt="React to the change",
        schedule="every 5m",
        monitor_script="mon.sh",
        deliver="local",
    )
    with pytest.raises(ValueError, match="no_agent"):
        update_job(job["id"], {"no_agent": True, "script": "w.sh"})


def test_update_job_rejects_adding_monitor_to_no_agent_job(hermes_env):
    from cron.jobs import create_job, update_job

    _write_script(hermes_env, "w.sh", "echo hi\n")
    _write_script(hermes_env, "mon.sh", "echo stable\n")
    job = create_job(
        prompt=None,
        schedule="every 5m",
        script="w.sh",
        no_agent=True,
        deliver="local",
    )
    with pytest.raises(ValueError, match="no_agent"):
        update_job(job["id"], {"monitor_script": "mon.sh"})


def test_update_job_rejects_second_monitor_source(hermes_env):
    from cron.jobs import create_job, update_job

    _write_script(hermes_env, "mon.sh", "echo stable\n")
    job = create_job(
        prompt="React",
        schedule="every 5m",
        monitor_script="mon.sh",
        deliver="local",
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        update_job(job["id"], {"monitor_url": "https://example.com/status"})


def test_update_job_allows_clearing_monitor_then_no_agent(hermes_env):
    """Clearing the monitor and flipping no_agent in ONE update is valid —
    the invariant is checked on the merged record, not per-field."""
    from cron.jobs import create_job, get_job, update_job

    _write_script(hermes_env, "mon.sh", "echo stable\n")
    _write_script(hermes_env, "w.sh", "echo hi\n")
    job = create_job(
        prompt="React",
        schedule="every 5m",
        monitor_script="mon.sh",
        deliver="local",
    )
    update_job(job["id"], {"monitor_script": "", "no_agent": True, "script": "w.sh"})
    reloaded = get_job(job["id"])
    assert reloaded.get("monitor_script") is None
    assert reloaded["no_agent"] is True




# ---------------------------------------------------------------------------
# cron.monitor: hashing + diff unit behavior
# ---------------------------------------------------------------------------


def test_hash_is_exact_bytes(hermes_env):
    from cron.monitor import hash_monitor_output

    assert hash_monitor_output("a\nb") == hash_monitor_output("a\nb")
    # Exact-bytes contract: even whitespace-only differences are changes.
    assert hash_monitor_output("a\nb") != hash_monitor_output("a\nb ")


def test_unified_diff_is_capped(hermes_env):
    from cron.monitor import MAX_DIFF_CHARS, build_monitor_diff

    old = "\n".join(f"line {i}" for i in range(5000))
    new = "\n".join(f"LINE {i}" for i in range(5000))
    diff = build_monitor_diff(old, new)
    assert len(diff) <= MAX_DIFF_CHARS + 200  # cap + truncation notice
    assert "truncated" in diff


# ---------------------------------------------------------------------------
# scheduler.run_job: monitor gate behavior
# ---------------------------------------------------------------------------


def _make_monitor_job(hermes_env, script_body: str):
    from cron.jobs import create_job

    _write_script(hermes_env, "mon.sh", script_body)
    return create_job(
        prompt="Summarize what changed", model="test-model",
        schedule="every 5m",
        monitor_script="mon.sh",
        deliver="local",
    )


def test_first_run_always_runs_agent(hermes_env, monkeypatch):
    from cron.scheduler import run_job

    job = _make_monitor_job(hermes_env, "echo 'state A'\n")
    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)

    success, _doc, _final, error = run_job(job)
    assert success is True
    assert error is None
    assert observed["agent_runs"] == 1
    # First run: new output is injected as monitor context.
    assert "state A" in observed["prompts"][0]


def test_bidi_monitor_output_is_sanitized_before_agent(hermes_env, monkeypatch):
    """Runtime monitor data with a WhatsApp-style bidi marker must not block the job (#111523)."""
    from cron.scheduler import run_job

    job = _make_monitor_job(hermes_env, "printf 'Alice\\342\\200\\252 Work\\n'\n")
    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)

    success, _, _, error = run_job(job)

    assert success is True
    assert error is None
    assert observed["agent_runs"] == 1
    assert "\u202a" not in observed["prompts"][0]
    assert "Alice Work" in observed["prompts"][0]


def test_monitor_script_uses_configured_interpreter(hermes_env, monkeypatch):
    """A monitor script uses the same job-level interpreter as `script`."""
    import stat

    from cron.jobs import create_job
    from cron.scheduler import run_job

    wrapper = hermes_env / "venv" / "bin" / "python3"
    wrapper.parent.mkdir(parents=True)
    wrapper.write_text(
        f"#!{sys.executable}\n"
        "import os, sys\n"
        "env = os.environ.copy()\n"
        'env["CRON_MONITOR_WRAPPER_USED"] = "1"\n'
        "os.execve(sys.executable, [sys.executable, *sys.argv[1:]], env)\n",
        encoding="utf-8",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    _write_script(
        hermes_env,
        "mon.py",
        'import os\nprint(os.environ.get("CRON_MONITOR_WRAPPER_USED", "0"))\n',
    )
    job = create_job(
        prompt="React to the change",
        schedule="every 5m",
        monitor_script="mon.py",
        interpreter=str(wrapper),
        deliver="local",
    )
    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)

    success, _, _, error = run_job(job)

    assert success is True
    assert error is None
    assert "1" in observed["prompts"][0]


def test_unchanged_output_suppresses_agent_run(hermes_env, monkeypatch):
    from cron.jobs import get_job
    from cron.scheduler import SILENT_MARKER, run_job

    job = _make_monitor_job(hermes_env, "echo 'state A'\n")
    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)

    run_job(job)
    assert observed["agent_runs"] == 1

    # Second tick with identical output → suppressed: no agent, silent.
    job = get_job(job["id"])
    success, doc, final, error = run_job(job)
    assert success is True
    assert error is None
    assert final == SILENT_MARKER
    assert observed["agent_runs"] == 1  # unchanged — agent NOT re-invoked
    assert "no_change" in doc


def test_changed_output_injects_diff(hermes_env, monkeypatch):
    from cron.jobs import get_job
    from cron.scheduler import run_job

    job = _make_monitor_job(hermes_env, "echo 'state A'\n")
    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)

    run_job(job)

    # Mutate the monitored source, then fire again.
    _write_script(hermes_env, "mon.sh", "echo 'state B'\n")
    job = get_job(job["id"])
    success, _doc, _final, _error = run_job(job)
    assert success is True
    assert observed["agent_runs"] == 2
    prompt = observed["prompts"][1]
    assert "-state A" in prompt
    assert "+state B" in prompt
    assert "state B" in prompt  # new output included verbatim


def test_hash_persists_across_scheduler_restart(hermes_env, monkeypatch):
    """Suppression state must survive a scheduler restart (module reload)."""
    import importlib

    from cron.scheduler import run_job

    job = _make_monitor_job(hermes_env, "echo 'state A'\n")
    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)

    run_job(job)
    assert observed["agent_runs"] == 1

    # Simulate restart: reload the cron modules, dropping in-memory state.
    import cron.jobs
    importlib.reload(cron.jobs)
    import cron.monitor
    importlib.reload(cron.monitor)
    import cron.scheduler
    importlib.reload(cron.scheduler)
    _install_agent_stubs(monkeypatch, observed)

    job = cron.jobs.get_job(job["id"])
    assert job["monitor_state"]["last_output_hash"]
    success, _doc, final, _error = cron.scheduler.run_job(job)
    assert success is True
    assert final == cron.scheduler.SILENT_MARKER
    assert observed["agent_runs"] == 1  # still suppressed after restart


def test_monitor_script_failure_is_error_not_change(hermes_env, monkeypatch):
    from cron.jobs import get_job
    from cron.scheduler import run_job

    job = _make_monitor_job(hermes_env, "echo 'state A'\n")
    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)

    run_job(job)
    stored_hash = get_job(job["id"])["monitor_state"]["last_output_hash"]

    # Break the source: non-zero exit must be an error, never a "change".
    _write_script(hermes_env, "mon.sh", "echo boom >&2\nexit 3\n")
    job = get_job(job["id"])
    success, _doc, _final, error = run_job(job)
    assert success is False
    assert error is not None
    assert observed["agent_runs"] == 1  # agent NOT invoked on source failure
    # Stored hash untouched — a later recovery to 'state A' still suppresses.
    assert get_job(job["id"])["monitor_state"]["last_output_hash"] == stored_hash


# ---------------------------------------------------------------------------
# cronjob tool: API-layer wiring
# ---------------------------------------------------------------------------


def test_cronjob_tool_create_with_monitor_script(hermes_env):
    from cron.jobs import get_job
    from tools.cronjob_tools import cronjob

    _write_script(hermes_env, "mon.sh", "echo hi\n")
    result = json.loads(
        cronjob(
            action="create",
            prompt="React",
            schedule="every 5m",
            monitor_script="mon.sh",
            deliver="local",
        )
    )
    assert result.get("success") is True
    job = get_job(result["job_id"])
    assert job["monitor_script"] == "mon.sh"


def test_cronjob_tool_rejects_monitor_script_path_escape(hermes_env):
    from tools.cronjob_tools import cronjob

    result = json.loads(
        cronjob(
            action="create",
            prompt="React",
            schedule="every 5m",
            monitor_script="../evil.sh",
            deliver="local",
        )
    )
    assert result.get("success") is False


def test_cronjob_tool_update_clears_monitor_script(hermes_env):
    from cron.jobs import get_job
    from tools.cronjob_tools import cronjob

    _write_script(hermes_env, "mon.sh", "echo hi\n")
    created = json.loads(
        cronjob(
            action="create",
            prompt="React",
            schedule="every 5m",
            monitor_script="mon.sh",
            deliver="local",
        )
    )
    result = json.loads(
        cronjob(action="update", job_id=created["job_id"], monitor_script="")
    )
    assert result.get("success") is True
    assert get_job(created["job_id"]).get("monitor_script") is None



# ---------------------------------------------------------------------------
# Baseline choice, preview and field selection
# ---------------------------------------------------------------------------


def _monitor_job_via_tool(hermes_env, script_body: str, **fields):
    from cron.jobs import get_job
    from tools.cronjob_tools import cronjob

    _write_script(hermes_env, "feed.sh", script_body)
    created = json.loads(cronjob(action="create", prompt="Tell me what is new",
                                 schedule="every 1h", monitor_script="feed.sh",
                                 deliver="local", **fields))
    assert created.get("success") is True, created
    return get_job(created["job_id"])


def test_future_baseline_ignores_existing_items_and_rebaselines_a_new_source(
        hermes_env, monkeypatch):
    """A prepopulated feed stays silent after future-only setup; a new item wakes the agent once;
    switching the source starts a new silent baseline instead of diffing two unrelated pages."""
    from cron.jobs import get_job, update_job
    from cron.scheduler import SILENT_MARKER, run_job

    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)
    job = _monitor_job_via_tool(hermes_env, "echo 'old 1'\necho 'old 2'\n",
                                monitor_baseline="future")

    for _ in range(2):
        success, doc, final, _err = run_job(get_job(job["id"]))
        assert (success, final) == (True, SILENT_MARKER)
    assert observed["agent_runs"] == 0

    _write_script(hermes_env, "feed.sh", "echo 'old 1'\necho 'old 2'\necho 'NEW 3'\n")
    run_job(get_job(job["id"]))
    run_job(get_job(job["id"]))
    assert observed["agent_runs"] == 1
    assert "+NEW 3" in observed["prompts"][0]

    _write_script(hermes_env, "other.sh", "echo 'an unrelated page'\n")
    update_job(job["id"], {"monitor_script": "other.sh"})
    success, doc, final, _err = run_job(get_job(job["id"]))
    assert (success, final) == (True, SILENT_MARKER)
    assert "baseline recorded" in doc
    assert observed["agent_runs"] == 1


def test_failed_preview_keeps_last_good_baseline_and_seed_needs_the_previewed_source(hermes_env):
    from cron.jobs import get_job, update_job
    from cron.monitor import check_monitor, preview_monitor, seed_monitor_baseline

    job = _monitor_job_via_tool(hermes_env, "echo 'state A'\n")
    preview = preview_monitor(job)
    assert preview.ok and preview.baseline == "none"
    assert get_job(job["id"])["monitor_state"] is None  # preview is read-only
    assert seed_monitor_baseline(job["id"], preview) == (True, "baseline saved")
    good = get_job(job["id"])["monitor_state"]
    assert check_monitor(get_job(job["id"])).changed is False  # seeded: existing state is quiet

    _write_script(hermes_env, "feed.sh", "echo boom >&2\nexit 3\n")
    failed = preview_monitor(get_job(job["id"]))
    assert failed.ok is False
    assert seed_monitor_baseline(job["id"], failed)[0] is False
    assert get_job(job["id"])["monitor_state"] == good

    _write_script(hermes_env, "feed.sh", "echo 'state B'\n")
    stale = preview_monitor(get_job(job["id"]))
    _write_script(hermes_env, "other.sh", "echo 'elsewhere'\n")
    update_job(job["id"], {"monitor_script": "other.sh"})
    ok, message = seed_monitor_baseline(job["id"], stale)
    assert ok is False and "changed since this preview" in message
    assert get_job(job["id"])["monitor_state"] == good


def test_field_selector_fires_once_per_watched_change_and_rejects_schema_gaps(
        hermes_env, monkeypatch):
    """Shuffled items and a changing fetch timestamp stay quiet; a price change fires once;
    a missing required field is a source error that leaves the baseline alone."""
    from cron.jobs import get_job
    from cron.scheduler import SILENT_MARKER, run_job

    def feed(items, fetched):
        payload = json.dumps({"fetched_at": fetched, "data": {"items": items}})
        return f"cat <<'EOF'\n{payload}\nEOF\n"

    a = {"id": "a", "price": 10, "status": "open", "seen": 1}
    b = {"id": "b", "price": 20, "status": "open", "seen": 1}
    observed: dict = {}
    _install_agent_stubs(monkeypatch, observed)
    job = _monitor_job_via_tool(
        hermes_env, feed([a, b], "t1"), monitor_baseline="future",
        monitor_select="items=data.items; key=id; fields=price,status; on=new,changed")
    assert get_job(job["id"])["monitor_select"]["on"] == ["new", "changed"]
    run_job(get_job(job["id"]))

    _write_script(hermes_env, "feed.sh", feed([dict(b, seen=9), a], "t2"))
    assert run_job(get_job(job["id"]))[2] == SILENT_MARKER

    _write_script(hermes_env, "feed.sh", feed([dict(b, price=25), a], "t3"))
    run_job(get_job(job["id"]))
    run_job(get_job(job["id"]))
    assert observed["agent_runs"] == 1
    assert '~ b: {"price": 20, "status": "open"} → {"price": 25, "status": "open"}' in \
        observed["prompts"][0]

    _write_script(hermes_env, "feed.sh", feed([a], "t4"))  # removal is not watched
    assert run_job(get_job(job["id"]))[2] == SILENT_MARKER

    good = get_job(job["id"])["monitor_state"]
    _write_script(hermes_env, "feed.sh", feed([{"id": "a", "status": "open"}], "t5"))
    success, _doc, _final, error = run_job(get_job(job["id"]))
    assert success is False and "missing required field 'price'" in error
    assert get_job(job["id"])["monitor_state"] == good
    assert observed["agent_runs"] == 1
