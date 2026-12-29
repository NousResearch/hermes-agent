"""User-facing cron failure notices: plain words, the real output path, and the exact `hermes cron`
command to act on. Contract tests, not snapshots (root AGENTS.md).

The classifier is `agent.error_classifier.classify_api_error`; these tests pin what the copy table
does with its verdict, not the verdict itself.
"""

import re

from cron import scheduler
from cron.scheduler import _compose_run_delivery, _summarize_cron_failure_for_delivery
from hermes_constants import display_hermes_home

JOB = {"name": "Morning brief", "id": "ab12cd34"}
_HTTP_LEAD = re.compile(r"failed: (HTTP|Error code:|provider )")


def _no_chain(monkeypatch):
    monkeypatch.setattr(scheduler, "load_config", dict)
    monkeypatch.setattr(scheduler, "get_fallback_chain", lambda cfg: [])






def test_auth_failure_names_the_pinned_provider_and_the_failing_profile(monkeypatch, tmp_path):
    """A profile's credentials are its own (93889b770da): the notice must send the operator to
    THIS profile's sign-in for the job's pinned provider, never a bare placeholder (#114012)."""
    _no_chain(monkeypatch)
    profile_home = tmp_path / ".hermes" / "profiles" / "ops"
    profile_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    msg = _summarize_cron_failure_for_delivery(
        {**JOB, "provider": "openai-codex"}, "Error code: 401 - Unauthorized")
    assert "`hermes -p ops auth add openai-codex --type oauth`" in msg, msg
    assert "<provider>" not in msg
    unpinned = _summarize_cron_failure_for_delivery(JOB, "Error code: 401 - Unauthorized")
    assert "`hermes -p ops auth add <provider>`" in unpinned, unpinned


def test_rate_and_usage_limit_phrases_still_yield_a_provider_notice(monkeypatch):
    """The old cron regex ladder matched these substrings; the shared classifier must too, or a
    Nous Portal limit turns into a raw generic notice."""
    _no_chain(monkeypatch)
    for text in (
        "Nous Portal rate limit active until 15:00",
        "RuntimeError: usage limit reached for this key",
        "You have hit your weekly usage limit",
        "insufficient quota",
    ):
        msg = _summarize_cron_failure_for_delivery(JOB, text)
        assert "limit" in msg.lower(), msg
        assert not _HTTP_LEAD.search(msg), msg
        assert "`hermes cron run ab12cd34`" in msg or "`hermes cron edit ab12cd34" in msg, msg


def test_cron_cause_gloss_is_the_shared_table():
    """Cron, subagent and chat notices read one reason->cause table (agent/turn_failure_copy.py)."""
    from agent.turn_failure_copy import FAILURE_CAUSE_GLOSS
    from cron.scheduler_failure_copy import provider_failure_notice

    for reason in FAILURE_CAUSE_GLOSS:
        notice = provider_failure_notice("Morning brief", "ab12cd34", reason, backup_provider_phrase="x.")
        assert notice is not None and "`hermes cron" in notice, reason
    assert provider_failure_notice("Morning brief", "ab12cd34", "unknown", backup_provider_phrase="x.") is None






def test_crashed_monitor_script_is_not_a_provider_failure_and_its_output_stays_local(
    monkeypatch, tmp_path,
):
    """A monitor script that dies before the agent runs is not a provider fault, and its captured
    stderr (a traceback carrying the script's own command line) never reaches chat (#156227,
    #99988): "timed out" read as a model timeout, a third-party "HTTP 403" as a provider sign-in."""
    from hermes_constants import get_hermes_home

    _no_chain(monkeypatch)
    monkeypatch.setattr(scheduler, "_upsert_incident_for_failure", lambda *a, **kw: (False, None))
    monkeypatch.setattr(scheduler, "_failure_streak_nudge", lambda job: "")
    scripts = get_hermes_home() / "scripts"
    scripts.mkdir(parents=True, exist_ok=True)
    (scripts / "crash_monitor.py").write_text(
        "import sys\n"
        "sys.stderr.write(\"Traceback (most recent call last):\\n\"\n"
        "                 \"subprocess.TimeoutExpired: Command ['curl', '-u', 'user:secret-token'] \"\n"
        "                 \"timed out after 30 seconds (HTTP 403)\\n\")\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    job = {**JOB, "monitor_script": "crash_monitor.py"}
    early, _, _ = scheduler._apply_monitor_gate(job, job["id"], job["name"], None)
    ok, _doc, final_response, error = early
    assert ok is False and error.startswith("Script exited with code 1"), error
    text, *_ = _compose_run_delivery(
        job, success=False, error=error, final_response=final_response, output_file=tmp_path / "o.md")
    assert "No model was invoked" in text and "did not finish successfully" in text, text
    assert "model service" not in text and "sign in" not in text.lower(), text
    assert "secret-token" not in text and "Traceback" not in text, text
    assert f"{display_hermes_home()}/cron/output/ab12cd34/" in text, text
    assert "`hermes cron runs ab12cd34`" in text, text


def test_a_script_body_too_long_for_a_filename_stays_local(monkeypatch):
    """#99988: before Python 3.14, Path.exists() raises ENAMETOOLONG for a script body stored as
    the script path. The runner reports it like 3.14 does (not found) for a monitor and a pre-run
    script alike, instead of letting an OSError carrying the body escape to the crash notice."""
    import errno
    from pathlib import Path

    from cron.scheduler_script import _run_job_script

    _no_chain(monkeypatch)
    real_exists = Path.exists

    def exists_before_314(self, *a, **kw):
        if any(len(part) > 255 for part in self.parts):
            raise OSError(errno.ENAMETOOLONG, "File name too long", str(self))
        return real_exists(self, *a, **kw)

    monkeypatch.setattr(Path, "exists", exists_before_314)
    body = "TOKEN=secret-token; curl -H 'Authorization: Bearer x' " + "x" * 300
    ok, error = _run_job_script(body)
    assert ok is False and error.startswith("Script not found:"), error
    job = {**JOB, "monitor_script": body}
    early, _, _ = scheduler._apply_monitor_gate(job, job["id"], job["name"], None)
    msg = _summarize_cron_failure_for_delivery(job, early[3])
    assert "No model was invoked" in msg and "secret-token" not in msg, msg


def test_source_shapes_stay_local_while_real_provider_failures_keep_their_notice(monkeypatch):
    """Every runner shape takes the script notice (a script body stored as the path is never
    echoed), while an actual provider timeout or 401 keeps the provider copy."""
    _no_chain(monkeypatch)
    body = '#!/usr/bin/env bash\nTOKEN=x\ncurl -H "Authorization: Bearer $TOKEN" https://ghcr.io  # HTTP 401'
    for job in (JOB, {**JOB, "no_agent": True}):  # a no_agent script may have run partway
        for text in (
            f"Script not found: /h/.hermes/scripts/{body}. Cron scripts are looked up only here.",
            f"Script execution failed: {OSError(63, 'File name too long', body)}",
            "monitor_url fetch failed: Client error '429 Too Many Requests' for url 'https://x.test/'",
            "Script exited with code 1\nstderr:\ncurl -u user:secret-token failed",
        ):
            msg = _summarize_cron_failure_for_delivery(job, text)
            assert "No model was invoked" in msg and "never ran" not in msg, (text, msg)
            assert "model service" not in msg, (text, msg)
            assert "Authorization" not in msg and "429" not in msg and "secret-token" not in msg, msg
    found = _summarize_cron_failure_for_delivery(
        JOB, "Script not found: /h/.hermes/scripts/x.py. Cron scripts are looked up only here.")
    assert "Script not found: /h/.hermes/scripts/x.py." in found and "looked up" not in found, found
    for error, shown in (  # refusals with no output, URL or body keep their cause and fix
        ("Interpreter not found: ~/venvs/report/bin/python3", "Interpreter not found: ~/venvs/report/bin/python3."),
        ("monitor_url blocked: private/internal or unsafe destination (intranet monitors need "
         "security.allow_private_urls: true)", "security.allow_private_urls: true"),
        ("monitor_url blocked: the site is on security.website_blocklist", "security.website_blocklist"),
    ):
        msg = _summarize_cron_failure_for_delivery(JOB, error)
        assert shown in msg and "secret-token" not in msg, msg
    assert "AI model service did not respond in time" in _summarize_cron_failure_for_delivery(
        JOB, "Request timed out.")
    # A crash message that merely starts with the word is not the runner's interpreter refusal.
    assert "No model was invoked" not in _summarize_cron_failure_for_delivery(
        JOB, "interpreter shutdown while the provider request timed out")
    assert "rejected the sign-in" in _summarize_cron_failure_for_delivery(
        JOB, "RuntimeError: HTTP 401: User not found.")


def test_every_runner_refusal_takes_the_script_notice_without_echoing_its_values(monkeypatch, tmp_path):
    """The prefix table matches text that cron.scheduler_script and cron.monitor own, so drive the
    real producers: a reworded refusal fails here instead of silently reaching the provider
    classifier with a script body or a credentialed URL in it (#99988, #156227)."""
    from cron.monitor import _fetch_monitor_url, _run_monitor_source
    from cron.scheduler_script import _resolve_cron_interpreter, _resolve_script_path
    from hermes_constants import get_hermes_home

    _no_chain(monkeypatch)
    (get_hermes_home() / "scripts" / "a-dir").mkdir(parents=True)
    not_python = tmp_path / "bash"
    not_python.write_text("", encoding="utf-8")
    not_python.chmod(0o755)
    refusals = [
        _resolve_script_path("a\x00b")[1],
        _resolve_script_path("../secret-token.py")[1],
        _resolve_script_path("curl -s -H X-Token=secret-token example.test")[1],  # body as path
        _resolve_script_path("a-dir")[1],
        _resolve_cron_interpreter("python3")[1],
        _resolve_cron_interpreter(str(tmp_path / "missing" / "python3"))[1],
        _resolve_cron_interpreter("~no-such-user-165759/bin/python3")[1],
        _resolve_cron_interpreter(str(tmp_path))[1],
        _resolve_cron_interpreter(str(not_python))[1],
        _fetch_monitor_url("ftp://user:secret-token@x.test/")[1],
        _fetch_monitor_url("http://127.0.0.1/secret-token")[1],
        _run_monitor_source({})[1],
    ]
    for job in (JOB, {**JOB, "no_agent": True}):
        for error in refusals:
            msg = _summarize_cron_failure_for_delivery(job, error)
            assert "No model was invoked" in msg and "model service" not in msg, (error, msg)
            assert "secret-token" not in msg, (error, msg)


def test_a_value_pasted_into_script_or_interpreter_keeps_its_cause_but_not_its_text(monkeypatch):
    """A whitespace-free paste (a bare API key in ``script`` or ``interpreter``) is creatable and
    fails as "not found" every tick: the cause reaches chat and the agent's prompt, the value does
    not. A real script or Python executable path still does."""
    from cron.scheduler import _build_job_prompt
    from cron.scheduler_script import _resolve_cron_interpreter, _resolve_script_path

    _no_chain(monkeypatch)
    key = "sk-proj-" + "AbCdEf0123456789" * 3
    for error, cause in (
        (_resolve_script_path(key)[1], "Script not found"),
        (_resolve_cron_interpreter("~/" + key)[1], "Interpreter not found"),
        (_resolve_cron_interpreter("~/" + key + "python3")[1], "Interpreter not found"),
    ):
        msg = _summarize_cron_failure_for_delivery(JOB, error)
        assert f"failed: {cause}. No model was invoked" in msg and key not in msg, msg
    prompt = _build_job_prompt({**JOB, "prompt": "Report status.", "script": key})
    assert "Script not found" in prompt and key not in prompt, prompt
    msg = _summarize_cron_failure_for_delivery(JOB, _resolve_script_path("report.py")[1])
    assert "report.py." in msg, msg


def test_script_output_quoting_the_preflight_marker_is_still_a_script_failure(monkeypatch, tmp_path):
    """Only the preflight puts ``[blocked_config]`` at the head of the error; captured script output
    that merely contains it must not take the preflight notice, which echoes the error text."""
    _no_chain(monkeypatch)
    monkeypatch.setattr(scheduler, "_upsert_incident_for_failure", lambda *a, **kw: (False, None))
    monkeypatch.setattr(scheduler, "_failure_streak_nudge", lambda job: "")
    error = "Script exited with code 1\nstderr:\n[blocked_config] curl -u user:secret-token failed"
    text, blocked, *_ = _compose_run_delivery(
        JOB, success=False, error=error, final_response="", output_file=tmp_path / "o.md")
    assert blocked is False and "No model was invoked" in text, text
    assert "secret-token" not in text, text


def test_blocked_config_notice_says_it_did_not_run_and_will_self_heal():
    text, blocked, *_ = _compose_run_delivery(
        JOB, success=False, error="[blocked_config] provider credential missing: no key",
        final_response="", output_file=None)
    assert blocked is True
    assert "provider credential missing: no key" in text
