"""`hermes cron runs` says why a successful run sent nothing, as that run recorded it (#158538)."""
import pytest

from cron import executions, jobs
from cron.scheduler_prompt import (
    _PROMPT_FRAME, _PROMPT_HEADING, _PROMPT_SEPARATOR, _RESPONSE_FRAME, _RESPONSE_HEADING,
    _RESPONSE_TERMINATOR, _inject_context_from)
from cron.scheduler_quiet import note_quiet, quiet_reason, stamp_output


def _agent_doc(response: str, prompt: str = "Check it.") -> str:
    return (f"# Cron Job: watch\n\n**Job ID:** abc\n\n{_PROMPT_FRAME}{len(prompt)}\n{_PROMPT_HEADING}"
            f"{prompt}{_PROMPT_SEPARATOR}{_RESPONSE_FRAME}{len(response)}\n{_RESPONSE_HEADING}"
            f"{response}{_RESPONSE_TERMINATOR}")


def _save(job_id, execution_id, output, code=None, *, stem):
    job = {"id": job_id, "execution_id": execution_id}
    if code:
        note_quiet(job, code)
    path = jobs.get_cron_output_dir() / job_id / f"{stem}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stamp_output(job, output, success=True), encoding="utf-8")
    assert "_quiet_reason" not in job
    return path


@pytest.mark.parametrize("response, reason", [
    ("[SILENT]", "agent replied [SILENT]"),
    ("```text\n[SILENT]\n```", "agent replied [SILENT]"),
    ("NO REPLY", "agent replied [SILENT]"),
    ("[SILENT] Nothing new since 09:00.", "agent replied [SILENT]: Nothing new since 09:00."),
    ("`[SILENT]` -10 °C overnight, still above the alert line",
     "agent replied [SILENT]: -10 °C overnight, still above the alert line"),
    ("[静默] 没有新变化", "agent replied [SILENT]: 没有新变化"),
    ("All 4 builds green.\n\nNO_REPLY", "agent replied [SILENT]: All 4 builds green."),
    ("[SILENT]\n\x1b[31mred\x1b[0m\x07 api_key=sk-abcdefghijklmnopqrstuvwxyz123456",
     None),  # checked below: escapes and the key never reach the terminal
    ("[SILENT]\n" + "x" * 300, "agent replied [SILENT]: " + "x" * 199 + "…"),
    ("`[SILENT]`", "agent replied [SILENT]"),
    ("`[SILENT] No new releases`", "agent replied [SILENT]: No new releases"),
    ("``[SILENT] No new releases``", "agent replied [SILENT]: No new releases"),
    ("`[SILENT]` No new releases", "agent replied [SILENT]: No new releases"),
    ("`[SILENT]` see `v2.1` notes", "agent replied [SILENT]: see `v2.1` notes"),
    ("`[SILENT] nothing new`\nchecked 4 feeds", "agent replied [SILENT]: nothing new checked 4 feeds"),
    ("`[SILENT] No new releases` Checked 4 feeds", "agent replied [SILENT]: No new releases Checked 4 feeds"),
    ("\u200b`[SILENT]` note", "agent replied [SILENT]: note"),
    ("\u200b```\n[SILENT]\n```\u200b", "agent replied [SILENT]"),
    ("[SILENT] flags \U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f",
     "agent replied [SILENT]: flags \U0001f3f4\U000e0067\U000e0062\U000e0065\U000e006e\U000e0067\U000e007f"),
])
def test_agent_note_uses_the_delivery_matcher_and_is_terminal_safe(tmp_path, response, reason):
    from cron.scheduler import _is_cron_silence_response

    assert _is_cron_silence_response(response)  # the delivery lane would suppress this reply
    with jobs.use_cron_store(tmp_path):
        _save("abc", "a" * 32, _agent_doc(response), "agent_silent", stem="2026-12-07_08-00-00")
        got = quiet_reason(jobs.get_cron_output_dir() / "abc", "a" * 32)
    if reason is not None:
        assert got == reason
    else:
        assert got.startswith("agent replied [SILENT]: red")
        assert "\x1b" not in got and "\x07" not in got and "sk-abcdefghijklmnop" not in got


@pytest.mark.parametrize("line", [
    "password=MySuperSecretPass99",
    "password: MySuperSecretPass99",
    "export password=MySuperSecretPass99",
    "\u200bpassword=MySuperSecretPass99",
    "[SILENT]: \u200bpassword=MySuperSecretPass99",
    "checked https://example.org\npassword=MySuperSecretPass99",
    pytest.param("password=MySuperSecretPass99\n" + "x" * 2050 + " https://example.org", id="late-url"),
    "-----BEGIN OPENSSH " + "PRIVATE KEY-----\nMySuperSecretPass99MySuperSecretPass99\nMySuperSecretPass99",
    "api_key=sk-abcdefghijkl\x0cmnopMySuperSecretPass99",  # a control character inside the token
])
def test_a_secret_on_its_own_line_is_redacted_before_the_note_is_flattened(tmp_path, line):
    """The redactor's config, YAML and private-key rules read line by line."""
    with jobs.use_cron_store(tmp_path):
        _save("abc", "a" * 32, _agent_doc(f"[SILENT] saw error\n{line}"), "agent_silent", stem="2026-12-07_08-00-00")
        got = quiet_reason(jobs.get_cron_output_dir() / "abc", "a" * 32)
    assert got.startswith("agent replied [SILENT]: saw error ")
    assert "MySuperSecretPass99" not in got and "\n" not in got


def test_the_trailer_never_reaches_dashboard_previews_or_manual_run_output(tmp_path):
    from hermes_cli.web_routers.cron import _cron_output_run_preview
    from tools.cronjob_tools import _latest_job_output_excerpt

    output = "# Cron Job: w\n**Mode:** no_agent (script)\n**Status:** silent (empty output)\n"
    with jobs.use_cron_store(tmp_path):
        plain = _save("plain", "a" * 32, output, stem="2026-12-07_08-00-00")
        stamped = _save("stamped", "b" * 32, output, "script_empty", stem="2026-12-07_08-00-00")
        assert "hermes-cron-run" in stamped.read_text(encoding="utf-8-sig")
        assert _cron_output_run_preview(stamped) == _cron_output_run_preview(plain) != ""
        assert _latest_job_output_excerpt("stamped") == _latest_job_output_excerpt("plain") == output.strip()


def test_reason_comes_only_from_the_runs_own_stamp(tmp_path):
    with jobs.use_cron_store(tmp_path):
        directory = jobs.get_cron_output_dir() / "abc"
        # Loud script output quoting a heading and a marker is never a quiet run.
        loud = "# Cron Job: w\n**Mode:** no_agent (script)\n\n---\n\nReport:\n## Response\n\n[SILENT]\n"
        _save("abc", "b" * 32, loud, stem="2026-12-07_08-00-01")
        # Malformed frames (a 4800-digit length) are rejected without raising.
        malformed = _agent_doc("[SILENT] note").replace(f"{_RESPONSE_FRAME}13", _RESPONSE_FRAME + "9" * 4800)
        _save("abc", "c" * 32, malformed, "agent_silent", stem="2026-12-07_08-00-02")
        # Two docs claiming one run: ambiguous, so no reason.
        for stem in ("2026-12-07_08-00-03", "2026-12-07_08-00-04"):
            _save("abc", "d" * 32, "# Cron Job: w\n**Status:** no_change\n", "monitor_unchanged", stem=stem)
        # A doc written before this change carries no stamp.
        (directory / "2026-12-07_07-00-00.md").write_text(
            "# Cron Job: w\n**Status:** no_change (agent run suppressed)\n", encoding="utf-8")
        # A neighbouring run's doc keeps its own reason.
        _save("abc", "e" * 32, "# Cron Job: w\n**Status:** silent (wakeAgent=false)\n", "script_gate",
              stem="2026-12-07_08-00-05")
        assert quiet_reason(directory, "b" * 32) is None
        assert quiet_reason(directory, "c" * 32) == "agent replied [SILENT]"
        assert quiet_reason(directory, "d" * 32) is None
        assert quiet_reason(directory, "f" * 32) is None
        assert quiet_reason(directory, "e" * 32) == "script gate returned wakeAgent=false"


def test_a_doc_replaced_after_the_scan_never_lends_its_note_to_another_run(tmp_path, monkeypatch):
    import cron.scheduler_quiet as quiet

    with jobs.use_cron_store(tmp_path):
        directory = jobs.get_cron_output_dir() / "abc"
        path = _save("abc", "a" * 32, _agent_doc("[SILENT] note from A"), "agent_silent", stem="2026-12-07_08-00-00")
        job_b = {"id": "abc", "execution_id": "b" * 32}
        note_quiet(job_b, "agent_silent")
        replacement = stamp_output(job_b, _agent_doc("[SILENT] note from B"), success=True)
        scan = quiet._trailer

        def scan_then_replace(candidate):
            stamp = scan(candidate)
            (directory / "next.tmp").write_text(replacement, encoding="utf-8")
            (directory / "next.tmp").replace(candidate)  # the next run's atomic write, same second
            return stamp
        monkeypatch.setattr(quiet, "_trailer", scan_then_replace)

        assert quiet.quiet_reasons(directory, ["a" * 32]) == {}
        monkeypatch.setattr(quiet, "_trailer", scan)
        # Same-second filenames are one file: the newer run's reason survives, the older one's is gone.
        assert quiet.quiet_reasons(directory, ["a" * 32, "b" * 32]) == {
            "b" * 32: "agent replied [SILENT]: note from B"}
        assert path.exists()


def test_a_lost_claim_still_consumes_the_quiet_note():
    """The note belongs to one run: a fire whose claim is gone saves nothing and keeps no note."""
    import contextlib
    from types import SimpleNamespace

    from cron.scheduler import _FireClaimLostDuringSideEffect, _RunDelivery, _save_compose_deliver

    job = {"id": "abc", "execution_id": "a" * 32}
    note_quiet(job, "monitor_unchanged")
    fence = SimpleNamespace(side_effect_fence=lambda: contextlib.nullcontext(False))
    with pytest.raises(_FireClaimLostDuringSideEffect):
        _save_compose_deliver(_RunDelivery(job=job, success=True, error=None), fence, "", "doc",
                              adapters=None, loop=None, verbose=False, execution_token=None)
    assert "_quiet_reason" not in job


def test_stamped_silent_docs_leave_continuity_unchanged(tmp_path):
    with jobs.use_cron_store(tmp_path):
        directory = jobs.get_cron_output_dir() / "abcdef"
        directory.mkdir(parents=True)
        (directory / "2026-12-07_07-00-00.md").write_text(_agent_doc("Disk at 91%"), encoding="utf-8")
        _save("abcdef", "a" * 32, _agent_doc("[SILENT] all quiet"), "agent_silent", stem="2026-12-07_08-00-00")
        _save("abcdef", "b" * 32, "# Cron Job: w\n**Mode:** monitor\n**Status:** no_change (agent run suppressed)\n",
              "monitor_unchanged", stem="2026-12-07_09-00-00")
        _save("abcdef", "c" * 32, "# Cron Job: w\n\n**Job ID:** abcdef\n**Mode:** script\n**Status:** silent (empty output)\n",
              "script_empty", stem="2026-12-07_10-00-00")  # an agent job's script printed nothing
        prompt, injected = _inject_context_from({"id": "abcdef", "context_from": ["self"]}, "next")
        assert injected and "Disk at 91%" in prompt and "hermes-cron-run" not in prompt


def test_cron_runs_prints_reasons_only_for_completed_suppressed_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen: list = []

    def run(output, code, *, success=True, outcome="suppressed"):
        row = executions.create_execution("quietjob", source="builtin")
        _save("quietjob", row["id"], output, code, stem=f"2026-12-07_08-00-0{len(seen)}")
        executions.finish_execution(row["id"], success=success, delivery_outcome=outcome,
                                    error=None if success else "script exited 3")
        seen.append(row["id"])
        return row["id"]
    unchanged = run("# Cron Job: w\n**Status:** no_change (agent run suppressed)\n", "monitor_unchanged")
    delivered = run(_agent_doc("[SILENT] x"), "agent_silent", outcome="delivered")
    failed = run("# Cron Job: w\n**Status:** silent (empty output)\n", "script_empty", success=False, outcome="failed")
    from hermes_cli.cron import cron_runs

    cron_runs("quietjob", limit=10)

    out = capsys.readouterr().out.splitlines()
    detail = {line.split()[0]: out[i + 1].strip() if i + 1 < len(out) else ""
              for i, line in enumerate(out) if line and not line.startswith(" ")}
    assert detail[unchanged] == "quiet: monitor source unchanged since the last check"
    assert not detail[delivered].startswith("quiet:")
    assert detail[failed] == "script exited 3"
    assert sum("quiet:" in line for line in out) == 1
