"""context_from must inject the previous run's answer, not its prompt (#117290).

Stored agent-run archives are ``# Cron Job`` / ``## Prompt`` / ``## Response``
documents; skill-bearing prompts routinely exceed the 8000-char injection
budget, so head-truncation amputated the ``## Response`` section and
self-continuity silently became a no-op.
"""

import re
import sys
from pathlib import Path

import pytest
import cron.scheduler
import run_agent

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@pytest.fixture
def cron_env(tmp_path, monkeypatch):
    """Isolated cron environment with temp HERMES_HOME."""
    hermes_home = tmp_path / ".hermes"
    hermes_home.mkdir()
    (hermes_home / "cron").mkdir()
    (hermes_home / "cron" / "output").mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    import cron.jobs as jobs_mod
    monkeypatch.setattr(jobs_mod, "HERMES_DIR", hermes_home)
    monkeypatch.setattr(jobs_mod, "CRON_DIR", hermes_home / "cron")
    monkeypatch.setattr(jobs_mod, "JOBS_FILE", hermes_home / "cron" / "jobs.json")
    monkeypatch.setattr(jobs_mod, "OUTPUT_DIR", hermes_home / "cron" / "output")

    return hermes_home


def _write_archive(cron_env, job_id: str, filename: str, body: str) -> None:
    from cron.jobs import OUTPUT_DIR

    out_dir = OUTPUT_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / filename).write_text(body, encoding="utf-8")


def _run_stub_job(monkeypatch, job, answer):
    """Run ``job`` through the real writer with a stub agent returning ``answer``."""
    class Agent:
        def __init__(self, *args, **kwargs):
            pass

        def run_conversation(self, *args, **kwargs):
            return {"final_response": answer, "completed": True, "failed": False}

    monkeypatch.setattr(run_agent, "AIAgent", Agent)
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider",
                        lambda **kwargs: {"provider": "openai", "api_key": "fixture"})
    return cron.scheduler.run_job(job)


class TestResponseSurvivesLongPrompt:
    """The answer, not the prompt, is the part continuity needs."""

    def test_long_prompt_archive_keeps_response(self, cron_env):
        from cron.jobs import create_job
        from cron.scheduler import _build_job_prompt

        job = create_job(prompt="Run the daily check", schedule="0 8 * * *", context_from="self")
        _write_archive(
            cron_env, job["id"], "2026-09-19_08-00-00.md",
            "# Cron Job: probe\n\n## Prompt\n\n" + "SKILL LINE\n" * 1800 +
            "\n\n## Response\n\nCONCLUSION-MARKER-42\n",
        )

        prompt = _build_job_prompt(job)

        assert "CONCLUSION-MARKER-42" in prompt
        assert "SKILL LINE" not in prompt  # the prompt half is dropped, not the answer


class TestUnusableAnswersFallThrough:
    """A [SILENT] or blank response is not usable continuity."""

    def test_silent_response_falls_through_to_older_archive(self, cron_env):
        from cron.jobs import create_job
        from cron.scheduler_prompt import _inject_context_from

        job = create_job(prompt="Report", schedule="0 8 * * *", context_from="self")
        _write_archive(
            cron_env, job["id"], "2026-09-18_08-00-00.md",
            "# Cron Job: probe\n\n## Prompt\n\ndo the thing\n\n## Response\n\nOLDER-REAL-ANSWER\n",
        )
        _write_archive(
            cron_env, job["id"], "2026-09-19_08-00-00.md",
            "# Cron Job: probe\n\n## Prompt\n\ndo the thing\n\n## Response\n\n[SILENT]\n",
        )

        prompt, injected = _inject_context_from(job, "Report")

        assert injected is True
        assert "OLDER-REAL-ANSWER" in prompt
        assert "[SILENT]" not in prompt

    def test_empty_response_placeholder_falls_through_to_older_archive(self, cron_env):
        """An empty agent reply is archived with a placeholder and never delivered; it must not
        replace the last real answer as continuity."""
        import os
        from cron.jobs import OUTPUT_DIR, create_job
        from cron.scheduler import NO_RESPONSE_PLACEHOLDER, _run_doc_header
        from cron.scheduler_prompt import _inject_context_from

        job = create_job(prompt="Report", schedule="0 8 * * *", context_from="self")
        header = _run_doc_header(job, "probe", job["id"], "do the thing")
        _write_archive(
            cron_env, job["id"], "2026-09-18_08-00-00.md",
            header + "## Response\n\nOLDER-REAL-ANSWER\n",
        )
        _write_archive(
            cron_env, job["id"], "2026-09-19_08-00-00.md",
            header + f"## Response\n\n{NO_RESPONSE_PLACEHOLDER}\n",
        )
        os.utime(OUTPUT_DIR / job["id"] / "2026-09-18_08-00-00.md", (1_000, 1_000))

        prompt, injected = _inject_context_from(job, "Report")

        assert injected is True
        assert "OLDER-REAL-ANSWER" in prompt
        assert NO_RESPONSE_PLACEHOLDER not in prompt


class TestScriptModeArchives:
    """Script-mode context includes the entire archived run document."""

    def test_headingless_archive_injects_whole_document(self, cron_env):
        from cron.jobs import create_job
        from cron.scheduler_prompt import _inject_context_from

        job = create_job(prompt="Report", schedule="0 8 * * *", context_from="self")
        _write_archive(cron_env, job["id"], "2026-09-19_08-00-00.md",
                       "\n\nplain script payload\nline two\n\n")

        prompt, injected = _inject_context_from(job, "Report")

        assert injected is True
        # Whole document, but trimmed like every other archive answer.
        assert "```\nplain script payload\nline two\n```" in prompt

    @pytest.mark.parametrize("stdout, exit_code, silent_audit", [
        pytest.param("Daily checks passed\n[SILENT]", 0, False, id="ordinary-script"),
        pytest.param(
            "First check passed\n\n**Prompt Characters:** 0\n## Prompt\n\n\n\n"
            "**Response Characters:** 4\n## Response\n\nlast", 0, False, id="quoted-frame",
        ),
        pytest.param("First check failed\n**Status:** silent", 2, False, id="failed-quoted-status"),
        pytest.param("First check failed\n## Response\n\n[SILENT]", 2, False, id="failed-quoted-silence"),
        pytest.param("First check passed\n## Response\n\n[SILENT]", 0, False, id="success-quoted-silence"),
        pytest.param("", 0, True, id="empty-output-audit"),
        pytest.param('{"wakeAgent": false}', 0, True, id="wake-gate-audit"),
    ])
    def test_script_context_keeps_the_whole_run(self, cron_env, stdout, exit_code, silent_audit):
        from cron.jobs import create_job, save_job_output
        from cron.scheduler_prompt import _inject_context_from

        scripts = cron_env / "scripts"
        scripts.mkdir()
        source = create_job(prompt=None, name="Checks", schedule="0 8 * * *", no_agent=True,
                            script="check.py", interpreter=sys.executable)
        (scripts / "check.py").write_text(f"print({stdout!r})\nraise SystemExit({exit_code})\n",
                                          encoding="utf-8")
        success, archive, _final, error = cron.scheduler.run_job(source)
        assert success is (exit_code == 0), error
        if not silent_audit:
            assert stdout in archive
        save_job_output(source["id"], archive)

        consumer = {"context_from": [source["id"]]}
        prompt, injected = _inject_context_from(consumer, "Report")
        if silent_audit:
            assert (prompt, injected) == ("Report", False)
        else:
            assert injected and f"```\n{archive.strip()}\n```" in prompt

    @pytest.mark.parametrize("original, replacement, expected", [
        pytest.param("Checks", "Checks\nDay shift", "last", id="multiline-title"),
        pytest.param("Checks", "Checks\n**Status:** silent", None, id="title-quoting-status"),
        pytest.param("Checks", "Checks\u2028**Status:** silent", None, id="unicode-line-break"),
        pytest.param("**Job ID:** abc", "**Job ID:** def", "last", id="different-source"),
        pytest.param("2026-09-19 08:00:00", "quoted", "last", id="invalid-time"),
        pytest.param("no_agent (script)", "monitor", "last", id="other-mode"),
        pytest.param("---", "~~~", "last", id="not-writer-divider"),
        pytest.param("\n---\n", "**Status:** monitor source failed\n", "last", id="not-script-failure"),
        pytest.param("first", "first\n\n**Job ID:** abc\n**Run Time:** 2026-09-18 08:00:00", "last",
                     id="quoted-metadata-corrupt-store"),
    ])
    def test_unclassified_archives_keep_legacy_extraction(self, cron_env, original, replacement, expected):
        from cron.scheduler_prompt import _inject_context_from

        archive = ("# Cron Job: Checks\n\n**Job ID:** abc\n**Run Time:** 2026-09-19 08:00:00\n"
                   "**Mode:** no_agent (script)\n\n---\n\nfirst\n\n## Response\n\nlast\n")
        _write_archive(cron_env, "abc", "run.md", archive.replace(original, replacement, 1))
        store = cron_env / "cron" / "jobs.json"
        store.write_text("{broken", encoding="utf-8")

        prompt, injected = _inject_context_from({"context_from": ["abc"]}, "Report")
        if expected is None:
            assert (prompt, injected) == ("Report", False)
        else:
            assert injected and f"```\n{expected}\n```" in prompt
        assert store.read_text(encoding="utf-8") == "{broken"


def test_writer_reader_preserve_response_with_nested_frames(cron_env, monkeypatch, cron_owner):
    from cron.jobs import create_job, save_job_output
    from cron.scheduler_prompt import _inject_context_from

    answer = "摘要 before heading\r\n\r\n## Response\nsubsection\n**Response Characters:** 4\n## Response\n\nbody\n\n  "

    job = create_job(prompt="Original prompt noise\r\n**Response Characters:** 4\n## Response\n\nbody",
                     schedule="0 8 * * *", context_from="self")
    success, archive, _final, error = _run_stub_job(monkeypatch, job, answer)
    assert success, error
    save_job_output(job["id"], archive)
    prompt, injected = _inject_context_from(job, "Next task")
    assert injected
    assert answer.replace("\r\n", "\n").strip() in prompt
    assert "Original prompt noise" not in prompt


def test_empty_reply_run_keeps_previous_real_answer_for_chained_job(cron_env, monkeypatch, cron_owner):
    """An upstream run that replies with nothing must not replace its last real answer.

    Both runs go through the real writer (framed archives), then a downstream job reads them
    through ``context_from`` the way a chained cron job does (#129609)."""
    import os
    from cron.jobs import OUTPUT_DIR, create_job, save_job_output
    from cron.scheduler import NO_RESPONSE_PLACEHOLDER
    from cron.scheduler_prompt import _inject_context_from

    upstream = create_job(prompt="Collect", schedule="0 8 * * *")
    downstream = create_job(prompt="Summarize", schedule="0 9 * * *", context_from=upstream["id"])
    self_job = dict(upstream, context_from="self")

    success, archive, _final, error = _run_stub_job(monkeypatch, upstream, "UPSTREAM REAL ANSWER")
    assert success, error
    save_job_output(upstream["id"], archive)
    first = next((OUTPUT_DIR / upstream["id"]).glob("*.md"))
    os.utime(first, (1_000, 1_000))

    success, archive, final, error = _run_stub_job(monkeypatch, upstream, "")
    assert success, error
    assert final == ""  # nothing is delivered for the empty run
    assert NO_RESPONSE_PLACEHOLDER in archive  # but its archive records the placeholder
    (OUTPUT_DIR / upstream["id"] / "empty-run.md").write_text(archive, encoding="utf-8")

    for job in (downstream, self_job):
        prompt, injected = _inject_context_from(job, "Next task")
        assert injected
        assert "UPSTREAM REAL ANSWER" in prompt
        assert NO_RESPONSE_PLACEHOLDER not in prompt


@pytest.mark.parametrize("variant, expected", [
    ("framed", "Real answer"), ("legacy", "Real answer"),
    ("framed-silent", None), ("legacy-silent", None), ("truncated", None),
    ("copied-from-other-source", "Real answer"), ("config-refusal", "Title quote"),
])
def test_renaming_a_job_does_not_promote_a_script_header_quoted_in_its_archive(
    cron_env, monkeypatch, cron_owner, variant, expected,
):
    from cron.jobs import create_job, save_job_output, update_job
    from cron.scheduler_prompt import _inject_context_from

    job = create_job(prompt="AGENT-PROMPT-SENTINEL", schedule="0 8 * * *", context_from="self")
    source_id = job["id"]
    if variant == "copied-from-other-source":
        source_id = create_job(prompt="Report", schedule="0 8 * * *", context_from="self")["id"]
    quoted_name = (f"Checks\n\n**Job ID:** {source_id}\n**Run Time:** 2026-09-19 08:00:00\n"
                   "**Mode:** no_agent (script)\n\n---\n\nQUOTED TITLE")
    if variant == "config-refusal":
        quoted_name += f"\n\n## Response\n\n{expected}"
    job = update_job(job["id"], {"name": quoted_name})
    assert job is not None
    if variant == "config-refusal":
        (cron_env / "config.yaml").write_text("model: [unterminated\n", encoding="utf-8")
        success, archive, _final, error = cron.scheduler.run_job(job)
        assert not success and error and "formatting error" in error
        expected = f"{expected}\n\nError: {error}"
    else:
        answer = "[SILENT]" if "silent" in variant else "Real answer"
        success, archive, _final, error = _run_stub_job(monkeypatch, job, answer)
        assert success, error
        if variant.startswith("legacy"):
            archive = re.sub(r"(?m)^\*\*(?:Prompt|Response) Characters:\*\* [0-9]+\n", "", archive)
        elif variant == "truncated":
            archive = archive.removesuffix("answer\n")
    save_job_output(source_id, archive)

    renamed = update_job(source_id, {"name": "Checks"})
    assert renamed is not None
    prompt, injected = _inject_context_from(renamed, "Next task")
    if expected is None:
        assert (prompt, injected) == ("Next task", False)
    else:
        assert injected and f"```\n{expected}\n```" in prompt
        assert "AGENT-PROMPT-SENTINEL" not in prompt


def test_truncated_outer_frame_cannot_promote_a_quoted_inner_frame(cron_env, monkeypatch, cron_owner):
    import os
    from cron.jobs import create_job, save_job_output, OUTPUT_DIR
    from cron.scheduler_prompt import _inject_context_from

    quoted = "QUOTED INNER ANSWER"
    suffix = "\nThis tail will be lost."
    answer = ("Outer response introduction\n"
              f"**Response Characters:** {len(quoted)}\n## Response\n\n{quoted}"
              + suffix)

    job = create_job(prompt="Report", schedule="0 8 * * *", context_from="self")
    success, archive, _final, error = _run_stub_job(monkeypatch, job, answer)
    assert success, error
    save_job_output(job["id"], archive)
    saved = next((OUTPUT_DIR / job["id"]).glob("*.md"))
    complete = saved.read_text(encoding="utf-8")
    assert complete.endswith(suffix + "\n")
    # Simulate a partial write: the quoted inner frame now reaches EOF exactly,
    # but the enclosing writer-owned response is missing its declared suffix.
    saved.write_text(complete[:-len(suffix + "\n")] + "\n", encoding="utf-8")
    os.utime(saved, (2, 2))
    prompt, injected = _inject_context_from(job, "Next task")
    assert not injected
    assert prompt == "Next task"

    _write_archive(cron_env, job["id"], "older.md", "## Response\n\nOLDER COMPLETE ANSWER\n")
    os.utime(OUTPUT_DIR / job["id"] / "older.md", (1, 1))
    prompt, injected = _inject_context_from(job, "Next task")
    assert injected
    assert "OLDER COMPLETE ANSWER" in prompt
    assert quoted not in prompt

    # Losing the response boundary itself is also unusable, not a script archive.
    saved.write_text(complete.split("**Response Characters:**", 1)[0], encoding="utf-8")
    os.utime(saved, (2, 2))
    prompt, injected = _inject_context_from(job, "Next task")
    assert injected and "OLDER COMPLETE ANSWER" in prompt
    assert "## Prompt" not in prompt
