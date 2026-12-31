"""Cron job prompt assembly: context_from injection, skill loading, the assembled-prompt
injection scan, and the credential-exfil / config-block guards.

Split out of ``cron.scheduler``. Import names from this module directly (``cron.scheduler`` only
imports the few it calls itself). Origin-resident helpers and sibling split modules are reached
late-bound (``_sched`` / module refs at the bottom) so monkeypatching the defining module works.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from hermes_time import now as _hermes_now
from typing import Optional

from agent.hook_output_spill import spill_injected
from cron import prompt_scan
from cron.scheduler_failure_copy import script_failure_summary
from terminal_backends.terminal_scope import terminal_env
from tools.results import DEFAULT_RESULT_SIZE_CHARS

# Log-record parity with the origin module.
logger = logging.getLogger("cron.scheduler")


def _parse_wake_gate(script_output: str) -> bool:
    """Wake gate: False only if the last non-empty stdout line is JSON ``{"wakeAgent": false}``
    (agent skipped entirely — no LLM run, no delivery); anything else wakes normally.

    Any other output (non-JSON, missing flag, gate absent, or ``wakeAgent: true``) means wake the agent
    normally. See #1232.
    """
    stripped_lines = [line for line in (script_output or "").splitlines() if line.strip()]
    if not stripped_lines:
        return True
    try:
        gate = json.loads(stripped_lines[-1].strip())
    except (json.JSONDecodeError, ValueError):
        return True
    return not isinstance(gate, dict) or gate.get("wakeAgent", True) is not False


def _prepend_context_block(prompt: str, heading: str, intro: str, body: str) -> str:
    """Prefix ``prompt`` with a fenced ``## heading`` data block."""
    return f"## {heading}\n{intro}\n\n```\n{body}\n```\n\n{prompt}"


def _job_skill_names(job: dict) -> list[str]:
    """Normalized skill names from ``skills`` (list or str) or the legacy singular ``skill``."""
    skills = job.get("skills")
    if skills is None:
        legacy = job.get("skill")
        skills = [legacy] if legacy else []
    elif isinstance(skills, str):
        skills = [skills]
    return [str(name).strip() for name in skills if str(name).strip()]


_MIN_CONTEXT_CHARS = 8000  # what each source keeps when a job reads from many

_SELF_CONTEXT_INTRO = (
    "The following is this job's most recent non-silent output from a previous run. Use it "
    "for continuity: avoid repeating what was already reported, and continue where the last "
    "run left off."
)
_UPSTREAM_CONTEXT_INTRO = (
    "The following is the most recent output from a preceding cron job. Use it as context for "
    "your analysis."
)

# Run-document length frames. The writer (``cron.scheduler.run_job``) stamps
# these labels; the reader below parses them. Defined here (not in scheduler.py)
# because this module binds ``_sched`` only at import tail, so module-level
# patterns cannot be built from scheduler attributes without an import cycle.
_PROMPT_FRAME = "**Prompt Characters:** "
_RESPONSE_FRAME = "**Response Characters:** "
_PROMPT_HEADING = "## Prompt\n\n"
_RESPONSE_HEADING = "## Response\n\n"
_PROMPT_SEPARATOR = "\n\n"  # writer's blank line after the prompt body
_RESPONSE_TERMINATOR = "\n"  # writer's trailing newline after the response body
# Archive text for a run whose agent produced no reply (nothing is delivered for it).
NO_RESPONSE_PLACEHOLDER = "(No response generated)"
_PROMPT_FRAME_RE = re.compile(
    rf"(?m)^{re.escape(_PROMPT_FRAME)}(\d+)\n{re.escape(_PROMPT_HEADING)}")
_RESPONSE_FRAME_RE = re.compile(
    rf"(?m)^{re.escape(_RESPONSE_FRAME)}(\d+)\n{re.escape(_RESPONSE_HEADING)}")


def _job_doc_header(job_name: str, job_id: str, now_iso: str, mode: str) -> str:
    """Common markdown header for the short-circuit run docs (no_agent / monitor)."""
    return (
        f"# Cron Job: {job_name}\n\n"
        f"**Job ID:** {job_id}\n"
        f"**Run Time:** {now_iso}\n"
        f"**Mode:** {mode}\n"
    )


def _archive_answer(archive: str) -> str | None:
    """The reusable answer of a stored run, using its length frame when available.

    Framed runs (``_PROMPT_FRAME``/``_RESPONSE_FRAME`` stamps) validate the
    response length before whitespace normalization, so quoted frames inside the
    prompt or answer can never become boundaries and a truncated write is
    rejected. Archives without the heading (script-mode runs) stay whole-document.
    For legacy unframed archives the LAST ``## Response`` occurrence is the
    writer's boundary — the assembled prompt half can itself carry the literal
    heading (a skill documenting its response format, an injected previous answer
    quoting it), so an early split would re-inject the prompt noise this
    extraction exists to drop.
    ``None`` marks "no usable answer" — a blank, empty-reply placeholder, or silent
    response (any form the delivery lane itself suppresses) — so the caller falls
    through to an older archive instead of injecting prompt noise the job already has.
    """
    # New writers stamp the prompt length outside user-owned text. Jump past
    # that prompt instead of searching its quoted markers for a response frame.
    prompt_frame = _PROMPT_FRAME_RE.search(archive)
    if (prompt_frame is not None
            and archive.find(_PROMPT_HEADING) == prompt_frame.end() - len(_PROMPT_HEADING)):
        response_start = prompt_frame.end() + int(prompt_frame.group(1)) + len(_PROMPT_SEPARATOR)
        frame = _RESPONSE_FRAME_RE.match(archive, response_start)
        tail = archive[frame.end():] if frame is not None else ""
        # A missing or truncated writer-owned boundary is unusable.
        if (frame is None or len(tail) != int(frame.group(1)) + len(_RESPONSE_TERMINATOR)
                or not tail.endswith(_RESPONSE_TERMINATOR)):
            return None
        answer = tail[:-len(_RESPONSE_TERMINATOR)].strip()
    elif "## Response" not in archive:
        return archive.strip()
    else:
        answer = archive.rpartition("## Response")[2].strip()
    if (not answer or answer == NO_RESPONSE_PLACEHOLDER
            or _sched._is_cron_silence_response(answer)):
        return None
    return answer


def redact_run_document(document: str, redact: Callable[[str], str]) -> str:
    """*document* masked part by part with its length frames recounted, for the last write that masks it.

    Masking changes lengths, so frames stamped before it no longer fit and ``_archive_answer`` found no
    answer (#153079). Text without intact frames is masked as a whole."""
    prompt_at = _PROMPT_FRAME_RE.search(document)
    if prompt_at is None or document.find(_PROMPT_HEADING) != prompt_at.end() - len(_PROMPT_HEADING):
        return redact(document)
    try:
        prompt_end = prompt_at.end() + int(prompt_at.group(1))
        response_at = _RESPONSE_FRAME_RE.match(document, prompt_end + len(_PROMPT_SEPARATOR))
        response_length = int(response_at.group(1)) if response_at else -1
    except (ValueError, OverflowError):  # a stamp no writer made
        return redact(document)
    if response_at is None or len(document) != response_at.end() + response_length + len(_RESPONSE_TERMINATOR):
        return redact(document)
    title, prompt, response = map(redact, (document[:prompt_at.start()], document[prompt_at.end():prompt_end],
                                           document[response_at.end():-len(_RESPONSE_TERMINATOR)]))

    def framed(prompt_stamp: object, response_stamp: object) -> str:
        return (f"{title}{_PROMPT_FRAME}{prompt_stamp}\n{_PROMPT_HEADING}{prompt}{_PROMPT_SEPARATOR}"
                f"{_RESPONSE_FRAME}{response_stamp}\n{_RESPONSE_HEADING}{response}{_RESPONSE_TERMINATOR}")

    whole = redact(document)
    if whole != framed(prompt_at.group(1), response_at.group(1)):
        return whole  # a secret spans two parts (a private key cut by the prompt's end)
    return framed(len(prompt), len(response))


def _clip_to_context_budget(text: str, output_file: Path, limit: int) -> str:
    """Clip oversized context head+tail; conclusions and summaries sit at the end. The marker names the
    run document that already holds the whole text; a sandboxed agent, which has no ``cron/output``
    mount, gets the shared preview and a copy it can open. Text the injection scanner flags is never
    pointed at: the scan of the finished prompt would not see the omitted part."""
    if len(text) <= limit:
        return text
    cleaned, flagged = prompt_scan._scan_cron_skill_assembled(text)
    if not flagged and (terminal_env("TERMINAL_ENV") or "local").strip().lower() != "local":
        return spill_injected(cleaned, source="job output", limit=limit)
    keep = limit // 2
    omitted = len(text) - 2 * keep
    where = ("withheld by the prompt-injection scan" if flagged
             else f"the full output is in {output_file} (open it with read_file)")
    return f"{text[:keep]}\n\n[... {omitted} chars omitted; {where} ...]\n\n{text[-keep:]}"


def _job_tool_names(job: dict) -> set[str]:
    """Tool names this job's run gets: its allowlist resolved against the platform config."""
    from hermes_cli.config import load_config_readonly
    from tools.toolsets import _select_tool_names
    cfg = load_config_readonly()
    return _select_tool_names(_sched._resolve_cron_enabled_toolsets(job, cfg),
                              _sched._resolve_cron_disabled_toolsets(cfg), quiet_mode=True)


def _can_defer_skill_bodies(job: dict) -> bool:
    """True when a skill body may be left out of the wake prompt for the run to fetch itself.
    Deferral needs the scheduled agent to load the body on its own (its selected tools include
    ``skill_view``) and the job's own prompt to name the task: a skills-only job (empty prompt)
    IS the skill, and a selection without ``skill_view`` (explicit zero toolsets, restricted
    notification-only selections) could never recover the omitted instructions — both keep the
    eager body. Unreadable tool selection keeps it too: eager is the safe fallback."""
    if not str(job.get("prompt") or "").strip():
        return False
    try:
        return "skill_view" in _job_tool_names(job)
    except Exception:
        logger.debug("cron: tool resolution failed; keeping the eager skill body", exc_info=True)
        return False


def _bound_script_output(job: dict, output: str) -> str:
    """Script output by the tool-result limit; whole for a job that could not open the saved file. Scanned
    before it is saved, because the scan of the finished prompt only sees the preview."""
    if len(output) <= DEFAULT_RESULT_SIZE_CHARS:
        return output
    if not _job_tool_names(job) & {"read_file", "terminal"}:
        return output
    output = _scan_assembled_cron_prompt(output, job, has_injected_data=True)
    preview = spill_injected(output, source="script output")
    return preview if "full content saved to" in preview.partition("\n")[0] else output


def _inject_context_from(job: dict, prompt: str) -> tuple[str, bool]:
    """Prepend the latest output of each ``context_from`` job; returns ``(prompt, injected)``."""
    context_from = job.get("context_from")
    if not context_from:
        return prompt, False
    from cron.jobs import get_cron_output_dir
    output_dir = get_cron_output_dir()
    if isinstance(context_from, str):
        context_from = [context_from]
    injected = False
    # All sources together stay near one tool result, however many the job reads from.
    limit = max(_MIN_CONTEXT_CHARS, DEFAULT_RESULT_SIZE_CHARS // max(1, len(context_from)))
    for source_job_id in context_from:
        # "self" = the job's own id: continuity across runs without touching session history.
        if isinstance(source_job_id, str) and source_job_id.strip().lower() == "self":
            source_job_id = str(job.get("id") or "")
        is_self = source_job_id == job.get("id")
        # Traversal guard — valid job IDs are hex strings.
        if not source_job_id or not all(c in "0123456789abcdef" for c in source_job_id):
            logger.warning(
                "context_from: skipping invalid job_id %r for job_id=%r name=%r%s",
                source_job_id, job.get("id"), job.get("name"),
                _delivery._cron_job_origin_log_suffix(job),
            )
            continue
        try:
            output_files = sorted(
                (output_dir / source_job_id).glob("*.md"), key=lambda f: f.stat().st_mtime,
                reverse=True,
            )
            latest_output = ""
            for output_file in output_files:
                candidate = output_file.read_text(encoding="utf-8-sig")
                # Only the run header describes suppression; script/agent payloads can
                # quote these markers. Keep error documents useful for recovery context.
                header = candidate.split("\n---\n", 1)[0].split("\n## Prompt", 1)[0]
                silent_audit = candidate.startswith("# Cron Job:") and any(
                    line.startswith(("**Status:** no_change", "**Status:** silent",
                                     "Script gate returned `wakeAgent=false`"))
                    for line in header.splitlines()
                )
                if not candidate.strip() or silent_audit:
                    continue
                answer = _archive_answer(candidate)
                if answer is None:
                    continue  # [SILENT]/blank response — try an older archive
                latest_output = answer
                break
            if not latest_output:
                continue  # silent skip — no archive with a usable answer
            latest_output = _clip_to_context_budget(latest_output, output_file, limit)
            if is_self:
                from cron.delivery_outcome import previous_output_delivery_note
                intro = f"{_SELF_CONTEXT_INTRO} {previous_output_delivery_note(job)}".rstrip()
                prompt = _prepend_context_block(
                    prompt, "Your previous run's output", intro, latest_output)
            else:
                prompt = _prepend_context_block(
                    prompt, f"Output from job '{source_job_id}'", _UPSTREAM_CONTEXT_INTRO,
                    latest_output,
                )
            injected = True
        except (OSError, PermissionError) as e:
            # silent skip — never put error text into the prompt
            logger.warning("context_from: failed to read output for job %r: %s", source_job_id, e)
    return prompt, injected


def _load_cron_skill_parts(job: dict, skill_names: list[str]) -> list[str]:
    """Load each named skill/bundle into prompt parts; unknown ones are skipped with a notice."""
    from tools.skills_tool import skill_view
    from tools.skill_usage import bump_use
    from agent.skill_bundles import build_bundle_invocation_message, resolve_bundle_command_key
    from agent.skill_commands import _SKILL_DIR_NOTE, _inject_skill_config, ambiguous_skill_label
    from agent.skill_utils import normalize_skill_lookup_name
    job_label = job.get("name", job.get("id"))
    task_id = str(job.get("id") or "") or None
    parts: list[str] = []
    skipped: list[str] = []

    def _skip(msg: str, *args, label: str | None = None) -> None:
        logger.warning("Cron job '%s': " + msg, job_label, *args)
        skipped.append(label or skill_name)

    defer_bodies = _can_defer_skill_bodies(job)
    for skill_name in skill_names:
        # Bundles shadow same-slug skills, mirroring the CLI/gateway slash-command path.
        bundle_key = resolve_bundle_command_key(skill_name.lstrip("/"))
        if bundle_key:
            # Bundles stay eager by design — the invocation message is the task itself.
            bundle_payload = build_bundle_invocation_message(
                bundle_key, user_instruction="", task_id=task_id)
            if bundle_payload:
                if parts:
                    parts.append("")
                parts.append(bundle_payload[0])
            else:
                _skip("bundle '%s' could not load any skills, skipping", skill_name)
            continue

        try:
            loaded = json.loads(skill_view(normalize_skill_lookup_name(skill_name)))
        except (json.JSONDecodeError, TypeError):
            _skip("skill '%s' returned invalid JSON, skipping", skill_name)
            continue
        if ambiguous := ambiguous_skill_label(skill_name, loaded):
            _skip("%s — skipping", ambiguous, label=ambiguous)
            continue
        if not loaded.get("success"):
            _skip(
                "skill not found, skipping — %s",
                loaded.get("error") or f"Failed to load skill '{skill_name}'")
            continue

        # The prompt carries only the skill index entry, but this read still
        # crosses the cron execution boundary. Scan the body here so deferred
        # loading cannot bypass cron's injection guard.
        _, scan_error = prompt_scan._scan_cron_skill_assembled(str(loaded.get("content") or ""))
        if scan_error:
            logger.warning(
                "Cron job '%s': loaded skill '%s' blocked by injection scanner — %s",
                job_label, skill_name, scan_error,
            )
            raise _sched.CronPromptInjectionBlocked(scan_error)

        try:
            bump_use(skill_name, task_id=task_id)
        except Exception:
            logger.debug("Cron job: failed to bump skill usage for '%s'", skill_name, exc_info=True)

        if parts:
            parts.append("")
        description = str(loaded.get("description") or "").strip()
        if defer_bodies:
            parts.extend([
                f'[The "{skill_name}" skill is available for this job. Use skill_view(name="{normalize_skill_lookup_name(skill_name)}") to load its instructions when needed.]',
                f"Description: {description}" if description else "",
            ])
        else:
            # This run could never recover an omitted body (no skill_view, or the prompt-less
            # skill IS the task), so keep upstream's eager wording byte-exact.
            parts.extend([
                f'[IMPORTANT: The user has invoked the "{skill_name}" skill, indicating they want you to follow its instructions. The full skill content is loaded below.]',
                "",
                str(loaded.get("content") or "").strip()])
        # Match the interactive skill path: external skills do not live under
        # ~/.hermes/skills, so give cron the resolved directory for scripts. Deferred
        # runs need it too: the body is fetched later, the directory is tiny.
        if loaded.get("skill_dir"):
            parts.extend(["", f"[Skill directory: {loaded['skill_dir']}]", _SKILL_DIR_NOTE])
        _inject_skill_config(loaded, parts)

    if skipped:
        parts.insert(0, (
            f"[IMPORTANT: The following skill(s) were listed for this job but could not be found "
            f"and were skipped: {', '.join(skipped)}. "
            f"Start your response with a brief notice so the user is aware, e.g.: "
            f"'⚠️ Skill(s) not found and skipped: {', '.join(skipped)}']"
        ))
    return parts


_CRON_HINT = (
    "[IMPORTANT: You are running as a scheduled cron job. "
    "DELIVERY: Your final response will be automatically delivered "
    "to the user — do NOT use send_message or try to deliver "
    "the output yourself. Just produce your report/output as your "
    "final response and the system handles the rest. "
    "SILENT: If there is genuinely nothing new to report, respond "
    "with exactly \"[SILENT]\" (nothing else) to suppress delivery. "
    "[SILENT] is a literal ASCII control token — never translate or "
    "rephrase it, whatever language the rest of your answer uses. "
    "Never combine [SILENT] with content — either report your "
    "findings normally, or say [SILENT] and nothing more. "
    "FAILURE: If a delegated child fails and this cron run must be "
    "recorded as failed, put [CRON_FAILURE] on the first line by itself, "
    "then explain the child failure on following lines. "
    "RECURSION: This is a run of an EXISTING scheduled job — execute "
    "the task now. NEVER create or update a cron job because of "
    "recurring or future-schedule language in the task prompt below; "
    "treat phrasing like \"each Monday\" or \"every day at 9\" as "
    "context for this run, not as a request to schedule another job. "
    "Report a check that failed or could not be verified instead of answering "
    "[SILENT], unless the job sets its own rule for failures.]\n\n"
)


def _run_time_line(job: Optional[dict] = None) -> str:
    """This fire's wall-clock time in the job's pinned zone, else the configured one. The system
    prompt is date-only (byte-stable for caching), so without it a 07:00 brief can't tell itself
    from a 19:00 retry. Kept outside ``_CRON_HINT`` and after it: the hint stays byte-stable, and
    cron sessions are fresh per fire. A pinned job reads its schedule in its own zone, so its run
    time is stated there too (a 09:00 New York job is not told 06:00 from a Los Angeles profile)."""
    from cron.jobs_time import zone_for_job
    from hermes_time import safe_strftime
    now = _hermes_now()
    pinned = zone_for_job(job or {})
    if pinned is not None:
        now = now.astimezone(pinned)
    offset = now.strftime("%z")
    zone = f" (UTC{offset[:3]}:{offset[3:]})" if offset else ""
    return f"[CURRENT RUN TIME: {safe_strftime(now, '%A, %Y-%m-%d %H:%M %Z').strip()}{zone}]\n\n"


def _build_job_prompt(
    job: dict, prerun_script: Optional[tuple] = None, extra_prompt: Optional[str] = None,
    runtime_data_prompt: Optional[str] = None,
) -> Optional[str]:
    """Build the effective prompt for a cron job, optionally loading skills first.
    ``prerun_script``: cached ``(success, stdout)`` from a script the caller already ran (wake-gate
    check) — skips re-execution. ``extra_prompt``: user-authored per-run ``## Run Context`` for this
    fire only, never persisted to the job. ``runtime_data_prompt`` is operator-configured runtime
    data (such as monitor output) and is scanned as injected data rather than user input.

    When provided, the script is not re-executed and the cached result is used for prompt injection. When
    omitted, the script (if any) runs inline as before. extra_prompt: Optional per-run context (from
    ``cronjob(action='run')``, 57331 — salvaged from #57342 by @liuhao1024).
    """
    user_prompt = str(job.get("prompt") or "")
    if extra_prompt:
        user_prompt = f"{user_prompt}\n\n## Run Context\n{extra_prompt}"
    prompt = user_prompt
    # Runtime DATA (script stdout, upstream output) legitimately quotes command-shape strings, so it
    # must not be scanned with the strict user-prompt set — see _scan_assembled_cron_prompt.
    has_injected_data = False
    if runtime_data_prompt:
        prompt = f"{prompt}\n\n## Run Context\n{runtime_data_prompt}"
        has_injected_data = True

    script_path = job.get("script")
    if script_path:
        success, script_output = (
            prerun_script if prerun_script is not None
            else _script._run_job_script(
                script_path, workdir=_sched._resolve_job_workdir(job, str(job.get("id") or "")),
                interpreter=job.get("interpreter")))
        if success and not script_output:
            return None  # no output → nothing to report, skip the AI call
        if success:
            heading, intro, body = (
                "Script Output", "The following data was collected by a pre-run script. "
                                 "Use it as context for your analysis.",
                _bound_script_output(job, script_output))
        else:
            # The model is told to report this and its reply is delivered to chat, so the captured
            # stderr (a traceback carrying the script's own command line, credentials included)
            # stays on this host: the full text goes to the local log, the model gets one vetted
            # line (#156227).
            logger.warning("Cron job '%s': pre-run script failed: %s", job.get("id"), script_output)
            heading, intro, body = (
                "Script Error", "The data-collection script failed. Report this to the user; its "
                                "full output is in the Hermes log on this machine (`hermes logs errors`).",
                script_failure_summary(script_output))
        prompt = _prepend_context_block(prompt, heading, intro, body)
        has_injected_data = True

    prompt, _ctx_injected = _inject_context_from(job, prompt)
    has_injected_data = has_injected_data or _ctx_injected

    # Durable per-job notepad; empty renders as "" so unused → byte-identical prompt.
    from cron import notepad as cron_notepad
    notepad_section = cron_notepad.render_notepad_section(str(job.get("id") or ""))
    if notepad_section:
        prompt = f"{notepad_section}{prompt}"
        has_injected_data = True

    prompt = _CRON_HINT + _run_time_line(job) + prompt
    skill_names = _job_skill_names(job)
    if not skill_names:
        return _scan_assembled_cron_prompt(
            prompt, job, has_skills=False, has_injected_data=has_injected_data,
            user_prompt=user_prompt,
        )

    parts = _load_cron_skill_parts(job, skill_names)
    stable_prefix = None
    if prompt:
        from agent.skill_commands import append_user_instruction
        parts.append("")
        # Skill blocks are stable per job config; the appended instruction is volatile per-run.
        # Declare that boundary for the Anthropic cache planner.
        # The skill blocks (and any skipped-skill notice) above are stable per job config; the appended
        # instruction carries the volatile per-run data (cron hint + prompt + script output + run context).
        # See #81867.
        stable_prefix = append_user_instruction(parts, prompt)
    assembled = _scan_assembled_cron_prompt("\n".join(parts), job, has_skills=True, user_prompt=user_prompt)
    if (
        stable_prefix
        and len(assembled) > len(stable_prefix)
        and assembled.startswith(stable_prefix)
    ):
        # Guarded: the scanner may mutate the bytes; mismatch → whole-message caching.
        from agent.prompt_cache_boundary import register_stable_prefix
        register_stable_prefix(stable_prefix)
    return assembled


def _scan_assembled_cron_prompt(
    assembled: str, job: dict, *, has_skills: bool = False, has_injected_data: bool = False,
    user_prompt: Optional[str] = None,
) -> str:
    """Scan the assembled cron prompt for injection; raise ``CronPromptInjectionBlocked`` on a hit.
    Needed because skill content is loaded from disk at runtime (never scanned at create/update)
    and cron auto-approves tool calls. Tier by what the prompt CONTAINS: user prompt + hint only →
    STRICT ``_scan_cron_prompt``; skills or injected data → LOOSER ``_scan_cron_skill_assembled``
    (command-shape patterns dropped, invisible unicode sanitized not blocked, so a false positive
    cannot permanently kill a job), and ``user_prompt`` on its own STRICT. With skills, invisible unicode
    in ``user_prompt`` is stripped before that scan; without skills it blocks.

    Since cron runs non-interactively (auto-approves tool calls), a malicious skill carrying an injection
    payload bypassed every gate. See #3968.
    """
    from tools.cronjob_tools import _scan_cron_prompt
    from cron.prompt_scan import _scan_cron_skill_assembled, _strip_invisible_unicode
    if has_skills or has_injected_data:
        # The cleaned (sanitized) prompt is what actually runs.
        assembled, scan_error = _scan_cron_skill_assembled(assembled)
        if not scan_error and user_prompt:
            # Skill jobs always ran with these characters stripped; refusing them now would stop stored jobs.
            scan_error = _scan_cron_prompt(_strip_invisible_unicode(user_prompt)[0] if has_skills else user_prompt)
    else:
        scan_error = _scan_cron_prompt(assembled)
    if scan_error:
        logger.warning(
            "Cron job '%s': assembled prompt blocked by injection scanner — %s",
            job.get("name") or job.get("id") or "<unknown>", scan_error)
        raise _sched.CronPromptInjectionBlocked(scan_error)
    return assembled


def _guard_job_credential_exfil(job: dict) -> None:
    """Fail closed (RuntimeError) if the stored provider/base_url pair could exfiltrate a key.
    Runtime backstop: jobs persisted before the create/update guard, or written directly to the
    store, reach provider resolution unchecked. Fallback providers come from operator config and
    are validated by the caller, not here."""
    try:
        from tools.cronjob_tools import _validate_cron_base_url
        err = _validate_cron_base_url(job.get("provider"), job.get("base_url"))
    except Exception as exc:
        # Fail CLOSED on validator/import errors — but only for jobs WITH a base_url override;
        # a job without one cannot exfiltrate via this path, so it still runs.
        err = (
            f"could not validate provider/base_url pair "
            f"({exc.__class__.__name__}: {exc}); refusing to run a job with "
            "an unverified base_url override"
        ) if job.get("base_url") else None
    if err:
        job_id = job.get("id")
        logger.error(
            "Job '%s': refusing to run — unsafe provider/base_url pair could "
            "exfiltrate a stored credential: %s",
            job_id, err)
        raise RuntimeError(f"Cron job '{job_id}' blocked for safety: {err}")


def _block_and_pause_job(
    job_id: str, job_name: str, reason: str) -> tuple[bool, str, str, Optional[str]]:
    """Fail a run closed and pause the job: an unrunnable job left enabled re-fires every tick
    forever; ``paused_at``/``paused_reason`` give an auditable record."""
    from cron.jobs import pause_job
    logger.error("Job '%s': %s", job_id, reason)
    try:
        pause_job(job_id, f"Auto-paused by scheduler: {reason}")
    except Exception:
        logger.exception("Job '%s': failed to auto-pause unrunnable job", job_id)

    now_iso = _hermes_now().strftime("%Y-%m-%d %H:%M:%S")
    doc = (
        f"# Cron Job: {job_name}\n\n"
        f"**Job ID:** {job_id}\n"
        f"**Run Time:** {now_iso}\n"
        f"**Status:** blocked (unrunnable job) — auto-paused\n\n"
        f"{reason}\n"
    )
    alert = f"⚠ Cron job '{job_name}' was auto-paused\n\n{reason}"
    return False, doc, alert, reason


# Late-bound origin namespace (see module docstring). Imported LAST so this module is fully
# populated before ``scheduler`` re-exports from it.
from cron import scheduler as _sched
from cron import scheduler_delivery as _delivery
from cron import scheduler_script as _script
