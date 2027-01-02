"""hermes hooks — inspect and manage shell-script hooks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List


# ``"name": `` with its string or number, or up to the bracket of its list or object, in text that is not valid
# JSON as a whole; a truncated string runs to the end.
_JSON_TEXT_FIELD_RE = re.compile(
    r'("([^"\\\n]{1,128}+)"\s*+:\s*+(")?+)(?(3)(?:[^"\\]|\\.)++\\?|(?:-?\d[\w.+\-]*+|(?=([\[{]))))', re.DOTALL)
# Header names that hold a credential but do not end in a word for one.
_CREDENTIAL_HEADERS = frozenset({"cookie", "set-cookie", "proxy-authorization"})


def _is_credential_name(key: str) -> bool:
    """Whether a field with this name holds a credential. Every check here uses it, and it sees only the
    name, so a value is masked the same whatever its length, type or depth."""
    from agent.redact import _is_numeric_secret_key  # health: allow PLC0415 -- keep CLI startup lean
    name = key.strip(" :=")  # {"Cookie:": "..."}
    return name.casefold() in _CREDENTIAL_HEADERS or _is_numeric_secret_key(name.replace("-", "_"))


def _redacted(text: str) -> str:
    from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- keep CLI startup lean
    return redact_sensitive_text(text, redact_url_credentials=True, keep_phone_numbers=True)


def _shown(value: Any) -> str:
    """*value* for the terminal with credentials masked: hook commands, matchers, URLs and output can
    carry them, and this output gets pasted into bug reports. ``security.redact_secrets: false`` turns
    it off. The approval prompt (``agent.shell_hooks.consent``) stays exact: it is what the user reviews.

    A hook's output is mostly JSON, so a field named like a credential is masked whatever its value
    looks like; the text redactor alone leaves short and unusual ones."""
    from agent.redact import _redact_enabled  # health: allow PLC0415 -- keep CLI startup lean
    text = str(value)
    if not _redact_enabled():
        return _redacted(text)
    if text.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(text)
        except (ValueError, RecursionError):
            parsed = None  # not JSON as a whole: masked as text below
        masked = _shown_json(parsed)
        if masked != parsed:
            return json.dumps(masked)
    return _redacted(_mask_json_fields(text))


def _mask_json_fields(text: str) -> str:
    """*text* with the values of its credential-named JSON fields masked, for text that is not JSON as a whole."""
    shown, pos = [], 0
    while match := _JSON_TEXT_FIELD_RE.search(text, pos):
        start, end = match.span()
        shown.append(text[pos:start])
        pos = end
        if not _is_credential_name(match[2]):
            shown.append(match[0])  # stops at an opening bracket, so the fields inside it are searched too
        elif not match[4]:
            shown.append(f"{match[1]}***")
        else:
            try:
                value, pos = json.JSONDecoder().raw_decode(text, end)
                masked = _shown_json(value, match[2])
            except (ValueError, RecursionError):  # cut off or not JSON: where the value ends is unknown
                return "".join([*shown, match[1], "***"])
            shown.append(match[1] + (text[end:pos] if masked == value else json.dumps(masked)))
    return "".join([*shown, text[pos:]])


def _shown_json(value: Any, key: str = "") -> Any:
    """:func:`_shown` for parsed JSON, by leaf: a text pass over the dumped JSON can swallow a closing
    quote, and the hook would look like it wrote broken JSON. *key* is the field the value sits under."""
    from agent.redact import _redact_enabled  # health: allow PLC0415 -- keep CLI startup lean
    from agent.redact_structured import distinct_keys  # health: allow PLC0415 -- keep CLI startup lean
    if isinstance(value, dict):
        shown = {}
        for name, (field, item) in zip(distinct_keys(value, [_shown(k) for k in value]), value.items(), strict=True):
            # {"password": {"value": "..."}}: text keeps the credential's name, a number (min_length) its own.
            inherits = _is_credential_name(key) and not isinstance(item, (int, float))
            shown[name] = _shown_json(item, key if inherits else field)
        return shown
    if isinstance(value, list):
        return [_shown_json(item, key) for item in value]
    if not value or isinstance(value, bool):
        return value
    if _redact_enabled() and _is_credential_name(key):
        return "***"
    return _shown(value) if isinstance(value, str) else value


def hooks_command(args) -> None:
    """Entry point for ``hermes hooks`` — dispatches to the requested action."""
    sub = getattr(args, "hooks_action", None)
    if not sub:
        print("Usage: hermes hooks {list|test|revoke|doctor}")
        print("Run 'hermes hooks --help' for details.")
        return
    handler = _ACTIONS.get(sub)
    if handler is None:
        print(f"Unknown hooks subcommand: {sub}")
        return
    handler(args)


# ---------------------------------------------------------------------------
# list
# ---------------------------------------------------------------------------

def _cmd_list(_args) -> None:
    from hermes_cli.config import load_config
    from agent import outbound_webhooks, shell_hooks

    cfg = load_config()
    specs = shell_hooks.iter_configured_hooks(cfg)
    outbound = outbound_webhooks.iter_configured_targets(cfg)
    _print_config_problems(cfg)

    if not specs and not outbound:
        print("No shell hooks or outbound webhooks configured in ~/.hermes/config.yaml.")
        print("See `hermes hooks --help` or")
        print("    apps/docs/content/en/user-guide/features/hooks.md")
        print("for the config schema and worked examples.")
        return

    if not specs:
        print("No shell hooks configured in ~/.hermes/config.yaml.")
    else:
        by_event: dict[str, list] = {}
        for spec in specs:
            by_event.setdefault(spec.event, []).append(spec)
        approved = shell_hooks.allowlisted_pairs()
        print(f"Configured shell hooks ({len(specs)} total):\n")
        for event in sorted(by_event):
            print(f"  [{event}]")
            for spec in by_event[event]:
                is_approved = (spec.event, spec.command) in approved
                status = "✓ allowed" if is_approved else "✗ not allowlisted"
                mode = ", async_rewake" if spec.async_rewake else ""
                print(f"    - {_shown(spec.command)}{_matcher_part(spec)} (timeout={spec.timeout}s{mode}, {status})")
                entry = shell_hooks.allowlist_entry_for(spec.event, spec.command) if is_approved else None
                if entry and entry.get("approved_at"):
                    print(f"      approved_at: {entry['approved_at']}")
                    if changed := shell_hooks.script_change_since_approval(entry, spec.command):
                        print(f"      ⚠ {changed} — it does not run until approved again (`hermes hooks doctor`)")
            print()

    if outbound:
        print(f"Configured outbound webhooks ({len(outbound)} total):\n")
        for target in outbound:
            signed = "signed" if target.secret else "UNSIGNED"
            print(f"  - {_shown(target.label)}")
            print(f"      url:     {_shown(target.url)}")
            print(f"      events:  {', '.join(target.events)}{_matcher_part(target)} (timeout={target.timeout}s, {signed})")
        print()


def _print_config_problems(cfg) -> int:
    """Name the ``hooks:`` entries the parser dropped or changed; returns how many."""
    from agent.shell_hooks import hook_config_problems

    problems = hook_config_problems(cfg.get("hooks"))
    if problems:
        print("Problems in the hooks: section of config.yaml:\n")
        for problem in problems:
            print(f"  ✗ {_shown(problem)}")
        print()
    return len(problems)


def _matcher_part(obj) -> str:
    return f" matcher={_shown(obj.matcher)!r}" if obj.matcher else ""


# ---------------------------------------------------------------------------
# test
# ---------------------------------------------------------------------------

# Synthetic kwargs matching the real invoke_hook() call sites. They go verbatim to
# agent.shell_hooks.run_once() -> the same _serialize_payload() production uses, so the
# stdin a script sees under `hooks test` / `hooks doctor` has the runtime shape.
# The example tool and model calls belong to the same delegate. Top-level calls omit both fields.
_EXAMPLE_DELEGATE = {"subagent_id": "sa-0-test", "parent_session_id": "parent-sess"}
_DEFAULT_PAYLOADS = {
    "pre_tool_call": {
        **_EXAMPLE_DELEGATE,
        "tool_name": "terminal", "args": {"command": "echo hello"},
        "session_id": "test-session", "task_id": "test-task", "tool_call_id": "test-call",
    },
    "on_tool_start": {
        **_EXAMPLE_DELEGATE,
        "tool_name": "terminal", "args": {"command": "echo hello"},
        "session_id": "test-session", "task_id": "test-task", "tool_call_id": "test-call",
    },
    "post_tool_call": {
        **_EXAMPLE_DELEGATE,
        "tool_name": "terminal", "args": {"command": "echo hello"},
        "session_id": "test-session", "task_id": "test-task", "tool_call_id": "test-call",
        "result": '{"output": "hello"}', "duration_ms": 42,
    },
    "pre_llm_call": {
        "session_id": "test-session", "user_message": "What is the weather?",
        "conversation_history": [], "is_first_turn": True, "model": "gpt-4", "platform": "cli",
    },
    "post_llm_call": {"session_id": "test-session", "model": "gpt-4", "platform": "cli"},
    "pre_verify": {
        "session_id": "test-session", "platform": "cli", "model": "gpt-4", "coding": True,
        "attempt": 0, "final_response": "All done — the change is applied.",
        "changed_paths": ["src/app.tsx"],
    },
    "on_session_start": {"session_id": "test-session"},
    "on_session_open": {"session_id": "test-session", "platform": "cli", "reason": "create"},
    "on_session_end": {
        "session_id": "test-session", "task_id": "test-task", "turn_id": "test-turn",
        "completed": True, "failed": False, "interrupted": False,
        "turn_exit_reason": "text_response(stop)", "model": "gpt-4", "platform": "cli",
        "conversation_id": "test-session",
    },
    "on_steer_drained": {
        "session_id": "test-session", "turn_id": "test-turn", "platform": "cli",
        "text": "use the staging database", "stage": "after_tools",
    },
    "on_session_finalize": {"session_id": "test-session"},
    "on_session_reset": {"session_id": "test-session"},
    "on_session_delete": {"session_id": "test-session", "reason": "delete", "profile": "default"},
    "pre_api_request": {
        **_EXAMPLE_DELEGATE,
        "session_id": "test-session", "task_id": "test-task", "platform": "cli",
        "model": "claude-sonnet-4-6", "provider": "anthropic",
        "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages",
        "api_call_count": 1, "message_count": 4, "tool_count": 12,
        "approx_input_tokens": 2048, "request_char_count": 8192, "max_tokens": 4096,
    },
    "post_api_request": {
        **_EXAMPLE_DELEGATE,
        "session_id": "test-session", "task_id": "test-task", "platform": "cli",
        "model": "claude-sonnet-4-6", "provider": "anthropic",
        "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages",
        "api_call_count": 1, "api_duration": 1.234,
        "started_at": 1756000000.0, "ended_at": 1756000001.234, "first_chunk_at": 1756000000.512,
        "finish_reason": "stop", "message_count": 4, "response_model": "claude-sonnet-4-6",
        "usage": {"input_tokens": 2048, "output_tokens": 512}, "context_length": 200000,
        "assistant_content_chars": 1200, "assistant_tool_call_count": 0,
        # Per-advisor metrics on a MoA turn, None otherwise: MoA returns only the aggregator's
        # response, so without this an observer cannot see or price the fan-out.
        "moa_references": None,
        # {"provider", "model"} of the aggregator on a MoA turn, whose own provider/model name the preset.
        "moa_aggregator": None,
    },
    "pre_auxiliary_call": {
        **_EXAMPLE_DELEGATE,
        "aux_task": "title_generation", "session_id": "test-session", "task_id": "test-task",
        "turn_id": "test-turn", "api_request_id": "aux-0123abcd", "platform": "cli",
        "model": "claude-haiku-4-5", "provider": "anthropic",
        "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages",
        "api_call_count": 1, "retry_count": 0, "streaming": False, "message_count": 2,
        "tool_count": 0, "approx_input_tokens": 256, "request_char_count": 1024, "max_tokens": 64,
    },
    "post_auxiliary_call": {
        **_EXAMPLE_DELEGATE,
        "aux_task": "title_generation", "session_id": "test-session", "task_id": "test-task",
        "turn_id": "test-turn", "api_request_id": "aux-0123abcd", "platform": "cli",
        "model": "claude-haiku-4-5", "provider": "anthropic",
        "base_url": "https://api.anthropic.com", "api_mode": "anthropic_messages",
        "api_call_count": 1, "retry_count": 0, "streaming": False, "api_duration": 0.42,
        "started_at": 1756000000.0, "ended_at": 1756000000.42, "finish_reason": "stop",
        "response_model": "claude-haiku-4-5", "usage": {"input_tokens": 256, "output_tokens": 12},
        "assistant_content_chars": 40, "assistant_tool_call_count": 0, "error": None, "error_type": None,
    },
    "post_curator_run": {
        "run_dir": "/home/user/.hermes/logs/curator/20260101-000000",
        "run_json_path": "/home/user/.hermes/logs/curator/20260101-000000/run.json",
        "report_md_path": "/home/user/.hermes/logs/curator/20260101-000000/REPORT.md",
        "dry_run": False,
    },
    "subagent_stop": {
        "parent_session_id": "parent-sess", "child_session_id": "test-session", "child_role": None,
        "child_summary": "Synthetic summary for hooks test", "child_status": "completed",
        "tool_call_history": [{
            "tool_name": "write_file",
            "tool_input": {"argument_keys": ["content", "path"], "targets": {"path": "notes/report.txt"}},
            "input_bytes": 128, "output_bytes": 32, "status": "ok",
        }],
        "duration_ms": 1234,
    },
}


def _cmd_test(args) -> None:
    from hermes_cli.config import load_config
    from hermes_cli.plugins import VALID_HOOKS
    from agent import shell_hooks

    event = args.event
    if event not in VALID_HOOKS:
        print(f"Unknown event: {event!r}")
        print(f"Valid events: {', '.join(sorted(VALID_HOOKS))}")
        return

    # Synthetic kwargs merged with --for-tool (overrides tool_name) and --payload-file (extra kwargs).
    payload = dict(_DEFAULT_PAYLOADS.get(event, {"session_id": "test-session"}))
    for_tool = getattr(args, "for_tool", None)
    if for_tool:
        payload["tool_name"] = for_tool
    if getattr(args, "payload_file", None):
        try:
            custom = json.loads(Path(args.payload_file).read_text(encoding="utf-8-sig"))
            if isinstance(custom, dict):
                payload.update(custom)
            else:
                print(f"Warning: {args.payload_file} is not a JSON object; ignoring")
        except Exception as exc:
            print(f"Error reading payload file: {_shown(exc)}")
            return

    specs = [s for s in shell_hooks.iter_configured_hooks(load_config()) if s.event == event]
    if for_tool:
        specs = [
            s for s in specs
            if s.event not in {"pre_tool_call", "on_tool_start", "post_tool_call"} or s.matches_tool(for_tool)
        ]
    if not specs:
        print(f"No shell hooks configured for event: {event}")
        if for_tool:
            print(f"(with matcher filter --for-tool={for_tool})")
        return

    print(f"Firing {len(specs)} hook(s) for event '{event}':\n")
    for spec in specs:
        print(f"  → {_shown(spec.command)}")
        if spec.async_rewake and spec.timeout > shell_hooks.MAX_TIMEOUT_SECONDS:
            print(f"      (async_rewake: runs in the foreground here, capped at {shell_hooks.MAX_TIMEOUT_SECONDS}s "
                  f"instead of {spec.timeout}s)")
        _print_run_result(shell_hooks.run_once(spec, payload))
        print()


def _print_run_result(result: dict[str, Any]) -> None:
    if result.get("error"):
        print(f"      ✗ error: {_shown(result['error'])}")
    elif result.get("timed_out"):
        print(f"      ✗ timed out after {result['elapsed_seconds']}s")
    else:
        print(f"      exit={result.get('returncode')}  elapsed={result.get('elapsed_seconds', 0)}s")
        for stream in ("stdout", "stderr"):
            text = (result.get(stream) or "").strip()
            if text:
                print(f"      {stream}: {_truncate(_shown(text), 400)}")
        if result.get("failure"):
            print(f"      ✗ the hook {result['failure']}")
    # run_once always sets ``parsed`` (agent/shell_hooks/runner.py::_evaluate_result), so it is available even
    # when the hook errored or timed out. A failing hook's decision is the one thing `hooks test` exists
    # to show — failed-open and failed-closed must not render identically (#115968).
    parsed = result.get("parsed")
    if parsed and "wake" in parsed:
        wake = parsed["wake"]
        print(f"      wake (async_rewake, exit 2): {_truncate(_shown(wake), 400) or '<no output>'}" if wake is not None
              else "      wake: <none; an async_rewake hook wakes its session only on exit 2>")
    elif parsed:
        print(f"      parsed (Hermes wire shape): {json.dumps(_shown_json(parsed))}")
    else:
        print("      parsed: <none — hook contributed nothing to the dispatcher>")


def _truncate(s: str, n: int) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."


# ---------------------------------------------------------------------------
# revoke / doctor
# ---------------------------------------------------------------------------

def _cmd_revoke(args) -> None:
    from agent import shell_hooks

    removed = shell_hooks.revoke(args.command)
    if removed == 0:
        print(f"No allowlist entry found for command: {_shown(args.command)}")
        return
    print(f"Removed {removed} allowlist entry/entries for: {_shown(args.command)}")
    print(
        "Note: a running gateway stops running it within about 30 seconds (unless "
        "--accept-hooks / HERMES_ACCEPT_HOOKS / hooks_auto_accept approves every hook there); "
        "other running processes keep it until they restart."
    )


def _cmd_doctor(_args) -> None:
    from hermes_cli.config import load_config
    from agent import shell_hooks

    cfg = load_config()
    problems = _print_config_problems(cfg)
    specs = shell_hooks.iter_configured_hooks(cfg)
    if not specs and not problems:
        print("No shell hooks configured — nothing to check.")
        return
    print(f"Checking {len(specs)} configured shell hook(s)...\n")
    for spec in specs:
        print(f"  [{spec.event}] {_shown(spec.command)}")
        problems += _doctor_one(spec, shell_hooks)
        print()
    print(f"{problems} issue(s) found.  Fix before relying on these hooks." if problems else "All shell hooks look healthy.")


def _doctor_one(spec, shell_hooks) -> int:
    problems = 0
    # 1. Script exists and is executable
    if shell_hooks.script_is_executable(spec.command):
        print("      ✓ script exists and is executable")
    else:
        problems += 1
        print("      ✗ script missing or not executable "
              "(chmod +x the file, or fix the path)")
    # 2. Allowlist status
    entry = shell_hooks.allowlist_entry_for(spec.event, spec.command)
    if entry:
        print(f"      ✓ allowlisted (approved {entry.get('approved_at', '?')})")
    else:
        problems += 1
        print("      ✗ not allowlisted — hook will NOT fire at runtime "
              "(run with --accept-hooks once, or confirm at the TTY prompt)")
    # 3. The script is still the one approved (sha256 pinned at approval; older approvals: their mtime)
    changed = shell_hooks.script_change_since_approval(entry, spec.command) if entry else None
    if changed:
        problems += 1
        print(f"      ✗ {changed}: it does not run (a fail_closed hook blocks) until approved again "
              f"(review it, then `hermes hooks revoke` + approve at the next `hermes` prompt, or --accept-hooks)")
    elif entry:
        print("      ✓ script unchanged since approval")
    # 4. JSON smoke test on a synthetic payload — ONLY when already allowlisted. Otherwise doctor
    # would execute every script in a freshly-pulled config before the user reviewed it, which
    # contradicts the documented workflow ("spot newly-added hooks *before they register*").
    if not entry:
        print("      ℹ skipped JSON smoke test — not allowlisted yet. "
              "Approve the hook first (via TTY prompt or --accept-hooks), "
              "then re-run `hermes hooks doctor`.")
    elif changed:
        print("      ℹ skipped JSON smoke test — the script is not the approved one.")
    elif spec.async_rewake:
        # It may wait for hours by design, and a synthetic firing would reach whatever it waits on.
        print(f"      ℹ skipped smoke test: async_rewake hook (runs in the background, up to {spec.timeout}s). "
              f"Fire it with `hermes hooks test {spec.event}` to see the wake it would deliver.")
    elif shell_hooks.script_is_executable(spec.command):
        payload = _DEFAULT_PAYLOADS.get(spec.event, {"extra": {}})
        result = shell_hooks.run_once(spec, payload)
        if result.get("timed_out"):
            problems += 1
            print(f"      ✗ timed out after {result['elapsed_seconds']}s "
                  f"on synthetic payload (timeout={spec.timeout}s)")
        elif result.get("error"):
            problems += 1
            print(f"      ✗ execution error: {_shown(result['error'])}")
        else:
            rc = result.get("returncode")
            elapsed = result.get("elapsed_seconds", 0)
            stdout = (result.get("stdout") or "").strip()
            stderr = _shown((result.get("stderr") or "").strip()).splitlines()
            if result.get("failure"):
                problems += 1
                print(f"      ✗ the hook {result['failure']} on synthetic payload ({elapsed}s)"
                      + (f": {_truncate(stderr[-1], 200)}" if stderr else ""))
            elif rc and not stdout and "tool_name" in payload and not spec.matches_tool(payload["tool_name"]):
                print(f"      ℹ exit={rc} on a {payload['tool_name']} call, which its matcher leaves out. Try a real one: "
                      f"`hermes hooks test {spec.event} --for-tool <tool> --payload-file <file>`")
            elif not stdout:
                print(f"      ✓ ran clean with empty stdout "
                      f"(exit={rc}, {elapsed}s) — hook is observer-only")
            else:
                try:
                    json.loads(stdout)
                    print(f"      ✓ produced valid JSON on synthetic payload "
                          f"(exit={rc}, {elapsed}s)")
                except json.JSONDecodeError:
                    problems += 1
                    print(f"      ✗ stdout was not valid JSON (exit={rc}, "
                          f"{elapsed}s): {_truncate(_shown(stdout), 120)}")
    return problems


_ACTIONS = {
    "list": _cmd_list, "ls": _cmd_list,
    "test": _cmd_test,
    "revoke": _cmd_revoke, "remove": _cmd_revoke, "rm": _cmd_revoke,
    "doctor": _cmd_doctor,
}
