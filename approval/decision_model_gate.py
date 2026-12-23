"""The decision-model step of the shell command gate, and the pass report it makes.

Called from :func:`approval.gate._command_guards` after the pattern findings and before the human
gate. Moved out of ``approval.gate`` so that module stays within its line budget; the behaviour
is unchanged. Nothing here raises into the gate.
"""

from __future__ import annotations

import logging
import re

from agent.redact import redact_sensitive_text
from approval import context as approval_context
from approval import decision_model, decision_model_feedback, decision_model_notify
from approval.detection import parser_budget as _parser_budget
from approval.detection import patterns as _patterns
from approval.detection.patterns import detect_content_rule_keys, hardline_scan_incomplete

logger = logging.getLogger("approval.gate")

# Top-level separators of one shell statement: everything between them runs as one command line.
# ``|`` is deliberately absent (a pipeline is one pattern, ``curl … | sh``) and so is the ``&`` of a
# redirection (``2>&1``), which is handled in the walker.
_STATEMENT_SEPARATORS = frozenset({";", "&", "\n"})


def _statement_texts(command: str) -> list[str]:
    """The raw text of each top-level statement of *command*, in order, quote-aware.

    Splits on unquoted ``;``, ``&&``, ``||``, ``&`` and newlines only, so a pipeline in one
    statement stays whole; a quoted separator stays inside its statement.
    """
    statements: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i, n = 0, len(command)
    while i < n:
        ch = command[i]
        if quote is not None:
            if quote == '"' and ch == "\\" and i + 1 < n:
                buf.append(command[i:i + 2])
                i += 2
                continue
            if ch == quote:
                quote = None
            buf.append(ch)
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(command[i:i + 2])
            i += 2
            continue
        pair = command[i:i + 2]
        if pair == "|&":
            # A pipe into stderr is still one pipeline, not a statement break.
            buf.append(pair)
            i += 2
            continue
        if pair in ("&&", "||"):
            statements.append("".join(buf))
            buf = []
            i += 2
            continue
        if ch in _STATEMENT_SEPARATORS:
            if ch == "&" and i > 0 and command[i - 1] in "<>":
                # ``>&2`` / ``<&3`` redirect rather than background: not a statement break.
                buf.append(ch)
                i += 1
                continue
            statements.append("".join(buf))
            buf = []
            i += 1
            continue
        buf.append(ch)
        i += 1
    statements.append("".join(buf))
    return [text.strip() for text in statements if text.strip()]


_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
# Shell reserved words and grouping characters delimit simple commands like a statement separator.
_RESERVED_WORDS = frozenset({
    "if", "then", "elif", "else", "fi", "while", "until", "for", "do", "done", "in", "!",
    "{", "}", "(", ")", ";;"})
# Wrappers whose first non-option word runs the real command.
_WRAPPERS = frozenset({
    "env", "sudo", "time", "nohup", "exec", "command", "builtin", "nice", "ionice", "xargs",
    "/usr/bin/time"})


def _split_quote_aware(text: str, separators: tuple[str, ...]) -> list[str]:
    """Split *text* on unquoted separators (longest first), keeping quotes in their parts."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i, n = 0, len(text)
    seps = sorted(separators, key=len, reverse=True)
    while i < n:
        ch = text[i]
        if quote is not None:
            if quote == '"' and ch == "\\" and i + 1 < n:
                buf.append(text[i:i + 2])
                i += 2
                continue
            if ch == quote:
                quote = None
            buf.append(ch)
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            buf.append(text[i:i + 2])
            i += 2
            continue
        for sep in seps:
            if text.startswith(sep, i):
                parts.append("".join(buf))
                buf = []
                i += len(sep)
                break
        else:
            buf.append(ch)
            i += 1
    parts.append("".join(buf))
    return parts


def _pipeline_stages(statement: str) -> list[str]:
    """The quote-aware pipeline stages of one statement, split on unquoted ``|`` / ``|&``."""
    return [stage.strip() for stage in _split_quote_aware(statement, ("|&", "|")) if stage.strip()]


def _stage_words(stage: str) -> list[str]:
    """Quote-aware words of one pipeline stage; grouping parens separate words like spaces."""
    return [word for word in _split_quote_aware(stage, (" ", "\t", "\r", "\n", "(", ")")) if word]


def _strip_quotes(word: str) -> str:
    if len(word) >= 2 and word[0] == word[-1] and word[0] in "'\"":
        return word[1:-1]
    return word


def _has_unquoted_expansion(word: str) -> bool:
    """True when *word* holds an expansion marker the shell would evaluate, at any position.

    Walks the word with the same quoting and escaping :func:`_split_quote_aware` honours: a
    backslash escapes the next character, single quotes are literal, and double quotes still
    expand. Both ``$`` (``$X``, ``${X}``) and a backtick count, so a mid-word expansion such as
    ``cu${X}l`` is as dynamic as a leading one.
    """
    quote: str | None = None
    i, n = 0, len(word)
    while i < n:
        ch = word[i]
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if quote == '"':
            if ch == '"':
                quote = None
                i += 1
                continue
            if ch in "$`":
                return True
            i += 1
            continue
        if ch in "'\"":
            quote = ch
            i += 1
            continue
        if ch in "$`":
            return True
        i += 1
    return False


def _prefix_start(words: list[str]) -> int:
    """Index of the first word of a stage past leading reserved words and assignments."""
    start = 0
    while start < len(words) and (words[start] in _RESERVED_WORDS
                                  or _ASSIGNMENT_RE.match(words[start])):
        start += 1
    return start


def _command_candidates(words: list[str], start: int) -> list[int]:
    """Indices in a stage that may hold its command word.

    A wrapper (``sudo``, ``env``, ``time``, ``xargs`` and the like) takes options, option
    arguments and assignments before the real command word, and this scan cannot tell an option
    argument from the command word, so every word after a wrapper is a candidate. Otherwise only
    the first word past the prefixes is.
    """
    if words[start] in _WRAPPERS:
        return list(range(start + 1, len(words)))
    return [start]


def _expansion_in_command_position(command: str) -> bool:
    """True when a ``$`` or backtick expansion stands where a simple command's word would be.

    ``C=curl; $C … | sh``, ``X=cu; cu${X}l …`` and ``C=curl; $C …`` hide the command word behind
    an expansion: the detector needs the literal verb, so the class behind it is invisible. After
    leading assignments and reserved words, an expansion anywhere in the command word counts. A
    stage that starts with a wrapper (``sudo``, ``env``, ``time``, ``xargs`` and the like) takes
    options, option arguments and assignments before the real command word, and this scan cannot
    tell an option argument from the command word (``sudo -u root $X``), so any non-assignment
    word in a wrapper's stage carrying an expansion counts. An expansion after a literal command
    word is an argument (``rm -rf $BUILD``) and changes nothing.
    """
    for statement in _statement_texts(command):
        for stage in _pipeline_stages(statement):
            raw = _stage_words(stage)
            words = [_strip_quotes(word) for word in raw]
            start = _prefix_start(words)
            if start >= len(words):
                continue
            if words[start] in _WRAPPERS:
                for word, plain in zip(raw[start:], words[start:]):
                    if _ASSIGNMENT_RE.match(plain):
                        continue
                    if _has_unquoted_expansion(word):
                        return True
                continue
            if _has_unquoted_expansion(raw[start]):
                return True
    return False


_SHELL_BINARIES = frozenset({"sh", "bash", "dash", "ksh", "zsh", "ash"})


def _dynamic_code_carrier(command: str) -> bool:
    """True when a command position re-parses shell text this scan cannot follow.

    ``eval`` takes its arguments as shell code, so the scan cannot see the command word inside
    it. A shell binary (``sh``, ``bash``, ``dash``, ``ksh``, ``zsh``, ``ash``, with or without a
    path prefix) run with ``-c`` or ``-lc`` re-parses its payload the same way, and a payload
    carrying a ``$`` or backtick anywhere — quoted or not — can hide that code behind an
    expansion. Both are dynamic code carriers: never call such a scan complete.
    """
    for statement in _statement_texts(command):
        for stage in _pipeline_stages(statement):
            raw = _stage_words(stage)
            words = [_strip_quotes(word) for word in raw]
            start = _prefix_start(words)
            if start >= len(words):
                continue
            for index in _command_candidates(words, start):
                name = words[index].rsplit("/", 1)[-1].lower()
                if name == "eval":
                    return True
                if name in _SHELL_BINARIES:
                    found, payload = _patterns._bash_exec_payload(words[index + 1:])
                    if found and payload and ("$" in payload or "`" in payload):
                        return True
    return False


_SCAN_SENTINEL_DESCRIPTIONS = frozenset({
    _patterns._PARSER_LIMIT_DESCRIPTION, _patterns._SCAN_INCOMPLETE_DESCRIPTION})


def _all_classes(text: str) -> tuple[set[str], bool]:
    """``(keys, incomplete)``: every dangerous class *text* matches, and whether the scan ran out.

    Mirrors :func:`approval.detection.patterns.detect_dangerous_command` exactly — the same parser
    budget, the same failure handling — but drains the whole iterator instead of taking its first
    verb-level match. A single statement holding two classes (``rm -rf build | curl … | sh``) would
    otherwise report only the first, and a class listing for it would wave the second through.
    The parser-limit and scan-incomplete descriptions still count as a class key, and they also
    mark the scan incomplete so the caller refuses a model pass on a text it could not read.
    """
    keys: set[str] = set()
    incomplete = False
    try:
        with _parser_budget.parser_budget(text):
            for description in _patterns._iter_dangerous_descriptions(text):
                keys.add(str(description))
                if description in _SCAN_SENTINEL_DESCRIPTIONS:
                    incomplete = True
    except _parser_budget.ParserBudgetExceeded:
        keys.add(_patterns._SCAN_INCOMPLETE_DESCRIPTION)
        incomplete = True
    except RecursionError:
        keys.add(_patterns._PARSER_LIMIT_DESCRIPTION)
        incomplete = True
    if hardline_scan_incomplete(text):
        incomplete = True
    return keys, incomplete


def dangerous_class_scan(command: str) -> tuple[set[str], bool]:
    """``(keys, complete)``: every dangerous class *command* matches, and whether the scan read it all.

    ``_command_findings`` keeps only the first verb-level match, which is right for the card a person
    reads but wrong as an auto-pass test: ``rm -rf build; curl … | sh`` would list only
    ``recursive delete`` and a class listing for it would wave the fetch-and-run through. This is the
    independent scan the decision step uses, never the gate's finding list: the whole command plus
    each statement is read in full through the same verb-level detector (every class, not the first)
    and the content-rule key detector, and the keys are unioned. ``complete`` is False when the
    hardline scan or the detector could not read any of that text to the end; the caller then
    refuses a model pass.
    """
    text = str(command or "")
    keys: set[str] = set()
    complete = not hardline_scan_incomplete(text)
    found, incomplete = _all_classes(text)
    keys.update(found)
    if incomplete:
        complete = False
    keys.update(str(found_key) for found_key in detect_content_rule_keys(text))
    for statement in _statement_texts(text):
        if statement == text.strip():
            continue
        if hardline_scan_incomplete(statement):
            complete = False
        found, incomplete = _all_classes(statement)
        keys.update(found)
        if incomplete:
            complete = False
    if "$(" in text or "`" in text or "<(" in text or ">(" in text:
        # A command substitution body is a command the statement walker cannot see: a dangerous
        # class inside the substitution would be hidden from an auto-pass test keyed on the outer
        # class. A process substitution (``<(…)`` / ``>(…)``) runs a command the same way. Never
        # call such a scan complete, so no class listing can wave it through.
        complete = False
    if _expansion_in_command_position(text):
        # ``C=curl; $C …`` hides the command word behind a variable: the detector needs the
        # literal verb, so the class behind the expansion is invisible to this scan. Never call
        # such a scan complete, so no class listing can wave it through.
        complete = False
    if _dynamic_code_carrier(text):
        # ``eval`` and ``sh -c`` re-parse their arguments as shell code; a payload carrying a
        # ``$`` or backtick can hide its command word from this scan. Never call such a scan
        # complete, so no class listing can wave it through.
        complete = False
    return keys, complete

def _fire_decision_model_pass(command: str, description: str, keys: list[str],
                              session_key: str, record: dict | None = None,
                              result: dict | None = None, config: dict | None = None) -> None:
    """Report a model pass to plugin observers, and tell the chat what passed and how to answer it.

    Redaction is payload preparation: if it fails, observability and the notice are skipped rather
    than leaking raw data or disturbing the gate. The notice is the observer path's counterpart
    because first-party observers cannot reach the chat; :func:`approval.decision_model_notify.deliver`
    is the (currently unwired) transport.
    """
    try:
        payload = {
            "command": redact_sensitive_text(command, force=True),
            "description": redact_sensitive_text(description, force=True),
            "pattern_key": keys[0] if keys else "", "pattern_keys": list(keys),
            "session_key": session_key, "surface": "decision_model",
        }
    except Exception as exc:
        logger.debug("Decision model hook redaction failed: %s", exc, exc_info=True)
        return
    approval_context._fire_approval_hook(
        "post_approval_response", **payload, choice="decision_model_pass", decided_by="decision_model")
    try:
        rule_name, policy_line = decision_model.top_rule(result or {}, config or {})
        decision_model_notify.deliver_pass(
            session_key, payload["command"], (record or {}).get("gate"), rule_name, policy_line,
            str((record or {}).get("id") or ""), config or {},
            (record or {}).get("rules", {}).get(rule_name) if rule_name else None)
    except Exception as exc:
        logger.debug("Decision model pass notice failed (%s: %s)", type(exc).__name__, exc, exc_info=True)


def _held_by_feedback(session_key: str, findings: list[tuple[str, str]]) -> bool:
    """True when a person marked a class of this command wrong in this session.

    A broken feedback log must not decide anything, so a lookup failure counts as no hold.
    """
    try:
        return any(decision_model_feedback.is_denied_by_feedback(session_key, key)
                   for key, _ in findings or ())
    except Exception as exc:
        logger.debug("Decision gate feedback lookup failed (%s: %s)", type(exc).__name__, exc, exc_info=True)
        return False


def _decision_model_step(command: str, findings: list[tuple[str, str]],
                         pending: tuple[list[str], str] | None, unread: bool,
                         session_key: str) -> tuple[dict | None, str, bool]:
    """Score *command* with the decision model and report what the gate should do with it.

    ``(result, reason, model_prompts)``: a result ends the gate (a model pass under ``enforce``);
    ``reason`` is the model's opinion, which the caller appends to what a human is shown, in
    log-only mode too; the last value asks for the human gate even when every finding is already
    covered by an earlier answer. The block being absent, disabled, the command being read-only,
    an unreadable command (whose findings only a person may decide) and, with ``enforce`` off, a
    command with no findings all skip the call, and every run that does call leaves one log record.
    Nothing here raises into the gate.
    """
    try:
        config = approval_context._get_approval_config().get("decision_model") or {}
        if not isinstance(config, dict) or not config or config.get("enabled") is not True:
            return None, "", False
        if unread:
            return None, "", False
        if decision_model.read_only_command(command, config.get("read_prefixes") or []):
            return None, "", False
        enforce = config.get("enforce") is True
        if not findings and not enforce:
            # No pattern flagged this command and the score decides nothing: log-only mode
            # scores flagged commands only, as the docs state. Under enforce an unflagged command
            # is still scored, because a score in the prompt band asks a person even then.
            return None, "", False
        errors: list[str] = []
        result = decision_model.score_command(
            command, config, on_error=lambda kind, text: errors.append(f"{kind}: {text}"))
        # The gate's finding list keeps the first verb-level match; a model pass under enforce is
        # tested against this independent union scan instead, so a class listing for one statement
        # never waves a second dangerous statement through.
        class_scan = dangerous_class_scan(command) if enforce and isinstance(result, dict) else None
        verdict = decision_model.decide(result, command, findings, config, enforce=enforce,
                                        class_scan=class_scan)

        record = decision_model.new_record(
            result, command, findings, config, verdict, enforce=enforce,
            session_id=session_key, error=errors[0] if errors else None)
        # A class a person answered "wrong" keeps the record's own verdict but never passes: the
        # hold is the person's, not the model's, and it lives beside the model's opinion.
        held = _held_by_feedback(session_key, findings)
        if held:
            record["feedback_hold"] = True
        decision_model.append_log(record)
        if decision_model_notify.note_result(result is not None, session_key):
            decision_model_notify.deliver_down(session_key)
        # Calibration: with the per-command notice on, every scored command that is about to run
        # without a prompt is shown with its id, so a person can answer a pass nobody was asked about.
        if (pending is None and result is not None and not held and config.get("calibration_notice") is True
                and not (verdict.changes_behaviour and verdict.disposition == "passed_by_model" and findings)):
            # The notice is a surface, so it carries the same redacted command the pass notice does;
            # the log record keeps what was scored. A redaction failure skips the notice, never the
            # raw text.
            try:
                notice_record = {**record,
                                 "command": redact_sensitive_text(record.get("command") or "", force=True)}
            except Exception as exc:
                logger.debug("Decision model calibration redaction failed (%s: %s)",
                             type(exc).__name__, exc, exc_info=True)
            else:
                decision_model_notify.deliver_calibration(session_key, notice_record, config)
        if held:
            prompted = verdict.disposition == "prompted_by_model" and verdict.changes_behaviour
            return None, (verdict.reason if prompted else ""), prompted
        if not verdict.changes_behaviour:
            # No score means no opinion: the card stays the one the gate paints today.
            opinion = "" if verdict.disposition == "model_unavailable" else verdict.reason
            return None, opinion, False
        if verdict.disposition == "passed_by_model":
            if not findings:
                # An unflagged command the model also finds unremarkable is today's approval, nothing to
                # report: no observer event, no extra key.
                return {"approved": True, "message": None}, "", False
            keys = [key for key, _ in findings]
            description = "; ".join(text for _, text in findings)
            _fire_decision_model_pass(command, description, keys, session_key,
                                      record=record, result=result, config=config)
            return {"approved": True, "message": None, "decision_model_approved": True,
                    "description": description}, verdict.reason, False
        return None, verdict.reason, (verdict.disposition == "prompted_by_model"
                                      and verdict.changes_behaviour)
    except Exception as exc:
        logger.warning("Decision model step failed (%s: %s); the existing gate applies",
                       type(exc).__name__, exc, exc_info=True)
        return None, "", False

# The synthetic pattern key of a prompt the decision model forced on a command no pattern class
# flagged. It is one-run only in _ask_human: nothing persists under it.
_DECISION_MODEL_KEY = "decision_model"


def _model_forced_prompt(findings: list[tuple[str, str]], session_key: str, ask, model_reason: str):
    """The gate result of a model-forced prompt, or None when the normal gate should run.

    The model asked for a person even though an earlier answer may cover every finding: the answer
    stands only when it is the model's own key, never for a command it flagged, so a flagged
    command re-shows its findings and an unflagged one asks on the model's own key.
    """
    from approval.gate import _approval_scope  # health: allow PLC0415 -- the gate owns the scope ledger

    if findings:
        keys = [key for key, _ in findings]
        description = "; ".join(text for _, text in findings)
        # model_reason must ride the ask's keyword, not the description: _ask_human appends the reason
        # to what a person reads, so an appended copy here would reach the card twice.
        return ask(keys, description, by_model=True, model_reason=model_reason)
    if _approval_scope(session_key, _DECISION_MODEL_KEY) is None:
        return ask([_DECISION_MODEL_KEY], "decision model asked for a human",
                    by_model=True, model_reason=model_reason)
    return None
