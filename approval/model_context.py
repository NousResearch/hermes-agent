"""Unverified model-provided approval context: the optional purpose/effect/risk of a terminal call.

``approval.gate._command_guards`` sanitises the fields here and composes the one description every
built-in human prompt shows: the scanner warning verbatim, then the context as one code-fenced block
under a fixed heading. It is display only; the scanner warning stays the only authority for the
guardian, plugin transports, hooks and decision results. A chat prompt re-fits the block to its own
budget at send time (``gateway.run_turn_runner_approval_delivery``). The gate's built-in human prompts
take it from here too: the gateway notify payload (``_human_gateway_prompt``) and the CLI prompt
(``_cli_prompt_choice``), so ``approval/gate.py`` stays within its size cap. A prompt takes text as context
only when the gate composed it for that request: the gate then sends ``scanner_description``, the exact text
the block follows, beside the ``description`` that holds both (gateway payload, worker frame, viewer event,
CLI callback). Text alone never proves it: a plugin's reason or a disk name can spell the block. Every
budgeted prompt cuts the description there (``split_context_block``) and shows the block as its own section
after the scanner text and the gate's why line, in only the room that prompt has left: a chat card
(``gateway.platforms.base_exec_approval.render_exec_approval(context=)``), a text prompt
(``gateway.run_turn_runner_approval_text.text_prompt(context=)``) and the CLI panel
(``hermes_cli.cli_tui_wrap._context_rows``). An ``approvals.tools`` prompt previews a terminal call without
the context arguments, and a plugin's prompt lists the arguments another plugin changed without them
(``without_context_args``).
"""

import re
import unicodedata


def _clean_approval_context(approval_context: dict | None) -> dict:
    """Select optional model-supplied approval context by field name.

    Values pass through exactly as sent -- not stripped or truncated: the
    redactor must see each complete original field, or a registered secret
    loses its exact boundaries and a PEM its END marker.
    """
    if not isinstance(approval_context, dict):
        return {}
    allowed = {
        "purpose": "purpose",
        "effect": "effect",
        "risk": "risk",
        "approval_purpose": "purpose",
        "approval_effect": "effect",
        "approval_risk": "risk",
    }
    cleaned = {}
    for src, dst in allowed.items():
        value = approval_context.get(src)
        if isinstance(value, str) and value.strip():
            cleaned[dst] = value
    return cleaned


def _approval_context_or_fallback(approval_context: dict | None) -> dict:
    """Return normalized model-supplied approval context, if provided."""
    return _clean_approval_context(approval_context)


# The terminal tool's optional context arguments (``tools.terminal_tool.TERMINAL_SCHEMA``): display only.
TERMINAL_CONTEXT_ARGS = ("approval_purpose", "approval_effect", "approval_risk")


def without_context_args(tool_name: str, args):
    """``args`` as an ``approvals.tools`` prompt previews them (``approval.tool_policy._display_invocation``):
    a terminal call without its context arguments, which never change what runs, so they can neither push
    the command out of the preview nor appear there without the unverified framing of the command gate's
    block. The grant stays bound to the exact arguments, these included. The changed arguments a plugin's
    prompt lists (``hermes_cli.plugins._changed_call``), a resumed child's effect fence
    (``agent.subagents.effect_fence.operation_digest``) and a batched call's changed-arguments check
    (``agent.terminal_approval_batch``) also leave them out. Other calls are unchanged."""
    if tool_name != "terminal" or not isinstance(args, dict):
        return args
    return {key: value for key, value in args.items() if key not in TERMINAL_CONTEXT_ARGS}


# Characters that render invisibly, reorder text, or break lines without LF:
# every control except LF (TAB and CR included), format (zero-width, bidi, soft
# hyphen), surrogate, and line/paragraph separators.
_HIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
# A run that can open or close a code fence: backticks (CommonMark, Slack) or tildes (CommonMark).
_FENCE_RUN_RE = re.compile(r"`{3}|~{3}")
_WORD_RE = re.compile(r"\w+")


def _context_line(value: str) -> str:
    """A context field as the prompt shows it: its ``str.splitlines`` lines, stripped, joined by spaces."""
    return " ".join(filter(None, (ln.strip() for ln in value.splitlines())))


def _hidden_words(command: str) -> set[str]:
    """The words of ``command`` that its prompt hides: the ones its masked display no longer has. The command is
    masked as shell, which finds secrets the plain-text redaction of a field does not (``--password=$(echo x)``)."""
    from agent.redact import redact_approval_display  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    shown = redact_approval_display(command, force=True, is_command=True)
    return set(_WORD_RE.findall(command)) - set(_WORD_RE.findall(shown))


def _sanitize_explanation(explanation: dict | None, hidden: set[str] | frozenset[str] = frozenset()) -> dict:
    """Sanitize model-supplied approval context before it reaches any user surface.

    Each field is exactly ``redact_sensitive_text`` of the complete, original
    field (not even stripped), then length-capped -- or omitted.
    Normalizing the text around redaction (deleting invisible characters,
    rewriting separators, removing lines) repeatedly changed the syntax the
    redactor recognises, so a field it cannot show that way is dropped
    instead: one containing a hidden or non-LF line-break character, or, once redacted, one of the
    ``hidden`` words (``_hidden_words``: what the prompt hides in the command).
    The context is optional and unverified; the scanner warning is never affected.
    Returns an empty dict when the input is empty or invalid.
    """
    if not isinstance(explanation, dict) or not explanation:
        return {}
    from agent.redact import redact_sensitive_text  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    cleaned: dict[str, str] = {}
    total = 0
    for key in ("purpose", "effect", "risk"):
        value = explanation.get(key)
        if not isinstance(value, str) or not value.strip() or any(
            ch != "\n" and unicodedata.category(ch) in _HIDDEN_CATEGORIES for ch in value
        ):
            continue
        value = redact_sensitive_text(value, force=True)
        if not hidden.isdisjoint(_WORD_RE.findall(value)):
            continue
        if len(value) > 1000:
            value = value[:1000]
        if total + len(value) > 3000:
            value = value[:max(0, 3000 - total)]
        if value:
            cleaned[key] = value
            total += len(value)
    return cleaned


# Default budget for the combined approval description (CLI prompt, TUI/API
# payloads, text fallback). A chat approval prompt re-fits the annotation to the
# adapter's own card or message budget at send time, or leaves it out where that
# budget is not established (``gateway.run_turn_runner_approval_delivery._fit_approval_description``).
# Only the unverified model annotation yields to either: the scanner warnings name every key a
# session/always answer grants, so they are never shortened here.
_MAX_ENHANCED_DESC = 3500
_ENHANCED_DESC_TRUNC = "… [context truncated]"
_CONTEXT_HEAD = "Model-provided context (unverified):"
# The fence the text prompt puts around the command (``gateway.exec_approval.text_body``), which is also
# ``gateway.platforms.base_exec_approval.code_fence`` of the block's body: no field line has a fence run.
_CONTEXT_FENCE = "```"
_CONTEXT_LABELS = (("purpose", "Purpose: "), ("effect", "Effect: "), ("risk", "Risk: "))
# Distinct texts the display passes may make of one composed prompt; one that never settles is refused.
_DISPLAY_PASSES_SETTLE = 4


def _context_block(fields: list, budget: int) -> str:
    """The fenced block for ``fields`` (``(label, line)``) in at most ``budget`` characters. When the body
    does not fit, it keeps the field lines that do, the last one cut after its label, then the marker
    line; "" when not even one field line with a character after its label fits."""
    head, tail = f"\n\n{_CONTEXT_HEAD}\n{_CONTEXT_FENCE}\n", f"\n{_CONTEXT_FENCE}"
    lines = [label + line for label, line in fields]
    room = budget - len(head) - len(tail)
    if len("\n".join(lines)) > room:
        lines = "\n".join(lines)[:max(0, room - len(_ENHANCED_DESC_TRUNC) - 1)].split("\n")
        lines[-1] = lines[-1].rstrip()
        if len(lines[-1]) <= len(fields[len(lines) - 1][0]):
            lines.pop()
        lines = [*lines, _ENHANCED_DESC_TRUNC] if lines else []
    return head + "\n".join(lines) + tail if lines else ""


def _keeps_block(text: str, prefix: str, block: str) -> bool:
    """Whether ``text`` is ``prefix`` and then ``block`` line for line: its heading, fences and marker
    whole, and each field line still starting with its label."""
    labels = tuple(label for _key, label in _CONTEXT_LABELS)
    got, want = text[len(prefix):].split("\n"), block.split("\n")
    return text.startswith(prefix) and len(got) == len(want) and all(
        g.startswith(w[:len(next(label for label in labels if w.startswith(label)))])
        if w.startswith(labels) else g == w for g, w in zip(got, want))


def _display_keeps_block(system: str, block: str) -> bool:
    """Whether ``system + block`` keeps ``block`` (``_keeps_block``) through the display redaction the
    finished prompt still gets downstream.

    Every surface display-redacts the whole prompt again (``redact_approval_display``: unforced on the
    CLI prompt and the gateway notify callback, forced by ``gateway.run._redact_approval_command`` on
    the card, text and viewer payloads), some more than once. Across a line break that can take a
    field's neighbour: a field ending ``--token`` or ``Authorization:`` masks the next label or the
    closing fence as its value, and one ending ``api_key=`` joins the lines. So every text any sequence
    of those passes makes of ``system + block`` must be the same passes' text of ``system`` followed
    by the block, and the passes must settle within ``_DISPLAY_PASSES_SETTLE`` texts."""
    from agent.redact import redact_approval_display  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    seen, todo = set(), [(system, system + block)]
    while todo:
        pair = todo.pop()
        if pair not in seen:
            if len(seen) == _DISPLAY_PASSES_SETTLE or not _keeps_block(pair[1], pair[0], block):
                return False
            seen.add(pair)
            todo += [(redact_approval_display(pair[0], force=force), redact_approval_display(pair[1], force=force))
                     for force in (False, True)]
    return True


def _build_enhanced_description_with_context(
    system_desc: str,
    explanation: dict | None,
    max_len: int = _MAX_ENHANCED_DESC,
) -> str:
    """Combine the system-level risk description with sanitised model-supplied
    purpose/effect/risk context into a single description string suitable for
    every approval surface (gateway card and text prompt, CLI prompt, TUI/desktop).

    The scanner description is kept verbatim (blanks at its ends too); the context follows it as one
    code-fenced block under a fixed heading, cut to the rest of ``max_len``
    (marked as cut) or omitted when none is left. Each field is one line
    after its fixed label: its lines (every ``str.splitlines`` boundary) are
    joined with single spaces. Nothing inside can close the fence (a field
    with a run of three backticks or tildes is left out, and every line starts
    with a label), nor can anything before it have left a fence open (no block
    after a scanner text with such a run; ``_command_guards`` adds none to a
    command with one), so a chat renders
    the block as literal code -- no markup, HTML tag, mention or link in a
    field takes effect -- and on a plain-text surface model text still never
    starts a line of the prompt. A field is left out when the display
    redaction every surface applies to the finished prompt would take a line
    of the block (``_display_keeps_block``), as is the block if no field is left.

    Raises ``ValueError`` when ``system_desc`` is blank, whatever the context says — callers MUST
    refuse to deliver an insufficient approval prompt (fail-closed).
    """
    result = system_desc
    if not result.strip():
        raise ValueError(
            "Approval description is empty — refusing to deliver "
            "an insufficient approval prompt."
        )

    if isinstance(explanation, dict) and explanation and not _FENCE_RUN_RE.search(result):
        kept, block = [], ""
        for key, label in _CONTEXT_LABELS:
            line = _context_line(str(explanation.get(key, "")))
            if line and not _FENCE_RUN_RE.search(line):
                text = _context_block([*kept, (label, line)], max_len - len(result))
                if text and _display_keeps_block(result, text):
                    kept, block = [*kept, (label, line)], text
        result += block
    return result


def split_context_block(description: str, scanner_description: str | None) -> tuple[str, str]:
    """``(text, block)``: ``description`` cut after ``scanner_description``, the text the gate says it appended
    its context block to (``block`` from its heading), or ``(description, "")`` when the gate sent none: then
    the whole description is the reason, whatever it spells. Both must have had the same display redaction
    passes (``_display_keeps_block`` keeps the cut exact through them). Each budgeted prompt puts the gate's
    why line after ``text`` and ``block`` after both, as its own section (chat cards and text prompts:
    ``gateway.run_turn_runner_approval_delivery``; the CLI panel: ``hermes_cli.cli_modal_mixin._approval_callback``)."""
    if scanner_description and description.startswith(f"{scanner_description}\n\n{_CONTEXT_HEAD}\n"):
        return scanner_description, description[len(scanner_description) + 2:]
    return description, ""


def _command_prompt_context(command: str, scanner: str, description: str, approval_context: dict | None) -> dict:
    """``explanation`` and ``human_description`` for the command gate's ``_human_decision``.

    ``scanner`` is the combined text of every still-unapproved finding and ``description`` the same
    text as the prompt names it (after the machine tag). A blank ``scanner`` raises before anything is
    asked: the machine tag must not make a blank warning deliverable. ``description`` stays verbatim
    in the human description, so the human prompt names the machine too. ``human_description`` is None when no
    block was composed: the prompt is then exactly the prompt without context. A command with a fence run
    of its own can end the fence around it early on a text prompt and so flip which side of the
    context's fence is code: no context then. A field that repeats what the prompt hides in ``command`` is left out.
    """
    _build_enhanced_description_with_context(scanner, None)
    context = {} if _FENCE_RUN_RE.search(command) else _approval_context_or_fallback(approval_context)
    explanation = _sanitize_explanation(context, _hidden_words(command)) if context else {}
    shown = _build_enhanced_description_with_context(description, explanation)
    return {"explanation": explanation, "human_description": shown if shown != description else None}


def _human_notify_cb(notify_cb, human_description: str | None):
    """The gateway notify callback as the built-in human prompt sees it. Enqueued metadata and
    approval hooks retain scanner authority; only the built-in human rendering callback sees the
    (redacted) model context in ``human_description``, with the same hidden-character display
    escaping as the scanner description it replaces. The description it replaces goes along as
    ``scanner_description``: it tells a prompt where the context starts (``split_context_block``) and is the
    description for automated consumers (``gateway.session_prompt_hooks``). Without context the payload stays
    the queued request."""
    from agent.redact import redact_approval_display  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported

    def notify_human(approval_data):
        human_data = dict(approval_data)
        if human_description is not None:
            human_data["description"] = redact_approval_display(human_description)
            human_data["scanner_description"] = approval_data["description"]
        return notify_cb(human_data)
    return notify_human


def _human_gateway_prompt(notify_cb, data: dict, explanation: dict | None, human_description: str | None):
    """``(notify_cb, data)`` for ``approval.gateway_wait._await_gateway_decision``: the queued request
    keeps the scanner description and carries the sanitised ``explanation`` as metadata, and only the
    built-in human notify callback (``_human_notify_cb``) sees ``human_description``."""
    if explanation is not None:
        data = {**data, "explanation": explanation}
    return _human_notify_cb(notify_cb, human_description), data


def _cli_prompt_choice(spec, *, command: str, description: str, human_description: str | None,
                       pattern_key: str, pattern_keys: list[str], session_key: str, why: str | None,
                       allow_permanent: bool, allow_session: bool, smart_denied: bool, approval_callback,
                       kind: str = "command", jobs: list | None = None):
    """Ask on the interactive CLI: one combined prompt wrapped in the pre/post plugin hooks. Hooks
    see the scanner-only description; the prompt shows ``human_description`` when given, and gets the
    scanner description beside it (``split_context_block``). Both are display-redacted
    (``redact_approval_display``) when ``spec.redact_cli``. ``why`` is the gate's one policy line
    (``approval.provenance.prompt_reason``); ``kind``/``jobs`` the card the gate asks with (a schedule card has
    no ``human_description``), and ``pattern_key`` with ``kind`` tells the prompt a job suggestion. Returns the
    prompt's choice."""
    # The prompt and the hooks are looked up where the gate's callers patch them (approval.prompt does the same).
    from approval import context as approval_context, gate
    from agent.redact import redact_approval_display  # health: allow PLC0415 -- agent.redact reads security.redact_secrets when first imported
    prompt_command, prompt_description = command, description
    if spec.redact_cli:
        prompt_command = redact_approval_display(command)
        prompt_description = redact_approval_display(description)
    hook_kwargs = dict(command=prompt_command, description=prompt_description, pattern_key=pattern_key,
                       pattern_keys=list(pattern_keys), session_key=session_key, surface="cli")
    approval_context._fire_approval_hook("pre_approval_request", **hook_kwargs)
    human_prompt_description, scanner_description = prompt_description, None
    if human_description is not None:
        human_prompt_description = redact_approval_display(human_description) if spec.redact_cli else human_description
        scanner_description = prompt_description
    choice = gate.prompt_dangerous_approval(prompt_command, human_prompt_description, allow_permanent=allow_permanent,
                                            allow_session=allow_session, smart_denied=smart_denied, kind=kind, jobs=jobs,
                                            approval_callback=approval_callback, why=why, pattern_key=pattern_key,
                                            is_command=spec.noun == "command", scanner_description=scanner_description)
    approval_context._fire_approval_hook("post_approval_response", **hook_kwargs, choice=choice)
    return choice
