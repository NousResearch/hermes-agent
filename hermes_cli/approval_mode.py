"""Shared persistent approval-mode command logic.

Approval mode is profile-scoped configuration, not conversation state. Changing it affects
subsequent terminal guard checks immediately because approval.py loads config on each check; it must
not rebuild a live agent or mutate its system prompt/tool schema, preserving the prompt-cache
prefix.

``preapproved`` is the one per-chat value: it never writes the profile. It turns on preapproved-only mode for
the chat's approval key (``approval.preapproved``); choosing any profile mode afterwards ends it and lists what
it skipped. Choosing the mode the profile already has ends it without a write, so a managed or read-only
profile (or a Smart one) can always leave it without changing profile policy.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from io import StringIO
from typing import Optional

VALID_APPROVAL_MODES = ("manual", "smart", "off")
CHAT_APPROVAL_MODE = "preapproved"
_USAGE = "Usage: /approvals [manual|smart|off|preapproved]"


@dataclass(frozen=True)
class ApprovalModeResult:
    ok: bool
    mode: str
    changed: bool
    message: str


def _effective_mode() -> str:
    """Return the exact mode enforced by the terminal approval guard."""
    from approval.context import _get_approval_mode
    return _get_approval_mode()


def _chat_status(session_key: str, current: str) -> str:
    from approval import preapproved
    if not preapproved.is_active(session_key):
        return ""
    count = preapproved.skipped(session_key).total
    return f"\nThis chat: preapproved-only ({count} skipped so far). /approvals {current} ends it."


def _enable_preapproved(session_key: str, current: str) -> ApprovalModeResult:
    """Per-chat opt-in. Refused while approvals are bypassed: the mode can only make a prompt a refusal,
    and a bypass never prompts, so claiming it is on would be false."""
    from approval import gate, preapproved
    if not session_key:
        return ApprovalModeResult(False, current, False, "Preapproved-only needs an active chat.")
    if gate.is_approval_bypass_active_for_session(session_key):
        return ApprovalModeResult(False, current, False, (
            "Approvals are bypassed for this chat (--yolo, /yolo or approvals.mode: off), so preapproved-only "
            "cannot take effect. Turn the bypass off first."))
    if not preapproved.enable(session_key):
        count = preapproved.skipped(session_key).total
        return ApprovalModeResult(True, CHAT_APPROVAL_MODE, False, (
            f"This chat already runs only preapproved actions ({count} skipped so far). "
            f"/approvals {current} ends it."))
    return ApprovalModeResult(True, CHAT_APPROVAL_MODE, True, (
        "This chat now runs only preapproved actions: anything that would ask you is refused at once and "
        f"listed as skipped. Profile setting unchanged ({current}). /approvals {current} ends it."))


def _end_preapproved(session_key: str, result: ApprovalModeResult) -> ApprovalModeResult:
    from approval import preapproved
    report = preapproved.format_skipped(preapproved.disable(session_key))
    return ApprovalModeResult(True, result.mode, True,
                              f"{result.message}\nPreapproved-only is off for this chat.\n{report}")


def run_approval_mode_command(requested_mode: Optional[str], session_key: str = "") -> ApprovalModeResult:
    """Inspect or persist ``approvals.mode`` through canonical config APIs; ``preapproved`` is per chat."""
    current = _effective_mode()
    requested = (requested_mode or "").strip().lower()

    if not requested:
        return ApprovalModeResult(True, current, False, f"Approval mode: {current} (persistent profile setting)."
                                                        f"{_chat_status(session_key, current)}")
    if requested == CHAT_APPROVAL_MODE:
        return _enable_preapproved(session_key, current)
    if requested not in VALID_APPROVAL_MODES:
        return ApprovalModeResult(False, current, False, _USAGE)
    from approval import preapproved
    chat_local = bool(session_key) and preapproved.is_active(session_key)
    if chat_local and requested == current:
        # Leaving the chat-local mode for the profile's own mode is not a profile change: no write, so a
        # managed / read-only profile can still leave it and a Smart profile is not rewritten to manual.
        unchanged = ApprovalModeResult(True, current, False, f"Approval mode: {current} (persistent profile setting).")
        return _end_preapproved(session_key, unchanged)
    result = _persist_mode(requested, current)
    return _end_preapproved(session_key, result) if result.ok and chat_local else result


def _persist_mode(requested: str, current: str) -> ApprovalModeResult:
    """Write a profile mode through ``set_config_value`` and confirm it took effect."""
    # set_config_value is the canonical managed-scope/write-safety chokepoint. It reports managed
    # policy through stderr + SystemExit (a package-managed install: stderr alone), and the fail-closed write guard raises RuntimeError on an
    # unparseable config.yaml; capture both for slash-command output instead of terminating the
    # interactive worker.
    from hermes_cli.config import set_config_value
    output = StringIO()
    try:
        with redirect_stdout(output), redirect_stderr(output):
            set_config_value("approvals.mode", requested)
    except SystemExit:
        detail = output.getvalue().strip() or "Approval mode is managed and cannot be changed."
        return ApprovalModeResult(False, current, False, detail)
    except Exception as exc:  # health: allow BLE001 -- moved as-is: a failed write is reported as the slash reply, never a crash
        return ApprovalModeResult(False, current, False, f"Failed to save approval mode: {exc}")

    effective = _effective_mode()
    if effective != requested:
        from hermes_cli.config import is_managed
        if is_managed():  # refused without raising: the note it printed is the reason
            return ApprovalModeResult(False, effective, False, output.getvalue().strip())
        return ApprovalModeResult(
            False, effective, False,
            f"Approval mode remains {effective}; the requested value did not become effective.",
        )
    return ApprovalModeResult(
        True, effective, effective != current, f"Approval mode: {effective} (persistent profile setting).",
    )
