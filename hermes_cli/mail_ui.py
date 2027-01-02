"""Interactive CLI UI for Hermes Mail (`hermes mail` and `/mail`).

Provides bordered terminal panels and input prompts so users can claim their
permanent Hermes Mail address, approve or discard drafts, release held mail,
toggle outbound safety mode, verify trusted senders, compose/schedule mail,
and copy calendar subscribe links without ever opening the Portal.
"""

from __future__ import annotations

import sys
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from rich.console import Console
from rich.markup import escape as escape_markup
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from agent.turn_lineage import launched_by_hermes_turn
from tools.hermes_mail_native import (
    AGENT_REFUSAL,
    HermesMailControlResponse,
    HermesMailError,
    HermesMailTimeoutError,
    hermes_mail_control,
)

ControlFn = Callable[[dict[str, Any]], HermesMailControlResponse]
TtyCheck = Callable[[], bool]


def _default_is_tty() -> bool:
    try:
        return bool(sys.stdin.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _esc(value: Any) -> str:
    return escape_markup(str(value if value is not None else ""))


def _pick_inbox(view: dict[str, Any]) -> dict[str, Any] | None:
    inboxes = view.get("inboxes")
    if not isinstance(inboxes, list) or not inboxes:
        return None
    first = inboxes[0]
    return first if isinstance(first, dict) else None


def _render_overview(console: Console, view: dict[str, Any]) -> None:
    inbox = _pick_inbox(view)
    if inbox is None:
        domain = _esc(view.get("defaultDomain") or "your Hermes Mail domain")
        console.print(
            Panel(
                f"[bold]No Hermes Mail address claimed yet.[/bold]\n\n"
                f"Domain: [cyan]@{domain}[/cyan]\n"
                f"Addresses are [yellow]permanent[/yellow] once claimed.",
                title="Hermes Mail",
                border_style="cyan",
            )
        )
        return

    address = _esc(inbox.get("address") or inbox.get("inboxId") or "")
    outbound_mode = str(inbox.get("outboundMode") or "draft_first")
    wake_policy = _esc(inbox.get("wakePolicy") or "trusted_only")
    drafts = inbox.get("drafts") if isinstance(inbox.get("drafts"), list) else []
    held = inbox.get("held") if isinstance(inbox.get("held"), list) else []
    trusted = inbox.get("trustedSenders") if isinstance(inbox.get("trustedSenders"), list) else []

    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Field", style="dim")
    table.add_column("Value")
    table.add_row("Address", f"[bold cyan]{address}[/bold cyan]")
    table.add_row(
        "Outbound mode",
        "[yellow]Draft-first (requires approval)[/yellow]" if outbound_mode == "draft_first" else "[green]Direct send[/green]",
    )
    table.add_row("Inbound wake", wake_policy)
    table.add_row("Pending approvals", f"[bold]{len(drafts)}[/bold]" if drafts else "0")
    table.add_row("Held mail", f"[bold red]{len(held)}[/bold red]" if held else "0")
    table.add_row(
        "Trusted senders",
        ", ".join(_esc(x) for x in trusted) if trusted else "(none)",
    )

    console.print(Panel(table, title="Hermes Mail", border_style="cyan"))


def _refresh_after_timeout(console: Console, view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    try:
        refreshed = control({"kind": "status"})
        return refreshed.view or view
    except HermesMailError:
        return view


def _claim_flow(console: Console, view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    domain = _esc(view.get("defaultDomain") or "")
    suffix = f"@{domain}" if domain else ""
    console.print(
        Panel(
            f"Choose the permanent handle for your agent's email address.\n"
            f"Preview: [cyan]<handle>{suffix}[/cyan]\n"
            f"[dim]Addresses are permanent and cannot be renamed or deleted once claimed.[/dim]",
            title="Claim Hermes Mail Address",
            border_style="cyan",
        )
    )
    while True:
        handle = Prompt.ask("Handle (leave blank to cancel)", default="").strip().lower()
        if not handle:
            return view
        raw_domain = str(view.get("defaultDomain") or "")
        preview = _esc(f"{handle}@{raw_domain}" if raw_domain else handle)
        if not Confirm.ask(f"Claim permanent address [bold cyan]{preview}[/bold cyan]?", default=True):
            continue
        try:
            res = control({"kind": "claim", "username": handle})
            if res.view is not None:
                console.print(f"[green]Claimed {preview}.[/green]")
                return res.view
        except HermesMailTimeoutError as exc:
            console.print(f"[yellow]{_esc(exc)}[/yellow]")
            return _refresh_after_timeout(console, view, control)
        except HermesMailError as exc:
            console.print(f"[red]{_esc(exc)}[/red]")


def _handle_approvals(console: Console, inbox: dict[str, Any], view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    pending = inbox.get("drafts") if isinstance(inbox.get("drafts"), list) else []
    if not pending:
        console.print("[dim]No drafts waiting for approval.[/dim]")
        return view
    table = Table(title="Pending Draft Approvals", border_style="yellow")
    table.add_column("#", style="bold")
    table.add_column("To")
    table.add_column("Subject")
    table.add_column("Preview")
    for idx, item in enumerate(pending, 1):
        if not isinstance(item, dict):
            continue
        to_list = item.get("to") if isinstance(item.get("to"), list) else []
        table.add_row(
            str(idx),
            ", ".join(_esc(x) for x in to_list),
            _esc(item.get("subject") or "(no subject)"),
            _esc(str(item.get("preview") or "")[:60]),
        )
    console.print(table)
    choice = Prompt.ask("Draft # to review (blank to go back)", default="").strip()
    if not choice.isdigit():
        return view
    index = int(choice) - 1
    if index < 0 or index >= len(pending):
        return view
    draft = pending[index]
    draft_id = str(draft.get("draftId") or "")
    inbox_id = str(inbox.get("inboxId") or "")
    action = Prompt.ask("Action", choices=["approve", "discard", "cancel"], default="approve")
    if action == "cancel":
        return view
    past_tense = "approved" if action == "approve" else "discarded"
    payload: dict[str, Any] = {"kind": action, "inboxId": inbox_id, "draftId": draft_id}
    if action == "approve":
        fingerprint = str(draft.get("fingerprint") or "")
        if not fingerprint:
            console.print("[yellow]Refresh status to load the latest draft version before approving.[/yellow]")
            return view
        payload["fingerprint"] = fingerprint
    try:
        res = control(payload)
        console.print(f"[green]Draft {past_tense}.[/green]")
        return res.view or view
    except HermesMailTimeoutError as exc:
        console.print(f"[yellow]{_esc(exc)}[/yellow]")
        return _refresh_after_timeout(console, view, control)
    except HermesMailError as exc:
        console.print(f"[red]{_esc(exc)}[/red]")
        return view


def _handle_held(console: Console, inbox: dict[str, Any], view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    held = inbox.get("held") if isinstance(inbox.get("held"), list) else []
    if not held:
        console.print("[dim]No held mail right now.[/dim]")
        return view
    table = Table(title="Held Mail", border_style="red")
    table.add_column("#", style="bold")
    table.add_column("From")
    table.add_column("Subject")
    table.add_column("Preview")
    for idx, item in enumerate(held, 1):
        if not isinstance(item, dict):
            continue
        table.add_row(
            str(idx),
            _esc(item.get("from") or ""),
            _esc(item.get("subject") or "(no subject)"),
            _esc(str(item.get("preview") or "")[:60]),
        )
    console.print(table)
    choice = Prompt.ask("Message # to handle (blank to go back)", default="").strip()
    if not choice.isdigit():
        return view
    index = int(choice) - 1
    if index < 0 or index >= len(held):
        return view
    msg = held[index]
    event_id = str(msg.get("eventId") or "")
    inbox_id = str(inbox.get("inboxId") or "")
    action = Prompt.ask("Action", choices=["release", "block", "cancel"], default="cancel")
    if action == "cancel":
        return view
    payload: dict[str, Any] = {"kind": action, "inboxId": inbox_id, "eventId": event_id}
    if action == "release":
        payload["reason"] = Prompt.ask("Reason for release", default="Verified safe by owner").strip() or "Verified safe"
    past_tense = "released" if action == "release" else "blocked"
    try:
        res = control(payload)
        console.print(f"[green]Message {past_tense}.[/green]")
        return res.view or view
    except HermesMailTimeoutError as exc:
        console.print(f"[yellow]{_esc(exc)}[/yellow]")
        return _refresh_after_timeout(console, view, control)
    except HermesMailError as exc:
        console.print(f"[red]{_esc(exc)}[/red]")
        return view


def _handle_trust(console: Console, inbox: dict[str, Any], view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    inbox_id = str(inbox.get("inboxId") or "")
    email = Prompt.ask("Personal email to trust (blank to cancel)", default="").strip()
    if not email:
        return view
    try:
        res = control({"kind": "request_trust_code", "inboxId": inbox_id, "email": email})
        view = res.view or view
        console.print(f"[cyan]Verification code sent to {_esc(email)}.[/cyan]")
        code = Prompt.ask("Enter 6-digit verification code (blank to cancel)", default="").strip()
        if not code:
            return view
        res2 = control({"kind": "verify_trust_code", "inboxId": inbox_id, "email": email, "code": code})
        console.print(f"[green]{_esc(email)} is now trusted.[/green]")
        return res2.view or view
    except HermesMailTimeoutError as exc:
        console.print(f"[yellow]{_esc(exc)}[/yellow]")
        return _refresh_after_timeout(console, view, control)
    except HermesMailError as exc:
        console.print(f"[red]{_esc(exc)}[/red]")
        return view


def _handle_calendar(console: Console, inbox: dict[str, Any], control: ControlFn, *, rotate: bool = False) -> bool:
    inbox_id = str(inbox.get("inboxId") or "")
    kind = "rotate_subscribe_link" if rotate else "subscribe_link"
    try:
        res = control({"kind": kind, "inboxId": inbox_id})
    except HermesMailError as exc:
        console.print(f"[red]{_esc(exc)}[/red]")
        return False
    links = res.links or {}
    console.print(
        Panel(
            f"[bold]Google Calendar:[/bold] {_esc(links.get('googleCalendarUrl') or '-')}\n"
            f"[bold]Apple / Webcal:[/bold]  {_esc(links.get('webcalUrl') or '-')}\n"
            f"[bold]ICS Feed URL:[/bold]    {_esc(links.get('icsUrl') or '-')}\n\n"
            f"[dim]Keep these subscription URLs private.[/dim]",
            title="Hermes Mail Calendar Subscribe Links",
            border_style="green",
        )
    )
    return True


@dataclass(frozen=True)
class _ComposeDraft:
    """One message as typed. The key names this exact message, so resending it unchanged cannot
    deliver a second copy; editing makes a new draft and so a new key."""

    to: str
    subject: str
    text: str
    send_at: str
    idempotency_key: str = field(default_factory=lambda: str(uuid.uuid4()))

    def payload(self, inbox_id: str) -> dict[str, Any]:
        return {
            "kind": "compose",
            "mode": "schedule" if self.send_at else "send",
            "inboxId": inbox_id,
            "to": [part.strip() for part in self.to.split(",") if part.strip()],
            "subject": self.subject,
            "text": self.text,
            "idempotencyKey": self.idempotency_key,
            **({"sendAt": self.send_at} if self.send_at else {}),
        }


def _prompt_new_draft() -> _ComposeDraft | None:
    to = Prompt.ask("To (comma-separated, blank to cancel)", default="").strip()
    if not to:
        return None
    return _ComposeDraft(
        to=to,
        subject=Prompt.ask("Subject", default="").strip(),
        text=Prompt.ask("Message body", default="").strip(),
        send_at=Prompt.ask("Schedule UTC ISO timestamp (optional, blank to send now)", default="").strip(),
    )


def _prompt_edited(label: str, current: str) -> str:
    """Enter keeps *current*; a lone ``-`` clears it."""
    answer = Prompt.ask(f"{label} (Enter keeps, - clears)", default=current).strip()
    return "" if answer == "-" else answer


def _edit_draft(draft: _ComposeDraft) -> _ComposeDraft:
    return _ComposeDraft(
        to=Prompt.ask("To (Enter keeps)", default=draft.to).strip(),
        subject=_prompt_edited("Subject", draft.subject),
        text=_prompt_edited("Message body", draft.text),
        send_at=_prompt_edited("Schedule UTC ISO timestamp", draft.send_at),
    )


def _handle_compose(console: Console, inbox: dict[str, Any], view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    inbox_id = str(inbox.get("inboxId") or "")
    draft = _prompt_new_draft()
    while draft is not None:
        try:
            res = control(draft.payload(inbox_id))
            console.print("[green]Scheduled draft created.[/green]" if draft.send_at else "[green]Message sent.[/green]")
            return res.view or view
        except HermesMailTimeoutError as exc:
            console.print(f"[yellow]{_esc(exc)}[/yellow]")
            console.print("[dim]Retry cannot send a second copy. Edit sends a new message.[/dim]")
            view = _refresh_after_timeout(console, view, control)
        except HermesMailError as exc:
            console.print(f"[red]{_esc(exc)}[/red]")
        choice = Prompt.ask(
            r"Your message is kept. \[r] Retry, \[e] Edit fields, \[c] Cancel and discard",
            choices=["r", "e", "c"],
            default="r",
        )
        if choice == "c":
            break
        if choice == "e":
            draft = _edit_draft(draft)
    return view


def _handle_mode_toggle(console: Console, inbox: dict[str, Any], view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    current = str(inbox.get("outboundMode") or "draft_first")
    wake = str(inbox.get("wakePolicy") or "trusted_only")
    nxt = "direct_send" if current == "draft_first" else "draft_first"
    try:
        res = control(
            {
                "kind": "settings",
                "inboxId": str(inbox.get("inboxId") or ""),
                "outboundMode": nxt,
                "wakePolicy": wake,
            }
        )
        console.print(f"[green]Outbound mode set to {_esc(nxt)}.[/green]")
        return res.view or view
    except HermesMailTimeoutError as exc:
        console.print(f"[yellow]{_esc(exc)}[/yellow]")
        return _refresh_after_timeout(console, view, control)
    except HermesMailError as exc:
        console.print(f"[red]{_esc(exc)}[/red]")
        return view


def _handle_refresh(console: Console, _inbox: dict[str, Any], view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    try:
        return control({"kind": "status"}).view or view
    except HermesMailError as exc:
        console.print(f"[red]{_esc(exc)}[/red]")
        return view


def _handle_calendar_view(console: Console, inbox: dict[str, Any], view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    _handle_calendar(console, inbox, control, rotate=False)
    return view


def _handle_calendar_rotate(console: Console, inbox: dict[str, Any], view: dict[str, Any], control: ControlFn) -> dict[str, Any]:
    _handle_calendar(console, inbox, control, rotate=True)
    return view


_MENU_DISPATCH: dict[str, Callable[[Console, dict[str, Any], dict[str, Any], ControlFn], dict[str, Any]]] = {
    "a": _handle_approvals,
    "h": _handle_held,
    "c": _handle_compose,
    "m": _handle_mode_toggle,
    "t": _handle_trust,
    "l": _handle_calendar_view,
    "R": _handle_calendar_rotate,
    "r": _handle_refresh,
}


def _run_interactive_menu(con: Console, view: dict[str, Any], control: ControlFn) -> int:
    while True:
        _render_overview(con, view)
        inbox = _pick_inbox(view)
        if inbox is None:
            if not Confirm.ask("Claim your permanent Hermes Mail address now?", default=True):
                return 0
            view = _claim_flow(con, view, control)
            if _pick_inbox(view) is None:
                return 0
            continue

        choice = Prompt.ask(
            r"Action (\[a]pprovals \[h]eld \[c]ompose \[m]ode \[t]rust \[l]inks \[R]otate-cal \[r]efresh \[q]uit)",
            choices=["a", "h", "c", "m", "t", "l", "R", "r", "q"],
            default="q",
        )
        if choice == "q":
            return 0
        handler = _MENU_DISPATCH.get(choice)
        if handler is not None:
            view = handler(con, inbox, view, control)


def run_mail_cli(
    *,
    subcommand: str | None = None,
    username: str | None = None,
    rotate: bool = False,
    console: Console | None = None,
    control: ControlFn = hermes_mail_control,
    is_tty: TtyCheck = _default_is_tty,
) -> int:
    """Entry point for both `hermes mail` and `/mail` in CLI."""
    con = console or Console()

    # Human-verified mutations (interactive menu, claiming a permanent handle,
    # rotating calendar tokens) need a person at the prompt. A terminal alone does
    # not prove that: the agent's own terminal tool can open a PTY and type into it,
    # so a command a Hermes turn started is refused whatever its stdin is.
    needs_person = subcommand not in ("status", "calendar") or (subcommand == "calendar" and rotate)
    refusal = None
    if needs_person and launched_by_hermes_turn():
        refusal = AGENT_REFUSAL
    elif needs_person and not is_tty():
        refusal = (
            "Hermes Mail interactive controls require a real terminal (TTY). "
            "Run `hermes mail` directly in your terminal or open Mail in Hermes Desktop."
        )
    if refusal:
        con.print(Panel(f"[red]{_esc(refusal)}[/red]", title="Hermes Mail", border_style="red"))
        return 1

    try:
        if subcommand == "claim":
            handle = (username or "").strip().lower()
            if not handle:
                status_res = control({"kind": "status"})
                view = _claim_flow(con, status_res.view or {}, control)
                _render_overview(con, view)
                return 0
            res = control({"kind": "claim", "username": handle})
            _render_overview(con, res.view or {})
            return 0

        res = control({"kind": "status"})
        view = res.view or {}
    except HermesMailError as exc:
        con.print(Panel(f"[red]{_esc(exc)}[/red]", title="Hermes Mail", border_style="red"))
        return 1

    if subcommand == "status":
        _render_overview(con, view)
        return 0

    if subcommand == "calendar":
        inbox = _pick_inbox(view)
        if inbox is None:
            con.print("[yellow]Claim a Hermes Mail address first (`hermes mail claim`).[/yellow]")
            return 1
        return 0 if _handle_calendar(con, inbox, control, rotate=rotate) else 1

    return _run_interactive_menu(con, view, control)
