"""``hermes photon ...`` for both Photon versions, and Photon 2.0's setup and status.

A Spectrum profile keeps Spectrum's commands, each followed by the recommendation to move to 2.0;
``hermes photon upgrade`` is that move, and only adds 2.0 credentials. Every other profile, a new
user's included, sets up Photon 2.0.

Setup reuses the project credentials already configured (``PHOTON_PROJECT_ID`` +
``PHOTON_API_KEY``, e.g. set by hand with no browser) and signs in with Photon's device login only
for the steps that need the account: picking or creating the project, minting its key and
assigning a line. A new key is saved last, after the line is assigned: saving it is what puts the
install on Photon 2.0, so a setup that fails leaves the install as it was.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from typing import Callable, Optional

from hermes_cli.colors import Colors, color
from hermes_cli.timefmt import relative_time
from hermes_constants import display_hermes_home

from .. import cli as spectrum_cli
from ..cli import _autoconfigure_access, _prompt
from . import auth as photon_auth
from .version import UPGRADE_NOTICE, runs_spectrum


def register_cli(parser: argparse.ArgumentParser) -> None:
    """Spectrum's subcommands plus ``upgrade``. The Spectrum-only ones (``install-sidecar``, ``telemetry``)
    stay on every profile: images bake the sidecar in before any credentials exist."""
    spectrum_cli.register_cli(parser)
    subcommands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    upgrade_parser = subcommands.add_parser(
        "upgrade", help="Move this profile from Photon Spectrum to Photon 2.0 (Spectrum credentials are kept)")
    for flag, text in (("--project-name", "Project name (default: 'Hermes Agent')"),
                       ("--phone", "Your E.164 phone number (default: the one Spectrum uses)"),
                       ("--first-name", None), ("--last-name", None), ("--email", None)):
        upgrade_parser.add_argument(flag, default=None, help=text)
    upgrade_parser.add_argument("--no-browser", action="store_true",
                                help="Don't try to open a browser for device login; print the URL only")
    parser.set_defaults(func=dispatch)


def dispatch(args: argparse.Namespace) -> int:
    command = getattr(args, "photon_command", None) or "status"
    if command == "upgrade":
        return upgrade(args)
    if not runs_spectrum():
        return {"setup": setup, "status": status}.get(command, spectrum_cli.dispatch)(args)
    result = spectrum_cli.dispatch(args)
    _recommend_upgrade()
    return result


def gateway_setup() -> None:
    """Photon in the ``hermes gateway setup`` wizard."""
    if runs_spectrum():
        spectrum_cli.gateway_setup()
        _recommend_upgrade()
        return
    setup(argparse.Namespace(project_name=None, phone=None, first_name=None, last_name=None, email=None,
                             no_browser=False))


def _recommend_upgrade() -> None:
    """On stderr, so scripts that read a command's output see it unchanged."""
    print("\n" + color(UPGRADE_NOTICE, Colors.YELLOW), file=sys.stderr)


def upgrade(args: argparse.Namespace) -> int:
    """Move a Spectrum profile to Photon 2.0. Nothing of Spectrum's is touched, so removing the 2.0 key
    moves it back."""
    if not runs_spectrum():
        if all(photon_auth.load_runtime_credentials()):
            print("This install already runs on Photon 2.0.")
            return 0
        return setup(args)
    print("Photon 2.0 in Hermes has no polls or message effects yet, and chats start fresh on it.\n")
    result = setup(args, switching=True)
    if result == 0:
        print("\nYour Spectrum credentials are untouched. To go back, remove PHOTON_API_KEY from "
              f"{display_hermes_home()}/.env and restart the gateway.")
    return result


def _device_login(args: argparse.Namespace) -> str:
    """Run Photon's RFC 8628 device login and return the account access token."""
    def _show_code(code: photon_auth.DeviceCode) -> None:
        print("\n┌─ Photon device login ────────────────────────────────────────\n"
              f"│  Open this URL:  {code.verification_uri_complete or code.verification_uri}\n"
              f"│  Enter the code: {code.user_code}\n"
              "│  (waiting for approval — Ctrl-C to cancel)\n"
              "└──────────────────────────────────────────────────────────────\n")
    print(f"  Sign in to Photon 2.0 (no account yet? create one at {photon_auth.DASHBOARD_URL})")
    token = photon_auth.login_device_flow(open_browser=not args.no_browser, on_user_code=_show_code)
    email = photon_auth.signed_in_email()
    # Never print any portion of the token (shoulder-surfing / screen recordings).
    print(f"  ✓ signed in{' as ' + email if email else ''}")
    return token


def _account_session(args: argparse.Namespace) -> Callable[[], str]:
    """The account token, fetched on first use: the stored device-login session when Photon
    still honours it, else a fresh device login. Steps that the project key covers never ask."""
    token: Optional[str] = None

    def get() -> str:
        nonlocal token
        if token is None:
            token = photon_auth.load_account_token() or _device_login(args)
        return token
    return get


def _choose(question: str, count: int, default: int) -> int:
    """The operator's pick from a printed list, 1 to ``count``. Ctrl-C stops setup rather than taking the default."""
    while True:
        try:
            answer = input(color(f"  {question} [{default}]: ", Colors.CYAN)).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            raise photon_auth.PhotonAuthError("cancelled") from None
        if not answer:
            return default
        if answer.isdecimal() and 1 <= int(answer) <= count:
            return int(answer)
        print(f"  Enter a number from 1 to {count}.")


def _pick_organization(orgs: list[dict], preferred: Optional[str]) -> str:
    """The organization to create the project in: the one used before, the only one, or the
    operator's pick (owned organizations first; non-interactive runs take the first)."""
    if not orgs:
        raise photon_auth.PhotonAuthError(
            f"this Photon account has no organization yet; finish signing up at {photon_auth.DASHBOARD_URL}, "
            "then run the command again")
    if preferred and any(o["organization_id"] == preferred for o in orgs):
        return preferred
    if len(orgs) == 1:
        return orgs[0]["organization_id"]
    orgs = sorted(orgs, key=lambda o: not o["owned"])
    choice = 1
    if sys.stdin.isatty():
        print("  Your Photon organizations:")
        for i, org in enumerate(orgs, 1):
            print(f"    {i}. {org['name']}{' (owner)' if org['owned'] else ''}")
        choice = _choose("Create the project in which organization?", len(orgs), 1)
    org = orgs[choice - 1]
    print(f"  Using organization '{org['name']}'")
    return org["organization_id"]


def _describe_project(project: dict, *, show_organization: bool) -> str:
    details = [f"in {project['organization']}"] if show_organization else []
    if "numbers" in project:
        numbers = [f"{line} for {person}" if person else line for line, person in project["numbers"]]
        details.append(", ".join(numbers[:3]) + (f" and {len(numbers) - 3} more" if len(numbers) > 3 else "")
                       or "no phone number")
        details.append(f"last message {_when(project['last_message_at'])}" if project["last_message_at"]
                       else "no messages yet")
    details.append(f"created {_when(project['created_at'])}")
    return f"{project['name']}: {'; '.join(details)}"


def _when(timestamp: str) -> str:
    return relative_time(datetime.fromisoformat(timestamp))


def _pick_project(token: str, name: str, *, named: bool, previous: Optional[str],
                  organization_id: Optional[str]) -> tuple[str, str]:
    """``(project_id, organization_id)`` of a new project called ``name``, or of an existing one the operator
    picks. With nobody to ask, only ``--project-name`` (``named``) reuses one: another Hermes may be on it."""
    organizations = photon_auth.list_organizations(token)
    projects = photon_auth.find_projects_by_name(token, organizations, name)
    chosen = projects[0] if projects and named else None
    if projects and sys.stdin.isatty() and not (named and len(projects) == 1):
        print(f"  You already have {'a project' if len(projects) == 1 else 'projects'} called '{name}':")
        for i, project in enumerate(projects, 1):
            print(f"    {i}. {_describe_project(project, show_organization=len(organizations) > 1)}")
        new = len(projects) + 1
        print(f"    {new}. Create a new project\n"
              "  Don't reuse one that another Hermes is running on: both would answer every message.")
        before = next((i for i, p in enumerate(projects, 1) if p["project_id"] == previous), new)
        pick = _choose("Which one should this Hermes use?", new, before)
        chosen = projects[pick - 1] if pick < new else None
    elif projects and not chosen:
        print(f"  '{name}' already exists; creating another one. To reuse it, add --project-name '{name}'")
    if chosen:
        print(f"  ✓ using project '{chosen['name']}' ({chosen['project_id']})")
        return chosen["project_id"], chosen["organization_id"]
    organization_id = _pick_organization(organizations, organization_id)
    project_id = photon_auth.create_project(token, organization_id, name)
    print(f"  ✓ created project '{name}' ({project_id})")
    return project_id, organization_id


def _connect_project(args: argparse.Namespace, account: Callable[[], str]) -> tuple[str, str, Optional[str]]:
    """[1/3] ``(project_id, api_key, new_key_id)``. A configured key Photon still accepts is reused (a new
    one would break a running gateway until restart); otherwise the account picks or creates the
    project and mints a key, whose id is returned."""
    project_id, api_key = photon_auth.load_runtime_credentials()
    if project_id and api_key and not photon_auth.project_key_rejected(project_id, api_key):
        print(f"[1/3] Using the configured Photon project {project_id}")
        return project_id, api_key, None
    print("[1/3] Photon refused the configured API key — minting a new one" if project_id and api_key
          else "[1/3] Connecting a Photon project...")
    token = account()
    record = photon_auth.load_project_record()
    name = args.project_name or record.get("name") or photon_auth.DEFAULT_PROJECT_NAME
    organization_id, unfinished = record.get("organization_id"), bool(record.get("unfinished"))
    if args.project_name and args.project_name != record.get("name"):
        project_id = None  # a named project wins over the one an earlier run recorded
    if project_id and not photon_auth.project_exists(token, project_id):
        project_id = None
    if not project_id or (unfinished and sys.stdin.isatty()):
        project_id, organization_id = _pick_project(
            token, name, named=bool(args.project_name), previous=project_id, organization_id=organization_id)
        unfinished = True
    api_key_id, api_key = photon_auth.mint_project_key(token, project_id)
    previous_key_id = record.get("api_key_id") if record.get("project_id") == project_id else None
    photon_auth.store_project_record(  # keeps the previous key's id until the new key replaces it
        project_id=project_id, organization_id=organization_id, api_key_id=previous_key_id, name=name,
        unfinished=unfinished)
    return project_id, api_key, api_key_id


def _save_new_key(account: Callable[[], str], project_id: str, api_key: str, api_key_id: str) -> None:
    """Put the install on the new key, then retire the one it replaces."""
    record = photon_auth.load_project_record()
    photon_auth.save_runtime_credentials(project_id, api_key)
    photon_auth.store_project_record(project_id=project_id, organization_id=record.get("organization_id"),
                                     api_key_id=api_key_id, name=record.get("name"))
    if record.get("api_key_id"):
        _revoke_key(account, project_id, record["api_key_id"])
    print(f"  ✓ API key saved (PHOTON_API_KEY in {display_hermes_home()}/.env)\n"
          "  ⚠ If the gateway is running, restart it to pick up the new key:  hermes gateway restart")


def _revoke_key(account: Callable[[], str], project_id: str, api_key_id: str) -> None:
    try:
        photon_auth.revoke_project_key(account(), project_id, api_key_id)
    except (photon_auth.PhotonError, RuntimeError, OSError) as e:
        print(f"      (could not revoke the unused Hermes API key {api_key_id}: {e})", file=sys.stderr)


def _assign_line(args: argparse.Namespace, account: Callable[[], str], project_id: str,
                 api_key: str, phone: str) -> Optional[dict]:
    """[2/3] Give ``phone`` a shared iMessage line (idempotent). The project key can look an
    assignment up; creating one takes a seat, so it falls back to the account. None when the
    project has a dedicated line instead."""
    print(f"      Assigning an iMessage line to {phone}...")
    if photon_auth.get_imessage_mode(api_key, project_id) == "dedicated":
        print(f"  ✓ this project has a dedicated iMessage line; its number is in the dashboard ({photon_auth.DASHBOARD_URL})")
        return None
    details = {"phone": phone, "first_name": args.first_name, "last_name": args.last_name, "email": args.email}
    try:
        assignment, created = photon_auth.ensure_line_assignment(api_key, project_id, **details)
    except photon_auth.ApiError as e:
        if e.status != 403:
            raise
        assignment, created = photon_auth.ensure_line_assignment(account(), project_id, **details)
    print("  ✓ iMessage line assigned" if created else "  ✓ iMessage line already assigned")
    return assignment


_FIRST_TEXT_WAIT_S = 300


def _wait_for_first_text(project_id: str, api_key: str, phone: str, assignment: dict) -> bool:
    """A shared line can only reply to and start conversations with a number that has texted
    it. Name that one manual step and, on a TTY, wait (bounded) for it. True once it landed."""
    line = assignment["assigned_phone_number"]
    if assignment["opted_in"]:
        print("  ✓ you've texted your line — routing is live")
        return True
    print("\n" + color("      One manual step: text your agent", Colors.CYAN, Colors.BOLD))
    print("      Photon's shared line can only message you after you've messaged it:\n"
          f"        1. Open Messages on {phone}.\n"
          f"        2. Text {line} — one message of any content is enough.")
    if not sys.stdin.isatty():  # scripted setup / CI: nobody can answer the poll
        print("      Non-interactive run — skipping the wait. Verify later with `hermes photon status`.")
        return False
    print(f"      Setup waits here (up to {_FIRST_TEXT_WAIT_S // 60} minutes) and continues once it lands.\n"
          "      (Ctrl-C to skip — your line is already saved.)")

    def _on_waiting(attempt: int) -> None:
        if attempt % 6 == 0:
            print("      ... still waiting for your message to land")
    try:
        texted = photon_auth.wait_for_first_text(
            api_key, project_id, phone, timeout_s=_FIRST_TEXT_WAIT_S, on_waiting=_on_waiting)
        why = f"No message seen within {_FIRST_TEXT_WAIT_S // 60} minutes."
    except KeyboardInterrupt:
        texted, why = False, "Wait skipped (Ctrl-C)."
        print()
    if not texted:
        print(f"      ⚠ {why}\n        Text {line} once from {phone}, then check with `hermes photon status`.")
        return False
    print("  ✓ message received — routing is live")
    return True


def _show_agent_number(number: str) -> None:
    print("\n" + "\n".join((
        color("┌─ Your agent's iMessage number ───────────────────────────────", Colors.GREEN),
        color("│  📱 ", Colors.GREEN) + color(number, Colors.GREEN, Colors.BOLD),
        color("│  Text this number from your phone to talk to your agent.", Colors.GREEN),
        color("└──────────────────────────────────────────────────────────────", Colors.GREEN))))


def setup(args: argparse.Namespace, *, switching: bool = False) -> int:
    """Connect this install to Photon 2.0. ``switching`` (from Spectrum) needs the operator's number:
    without a line the install would trade a working iMessage number for none."""
    if not photon_auth.ensure_sdk():
        print("Photon's Python client (the `photon` extra) could not be installed", file=sys.stderr)
        return 1
    # Photon refusals, device-login failures (RuntimeError, TimeoutError) and storage writes (OSError).
    step_errors = (photon_auth.PhotonError, RuntimeError, OSError)
    account = _account_session(args)
    try:
        project_id, api_key, new_key_id = _connect_project(args, account)
    except step_errors as e:
        print(f"project setup failed: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # most likely while waiting for the sign-in to be approved
        print("\nsetup cancelled", file=sys.stderr)
        return 1
    stored_phone, _ = photon_auth.load_user_numbers()
    phone = args.phone or _prompt(color(
        "[2/3] Your iMessage phone number (E.164, e.g. +15551234567)"
        + (f" [{stored_phone}]" if stored_phone else "") + ": ", Colors.CYAN)) or stored_phone
    if switching and not phone:
        if new_key_id:
            _revoke_key(account, project_id, new_key_id)
        print("Photon 2.0 needs your phone number to give you a line; nothing was switched. Run it again with "
              "--phone +15551234567", file=sys.stderr)
        return 1
    assignment = None
    if not phone:
        print("      Skipped the iMessage line (no phone given). Re-run with --phone later.")
    else:
        try:  # name/email are optional and never prompted for (--first-name / --email)
            assignment = _assign_line(args, account, project_id, api_key, phone)
        except (ValueError, *step_errors) as e:
            reason = "invalid phone number" if isinstance(e, ValueError) else "line assignment failed"
            print(f"      {reason}: {e}", file=sys.stderr)
            if photon_auth.problem_code(e) == "SHARED_LINE_HANDLE_LIMIT_REACHED":
                print("      Your number already has a line in other Photon projects, and Photon has no unused one left "
                      "for it.\n      Run this again with --project-name and one of those projects, or with another "
                      f"--phone. Your projects: {photon_auth.DASHBOARD_URL}", file=sys.stderr)
            if new_key_id:
                _revoke_key(account, project_id, new_key_id)
            return 1
    if new_key_id:
        try:
            _save_new_key(account, project_id, api_key, new_key_id)
        except OSError as e:
            print(f"      could not save the API key: {e}", file=sys.stderr)
            return 1
    # [3/3] Enable the platform in config.yaml, or the channel silently stays offline.
    from hermes_cli.config import write_platform_config_field
    write_platform_config_field("photon", "enabled", True, raw=True)
    print("[3/3] ✓ photon platform enabled in config.yaml")
    if phone:  # otherwise the gateway denies the operator's own inbound and has no cron home space
        _autoconfigure_access(phone)
    if not phone:  # saved, but nothing can route until a number has a line
        print("\n⚠ Photon setup saved, but iMessage routing is NOT live: no phone number has a line.\n"
              "  Finish with:  hermes photon setup --phone +15551234567")
        return 0
    if assignment is not None:  # a dedicated line needs no assignment and can already reach this number
        line = assignment["assigned_phone_number"]
        photon_auth.store_user_numbers(phone_number=phone, assigned_phone_number=line)
        _show_agent_number(line)
        if not _wait_for_first_text(project_id, api_key, phone, assignment):  # the line cannot reach it until it texts in
            print(f"\n⚠ Photon setup saved, but iMessage routing is NOT live: text {line} once from {phone}.\n"
                  "  Check with `hermes photon status`.")
            return 0
    print("\n✓ Photon setup complete.\n"
          f"  {'Restart' if switching else 'Start'} the gateway:  hermes gateway {'restart' if switching else 'start'}")
    return 0


def status(_args: argparse.Namespace) -> int:
    phone, assigned = photon_auth.load_user_numbers()
    if phone and not assigned:
        try:
            photon_auth.refresh_user_numbers()
        except (photon_auth.PhotonError, RuntimeError, OSError) as e:
            print(f"      (could not refresh the Photon line: {e})", file=sys.stderr)
    # auth's emit callbacks are the only sinks that see credential-derived strings
    # (keeps cli.py taint-free for CodeQL).
    photon_auth.print_credential_summary(print)
    photon_auth.print_routing_status(print)
    return 0
