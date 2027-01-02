"""Profile account management shared by the provider picker and classic /model."""
import argparse
import contextlib
import shlex
import sys
import threading

from hermes_cli import named_accounts as accounts

_USAGE = 'accounts PROVIDER [list | use NAME | rename ID NAME | add-key NAME | add-login NAME]'


def _add(provider, action, label):
    from hermes_cli.auth_commands import auth_add_command
    if not sys.stdin.isatty() or threading.current_thread() is not threading.main_thread():
        raise accounts.AccountError("Run hermes model accounts in an interactive terminal to link credentials.")
    if not label.isprintable() or len(label) > 64 or label.strip().casefold() in ("", "auto"):
        raise accounts.AccountError("Choose a printable name other than Auto (up to 64 characters).")
    if any(r["label"].casefold() == label.strip().casefold() for r in accounts.list_accounts(provider)):
        raise accounts.AccountError("Choose a unique account name.")
    try:
        auth_add_command(argparse.Namespace(provider=provider, auth_type="oauth" if action == "add-login" else "api-key",
            label=label.strip(), api_key=None, browser=False, no_browser=False, force_consent=False, timeout=None,
            portal_url=None, inference_url=None, client_id=None, scope=None, insecure=False, ca_bundle=None))
    except SystemExit as exc:
        raise accounts.AccountError("Account not added. Check the provider and sign-in method.") from exc


def run(words, current=""):
    from hermes_cli.auth_commands import _normalize_provider
    provider = _normalize_provider(words[0] if words else current)
    if not provider or provider == "auto":
        raise accounts.AccountError(_USAGE)
    action = words[1] if len(words) > 1 else "list"
    values = words[2:]
    if action == "use" and len(values) == 1:
        accounts.set_default(provider, values[0])
        print("Profile default saved for new sessions. Existing sessions keep their credentials.")
    elif action == "rename" and len(values) == 2:
        accounts.rename_account(provider, *values)
    elif action in ("add-key", "add-login") and len(values) == 1:
        _add(provider, action, values[0])
    elif action != "list" or values:
        raise accounts.AccountError(_USAGE)
    pin = accounts.default_id(provider)
    rows = accounts.list_accounts(provider)
    print(f"{provider} accounts (profile default marked *)")
    print("  Auto" if pin else "* Auto")
    for row in rows:
        print(f"{'*' if row['selected'] else ' '} {row['label']}  ({row['kind']}, ID: {row['id']})")
    if pin and not any(row["selected"] for row in rows):
        print("Selected account unavailable. Choose Auto or another account.")
    print(_USAGE)


def command(args):
    from hermes_cli.runtime_provider import resolve_requested_provider
    try:
        run(args.account_args, "" if args.account_args else resolve_requested_provider())
    except accounts.AccountError as exc:
        raise SystemExit(str(exc)) from exc


def slash(cli, text):
    try:
        words = shlex.split(text)[1:]
    except ValueError:
        print(_USAGE)
        return

    def submit():
        try:
            run(words, getattr(cli, "provider", ""))
        except accounts.AccountError as exc:
            print(str(exc))

    if words[1:2] in (["add-key"], ["add-login"]) and getattr(cli, "_app", None):
        if threading.current_thread() is not threading.main_thread():
            print("Use hermes model accounts in an interactive terminal to add credentials.")
            return
        from prompt_toolkit.application import run_in_terminal

        def on_terminal():
            # The chat's stdout proxy holds prints until this returns, so the sign-in link would
            # only appear after its code prompt was answered. Write to the real terminal instead.
            with contextlib.redirect_stdout(sys.__stdout__ or sys.stdout), \
                    contextlib.redirect_stderr(sys.__stderr__ or sys.stderr):
                submit()
        run_in_terminal(on_terminal)
    else:
        submit()


def menu(current):
    from hermes_cli.main_provider_setup import _prompt_provider_choice
    from hermes_cli.auth_commands import _normalize_provider
    try:
        provider = _normalize_provider(input(f"Provider ID [{current or ''}]: ").strip() or current or "")
        if not provider or provider == "auto":
            return
        rows = accounts.list_accounts(provider)
        choices = ["Auto (provider pool)", *[f"{r['label']} ({r['id']})" for r in rows],
                   "Add API key...", "Add OAuth login...", "Rename account...", "Cancel"]
        default = next((i for i, r in enumerate(rows, 1) if r["selected"]), 0)
        index = _prompt_provider_choice(choices, default=default, title=f"{provider} account for new sessions:")
        if index is None or index == len(choices) - 1:
            return
        if index <= len(rows):
            run([provider, "use", rows[index - 1]["id"] if index else "auto"])
        elif index == len(choices) - 2:
            run([provider, "rename", input("Account ID: ").strip(), input("New name: ").strip()])
        else:
            run([provider, "add-key" if index == len(rows) + 1 else "add-login", input("Account name: ").strip()])
    except (KeyboardInterrupt, EOFError):
        return
    except accounts.AccountError as exc:
        print(str(exc))
