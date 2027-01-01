"""SDK CLI actions: the local argparse tree under ``hermes <name>`` and the interruptible run.

The parser stays in this process; a hosted handler receives only the declared values. The handler runs on a
worker thread in either plugin host, so Ctrl-C reaches it the same way: the first press makes its
``CliContext.wait`` return True, a second ends the command with status 130 while it still runs.
"""

import argparse
import logging
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, wait
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from hermes_sdk.commands import _absolute_cli_path

if TYPE_CHECKING:
    from hermes_sdk.commands import CliUI

logger = logging.getLogger(__name__)

INTERRUPTED_STATUS = 130
_KINDS = MappingProxyType({"str": str, "int": int, "float": float})
# Windows delivers Ctrl-C to a waiting main thread only between timed waits.
_POLL_SECS = 0.25

CliOutcome = tuple[str, int] | None


def literal_help(text: str) -> str:
    """*text* for an argparse ``help``, which argparse always %-formats."""
    return text.replace("%", "%%")


def literal_description(text: str) -> str:
    """*text* for an argparse ``description``, which argparse %-formats only when it names ``%(prog)``."""
    return literal_help(text) if "%(prog)" in text else text


def _without_terminal(handler: Callable[..., CliOutcome]) -> Callable[..., CliOutcome]:
    """An action that does not declare ``terminal`` keeps the exact keywords it was written for."""
    def call(values: dict[str, Any], *, cli_interactive: bool, cli_read_input: Callable[..., str],
             cli_open_browser: Callable[..., bool], **known: Any) -> CliOutcome:
        del cli_interactive, cli_read_input, cli_open_browser
        return handler(values, **known)

    return call


def add_actions(parser: argparse.ArgumentParser, actions: Sequence[Mapping[str, Any]]) -> None:
    """Build every declared ``path`` below ``hermes <name>``; the empty path is the command itself."""
    by_path = {tuple(action["path"]): action for action in actions}
    if len(by_path) != len(actions):
        raise ValueError(f"Duplicate CLI command under {parser.prog}")
    _add_level(parser, by_path, (), (), ())


def _add_level(parser: argparse.ArgumentParser, by_path: Mapping[tuple[str, ...], Mapping[str, Any]],
               path: tuple[str, ...], parent_destinations: tuple[str, ...],
               inherited_flags: tuple[Mapping[str, Any], ...]) -> None:
    action = by_path.get(path)
    depth = len(path)
    children = list(dict.fromkeys(p[depth] for p in by_path if len(p) > depth and p[:depth] == path))
    destinations = list(parent_destinations)
    flags_for_children = list(inherited_flags)
    groups: dict[str, argparse._MutuallyExclusiveGroup] = {}
    for field in action["fields"] if action is not None else ():
        if children and not field["name"].startswith("-"):
            raise ValueError(f"{parser.prog}: a command with subcommands takes only options")
        target: argparse.ArgumentParser | argparse._MutuallyExclusiveGroup = parser
        if (group := field.get("exclusive_group")) is not None:
            if group not in groups:
                groups[group] = parser.add_mutually_exclusive_group(required=True)
            target = groups[group]
        dest = _add_field(target, field)
        if dest in destinations:
            raise ValueError(f"{parser.prog}: {field['name']} repeats an argument of a parent command")
        destinations.append(dest)
        if field.get("inherited"):
            flags_for_children.append(field)
    # argparse merges a subparser's namespace into its parent. An omitted
    # inherited flag must not overwrite True from an earlier level.
    for field in inherited_flags:
        _add_field(parser, field, suppress_default=True)
    if action is not None:
        handler = action["handler"] if action.get("terminal") else _without_terminal(action["handler"])
        parser.set_defaults(_plugin_action=handler, _plugin_arguments=tuple(destinations))
    if not children:
        return
    commands = parser.add_subparsers(required=action is None)
    for word in children:
        child = by_path.get((*path, word))
        description = child["description"] if child is not None else ""
        _add_level(commands.add_parser(word, aliases=child.get("aliases", ()) if child is not None else (),
                                       help=literal_help(description),
                                       description=literal_description(description)),
                   by_path, (*path, word), tuple(destinations), tuple(flags_for_children))


def _add_field(parser: argparse.ArgumentParser | argparse._MutuallyExclusiveGroup, field: Mapping[str, Any],
               *, suppress_default: bool = False) -> str:
    name = field["name"]
    options: dict[str, Any] = {"help": argparse.SUPPRESS if field.get("hidden") else literal_help(field["help"])}
    if name.startswith("-"):  # argparse would name the value after a long alias of a short option
        options["dest"] = name.lstrip("-").replace("-", "_")
    if field.get("required"):
        options["required"] = True
    if field["flag"]:
        options["action"] = argparse.BooleanOptionalAction if field["negatable"] else "store_true"
    else:
        options["type"] = _absolute_cli_path if field.get("absolute_path") else _KINDS[field["kind"]]
        if field["repeat"]:
            options["action"] = "append"
        if field["choices"]:
            options["choices"] = field["choices"]
        if field["default"] is not None:
            default = field["default"]
            options["default"] = (
                list(default) if field["repeat"] and isinstance(default, (tuple, list)) else default
            )
        if field["optional"]:
            options["nargs"] = "?"
        elif field.get("one_or_more"):
            options["nargs"] = "+"
    if suppress_default:
        options["default"] = argparse.SUPPRESS
    return parser.add_argument(name, *field.get("aliases", ()), **options).dest


def run_action(namespace: argparse.Namespace) -> int:
    """``func`` of ``hermes <name>``: run the selected handler, print its text, exit with its status."""
    values = {
        key: tuple(value) if isinstance(value, list) else value
        for key in namespace._plugin_arguments
        for value in (vars(namespace)[key],)
    }
    outcome = _run_interruptible(namespace._plugin_action, values, lambda interrupted: {
        "cli_interactive": _interactive(), "cli_read_input": partial(_read_input, interrupted),
        "cli_open_browser": _open_browser})
    if outcome is None:
        return 0
    text, status = outcome
    if text:
        print(text)
    if status:
        raise SystemExit(status)
    return 0


def run_setup(handler: Callable[..., CliOutcome]) -> None:
    """Run a platform's ``setup`` in the gateway wizard, with the terminal a CLI action gets."""
    _run_interruptible(handler, {})


def _echo(text: str, style: str | None = None) -> None:
    if style is None:
        print(text, flush=True)
        return
    from hermes_cli import cli_output

    {"info": cli_output.print_info, "success": cli_output.print_success, "warning": cli_output.print_warning,
     "error": cli_output.print_error, "header": cli_output.print_header}[style](text)
    sys.stdout.flush()


def _interactive() -> bool:
    """Whether a prompt can be seen and answered here: both streams, as ``line_input`` and the wizards ask."""
    try:
        return bool(sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty())
    except ValueError:  # a closed stream
        return False


def _read_input(interrupted: threading.Event, raw: bool, max_bytes: int) -> str:
    from hermes_cli.plugin_sdk.cli_input import read_input

    try:
        return read_input(raw, max_bytes, interrupted)
    except KeyboardInterrupt:  # a setup flow reads on the main thread
        return ""


def _open_browser(url: str) -> bool:
    from hermes_cli.plugin_sdk.cli_input import open_browser

    return _interactive() and open_browser(url)


def _choose(title: str, items: list[str], selected: int, description: str = "",
            searchable: bool = False) -> int | None:
    from hermes_cli.curses_ui import curses_radiolist, curses_single_select

    if not (description or searchable):
        return curses_single_select(title, items, selected)
    answer = curses_radiolist(title, [*items], selected, cancel_returns=-1, description=description or None,
                              searchable=searchable)
    return None if answer < 0 else answer


def _checklist(title: str, items: list[str], selected: list[int]) -> list[int] | None:
    from hermes_cli.curses_ui import curses_checklist

    answer = curses_checklist(title, items, set(selected), cancel_returns={-1})
    return None if -1 in answer else sorted(answer)


def _ask(prompt: str, default: str, secret: bool) -> str | None:
    from hermes_cli.cli_output import line_input, masked_secret_prompt

    suffix = f" [{default}]" if default and not secret else ""
    try:
        answer = (masked_secret_prompt if secret else line_input)(f"{prompt}{suffix}: ")
    except (KeyboardInterrupt, EOFError):
        return None
    return answer or default


def _confirm(prompt: str, default: bool) -> bool:
    answer = _ask(prompt + (" [Y/n]" if default else " [y/N]"), "y" if default else "n", False)
    return answer is not None and answer.strip().lower() in {"y", "yes"}


def _model(models: list[str], current: str, title: str, provider: str | None = None) -> str | None:
    from hermes_cli.auth_model_picker import prompt_model_selection

    if not provider:
        return prompt_model_selection(models, current_model=current, title=title)
    from hermes_cli.models_pricing import get_pricing_for_provider

    try:
        pricing = get_pricing_for_provider(provider)
    except Exception:
        logger.debug("No prices for %s in the model picker", provider, exc_info=True)
        pricing = None
    return prompt_model_selection(
        models, current_model=current, title=title, pricing=pricing or None, confirm_provider=provider)


def terminal_ui() -> "CliUI":
    """The pickers bound to this terminal, for host setup flows that call a plugin."""
    from hermes_sdk.commands import CliUI

    return CliUI(_choose, _checklist, _ask, _confirm, _model, interactive=_interactive(),
                 _read_input=partial(_read_input, threading.Event()), _open_browser=_open_browser)


def _run_interruptible(handler: Callable[..., CliOutcome], values: dict[str, Any],
                       more: Callable[[threading.Event], dict[str, Any]] = lambda _interrupted: {}) -> CliOutcome:
    from agent.memory_provider import spawn_context_thread
    from hermes_cli.plugin_sdk.cli_input import restore_terminal

    interrupted = threading.Event()
    outcome: Future[CliOutcome] = Future()
    terminal = more(interrupted)

    def work() -> None:
        try:
            outcome.set_result(handler(
                values, cli_echo=_echo, cli_wait=interrupted.wait, cli_choose=_choose,
                cli_checklist=_checklist, cli_ask=_ask, cli_confirm=_confirm, cli_model=_model,
                **terminal,
            ))
        except BaseException as exc:  # health: allow BLE001 -- the main thread re-raises it, SystemExit included
            outcome.set_exception(exc)

    try:
        spawn_context_thread(work, name="plugin-cli-action").start()
        return _result(outcome)
    except KeyboardInterrupt:
        try:
            interrupted.set()
            return _result(outcome)
        except KeyboardInterrupt:
            raise SystemExit(INTERRUPTED_STATUS) from None
    finally:  # the handler's daemon thread may still be in a raw read, and dies with this process
        restore_terminal(interrupted)


def _result(outcome: Future[CliOutcome]) -> CliOutcome:
    while not outcome.done():
        wait((outcome,), timeout=_POLL_SECS)
    return outcome.result()
