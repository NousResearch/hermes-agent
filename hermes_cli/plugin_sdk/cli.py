"""SDK CLI actions: the local argparse tree under ``hermes <name>`` and the interruptible run.

The parser stays in this process; a hosted handler receives only the declared values. The handler runs on a
worker thread in either plugin host, so Ctrl-C reaches it the same way: the first press makes its
``CliContext.wait`` return True, a second ends the command with status 130 while it still runs.
"""

import argparse
import logging
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, wait
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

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


def add_actions(parser: argparse.ArgumentParser, actions: Sequence[Mapping[str, Any]]) -> None:
    """Build every declared ``path`` below ``hermes <name>``; the empty path is the command itself."""
    by_path = {tuple(action["path"]): action for action in actions}
    if len(by_path) != len(actions):
        raise ValueError(f"Duplicate CLI command under {parser.prog}")
    _add_level(parser, by_path, (), ())


def _add_level(parser: argparse.ArgumentParser, by_path: Mapping[tuple[str, ...], Mapping[str, Any]],
               path: tuple[str, ...], inherited: tuple[str, ...]) -> None:
    action = by_path.get(path)
    depth = len(path)
    children = list(dict.fromkeys(p[depth] for p in by_path if len(p) > depth and p[:depth] == path))
    destinations = list(inherited)
    for field in action["fields"] if action is not None else ():
        if children and not field["name"].startswith("-"):
            raise ValueError(f"{parser.prog}: a command with subcommands takes only options")
        dest = _add_field(parser, field)
        if dest in destinations:
            raise ValueError(f"{parser.prog}: {field['name']} repeats an argument of a parent command")
        destinations.append(dest)
    if action is not None:
        parser.set_defaults(_plugin_action=action["handler"], _plugin_arguments=tuple(destinations))
    if not children:
        return
    commands = parser.add_subparsers(required=action is None)
    for word in children:
        child = by_path.get((*path, word))
        description = child["description"] if child is not None else ""
        _add_level(commands.add_parser(word, help=literal_help(description),
                                       description=literal_description(description)),
                   by_path, (*path, word), tuple(destinations))


def _add_field(parser: argparse.ArgumentParser, field: Mapping[str, Any]) -> str:
    options: dict[str, Any] = {"help": literal_help(field["help"])}
    if field["flag"]:
        options["action"] = argparse.BooleanOptionalAction if field["negatable"] else "store_true"
    else:
        options["type"] = _KINDS[field["kind"]]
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
    return parser.add_argument(field["name"], **options).dest


def run_action(namespace: argparse.Namespace) -> int:
    """``func`` of ``hermes <name>``: run the selected handler, print its text, exit with its status."""
    values = {
        key: tuple(value) if isinstance(value, list) else value
        for key in namespace._plugin_arguments
        for value in (vars(namespace)[key],)
    }
    outcome = _run_interruptible(namespace._plugin_action, values)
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


def _echo(text: str) -> None:
    print(text, flush=True)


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

    return CliUI(_choose, _checklist, _ask, _confirm, _model)


def _run_interruptible(handler: Callable[..., CliOutcome], values: dict[str, Any]) -> CliOutcome:
    from agent.memory_provider import spawn_context_thread

    interrupted = threading.Event()
    outcome: Future[CliOutcome] = Future()

    def work() -> None:
        try:
            outcome.set_result(handler(
                values, cli_echo=_echo, cli_wait=interrupted.wait, cli_choose=_choose,
                cli_checklist=_checklist, cli_ask=_ask, cli_confirm=_confirm, cli_model=_model,
            ))
        except BaseException as exc:  # health: allow BLE001 -- the main thread re-raises it, SystemExit included
            outcome.set_exception(exc)

    try:
        spawn_context_thread(work, name="plugin-cli-action").start()
        return _result(outcome)
    except KeyboardInterrupt:
        interrupted.set()
        try:
            return _result(outcome)
        except KeyboardInterrupt:
            raise SystemExit(INTERRUPTED_STATUS) from None


def _result(outcome: Future[CliOutcome]) -> CliOutcome:
    while not outcome.done():
        wait((outcome,), timeout=_POLL_SECS)
    return outcome.result()
