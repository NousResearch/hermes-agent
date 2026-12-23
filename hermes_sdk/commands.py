"""Session commands, local CLI actions and packaged skills."""

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Literal

from .invocation import CommandContext
from .services import Choice, Services

if TYPE_CHECKING:
    from hermes_cli.plugins_idle_tasks import IdleTaskRun

__all__ = [
    "CliArgument",
    "CliContext",
    "CliResult",
    "CliUI",
    "CliValue",
    "CommandContext",
    "RpcContext",
]


@dataclass(frozen=True, slots=True)
class RpcContext:
    """The session selected by the client and the plugin's profile services."""

    session_id: str
    services: Services


RpcHandler = Callable[[RpcContext, Mapping[str, object]], object]


@dataclass(frozen=True, slots=True)
class Rpc:
    name: str
    callback: RpcHandler


@dataclass(frozen=True, slots=True)
class AuxiliaryTask:
    name: str
    display_name: str
    description: str
    defaults: dict[str, object]
    inherit_from: str | None


_SHORT_OPTION = re.compile(r"-[A-Za-z]")
# argparse owns -h; the top-level parser takes -p and joins the words after -c and -r before a subcommand sees them.
_HOST_SHORT_OPTIONS = frozenset({"-h", "-p", "-c", "-r"})

CliScalar = str | int | float | bool
CliValue = CliScalar | tuple[CliScalar, ...] | None
"""A parsed CLI value: a scalar, a tuple for a repeated option, or `None` when omitted."""


@dataclass(frozen=True, slots=True)
class CliArgument:
    """One declared positional, long option or one-letter option.

    `--long-name` and `-y` are options; any other name is a positional. The handler reads the
    value under the name without its dashes. Hermes reads `-h`, `-p`, `-c` and `-r` itself. A flag is `False` unless supplied. A `negatable` flag also accepts
    `--no-<name>` and is `None` unless supplied. `kind` converts each value.
    `choices` and `default` use converted values. `optional` applies only to a
    positional. `repeat` collects every option occurrence into a tuple.
    Omitting a repeated option with no default gives `None`; a tuple default is
    extended by supplied values (`argparse` `append` semantics).
    """

    name: str
    help: str = ""
    flag: bool = False
    kind: type[str] | type[int] | type[float] = str
    choices: tuple[CliScalar, ...] = ()
    default: CliValue = None
    optional: bool = False
    repeat: bool = False
    negatable: bool = False

    def __post_init__(self) -> None:
        key = self.dest
        if (
            not key.isidentifier()
            or key.startswith("_")
            or key in {"func", "command", "help"}
        ):
            raise ValueError(f"Invalid CLI argument: {self.name}")
        if self.name in _HOST_SHORT_OPTIONS:
            raise ValueError(f"Hermes reads {self.name} itself; choose another letter")
        if self.flag and not self.is_option:
            raise ValueError("Boolean flags must start with - or --")
        if self.negatable and not self.flag:
            raise ValueError("Only a flag can be negatable")
        if self.negatable and not self.name.startswith("--"):
            raise ValueError("A negatable flag needs a long name")
        if self.kind not in (str, int, float):
            raise TypeError("CLI kind must be str, int or float")
        if self.flag and (
            self.choices or self.default is not None or self.kind is not str
        ):
            raise ValueError("Flags cannot declare values")
        if self.flag and self.repeat:
            raise ValueError("Flags cannot be repeated")
        if self.optional and self.is_option:
            raise ValueError("Use optional only on a positional")
        if self.repeat and not self.is_option:
            raise ValueError("Repeat an option, not a positional")
        self._validate_values()

    @property
    def is_option(self) -> bool:
        """Whether the name declares an option rather than a positional."""
        return self.name.startswith("--") or _SHORT_OPTION.fullmatch(self.name) is not None

    @property
    def dest(self) -> str:
        """The key the handler reads this value under."""
        name = self.name[1:] if _SHORT_OPTION.fullmatch(self.name) else self.name.removeprefix("--")
        return name.replace("-", "_")

    def _validate_values(self) -> None:
        if isinstance(self.default, tuple) and not self.repeat:
            raise ValueError("Tuple defaults require repeat=True")
        if self.repeat and self.default is not None and not isinstance(self.default, tuple):
            raise ValueError("repeat defaults must be a tuple")
        values = (
            ()
            if self.default is None
            else self.default
            if isinstance(self.default, tuple)
            else (self.default,)
        )
        if any(type(value) is not self.kind for value in values):
            raise TypeError("CLI defaults must match kind")
        if any(type(value) is not self.kind for value in self.choices):
            raise TypeError("CLI choices must match kind")
        if self.choices and self.default is not None:
            if self.repeat and isinstance(self.default, tuple):
                if any(value not in self.choices for value in self.default):
                    raise ValueError("CLI default values must be in choices")
            elif self.default not in self.choices:
                raise ValueError("CLI default must be in choices")


@dataclass(frozen=True, slots=True)
class CliResult:
    """Text to print and the process status for the CLI action."""

    text: str = ""
    status: int = 0

    def __post_init__(self) -> None:
        if type(self.status) is not int or not 0 <= self.status <= 255:
            raise ValueError("CLI status must be between 0 and 255")


def _print_line(text: str) -> None:
    print(text, flush=True)


def _never_interrupted(seconds: float | None) -> bool:
    return Event().wait(seconds)


@dataclass(frozen=True, slots=True)
class CliUI:
    """Terminal pickers bound to the command. A cancelled picker returns None."""

    _choose: Callable[..., int | None]
    _checklist: Callable[[str, list[str], list[int]], Sequence[int] | None]
    _ask: Callable[[str, str, bool], str | None]
    _confirm: Callable[[str, bool], bool]
    _model: Callable[..., str | None]

    @staticmethod
    def _labels(choices: Sequence[Choice]) -> list[str]:
        return [f"{c.label}  {c.description}" if c.description else c.label for c in choices]

    def choose(
        self, title: str, choices: Sequence[Choice], *, selected: str = "", description: str = "",
        searchable: bool = False,
    ) -> str | None:
        """Pick one choice and return its value. `None` when canceled or when there are no choices.

        `description` stays on screen above the list. `searchable` lets `/` filter it.
        """
        if not choices:
            return None
        index = next((i for i, c in enumerate(choices) if c.value == selected), 0)
        extras = (description, searchable) if description or searchable else ()
        answer = self._choose(title, self._labels(choices), index, *extras)
        return None if answer is None else choices[answer].value

    def checklist(self, title: str, choices: Sequence[Choice], *, selected: Sequence[str] = ()) -> tuple[str, ...] | None:
        """Pick any number of choices and return their values. `None` when canceled."""
        if not choices:
            return ()
        indices = [i for i, c in enumerate(choices) if c.value in selected]
        answer = self._checklist(title, self._labels(choices), indices)
        return None if answer is None else tuple(choices[i].value for i in answer)

    def ask(self, prompt: str, *, default: str = "", secret: bool = False) -> str | None:
        """Prompt for text. `secret=True` hides the input."""
        return self._ask(prompt, default, secret)

    def confirm(self, prompt: str, *, default: bool = False) -> bool:
        """Ask a yes or no question."""
        return self._confirm(prompt, default)

    def prompt_model(
        self, models: Sequence[str], *, current: str = "", title: str = "Select model:",
        provider: str | None = None,
    ) -> str | None:
        """Pick one model from the supplied identifiers.

        With `provider`, the provider ID that serves them, the list shows Hermes' prices and an
        expensive choice asks for confirmation.
        """
        extras = (provider,) if provider else ()
        return self._model(list(models), current, title, *extras)


@dataclass(frozen=True, slots=True)
class CliContext:
    """A CLI invocation has a profile but no active chat.

    Call `echo` and `wait` from the handler's own thread. The first Ctrl-C
    makes `wait` return `True`. A second Ctrl-C ends the command with status
    130 while the handler is still running.
    """

    plugin_id: str
    services: Services
    ui: CliUI | None = field(default=None, kw_only=True)
    _echo: Callable[[str], object] = field(default=_print_line, repr=False)
    _wait: Callable[[float | None], object] = field(
        default=_never_interrupted, repr=False
    )

    def echo(self, text: str) -> None:
        """Show one line in the user's terminal now, before the handler returns."""
        if not isinstance(text, str):
            raise TypeError("CLI output must be text")
        self._echo(text)

    def wait(self, seconds: float | None = None) -> bool:
        """Sleep up to `seconds`, or until Ctrl-C with `None`. Returns whether the user interrupted."""
        return self._wait(seconds) is True


SlashHandler = Callable[[CommandContext, str], str | None | Awaitable[str | None]]
CliHandler = Callable[[CliContext, Mapping[str, CliValue]], str | CliResult | None]


@dataclass(frozen=True, slots=True)
class SlashCommand:
    name: str
    callback: SlashHandler
    description: str
    args_hint: str
    argument_mode: Literal["options", "text", "mixed"] | None
    busy_policy: Literal["dispatch"] | None


@dataclass(frozen=True, slots=True)
class CliCommand:
    name: str
    callback: CliHandler
    description: str
    arguments: tuple[CliArgument, ...]


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    path: Path
    description: str

    def resolve(self, root: Path) -> Path:
        path = (root / self.path).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise ValueError(f"Expected a skill file inside the package: {self.path}")
        return path


@dataclass(frozen=True, slots=True)
class LocaleDir:
    name: str
    path: Path

    def resolve(self, root: Path) -> Path:
        path = (root / self.path).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_dir():
            raise ValueError(f"Expected a locale directory inside the package: {self.path}")
        return path


IdleHandler = Callable[[Services, "IdleTaskRun"], str | None]


@dataclass(frozen=True, slots=True)
class IdleTask:
    name: str
    callback: IdleHandler
    interval_hours: float
    min_idle_hours: float
    first_run: Literal["defer", "immediate"]


Extension = SlashCommand | CliCommand | Skill | AuxiliaryTask | Rpc | LocaleDir | IdleTask
