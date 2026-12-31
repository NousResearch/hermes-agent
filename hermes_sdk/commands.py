"""Session commands, local CLI actions and packaged skills."""

import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from typing import TYPE_CHECKING, Any, Literal, TypeVar, get_args

from .invocation import CommandContext
from .services import Choice, Services

if TYPE_CHECKING:
    from hermes_cli.plugins_idle_tasks import IdleTaskRun

__all__ = [
    "Channel",
    "CliArgument",
    "CliContext",
    "CliOutbound",
    "CliResult",
    "CliStyle",
    "CliUI",
    "CliValue",
    "CommandContext",
    "RpcContext",
    "SendOutcome",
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
_HOST_OPTIONS = _HOST_SHORT_OPTIONS | {"--help", "--profile", "--continue", "--resume"}

CliScalar = str | int | float | bool
CliValue = CliScalar | tuple[CliScalar, ...] | None
"""A parsed CLI value: a scalar, a tuple for a repeated option, or `None` when omitted."""

_Answer = TypeVar("_Answer")

CliStyle = Literal["info", "success", "warning", "error", "header"]
"""How `CliContext.echo` shows a line: Hermes' own indent or symbol, and its color where the terminal has one."""


@dataclass(frozen=True, slots=True)
class CliArgument:
    """One declared positional, long option or one-letter option.

    `--long-name` and `-y` are options; any other name is a positional. The handler reads the
    value under the name without its dashes. Hermes reads `-h`, `-p`, `-c` and `-r` itself. A flag is `False` unless supplied. A `negatable` flag also accepts
    `--no-<name>` and is `None` unless supplied. `kind` converts each value.
    `choices` and `default` use converted values. `optional` applies only to a
    positional. `repeat` collects every option occurrence into a tuple.
    Omitting a repeated option with no default gives `None`; a tuple default is
    extended by supplied values (`argparse` `append` semantics). `aliases` are other
    spellings of an option, such as `("-y",)` for `--yes`; the handler still reads the
    value under `name`. An alias cannot be one of the four letters above, `--help`,
    `--profile`, `--continue` or `--resume`. `hidden` leaves an option out of `--help`.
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
    aliases: tuple[str, ...] = ()
    hidden: bool = False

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
        if self.hidden and not self.is_option:
            raise ValueError("Hide an option, not a positional")
        self._validate_aliases()
        self._validate_values()

    @property
    def is_option(self) -> bool:
        """Whether the name declares an option rather than a positional."""
        return self.name.startswith("--") or _SHORT_OPTION.fullmatch(self.name) is not None

    def _validate_aliases(self) -> None:
        if not isinstance(self.aliases, tuple):
            raise TypeError("CLI aliases must be a tuple of option names")
        if self.aliases and not self.is_option:
            raise ValueError("Only an option can have aliases")
        if len({self.name, *self.aliases}) != len(self.aliases) + 1:
            raise ValueError(f"{self.name} repeats an alias")
        for alias in self.aliases:
            long_name = alias.startswith("--") and alias[2:].replace("-", "_").isidentifier()
            if not long_name and not _SHORT_OPTION.fullmatch(alias):
                raise ValueError(f"Invalid CLI alias: {alias}")
            if alias in _HOST_OPTIONS:
                raise ValueError(f"Hermes reads {alias} itself; choose another alias")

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
    """The user's terminal while the command runs. A cancelled picker returns None.

    `interactive` is `True` when a person can answer: Hermes' own standard input and output are both a
    terminal. Read it instead of `sys.stdin.isatty()`, which is always `False` in the plugin host. The
    `setup` of a `Platform` does not get this fact yet and reads `False`.
    """

    _choose: Callable[..., int | None]
    _checklist: Callable[[str, list[str], list[int]], Sequence[int] | None]
    _ask: Callable[[str, str, bool], str | None]
    _confirm: Callable[[str, bool], bool]
    _model: Callable[..., str | None]
    interactive: bool = field(default=False, kw_only=True)
    _read_input: Callable[[bool, int], str] | None = field(default=None, kw_only=True, repr=False)
    _open_browser: Callable[[str], bool] | None = field(default=None, kw_only=True, repr=False)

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

    def read_input(self, *, raw: bool = False, max_bytes: int = 1_048_576) -> str:
        """Read piped or typed input to its end: end of file, or Ctrl-D at a terminal.

        `raw=True` accepts a long paste at a POSIX terminal, which otherwise cuts each line at about
        4 KB (1 KB on macOS). The paste is not shown. It changes nothing for piped input or on Windows,
        where Ctrl-Z then Enter ends the input. Input over `max_bytes` of UTF-8 raises `ValueError`
        and is never returned in part. The largest `max_bytes` is the default, 1 MiB. Ctrl-C gives an
        empty string; on Windows, piped input must end first.
        """
        if type(max_bytes) is not int or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer")
        if self._read_input is None:
            raise RuntimeError("This command has no terminal input to read")
        return self._read_input(raw, max_bytes)

    def open_browser(self, url: str) -> bool:
        """Open an `http` or `https` page in the user's graphical browser. Returns whether it opened.

        `False`, never an error, for any other address and where no local browser can open: a script,
        an SSH or cloud IDE session, or a machine without a display. Print the address as well.
        """
        return self._open_browser is not None and self._open_browser(url) is True


@dataclass(frozen=True, slots=True)
class Channel:
    """A chat Hermes can send to. Pass `target` to `CliOutbound.send`."""

    target: str
    platform: str
    name: str
    chat_type: str


@dataclass(frozen=True, slots=True)
class SendOutcome:
    """What happened to one message. `warnings` name parts Hermes left out, such as a file the platform cannot take.

    `mirrored` is `True` when the gateway confirmed a copy in the target chat's history, so its agent knows
    what was sent. It is `False` without a running gateway, without a session for that chat, or for text over 40 KiB.
    """

    ok: bool
    message_id: str | None = None
    error: str | None = None
    warnings: tuple[str, ...] = ()
    mirrored: bool = False


@dataclass(frozen=True, slots=True)
class CliOutbound:
    """Sends messages to chats of this profile while the command runs, from any of its threads.

    Only plugins bundled with Hermes or installed from the plugin catalog at tier verified or official may
    use it; both methods raise `PermissionError` for any other plugin.
    """

    _channels: Callable[[str | None], Sequence[Mapping[str, str]] | None] = field(repr=False)
    _send: Callable[[str, str, list[tuple[str, bytes]]], Mapping[str, Any] | None] = field(repr=False)

    def channels(self, *, platform: str | None = None) -> tuple[Channel, ...]:
        """List the chats Hermes knows, on every platform or one."""
        return tuple(Channel(**row) for row in self._open(self._channels(platform)))

    def send(self, target: str, text: str, *, attachments: Sequence[tuple[str, bytes]] = ()) -> SendOutcome:
        """Send as `hermes send` does. `target` is `platform`, `platform:chat` or `platform:chat:thread`.

        A bare platform is its home chat. `attachments` are `(file name, content)` pairs. A
        `MEDIA:<path>` tag in `text` also attaches that file when Hermes' media rules allow it, so do not pass
        on text you do not trust without removing such tags. A running gateway copies the message into the
        target chat's history; `mirrored` says whether it did. After a timeout the message may still arrive.
        """
        if not isinstance(target, str) or not isinstance(text, str):
            raise TypeError("target and text must be text")
        files = [(str(name), bytes(data)) for name, data in attachments]
        if not target.strip() or not (text.strip() or files):
            raise ValueError("send needs a target and a message or a file")
        answer = self._open(self._send(target, text, files))
        return SendOutcome(answer["ok"], answer.get("message_id"), answer.get("error"),
                           tuple(answer.get("warnings") or ()), answer.get("mirrored") is True)

    @staticmethod
    def _open(answer: _Answer | None) -> _Answer:
        if answer is None:  # a call that came after the command, from the plugin host
            raise RuntimeError("The command has finished")
        return answer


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
    _styled: Callable[[str, CliStyle], object] | None = field(default=None, kw_only=True, repr=False)
    _outbound: CliOutbound | None = field(default=None, kw_only=True, repr=False)

    @property
    def outbound(self) -> CliOutbound:
        """Sending to other chats. Only a command the user runs has it; a `Platform`'s `setup` does not."""
        if self._outbound is None:
            raise RuntimeError("Only a command the user runs can send to other chats")
        return self._outbound

    @property
    def interactive(self) -> bool:
        """Whether a person can answer at this terminal; the same fact as `ui.interactive`."""
        return self.ui is not None and self.ui.interactive

    def echo(self, text: str, *, style: CliStyle | None = None) -> None:
        """Show one line in the user's terminal now, before the handler returns.

        `style` shows it as Hermes' own `info`, `success`, `warning`, `error` or `header` line.
        `TestHost` and a `Platform`'s `setup` show a styled line as plain text.
        """
        if not isinstance(text, str):
            raise TypeError("CLI output must be text")
        if style is not None and style not in get_args(CliStyle):
            raise ValueError(f"Unknown CLI style: {style}")
        if style is None or self._styled is None:
            self._echo(text)
        else:
            self._styled(text, style)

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
    aliases: tuple[str, ...] = ()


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
