"""Session commands, local CLI actions and packaged skills."""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .events import CommandContext
from .services import Services

__all__ = ["CliArgument", "CliContext", "CommandContext", "RpcContext"]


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


@dataclass(frozen=True, slots=True)
class CliArgument:
    """One positional name or long option. Flags are false when omitted."""

    name: str
    help: str = ""
    flag: bool = False

    def __post_init__(self) -> None:
        key = self.name.removeprefix("--").replace("-", "_")
        if (
            not key.isidentifier()
            or key.startswith("_")
            or key in {"func", "command", "help"}
        ):
            raise ValueError(f"Invalid CLI argument: {self.name}")
        if self.flag and not self.name.startswith("--"):
            raise ValueError("Boolean flags must start with --")


@dataclass(frozen=True, slots=True)
class CliContext:
    """A CLI invocation has a profile but no active chat."""

    plugin_id: str
    services: Services


SlashHandler = Callable[[CommandContext, str], str | None | Awaitable[str | None]]
CliHandler = Callable[[CliContext, Mapping[str, str | bool | None]], str | None]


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


Extension = SlashCommand | CliCommand | Skill | AuxiliaryTask | Rpc
