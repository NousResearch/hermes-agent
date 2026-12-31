"""Terminal Environment Provider ABC.

Pluggable-backend interface for terminal execution environments (cloud sandboxes, remote
runners). Providers register via :meth:`PluginContext.register_terminal_environment_provider`;
:func:`terminal_backends.backends._create_environment` consults the registry for any ``TERMINAL_ENV``
/ ``terminal.backend`` value that is not a built-in (built-ins stay in ``terminal_backends/``;
third-party sandbox vendors do NOT have to live in core). :meth:`create_environment` returns
a ``TerminalEnvironment``; the factory stamps
``_hermes_backend_name`` on the result so file-path resolution can identify plugin backends.
"""

import abc
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import IO, Literal, Protocol

from agent.provider_base import ProviderBase
from hermes_sdk.commands import CliUI  # at runtime: the plugin host rebuilds the argument from this annotation


class ProcessHandle(Protocol):
    """A running script with cancellable, streaming output."""

    def poll(self) -> int | None:
        """Return the exit status, or `None` while the script runs."""
        ...

    def kill(self) -> None:
        """Stop the script."""
        ...

    def wait(self, timeout: float | None = None) -> int:
        """Wait for the script to exit and return its status."""
        ...

    @property
    def stdout(self) -> IO[str] | None:
        """The script's output stream, if captured."""
        ...

    @property
    def returncode(self) -> int | None:
        """The exit status, or `None` while the script runs."""
        ...


class TerminalEnvironment(Protocol):
    """One terminal session. Explicit working directories need not change the session cwd."""

    @property
    def cwd(self) -> str:
        """The session's current working directory."""
        ...

    def execute(
        self, command: str, cwd: str = "", *, timeout: int | None = None, stdin_data: str | None = None,
        rewrite_compound_background: bool = True, bounded_capture: bool = False,
        yield_handler: Callable[[ProcessHandle, str, str], dict[str, object]] | None = None,
        allow_cwd_fallback: bool = False,
    ) -> dict[str, object]:
        """Run one command and return its result."""
        ...

    def get_temp_dir(self) -> str:
        """Return a temporary directory inside the environment."""
        ...

    def cleanup(self) -> None:
        """Release the environment's resources."""
        ...


@dataclass(frozen=True, slots=True)
class HostLaunch:
    """Launch metadata only. A prefix must preserve inherited descriptors when handoff is active."""

    cwd: str
    kind: Literal["login", "command", "service"]
    secret_handoff: bool


class ShellPolicy:
    """Sandbox rules applied inside one environment, including the initial shell."""

    def prepare(self, command: str, cwd: str) -> str:
        """Transform the command body, which runs after restoring shell state."""
        return command

    def accept_cwd(self, cwd: str) -> bool:
        """Whether an observed directory may become the next command's default."""
        return True

    def close(self) -> None:
        """Release backend resources. Safe to repeat on finalization."""


class HostSandbox(ShellPolicy, abc.ABC):
    """Wrap host processes without taking ownership of the shell or its secret channel.

    When a vanished working directory leaves only one :meth:`accept_cwd` refuses, Hermes starts the shell in
    the initial directory instead, or in ``scratch`` when that is gone too.
    """

    supports_background: bool = True
    """`False` when a process cannot outlive the command that started it. Background launches are then refused."""

    background_refusal: str = "This sandbox ends with each command, so it cannot run background processes."
    """What the agent reads when `supports_background` is `False`."""

    @abc.abstractmethod
    def prefix(self, launch: HostLaunch) -> tuple[str, ...]:
        """Nonempty argv prefix. Raise if the sandbox cannot run this launch."""
        ...

    def open(self, *, cwd: str, timeout: int, scratch: str, persistent: bool = True) -> TerminalEnvironment:
        """Use an existing scratch directory visible at the same path inside and outside the sandbox.
        Under ``plugins.isolation: host`` Hermes runs the shell and calls this sandbox in the plugin host."""
        from terminal_backends.plugin import open_sandbox

        return open_sandbox(self, cwd, timeout, scratch, persistent)


@dataclass(frozen=True, slots=True)
class ShellScript:
    """A complete Bash script with its working directory and shell state already encoded."""

    script: str = field(repr=False)
    login: bool
    timeout: int
    stdin: str | None = field(repr=False)


class ScriptBackend(ShellPolicy, abc.ABC):
    """Run Bash in a separate filesystem. No host files or descriptors cross this boundary."""

    @abc.abstractmethod
    def start(self, request: ShellScript) -> ProcessHandle:
        """Start the script with stderr merged into text stdout."""
        ...

    def open(self, *, cwd: str, timeout: int, scratch: str, persistent: bool = True) -> TerminalEnvironment:
        """The backend owns its target-side scratch directory and its cleanup. In-process only: its process
        handles cannot cross the plugin host, so ``plugins.isolation: host`` refuses it before any script starts."""
        from terminal_backends.plugin import open_transport

        return open_transport(self, cwd, timeout, scratch, persistent)


class ShellBackend(ShellPolicy, abc.ABC):
    """Run Bash in a sandbox reached through a local command, such as a container's ``exec``.

    Hermes starts ``[*exec_prefix(), "bash", "-c", script]`` itself, with its terminal environment (credentials
    removed). The client must pass those words through unchanged and the sandbox needs ``bash``.
    """

    passwordless_sudo_probe: bool = False
    """Whether Hermes may run ``sudo -n true`` in the sandbox to learn if sudo needs a password."""

    @abc.abstractmethod
    def exec_prefix(self, *, user: str | None = None, interactive: bool = True) -> tuple[str, ...] | None:
        """Local argv that runs its remainder in the sandbox, or `None` while the sandbox is not running.
        `interactive` keeps stdin open. Ignore `user` if the backend cannot switch accounts."""
        ...

    def open(self, *, cwd: str, timeout: int, scratch: str, persistent: bool = True) -> TerminalEnvironment:
        """`scratch` is a writable directory inside the sandbox. Works in both plugin isolation modes: Hermes
        runs the shell and asks this backend for the argv."""
        from terminal_backends.plugin import open_shell

        return open_shell(self, cwd, timeout, scratch, persistent)


@dataclass(frozen=True, slots=True)
class SandboxMount:
    """A host file or folder to bind read-only into a sandbox."""

    kind: Literal["skills", "credential"]
    """`skills` is a folder of skills. `credential` is one file a skill or `terminal.credential_files` names."""

    host_path: str
    """The source on this host. It stays valid until the environment is cleaned up."""

    container_path: str
    """The absolute target under `/root/.hermes`."""


class TerminalEnvironmentProvider(ProviderBase):
    """Abstract base class for a pluggable terminal execution backend.

    :attr:`name` is the ``terminal.backend`` / ``TERMINAL_ENV`` value (``[a-z0-9_]``); the
    registry rejects built-in backend names.

    Classification contract — each core policy decision that was historically a frozenset of
    built-in names is a declarative attribute so a new backend cannot silently miss one:

    * ``is_remote`` — commands run off-host: suppresses host OS/home/cwd hints in the system
      prompt, the host Python probe, and remote-aware skill env handling.
    * ``is_container`` — own filesystem rooted away from the host: container resource config
      passed through, host-looking cwds sanitized, file tools use container path resolution.
    * ``skip_container_guards`` — sandbox disposable enough to skip dangerous-command approval
      prompts. Defaults to ``is_container``; backends that can mount host paths override to False.
    * ``cache_path_base`` — where auto-synced ``~/.hermes/cache`` files land inside the backend
      (``"~/.hermes"``, ``"/root/.hermes"``), or ``None`` when host paths remain correct.
    * ``strip_env_keys`` — vendor credential env vars, stripped from every subprocess the agent
      spawns so a model-authored command can never read them.
    * ``session_isolated_when_nonpersistent`` — non-persistent mode gives each session its own
      sandbox identity; opt in when a shared name would let two ephemeral runs destroy each other.
    * ``default_cwd`` — where commands start when ``terminal.cwd`` is unset or unusable there: an
      absolute in-sandbox path, or ``"~"`` for each sandbox's own home. With ``"~"``,
      ``create_environment`` receives ``cwd="~"`` (never expanded on the host) and the environment sets
      ``self.cwd`` to the absolute home it resolved; commands may also arrive with ``cwd="~"``.
      ``None`` keeps the generic ``/root``.
    * ``supports_streams`` — environments implement ``exec_prefix(*, user=None, interactive=True)``:
      a local argv that runs its remainder (``bash -c <script>``, passed through as separate words)
      inside the sandbox with stdin/stdout open, or ``None`` when it cannot right now. Bot Desktop,
      ``computer_use`` and the browser then follow the terminal into this backend, as they do for
      docker/ssh, instead of refusing.

    * ``wants_mounts`` — :meth:`create_environment` also receives ``mounts``, the read-only skill folders
      and credential files to bind into the sandbox. A backend that leaves it off is never passed the argument.

    * ``serves_hosted_scopes`` — the backend runs a hosted tenant's agent: every tool of a hosted scope
      (terminal, code execution, background processes, file tools) runs in its environment, and a
      hosted scope refuses any backend without it (built-ins included). See below.

    Under ``plugins.isolation: host`` only an environment from :meth:`HostSandbox.open` or
    :meth:`ShellBackend.open` reaches Hermes, which runs its shell here; any other is cleaned up in the
    host and refused. Bot Desktop placement still refuses a ``supports_streams`` backend there.

    **Hosted scopes** (``terminal_backends/hosted_scope.py``). With a hosted
    :class:`hermes_scope.Scope` bound, the sandbox is the agent's: its identity is
    ``SandboxIdentity(scope.tenant, scope.agent)`` and nothing else, so one agent has one sandbox
    whatever task or session a tool call carries. :meth:`create_environment` then also receives
    ``scope=`` (the bound scope) and ``sandbox=`` (the identity), and ``task_id`` is the identity's
    key. The environment it returns is wrapped by core in ``ScopedEnvironment``, which refuses any call
    made under another agent's scope (or under none) before it reaches the backend, and passes the
    bound scope as ``scope=`` to every operation. The environment must implement the hosted operation
    interface (``sandbox_scope.require_hosted_interface``: ``execute``, ``cleanup``, ``stop_idle`` (suspend:
    the workspace is kept and resumes on the next call; an idle hosted sandbox is never destroyed instead)
    and the long-lived process methods, plus ``fetch_file``/``fetch_realpath``/``get_temp_dir`` when
    present, each accepting ``scope=``) or it is refused at creation. The streams core hands back are proxies
    that refuse every pipe and ``poll`` operation under another agent's scope. The long-lived process
    methods are:

    * ``start_process(name, argv, *, child_env=None, scope)`` → ``ProcessStream`` with stdin and stdout
      open as byte pipes; ``attach_process(name, *, scope)`` → the running process's stream, or
      ``None``; ``stop_process(name, *, scope)`` → whether one was stopped. ``name`` is unique per
      sandbox. Suspending the sandbox once such a process is idle-stopped, and network isolation
      between sandboxes, are the backend's.

    Credentials never reach a hosted sandbox as values from the secret store; no credential broker
    exists yet, so core passes none.
    """

    is_remote: bool = True
    is_container: bool = True
    session_isolated_when_nonpersistent: bool = False
    supports_streams: bool = False
    wants_mounts: bool = False
    serves_hosted_scopes: bool = False

    @property
    def description(self) -> str:
        """One-line description shown in backend pickers."""
        return f"Run commands in a {self.display_name} environment."

    @property
    def skip_container_guards(self) -> bool:
        """Whether the sandbox is disposable enough to skip dangerous-command approval."""
        return self.is_container

    @property
    def cache_path_base(self) -> str | None:
        """Where synced cache files land in the backend, or `None` when host paths apply."""
        return None

    @property
    def default_cwd(self) -> str | None:
        """Where commands start when `terminal.cwd` is unset. `None` means `/root`."""
        return None

    @property
    def strip_env_keys(self) -> frozenset[str]:
        """Vendor credential variables removed from every subprocess the agent starts."""
        return frozenset()

    @property
    def env_description(self) -> str:
        """Prompt-builder fallback for where commands run when the live probe fails (e.g. ``"a Daytona workspace (Linux)"``)."""
        return f"a {self.display_name} environment (likely Linux)"

    @abc.abstractmethod
    def is_available(self) -> bool:
        """True when this backend can service commands. Cheap, NO network calls: runs during UI paints."""

    def check_requirements(self, config: dict[str, object]) -> bool:
        """Full requirements check with the merged terminal env config; log actionable errors before returning False."""
        return self.is_available()

    def probe(self) -> tuple[str, str]:
        """Dashboard picker health ``(status, detail)``; status ``ready``/``needs_setup``/``unavailable``. Never raise; <~2s."""
        return ("ready", "") if self.is_available() else ("needs_setup", f"{self.display_name} is not configured.")

    def setup_instructions(self) -> list[str]:
        """Lines printed by ``hermes setup`` after selection (the wizard persists ``terminal.backend`` itself)."""
        return []

    def post_setup(self) -> None:
        """Optional interactive hook run by ``hermes setup`` after selection (prompt for tokens, install SDKs).

        An override that declares a ``ui`` parameter receives this terminal's pickers, a ``hermes_sdk.CliUI``."""

    def post_setup_with_ui(self, ui: CliUI) -> None:
        """What ``hermes setup`` calls. Runs :meth:`post_setup`, with *ui* when the override declares it."""
        from hermes_sdk.tools import declaration

        hook: Callable[..., None] = self.post_setup
        if "ui" in declaration(hook).parameters:
            hook(ui=ui)
        else:
            hook()

    def doctor_checks(self) -> list[tuple[bool, str, str]]:
        """``hermes doctor`` rows ``(ok, label, detail)``; default reflects :meth:`is_available`."""
        try:
            ok = bool(self.is_available())
        except Exception:
            ok = False
        return [(ok, f"{self.display_name} backend", "(configured)" if ok else "(not configured — see setup instructions)")]

    @abc.abstractmethod
    def create_environment(
        self, *, cwd: str, timeout: int, task_id: str = "default", image: str | None = None,
        container_config: dict[str, object] | None = None, mounts: tuple[SandboxMount, ...] = (),
        **kwargs: object,
    ) -> TerminalEnvironment:
        """Create a terminal session. MUST accept ``**kwargs`` and ignore
        unknown keys so the factory can evolve without breaking older plugins. ``task_id`` keys reuse/persistence;
        ``container_config`` carries ``container_cpu/memory/disk/persistent`` when :attr:`is_container`.
        ``mounts`` is passed only when :attr:`wants_mounts` is set: bind each one read-only, in order. Credential
        files are included only for a bundled plugin or a catalog install at tier verified or official.
        Inside a hosted scope (only for :attr:`serves_hosted_scopes`) it also receives ``scope`` and
        ``sandbox``; the sandbox to create or resume is ``sandbox`` alone, and no ``mounts`` are passed."""
