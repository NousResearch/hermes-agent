"""Backend selection and a plugin's own backend settings: the host facade and its SDK binding.

`HostBackends` runs in the Hermes process that owns the plugin's profile and answers plain data, so
the plugin host reaches it as `ctx.backends`. `PluginBackends` is `Services.backends` in either
process: the settings edit runs in the plugin's process and is saved only when the block it read is
still what config.yaml holds.
"""

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args
import json

from .adapters import _public_url

if TYPE_CHECKING:
    from hermes_sdk import CommandContext
    from hermes_sdk.projection import Json
    from hermes_sdk.services import BackendInfo, TaskChoice, WebCapability
    from .activation import Registrar

_EDIT_ATTEMPTS = 5

# True where the plugin host serves a request that belongs to no call in flight: a plugin's own thread or task,
# or a callback after the call that started it returned.
no_caller: ContextVar[bool] = ContextVar("plugin_host_no_caller", default=False)

# The secrets a plugin host bound when it started, in the context of a request that brought no turn of its own.
# They miss every later change, so `owner_profile_scope` never answers from them.
host_start_secrets: ContextVar[Mapping[str, str] | None] = ContextVar("plugin_host_start_secrets", default=None)


@dataclass(frozen=True, slots=True)
class _Family:
    """Where a family lives: the registration kind that proves ownership, and its config.yaml keys."""

    kind: str
    section: str
    selection: str
    lowercase: bool = True  # how the family's registry keys provider names

    def path(self, name: str) -> tuple[str, ...]:
        """Where backend *name* keeps its settings."""
        return (self.section, "backends", name) if self.section == "delegation" else (self.section, name)


_FAMILIES = {
    "delegation": _Family("delegation_provider", "delegation", "backend"),
    "tts": _Family("tts_provider", "tts", "provider"),
    "transcription": _Family("transcription_provider", "stt", "provider"),
    "web": _Family("web_search_provider", "web", "backend", lowercase=False),
    "browser": _Family("browser_provider", "browser", "cloud_provider", lowercase=False),
}


def _family(family: str) -> _Family:
    if family not in _FAMILIES:
        raise ValueError(f"{family!r} is not a backend family plugins select here ({', '.join(_FAMILIES)})")
    return _FAMILIES[family]


def _delegation_only(family: str) -> None:
    if family != "delegation":
        raise ValueError(f"Only the delegation family is listed here, not {family!r}")


def reserved_names(section: str) -> frozenset[str]:
    """Keys of a config section Hermes reads itself, which a plugin of the same name must not claim."""
    from hermes_cli.config_defaults import DEFAULT_CONFIG
    from hermes_cli.terminal_env import TERMINAL_CONFIG_ENV_MAP
    from tools.tool_backend_helpers import selection_config_keys

    if section == "terminal":
        return frozenset({*DEFAULT_CONFIG[section], *TERMINAL_CONFIG_ENV_MAP})
    selection = {key.partition(".")[2] for key in selection_config_keys() if key.startswith(section + ".")}
    # `browser.camofox` is seeded for the plugin of that name.
    return frozenset({*DEFAULT_CONFIG[section], *selection, "providers"} - {"camofox"})


def _refuse_model_turn(family: str) -> None:
    """Only the user's own command, CLI, dashboard or setup action may switch these providers."""
    from agent.subagent_lifecycle import get_active_subagent_parent
    from tools.calls import in_tool_call

    if in_tool_call() or get_active_subagent_parent() is not None:
        raise PermissionError(f"The {family} provider cannot be selected from a model's turn or tool call")
    if no_caller.get():
        raise PermissionError(f"The {family} provider can be selected only while the user's action is running, "
                              "not from a background thread or task")


def _ready(family: str, key: str) -> bool:
    """Whether the registered provider can run in the bound profile; one that raises cannot."""
    from agent import browser_registry, transcription_registry, tts_registry, web_search_registry
    from agent.provider_registry import is_available_safe
    from tools.web_tools import _provider_is_ready

    if family == "web":  # a keyless free tier counts too
        return _provider_is_ready(web_search_registry._registry.get_provider(key))
    module = {"tts": tts_registry, "transcription": transcription_registry, "browser": browser_registry}[family]
    provider = module._registry.get_provider(key)
    return provider is not None and is_available_safe(
        provider, module.logger, f"{family} provider %s.is_available() raised %s")


def _web_capabilities(key: str) -> tuple[str, ...]:
    from agent import web_search_registry

    provider = web_search_registry._registry.get_provider(key)
    return tuple(name for name in ("search", "extract") if getattr(provider, f"supports_{name}")())


def _name_taken_by(family: str, key: str, section: dict[str, Any]) -> str:
    """What Hermes takes the name *key* for instead of the registered provider, with *section* in effect; empty
    when the name is the provider's. Whether it can run, or another setting outranks it, does not matter here."""
    from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER, normalize_browser_cloud_provider

    if key.lower() == NOUS_MANAGED_PROVIDER:
        return "the Nous subscription"
    if family == "tts":
        from speech.synthesis.plugins import _plugin_route_key

        return "" if _plugin_route_key(key, section) else "a built-in or command provider of that name"
    if family == "transcription":
        from speech.transcription.command import _NON_COMMAND_STT_NAMES, _resolve_command_stt_provider_config

        taken = key in _NON_COMMAND_STT_NAMES or _resolve_command_stt_provider_config(key, section) is not None
        return "a built-in or command provider of that name" if taken else ""
    if key != key.lower():
        return "nothing, because it looks names up in lower case"
    if family == "browser":
        from browser.session_cloud import UNREGISTERED_CHOICES

        if normalize_browser_cloud_provider(key) in UNREGISTERED_CHOICES:
            return "its own browser of that name"
    return ""


def _shadowed_by(family: str, key: str, section: dict[str, Any], capabilities: tuple[str, ...]) -> str:
    """What Hermes would run instead of the registered provider *key* with *section* in effect, by the family's
    own dispatch rules; empty when it runs the provider."""
    other = _name_taken_by(family, key, section)
    if other or family not in ("browser", "web"):
        return other
    if family == "browser":
        from browser.session_cdp import get_cdp_override_raw

        return "the configured CDP endpoint" if get_cdp_override_raw() else ""
    pins = [str(section.get(f"{name}_backend") or "").strip().lower() for name in capabilities]
    return "" if any(pin in ("", key) for pin in pins) else "the providers web.search_backend and web.extract_backend name"


def _refuse_pinned(before: Mapping[str, Any], after: Mapping[str, Any], prefix: str) -> None:
    """Refuse a change to a value the administrator pins: Hermes would keep using the pinned one."""
    from hermes_cli.managed_scope import managed_config_keys
    from hermes_cli.tools_config_providers import config_changes

    pins = managed_config_keys()
    for key in config_changes(dict(before), dict(after), prefix + "."):
        if any(key == pin or key.startswith(pin + ".") or pin.startswith(key + ".") for pin in pins):
            raise PermissionError(f"{key} is administrator-managed")


def _at(tree: object, path: tuple[str, ...]) -> object:
    for part in path:
        tree = tree.get(part) if isinstance(tree, dict) else None
    return tree


def _put(tree: dict[str, Any], path: tuple[str, ...], value: object) -> None:
    for part in path[:-1]:
        child = tree.get(part)
        if not isinstance(child, dict):
            child = tree[part] = {}
        tree = child
    tree[path[-1]] = value


def _choose(user_config: dict[str, Any], family: str, key: str, capabilities: tuple[str, ...]) -> None:
    """Write the selection as `hermes tools` does, dropping the old flag that would outrank it. Refused when
    Hermes would still run something else."""
    from hermes_cli.config_effective import _effective
    from utils import is_truthy_value

    spec = _FAMILIES[family]
    section = user_config.get(spec.section)
    before = section if isinstance(section, dict) else {}
    after = {**before, spec.selection: key}
    if family != "delegation":
        after.pop("use_gateway", None)
        _refuse_pinned(before, after, spec.section)
        # Judged as Hermes will read it, `${VAR}`s expanded and pins applied; the file keeps what the user wrote.
        effective = _effective({spec.section: after}).get(spec.section)
        if not isinstance(effective, dict) or effective.get(spec.selection) != key:
            raise PermissionError(f"{spec.section}.{spec.selection} is administrator-managed")
        if is_truthy_value(effective.get("use_gateway")):
            raise PermissionError(f"{spec.section}.use_gateway is administrator-managed")
        if other := _shadowed_by(family, key, effective, capabilities):
            raise ValueError(f"Selecting the {family} backend {key!r} would not run it: Hermes would use {other}")
    user_config[spec.section] = after


def _requested_capabilities(family: str, capabilities: Sequence[str]) -> tuple[str, ...]:
    from hermes_sdk.services import WebCapability

    if family != "web":
        raise ValueError(f"`capabilities` applies only to the web family, not {family!r}")
    known = get_args(WebCapability)
    if not capabilities or any(name not in known for name in capabilities):
        raise ValueError(f"`capabilities` takes one or more of {', '.join(known)}")
    return tuple(name for name in known if name in capabilities)


def _names(value: object, key: str) -> bool:
    """Whether a stored choice resolves to the backend registered as *key*; Hermes reads choices in lower case."""
    text = value.strip() if isinstance(value, str) else ""
    return key in (text, text.lower())


def _effective_section(section: str, value: Mapping[str, Any]) -> Mapping[str, Any]:
    """*value* as Hermes will read it: `${VAR}`s expanded and the administrator's pins applied."""
    from hermes_cli.config_effective import _effective

    effective = _effective({section: dict(value)}).get(section)
    return effective if isinstance(effective, dict) else {}


def _choose_capabilities(user_config: dict[str, Any], key: str, capabilities: tuple[str, ...]) -> None:
    """Write `web.<capability>_backend` as the per-capability picker does. Those keys outrank `web.backend` and
    `web.use_gateway`, which stay as they are for the other capability."""
    section = user_config.get("web")
    before = section if isinstance(section, dict) else {}
    pins = [f"{name}_backend" for name in capabilities]
    after = {**before, **dict.fromkeys(pins, key)}
    _refuse_pinned(before, after, "web")
    effective = _effective_section("web", after)
    for pin in pins:
        if not _names(effective.get(pin), key):
            raise PermissionError(f"web.{pin} is administrator-managed")
    if other := _shadowed_by("web", key, dict(effective), capabilities):
        raise ValueError(f"Selecting the web backend {key!r} would not run it: Hermes would use {other}")
    user_config["web"] = after


def _release(user_config: dict[str, Any], family: str, key: str, *, mask: bool = False) -> bool:
    """Drop every selection key that names *key*, or none: False when no key does. *mask* stores null instead."""
    spec = _FAMILIES[family]
    section = user_config.get(spec.section)
    before = section if isinstance(section, dict) else {}
    choices = (spec.selection, *(("search_backend", "extract_backend") if family == "web" else ()))
    effective = _effective_section(spec.section, before)
    named = [choice for choice in choices if _names(effective.get(choice), key)]
    if not named or (family != "delegation" and _name_taken_by(family, key, dict(effective))):
        return False
    after = {name: value for name, value in before.items() if name not in named}
    if mask:
        after.update(dict.fromkeys(named))
    _refuse_pinned(before, after, spec.section)
    left = _effective_section(spec.section, after)
    for choice in named:  # a pin the user's file does not repeat
        if _names(left.get(choice), key):
            raise PermissionError(f"{spec.section}.{choice} is administrator-managed")
    user_config[spec.section] = after
    return True


def _user_config_to_run_with() -> dict[str, Any]:
    """The bound profile's own settings as its file has them now, `${VAR}`s as written. A run that ignores the
    user's config gets none, or in a managed worker the settings that worker was started with."""
    from agent.safe_worker_policy import _current_policy
    from hermes_cli.config import get_config_path
    from hermes_cli.config_backend import user_config_ignored
    from hermes_cli.config_effective import load_user_config_raw_last_good

    worker = _current_policy()
    if worker is not None and worker.ignore_user_config:
        return load_user_config_raw_last_good()
    if worker is None and user_config_ignored():
        return {}
    # The explicit path skips a worker's frozen copy, which misses what the plugin itself just saved.
    return load_user_config_raw_last_good(get_config_path())


class HostBackends:
    """`ctx.backends` for one plugin, bound to its profile. Settings edits are limited to the
    backends this plugin registered."""

    def __init__(self, home: Callable[[], Path], owns: Callable[[str, str], bool]) -> None:
        self._home, self._owns = home, owns

    @contextmanager
    def _scope(self) -> Generator[None, None, None]:
        from hermes_cli.plugins_loader import _plugin_home_scope

        with _plugin_home_scope(self._home()):
            yield

    def _own(self, name: str, family: str) -> tuple[_Family, str]:
        spec = _family(family)
        key = name.strip().lower() if spec.lowercase else name.strip()
        if not key or not self._owns(spec.kind, key):
            raise ValueError(f"This plugin registered no {family} backend {name!r}")
        if family != "delegation" and key in reserved_names(spec.section):
            raise ValueError(f"{spec.section}.{key} is a Hermes setting, not a backend's own block")
        return spec, key

    def _edit(self, dotted: str, change: Callable[[dict[str, Any]], bool | None]) -> bool:
        """Run *change* on the user's config.yaml in one locked transaction; it returns False to save nothing.
        A key Remote Config locks refuses the whole edit: a plain save would drop that key and keep the rest."""
        from hermes_cli import config
        from hermes_cli.config_backend import ConfigLockedError, refusing_locked_omissions

        with self._scope():
            if config.is_managed():
                raise PermissionError(config.format_managed_message(f"change {dotted}"))
            config_path = config.get_config_path()
            with config.user_config_edit(config_path) as user_config:
                if change(user_config) is False:
                    return False
                try:
                    with refusing_locked_omissions(dotted.partition(".")[0]):
                        config.atomic_config_replace(config_path, user_config)
                except ConfigLockedError as exc:
                    raise PermissionError(str(exc)) from exc
            if dotted.startswith("browser."):
                from browser.session_cloud import reset_caches
                from hermes_constants import hermes_home_key

                reset_caches(hermes_home_key())
        return True

    def list(self, family: str) -> list["BackendInfo"]:
        from agent.delegation_backends import list_backends
        from hermes_sdk.services import BackendInfo

        _delegation_only(family)
        with self._scope():
            rows = list_backends()
        return [BackendInfo(r.name, r.label, r.description, r.available, r.reason, r.route_keys) for r in rows]

    def selected(self, family: str) -> str:
        from agent.delegation_backends import saved_backend
        from tools.tool_backend_helpers import read_selection

        spec = _family(family)
        with self._scope():
            return saved_backend() if family == "delegation" else read_selection(spec.section) or ""

    def select(self, family: str, name: str, *, session_key: str = "", apply_now: bool = False,
               capabilities: Sequence[str] | None = None) -> None:
        from agent.delegation_backends import set_global_backend

        requested = None if capabilities is None else _requested_capabilities(family, capabilities)
        if family == "delegation":
            with self._scope():
                set_global_backend(name, session_key=session_key, apply_now=apply_now)
            return
        spec, key = self._own(name, family)
        if apply_now:
            raise ValueError("`now` applies only to the delegation family")
        supported = self._require_selectable(family, key)
        if requested is not None:
            chosen = tuple(name for name in requested if name in supported)
            if not chosen:
                raise ValueError(f"The web backend {key!r} does not support {' or '.join(requested)}")
            self._edit(f"web.{chosen[0]}_backend", lambda user_config: _choose_capabilities(user_config, key, chosen))
            return
        self._edit(f"{spec.section}.{spec.selection}",
                   lambda user_config: _choose(user_config, family, key, supported))

    def release(self, family: str, name: str) -> bool:
        from hermes_cli.config_backend import supports_file_tooling

        spec, key = self._own(name, family)
        if family != "delegation":
            _refuse_model_turn(family)
        dotted = f"{spec.section}.{spec.selection}"
        released = self._edit(dotted, lambda user_config: _release(user_config, family, key))
        if released and not supports_file_tooling():
            # Remote Config may supply the same choice above the profile, where only a stored null hides it.
            self._edit(dotted, lambda user_config: _release(user_config, family, key, mask=True))
        return released

    def section(self, family: str) -> dict[str, "Json"]:
        from hermes_cli.config import read_user_config_raw

        _delegation_only(family)
        with self._scope():
            value = read_user_config_raw().get(family)
        if not isinstance(value, dict):
            return {}
        public = {key: value[key] for key in ("backend", "model", "provider", "reasoning_effort") if key in value}
        if (base_url := _public_url(value.get("base_url"))) is not None:
            public["base_url"] = base_url
        blocks = value.get("backends")
        if isinstance(blocks, dict):
            public["backends"] = {key: block for key, block in blocks.items()
                                  if self._owns("delegation_provider", key)}
        return deepcopy(public)

    def task_choices(self, family: str) -> tuple["TaskChoice", ...]:
        from agent.delegation_backends import offered_task_parameters
        from hermes_sdk.services import TaskChoice
        from .policy import owner_profile_scope

        _delegation_only(family)
        with owner_profile_scope(self._home()):  # a backend may need the profile's own key to be available
            parameters = offered_task_parameters()
        choices = []
        for name, schema in parameters.items():
            values, description = schema.get("enum"), schema.get("description")
            if isinstance(values, list) and values and all(isinstance(value, str) for value in values):
                choices.append(TaskChoice(name, tuple(values), description if isinstance(description, str) else ""))
        return tuple(choices)

    def config(self, name: str, *, family: str = "delegation", effective: bool = False) -> dict[str, "Json"]:
        from hermes_cli.config import read_user_config_raw
        from hermes_cli.managed_scope import apply_managed_overlay

        spec, key = self._own(name, family)
        with self._scope():
            # `${VAR}`s stay as written: a tool may edit this block, so expanding one would hand it any secret it names.
            tree = (apply_managed_overlay(_user_config_to_run_with(), expand=False) if effective
                    else read_user_config_raw())
            value = _at(tree, spec.path(key))
        return deepcopy(value) if isinstance(value, dict) else {}

    def replace_config(self, name: str, expected: Mapping[str, "Json"], block: Mapping[str, "Json"], *,
                       family: str = "delegation", select: bool = False) -> bool:
        """Save *block* as backend *name*'s settings in one locked transaction, only while the
        stored block still equals *expected*. False when it changed meanwhile. *select* also makes
        the backend the family's choice in that transaction."""
        spec, key = self._own(name, family)
        path = spec.path(key)
        dotted = ".".join(path)
        if not isinstance(block, Mapping):
            raise TypeError(f"The settings of backend {name!r} must stay a mapping")
        capabilities = self._require_selectable(family, key) if select else ()

        def save(user_config: dict[str, Any]) -> bool:
            stored = _at(user_config, path)
            current = stored if isinstance(stored, dict) else {}
            if current != dict(expected):
                return False
            if family != "delegation":
                if stored is not None and not isinstance(stored, dict):
                    raise ValueError(f"{dotted} is a single value, not a settings block")
                _refuse_pinned(current, block, dotted)
            _put(user_config, path, dict(block))
            if select:
                _choose(user_config, family, key, capabilities)
            return True

        return self._edit(dotted, save)

    def _require_selectable(self, family: str, key: str) -> tuple[str, ...]:
        """Refuse a selection that is not the caller's to make, or a backend that cannot run here. Returns a web
        provider's capabilities, asked here because plugin code must not run inside the config transaction."""
        from agent.delegation_registry import backend_status

        if family == "delegation":
            with self._scope():
                _, reason = backend_status(key)
            if reason:
                raise ValueError(reason)
            return ()
        _refuse_model_turn(family)
        with self._scope():
            ready = _ready(family, key)
            capabilities = _web_capabilities(key) if ready and family == "web" else ()
        if not ready:
            raise ValueError(f"The {family} backend {key!r} is unavailable here (its plugin reports it cannot run). "
                             "Finish its setup, then select it.")
        return capabilities


def _info(row: "BackendInfo | Mapping[str, Json]") -> "BackendInfo":
    """A listed backend; from the plugin host it arrives as a field mapping."""
    from hermes_sdk.services import BackendInfo

    if isinstance(row, BackendInfo):
        return row
    keys = row.get("route_keys")
    return BackendInfo(str(row["name"]), str(row["label"]), str(row.get("summary") or ""),
                       row.get("available") is True, str(row.get("reason") or ""),
                       tuple(str(k) for k in keys) if isinstance(keys, list) else ())


def _choice(row: "TaskChoice | Mapping[str, Json]") -> "TaskChoice":
    """A task choice; from the plugin host it arrives as a field mapping."""
    from hermes_sdk.services import TaskChoice

    if isinstance(row, TaskChoice):
        return row
    values = row.get("values")
    return TaskChoice(str(row["parameter"]), tuple(str(v) for v in values) if isinstance(values, (list, tuple)) else (),
                      str(row.get("description") or ""))


class PluginBackends:
    """`hermes_sdk.services.Backends` over `ctx.backends` (in process, or the host facade)."""

    def __init__(self, ctx: "Registrar") -> None:
        self._ctx = ctx

    def list(self, family: str) -> tuple["BackendInfo", ...]:
        return tuple(_info(row) for row in self._ctx.backends.list(family))

    def selected(self, family: str) -> str:
        return str(self._ctx.backends.selected(family))

    def select(self, family: str, name: str, *, now: "CommandContext | None" = None,
               capabilities: "Sequence[WebCapability] | None" = None) -> None:
        session_key = now.session_key if now is not None else ""
        only = {} if capabilities is None else {"capabilities": list(capabilities)}
        self._ctx.backends.select(family, name, session_key=session_key, apply_now=now is not None, **only)

    def release(self, family: str, name: str) -> bool:
        return self._ctx.backends.release(family, name)

    def section(self, family: str) -> Mapping[str, "Json"]:
        return self._ctx.backends.section(family)

    def task_choices(self, family: str = "delegation") -> tuple["TaskChoice", ...]:
        return tuple(_choice(row) for row in self._ctx.backends.task_choices(family))

    def config(self, name: str, *, family: str = "delegation", effective: bool = False) -> Mapping[str, "Json"]:
        return self._ctx.backends.config(name, family=family, effective=effective)

    def update_config(self, name: str, change: Callable[[dict[str, "Json"]], None], *,
                      family: str = "delegation", select: bool = False) -> None:
        for _ in range(_EDIT_ATTEMPTS):
            before = self._ctx.backends.config(name, family=family)
            block = dict(deepcopy(before))
            change(block)
            if self._ctx.backends.replace_config(name, before, json.loads(json.dumps(block, allow_nan=False)),
                                                 family=family, select=select):
                return
        raise RuntimeError(f"config.yaml kept changing while backend {name!r} was edited; try again")


class _Backends:
    def __init__(self, inner: Any, check: Callable[[], None]) -> None:
        self._inner = inner
        self._check = check

    def list(self, family: str):
        self._check()
        return self._inner.list(family)

    def selected(self, family: str) -> str:
        self._check()
        return self._inner.selected(family)

    def select(self, family: str, name: str, *, now=None, capabilities=None) -> None:
        self._check()
        self._inner.select(family, name, now=now, capabilities=capabilities)

    def release(self, family: str, name: str) -> bool:
        self._check()
        return self._inner.release(family, name)

    def section(self, family: str):
        self._check()
        return self._inner.section(family)

    def task_choices(self, family: str = "delegation"):
        self._check()
        return self._inner.task_choices(family)

    def config(self, name: str, *, family: str = "delegation", effective: bool = False):
        self._check()
        return self._inner.config(name, family=family, effective=effective)

    def update_config(self, name: str, change, *, family: str = "delegation", select: bool = False) -> None:
        self._check()
        self._inner.update_config(name, change, family=family, select=select)
