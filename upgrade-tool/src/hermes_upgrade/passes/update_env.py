"""The update process's view of a process-wide switch, the same for every home it serves.

The update tail runs each home's work with the update process's own environment, never with that
home's dotenv: v1.0.2 hermes_cli/update_cmd_maint.py:1076-1088 starts every profile's bundled skill
sync as a child of `{**os.environ, "HERMES_HOME": <profile>}` (profiles.py:1458-1475), and
default_plugins.py:294-308 reads `os.environ` for every home without binding a profile.

That environment is the process's own after `load_hermes_dotenv` ran for the launch home, layer by
layer and IN ORDER, each layer interpolated against what the earlier ones published
(v1.0.2 hermes_cli/env_loader.py:620-650 `_load_dotenv_with_fallback`, 1013-1025, 1105-1120
`_apply_managed_env`; the same order at v2026.8.3 env_loader.py, `load_hermes_dotenv`):
  1. the launch home's `.env`, override;
  2. the launch home's `.op.env`, fill-only, and only when the process then has no
     `OP_SERVICE_ACCOUNT_TOKEN` (the bootstrap gate). Offline that token is unknown unless the
     home's `.env` binds it, so both outcomes of the gate are possible launches;
  3. the administrator's managed `.env`, override, applied last.
From 0.23.4 a home whose profile a plugin runs elsewhere loads neither home layer
(v1.0.2 env_loader.py:727-763 `_bootstrap_env`, `_home_runs_elsewhere`).

No record names the launch home (coordinator ruling SK02): any home of the installation may have
started the update, so `possible` folds every home's layers as a candidate launch and answers one
installation-wide set of values, never a per-home one. A pass acts only when every possible value
leads to the same decision, and otherwise preserves and reports every home the switch could affect.
Each selector keeps its own normalization (see the `*_selects` helpers).

Each layer is one tagged load (`_load_layer`): the whole file is resolved first (a refused line is still
readable by later lines of the same file), then published with the target's launch-only refusal
(the inherited value stays), then the credential sanitizer runs over the STORED keys (upper case on
Windows), launch values included (v1.0.2 env_loader.py:384-402,620-661; hermes_constants.py:1094-1102).

Assumptions (not modelled; see REPORT of t_9c969b19 and t_b63b466c): the project `.env` beside the
release's code, external secret sources (skipped by the updater from 0.21.1; earlier ones are
unknowable offline), the profile-managed scrub after the home `.env` (env_loader.py:130-142; it
deletes only provider-routing names, never these switches) and the terminal config bridge do not
bind these switches. A process
variable other than a `HERMES_*` switch is unknown (UNRESOLVED), never assumed absent. A
`profiles_run_elsewhere` entry in the root (0.23.4+) adds a launch without home layers for any home,
which is coarser than the release's per-profile marker match and only ever adds possible values.
"""

import re
from collections.abc import Callable, Iterable, Mapping

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.lib import envfile
from hermes_upgrade.lib.envfile import UNRESOLVED, EnvUnknown
from hermes_upgrade.passes.machine import Machine

__all__ = [
    "bundled_plugins_select",
    "bundled_skills_select",
    "decide",
    "layered_process_environment",
    "lazy_veto",
    "possible",
]

type Value = str | EnvUnknown
type Layer = Callable[[Mapping[str, Value]], Iterable[tuple[str, Value]]]

_TOKEN = "OP_SERVICE_ACCOUNT_TOKEN"
# v1.0.2 env_loader.py:38,384-402 (`_sanitize_loaded_credentials`), v2026.8.3 env_loader.py:298-319:
# after each load, every process entry whose STORED key ends in one of these keeps only its ASCII
# characters (every release).
_CREDENTIAL = ("_API_KEY", "_TOKEN", "_SECRET", "_KEY")
# `LAUNCH_ONLY_ENV_KEYS` by target (hermes_constants.py:1094-1102, checked at every tag 0.23.1-1.0.2):
# none before 0.23.2; the loader refuses `name.upper()` in the set on every platform.
_LAUNCH_ONLY_ERAS = (
    ("0.23.2", ("HERMES_HOME", "HERMES_MANAGED_DIR")),
    ("0.23.4", ("GATEWAY_STATUS_REPORT_URL",)),
    ("0.23.5", ("HERMES_INSTALL_STATE_DIR",)),
    ("1.0.1", ("HERMES_POOL_CLAIM_SECRET",)),
)
_ELSEWHERE = "profiles_run_elsewhere"
_REFERENCE = re.compile(r"\$\{([^}:]*)(?::-[^}]*)?\}")  # the names a `${NAME}` / `${NAME:-x}` reads


# SWAP POINT for the shared helper (launch round t_9c0463b5 `effective_config.layered_process_environment`,
# readers round t_a721ee8c): same signature and contract, kept here because neither is on this base.
# - the snapshot a dotenv layer expands against holds each key only in its STORED spelling (Windows
#   CPython stores and looks up upper-case keys, Lib/os.py:769-782; POSIX keeps the name as written),
#   and the layer's own `${NAME}` lookup in it is exact-key (v1.0.2 env_loader.py:422-425);
# - `inherited` (the process environment before any layer) is asked with the stored key;
# - each layer's `(name, value)` pairs are published in order under the stored key, so a later
#   spelling of the same Windows name replaces an earlier one (env_loader.py:634-651);
# - only the finished result answers every spelling in `names` the way `os.environ` lookup does.
def layered_process_environment(
    platform, names: Iterable[str], inherited: Callable[[str], Value | None], layers: Iterable[Layer],
) -> dict[str, Value]:
    names = set(names)
    stored = str.upper if platform.fold_env_keys else _as_written
    env: dict[str, Value] = {}
    for key in sorted({stored(name) for name in names}):
        value = inherited(key)
        if value is not None:
            env[key] = value
    for layer in layers:
        for name, value in list(layer(dict(env))):
            env[stored(name)] = value
    for name in names:
        if stored(name) in env:
            env[name] = env[stored(name)]
    return env


def _as_written(key: str) -> str:
    return key


class _Impossible(Exception):
    """This outcome of the `.op.env` gate cannot happen for the environment the `.env` left."""


def _inherited(machine: Machine) -> Callable[[str], Value | None]:
    # The tool sees only the release's own `HERMES_*` switches of the process (unset: None). Any
    # other variable of the launch environment is unknown, never assumed absent.
    def ask(key: str) -> Value | None:
        return machine.hermes_env(key) if key.startswith("HERMES_") else UNRESOLVED
    return ask


# SWAP POINT for the shared helper: readers round t_a721ee8c `effective_config.load_layer` (B1-B3,
# with `launch_only_names` and `sanitize_credentials`), not on this base. Same contract; at merge,
# replace this function and `_launch_only` with that API over a `ProcessEnvironment`.
def _launch_only(target: str) -> frozenset[str]:
    index = RELEASES.index(target)
    return frozenset(
        name for since, names in _LAUNCH_ONLY_ERAS if index >= RELEASES.index(since) for name in names
    )


def _load_layer(data: bytes, target: str, stored: Callable[[str], str], *, override: bool) -> Layer:
    # One `_load_dotenv_with_fallback` (v1.0.2 env_loader.py:620-661):
    #  B1. the whole layer is resolved against the snapshot by exact key (`${NAME}` never folds);
    #      a line the target refuses is still readable by later lines of the same file;
    #  B2. each non-None entry in mapping order: fill-only (override=False) skips a name the process
    #      has (folded, :636), including one an earlier entry published; a launch-only name
    #      (`name.upper()`, hermes_constants.py:1098-1102) is refused and the inherited value stays
    #      (:638-640); otherwise it is published under its stored key (:650);
    #  B3. the sanitizer then walks the process entries by STORED key (Windows: upper case), launch
    #      values included, and strips non-ASCII from every credential-suffixed one (:384-402,661).
    # The returned pairs replay B2 then B3 onto the snapshot under stored keys.
    refused = _launch_only(target)

    def load(snapshot: Mapping[str, Value]) -> list[tuple[str, Value]]:
        env = dict(snapshot)
        pairs: list[tuple[str, Value]] = []
        for key, value in envfile.resolved_layer(data, target, snapshot, override=override).items():
            if value is None or (not override and stored(key) in env):
                continue
            if key.upper() in refused:
                continue
            env[stored(key)] = value
            pairs.append((key, value))
        for key, value in env.items():
            if isinstance(value, str) and not value.isascii() and key.endswith(_CREDENTIAL):
                pairs.append((key, value.encode("ascii", errors="ignore").decode("ascii")))
        return pairs
    return load


def _gated(layer: Layer, loads: bool, stored: Callable[[str], str]) -> Layer:
    # env_loader.py:1013-1025: `.op.env` loads only `if not os.environ.get(TOKEN)`, asked after the
    # `.env` load. An unknown token admits both outcomes; a known one only its own. Truthiness only:
    # the token's value is never kept, compared or reported.
    def apply(snapshot: Mapping[str, Value]) -> Iterable[tuple[str, Value]]:
        token = snapshot.get(stored(_TOKEN))
        if token is not UNRESOLVED and loads == bool(token):
            raise _Impossible
        return layer(snapshot) if loads else ()
    return apply


def _names(*layers: bytes | None, target: str) -> set[str]:
    names = set()
    for data in layers:
        for binding in envfile.bindings(data or b"", target):
            names.add(binding.name)
            names.update(_REFERENCE.findall(binding.raw or ""))
    return names


def _elsewhere_possible(ctx: StepContext) -> bool:
    if RELEASES.index(ctx.target) < RELEASES.index("0.23.4"):
        return False
    try:
        return ctx.root.exists(_ELSEWHERE)
    except OSError:
        return True


def _home_layers(view: HomeView) -> tuple[bytes | None, bytes | None]:
    return tuple(view.read_bytes(rel) if view.is_file(rel) else None for rel in (".env", ".op.env"))


# Original: every value `name` may have in the update process, installation-wide: one per possible
# launch (each home, and each outcome of its `.op.env` gate), after all of that launch's layers.
def possible(ctx: StepContext, machine: Machine, name: str) -> list[Value]:
    target = ctx.target
    stored = str.upper if machine.platform.fold_env_keys else _as_written
    managed = machine.managed_file(".env")
    values: list[Value] = []
    launches: list[tuple[bytes | None, bytes | None]] = []
    for view in ctx.homes:
        try:
            launches.append(_home_layers(view))
        except OSError:
            values.append(UNRESOLVED)
    if _elsewhere_possible(ctx):
        launches.append((None, None))
    for local, op in launches:
        names = {name, _TOKEN} | _names(local, op, managed, target=target)
        for loads in (True, False) if op is not None else (False,):
            layers: list[Layer] = []
            if local is not None:
                layers.append(_load_layer(local, target, stored, override=True))
            if op is not None:
                layers.append(_gated(_load_layer(op, target, stored, override=False), loads, stored))
            if managed is not None:
                layers.append(_load_layer(managed, target, stored, override=True))
            try:
                env = layered_process_environment(machine.platform, names, _inherited(machine), layers)
            except _Impossible:
                continue
            values.append(env.get(name, ""))  # unset reads as "" for every selector here
    return values


# v1.0.2 hermes_constants.py:691-708 (`_packaged_dir`): `os.getenv(var, "").strip()`.
def bundled_skills_select(value: Value) -> bool | None:
    return None if isinstance(value, EnvUnknown) else bool(value.strip())


# v1.0.2 hermes_cli/plugin_identity.py:173-177: `os.getenv("HERMES_BUNDLED_PLUGINS") or <repo>`,
# not stripped: one space is a (nonexistent) bundle path, i.e. a non-stock selection.
def bundled_plugins_select(value: Value) -> bool | None:
    return None if isinstance(value, EnvUnknown) else value != ""


# v1.0.2 hermes_cli/default_plugins.py:300-301: `.strip().lower() in ("1", "true", "yes")`.
def lazy_veto(value: Value) -> bool | None:
    return None if isinstance(value, EnvUnknown) else value.strip().lower() in ("1", "true", "yes")


# Original: True/False when every possible value agrees, None when the launch home decides it.
def decide(
    ctx: StepContext, machine: Machine, name: str, rule: Callable[[Value], bool | None]
) -> bool | None:
    verdicts = {rule(v) for v in possible(ctx, machine, name)}
    return verdicts.pop() if len(verdicts) == 1 and None not in verdicts else None
