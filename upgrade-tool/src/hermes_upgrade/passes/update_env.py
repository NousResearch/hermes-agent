"""The update process's view of a process-wide switch, the same for every home it serves.

The update tail runs each home's work with the update process's own environment, never with that
home's dotenv: v1.0.2 hermes_cli/update_cmd_maint.py:1076-1088 starts every profile's bundled skill
sync as a child of `{**os.environ, "HERMES_HOME": <profile>}` (profiles.py:1458-1475), and
default_plugins.py:294-308 reads `os.environ` for every home without binding a profile. That
environment is the process's own, with the launch home's `.env` (override) and the administrator's
`.env` (override, last) applied at startup (v1.0.2 hermes_cli/env_loader.py:727-763, `_bootstrap_env`,
the same layers `load_hermes_dotenv` publishes).

No record names the launch home (coordinator ruling SK02): any home of the installation may have
started the update, so a value bound in ANY home's `.env` may be in effect for EVERY home. `possible`
therefore answers one installation-wide set of values, never a per-home one; a pass acts only when
every possible value leads to the same decision, and otherwise preserves and reports every home the
switch could affect. Each selector keeps its own normalization (see the `*_selects` helpers).
"""

from collections.abc import Callable

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib import envfile
from hermes_upgrade.lib.envfile import UNRESOLVED, EnvUnknown
from hermes_upgrade.passes.machine import Machine

__all__ = ["bundled_plugins_select", "bundled_skills_select", "decide", "lazy_veto", "possible"]

type Value = str | EnvUnknown


# Original: the value one dotenv layer leaves `name` with (None: the layer does not set it). The tag's
# resolved mapping is applied entry by entry, skipping None (`envfile.resolved_layer`: from 1.0.1 a
# trailing bare `KEY` keeps an earlier `KEY=value`, before 1.0.1 it cancels it). Folded keys share one
# variable, so the last applied entry wins (v1.0.2 hermes_cli/env_loader.py:634-650).
def _layer(data: bytes, target: str, name: str, fold: bool) -> Value | None:
    found = None
    for key, value in envfile.resolved_layer(data, target).items():
        if value is not None and (key == name or (fold and key.upper() == name)):
            found = value
    return found


# Original: every value `name` may have in the update process, installation-wide.
def possible(ctx: StepContext, machine: Machine, name: str) -> list[Value]:
    fold = machine.platform.fold_env_keys
    values: list[Value] = []
    managed = machine.managed_file(".env")
    top = _layer(managed, ctx.target, name, fold) if managed is not None else None
    if isinstance(top, str) and top != "":
        return [top]  # applied last with override: a nonempty administrator value always wins
    if top is not None:
        values.append(top)  # empty or unresolved: cannot be shown to cancel the layers below
    unbound = False
    for view in ctx.homes:
        try:
            data = view.read_bytes(".env") if view.is_file(".env") else None
        except OSError:
            values.append(UNRESOLVED)
            unbound = True
            continue
        value = _layer(data, ctx.target, name, fold) if data is not None else None
        if value is None:
            unbound = True  # launched from this home, the process value stays in effect
        else:
            values.append(value)
    if unbound:
        values.append(machine.hermes_env(name) or "")  # unset reads as "" for every selector here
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
