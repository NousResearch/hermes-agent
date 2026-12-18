"""Update tail / bootstrap (START), after the config and protected-model passes.

The update invalidates every home's pre-update live catalogue before resolving
entries (hermes_cli/update_cmd_maint.py v0.23.2:1053-1073, v0.23.3-5:1040-1060,
v0.23.6-1.0.0:1245-1265, v1.0.1-2:1287-1307; also update_completion.py:509-512).
New-revision boot drops it too (v1.0.2 hermes_cli/post_update.py:337-345).
Model the offline fallback, not a successful HTTP response, nor an independent
later boot with a newly populated cache. This pass owns config.yaml alone.
"""

from collections.abc import Iterator
from contextlib import contextmanager

from ruamel.yaml import YAMLError

from hermes_upgrade.engine.api import StepContext
from hermes_upgrade.lib import effective_config as effective
from hermes_upgrade.lib import yamlio
from hermes_upgrade.lib.writers import config
from hermes_upgrade.passes.api import Binding, Member
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.plugin_defaults_memory import BUNDLE, MANAGED, UNREADABLE, VETO, Memory
from hermes_upgrade.passes.update_env import bundled_plugins_select, decide, lazy_veto
from hermes_upgrade.routines.plugins_record_settled_defaults import VARIANTS

__all__ = ["BINDING", "VARIANTS"]


# v1.0.2 hermes_cli/default_plugins.py:294-312; read through shared cold layers, fail closed.
# An empty, comment-only or null document is an empty layer (v1.0.2 gateway/config_loader.py:520-537,
# `read_config_doc(...) or {}`); any other non-mapping or unreadable file makes `fetch_policy` answer
# "unreadable" and keeps the home owed (default_plugins.py:300-305,383-384): reported, never recorded.
def _snapshot(ctx: StepContext, member: Member, machine: Machine) -> tuple[dict, Memory]:
    home, key = member.home, member.key
    if ctx.target not in ("1.0.0", "1.0.1", "1.0.2"):  # Empty checkout inventory through 0.23.6.
        return {}, Memory()
    raw = home.read_bytes(key) if home.exists(key) else None
    for layer, error in ((raw, UNREADABLE), (machine.managed_file(key), MANAGED)):
        if layer is None:
            continue
        try:
            doc = yamlio.load(layer.decode("utf-8-sig"), **config.reader_settings(ctx.target))
        except ValueError, TypeError, YAMLError, RecursionError:
            return {}, Memory(error=error)
        if doc.kind not in ("mapping", "empty", "comments", "null"):
            return {}, Memory(error=error)
    work = config.load(ctx.target, raw) if raw is not None else {}
    # The update process's switches, installation-wide (passes/update_env.py, ruling SK02):
    # fetch_policy reads os.environ for every home (default_plugins.py:294-308), and the launch home
    # whose dotenv shaped it is unknown. A veto every possible launch applies denies silently, as the
    # release does; one only some launches apply keeps every home owed and reported.
    veto = decide(ctx, machine, "HERMES_DISABLE_LAZY_INSTALLS", lazy_veto)
    if veto is True:
        return {}, Memory()
    if veto is None:
        return {}, Memory(error=VETO)
    # plugin_identity.py:173-177 selects the bundle by the environment (not stripped) and
    # default_plugins.py:78-100 drops a platform default the selected bundle still ships: unknown for
    # any other bundle, so a selection possible from any launch home is reported for every home.
    if decide(ctx, machine, "HERMES_BUNDLED_PLUGINS", bundled_plugins_select) is not False:
        return {}, Memory(error=BUNDLE)
    settings = effective.read_home(ctx.target, home, machine)
    policy = effective.lookup(settings, "security.allow_lazy_installs", True)
    if policy is effective.UNRESOLVED or policy is effective.NOT_REPRODUCIBLE:
        return {}, Memory(error="The lazy-install policy is unresolved; default plugins not recorded.")
    if policy is not True:
        return {}, Memory()
    env = effective.build_environment(ctx.target, home, machine)
    if env.get("HERMES_IGNORE_USER_CONFIG") in ("1", effective.UNRESOLVED):
        return {}, Memory()
    return work, Memory(raw, settings, env)


@contextmanager
def open_work(
    ctx: StepContext, member: Member, write: bool, machine: Machine
) -> Iterator[tuple[dict, Memory]]:
    try:
        snapshot = _snapshot(ctx, member, machine)
    except OSError, ValueError, TypeError, YAMLError, RecursionError:
        snapshot = {}, Memory(error=UNREADABLE)
    yield snapshot


BINDING = Binding(open_work)
