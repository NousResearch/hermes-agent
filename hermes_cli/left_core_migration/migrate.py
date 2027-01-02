"""Installing a row's catalog plugin: per-home migration (``hermes update``: :func:`migrate_home`,
:func:`migrate_all_homes`), the once-per-process retry at agent and gateway start (:func:`recover_at_startup`),
and the provider, platform and command hooks that recover one row on first use.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from home_retirement import per_home
from hermes_cli.memory_provider_migration import (
    _failed_recently, _failure_count, _failure_stamp, _home_allows_lazy_installs, _home_consent, _home_label,
    _install_command, _interactive, _note_failure, _unattended_consent, kept_off_sentence,
)
from hermes_cli.left_core_migration import rows as table
from hermes_cli.left_core_migration.homes import (
    _auth_store, _host_isolated, _installed_for_good, _installing, _placed, _placed_copy_removed, _plugin_lists, _read_config,
    _tree_lists, core_ran_platform, gateway_ran_platform, plugin_present,
)
from hermes_cli.left_core_migration.rows import LeftCoreFeature, feature_in_use, feature_notice
from hermes_cli.left_core_migration.hints import _platform_feature, _provider_feature
from hermes_cli.left_core_migration.locks import _installs_held, startup_lock_wait
from hermes_cli.left_core_migration.notices import RoutineNotice, _claim_notices, _queue_notice

logger = logging.getLogger(__name__)


def _implicit_provider_feature(home: Path, get_provider_profile: Callable[[str], Any]) -> Optional[LeftCoreFeature]:
    """A left-core provider row *home* uses implicitly (env-key auto-detection or a custom route on its
    native host) whose plugin is absent and unserved."""
    return next((
        f for f in table.LEFT_CORE
        if f.providers and not plugin_present(f.plugin, home)
        and all(get_provider_profile(p) is None for p in f.providers)
        and feature_in_use(f, home, process_env=True)
    ), None)


def recover_for_provider(name: Optional[str]) -> None:
    """Runtime resolution of *name*, a provider a left-core plugin supplies, in a home that uses it and lacks
    the plugin: run :func:`recover_at_startup` now. The CLI and Desktop resolve the provider before the agent
    (whose start runs the migration) exists, so they would otherwise stop at "unknown provider" on a home no
    ``hermes update`` migrated. Outcomes print in a declared terminal front end (:func:`serve_notices_on_stderr`),
    else wait for the home's next turn someone sees."""
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_constants import get_hermes_home, hermes_home_key
    from providers import get_provider_profile
    if _installs_held.get() or worker_config_snapshot() is not None:  # held or frozen worker: read no profile YAML
        return
    home = Path(get_hermes_home())
    raw = str(name or "").strip().lower()
    resolved = str(_auth_store(home).get("active_provider") or "").strip().lower() if raw in ("", "auto") else raw
    feature = _provider_feature(resolved)
    implicit = feature is None and raw in ("", "auto", "custom")
    if feature is None and not implicit:
        return
    # A terminal front end shows outcomes now, also those another process (the gateway this CLI started) kept;
    # otherwise (Desktop, gateway, a detached turn) the home's next watched turn in any process gets them. Never
    # inferred from a TTY: a foreground `hermes gateway run` has one, and its resolutions serve the chat user.
    say = (lambda message: print(message, file=sys.stderr)) if _terminal_front_end else None
    if feature is not None and say is not None:
        for message in _claim_notices(home):
            say(message)
    if hermes_home_key(home) in _attempted:  # this process already tried: skip the config/auth/.env reads
        return
    if feature is None:
        feature = _implicit_provider_feature(home, get_provider_profile)
        if feature is None:
            return
        if say is not None:
            for message in _claim_notices(home):
                say(message)
        recover_at_startup(say=say)
        return
    if plugin_present(feature.plugin, home) or get_provider_profile(resolved) is not None:
        return
    if feature_in_use(feature, home, process_env=True):
        recover_at_startup(say=say)


_terminal_front_end = False


def serve_notices_on_stderr() -> None:
    """This process is a terminal front end (the classic CLI, whose turns run in the gateway): outcomes of
    :func:`recover_for_provider` print to its stderr, also when its output is piped (``hermes chat -q``),
    since a resolution that fails before any agent exists (no credentials) leaves no agent to deliver them.
    Only a declaration counts: a foreground gateway has a TTY too, and its outcomes belong to the chat user."""
    global _terminal_front_end
    _terminal_front_end = True


_attempted: set[str] = per_home(set())
# The :func:`settings_fingerprint` each home in ``_attempted`` was last tried with.
_attempted_with: dict[str, str] = {}


def _core_carried(feature: LeftCoreFeature, selection: list) -> set[str]:
    """Which of *feature*'s toolsets core resolved on for a platform selecting *selection*: one named
    directly (a ``replaces_toolsets`` name stood for all of them), or all of them through a ``hermes`` /
    ``hermes-<platform>`` composite that included them."""
    every = set(feature.toolsets)

    def carries(name: str) -> set[str]:
        if name in feature.toolsets:
            return {name}
        if name in feature.replaces_toolsets:
            return every
        if name == "hermes":  # the legacy composite: tools_config resolves it as hermes-cli + hermes-api-server
            return carries("hermes-cli") | carries("hermes-api-server")
        on = name.startswith("hermes-") and name[len("hermes-"):].replace("-", "_") not in feature.off_platforms
        return every if on else set()
    return set().union(*(carries(str(name)) for name in selection))


_SCOPED_KEY = "_left_core_scoped"  # config.yaml: rows whose toolset scope this home already converted
# config.yaml: rows this home has had installed (by the migration, or by the user before it ran).
# Never written before the plugin dir exists, so a home whose install never succeeded keeps retrying.
_INSTALLED_KEY = "_left_core_installed"
# ``hermes_cli.default_plugins``' marker for the same one-time install of a ``default: true`` plugin.
_DEFAULT_INSTALLED_KEY = "_default_plugins_installed"


# config.yaml: rows whose ``left_at`` config step found the core feature in use in this home.
_USED_KEY = "_left_core_used"


def record_core_use(home: Path, config: dict, version: int, *, first_stamp: bool = False) -> bool:
    """Config step *version* hook, before it writes *config* (*home*'s raw config.yaml, still showing the
    core-era setup): mark every row that left core at *version* and that *home* uses. Returns whether
    *config* changed. The launch home's process env counts, as at agent start; so does a platform the home's
    gateway ran (:func:`gateway_ran_platform`), whose credentials a `hermes update` shell may not see. Only this
    step can read that record as core use: until it ran, core shipped the platform and its plugin stood down;
    later the plugin writes the same entry. *first_stamp*: *config* is
    the first stamp of a missing or unstamped file, which proves no core-era use for a :attr:`labs` row; only the
    gateway's record from core's time does (:func:`core_ran_platform`)."""
    def ran(feature: LeftCoreFeature) -> bool:
        if first_stamp and feature.labs:
            return _core_ran(home, feature)
        return (feature_in_use(feature, home, process_env=True)
                or bool(feature.platform) and gateway_ran_platform(home, feature.platform))

    used = [feature for feature in table.LEFT_CORE
            if feature.left_at == version and not _marked(config, _USED_KEY, feature) and ran(feature)]
    for feature in used:
        _mark(config, _USED_KEY, feature)
    return bool(used)


def _core_ran(home: Path, feature: LeftCoreFeature) -> bool:
    return bool(feature.platform) and core_ran_platform(home, feature.plugin, feature.platform, feature.left_at)


def _keep_proof(home: Path, feature: LeftCoreFeature) -> None:
    """Write :func:`_core_ran`'s answer into config.yaml, as *feature*'s config step does for a stamped home. The
    gateway's record is no lasting proof: a multiplexer drops its profiles' entries at each start."""
    from hermes_cli.config import user_config_edit, atomic_config_write
    from hermes_cli.config_backend import config_exists
    path = home / "config.yaml"
    try:
        with user_config_edit(path) as config:
            _mark(config, _USED_KEY, feature)
            if not config_exists(path):
                _stamp_created(home, config)
            atomic_config_write(path, config)
    except Exception as exc:  # health: allow BLE001 -- read-only or invalid config.yaml: this pass still has the proof
        logger.debug("left-core: proof of core use not kept for %s: %s", home, exc)


def _predates_split(home: Path, feature: LeftCoreFeature) -> bool:
    """*home* ran *feature* in core: its config is still below ``left_at`` (this pass ran before the
    config step), that step recorded the feature in use, or config.yaml is missing or unstamped. Every
    config.yaml Hermes writes carries a stamp, and the first save that stamps one records the rows in use
    (``config_version_stamp.note_first_stamp``), so only a home from before the split lacks it; core ran
    the feature there from its .env alone. For a :attr:`~LeftCoreFeature.labs` row that is no proof (a new home
    whose setup wrote only .env looks the same); the gateway's record from core's time is (:func:`_core_ran`)."""
    if not feature.left_at:
        return True
    config = _read_config(home)
    if _marked(config, _USED_KEY, feature):
        return True
    if "_config_version" not in config:
        return not feature.labs or _core_ran(home, feature)
    try:
        return int(config["_config_version"]) < feature.left_at
    except (TypeError, ValueError):
        return False


def _marked(config: dict, key: str, feature: LeftCoreFeature) -> bool:
    done = config.get(key)
    return isinstance(done, list) and feature.plugin in map(str, done)


def _scope_kept(config: dict, feature: LeftCoreFeature) -> bool:
    return not feature.toolsets or _marked(config, _SCOPED_KEY, feature)


def _mark(config: dict, key: str, feature: LeftCoreFeature) -> None:
    done = config.get(key)
    config[key] = sorted({*(map(str, done) if isinstance(done, list) else ()), feature.plugin})


def _turn_off_replaced(config: dict, feature: LeftCoreFeature) -> None:
    """Turn *feature*'s ``replaces_toolsets`` off in *config*: every saved platform list naming one names
    the plugin's toolsets instead (so turning core's toolset back on later stays that platform's choice),
    and ``agent.disabled_toolsets`` takes them, which also covers platforms on a default composite. One the
    user had already disabled there disables the plugin's toolsets too (they are on by default)."""
    from agent.skill_utils import parse_config_string_list
    from hermes_cli.toolset_validation import parse_platform_toolsets_value
    if feature.plugin == "camofox":
        # Capture the old browser selection before replacing it and disabling CDP.
        from hermes_cli.config_migrations_browser import split_browser_vault
        split_browser_vault(config, converting=True)
    replaced = set(feature.replaces_toolsets)
    saved = config.get("platform_toolsets")
    if isinstance(saved, dict):
        for platform, value in saved.items():
            selection = parse_platform_toolsets_value(value)
            if selection is not None and replaced & set(map(str, selection)):
                kept = [item for item in selection if str(item) not in replaced]
                saved[platform] = kept + [ts for ts in feature.toolsets if ts not in map(str, kept)]
    raw_agent = config.get("agent")
    agent: dict[str, Any] = raw_agent if isinstance(raw_agent, dict) else {}
    disabled = parse_config_string_list(agent.get("disabled_toolsets")) if agent.get("disabled_toolsets") else []
    turned_off = replaced if replaced.isdisjoint(disabled) else replaced | set(feature.toolsets)
    agent["disabled_toolsets"] = [*disabled, *sorted(turned_off - set(disabled))]
    config["agent"] = agent


def _keep_legacy_disable(config: dict, feature: LeftCoreFeature) -> None:
    """``agent.disabled_toolsets`` naming one of *feature*'s ``legacy_toolsets`` also names its toolsets."""
    from agent.skill_utils import parse_config_string_list
    raw_agent = config.get("agent")
    agent: dict[str, Any] = raw_agent if isinstance(raw_agent, dict) else {}
    disabled = parse_config_string_list(agent.get("disabled_toolsets")) if agent.get("disabled_toolsets") else []
    if set(feature.legacy_toolsets).isdisjoint(disabled):
        return
    agent["disabled_toolsets"] = [*disabled, *(ts for ts in feature.toolsets if ts not in disabled)]
    config["agent"] = agent


def _record_migration(home: Path, feature: LeftCoreFeature) -> None:
    """Keep *feature*'s core-era toolset scope, and mark it installed once its plugin is in *home*,
    in one config write.

    Scope: record the toolsets in ``known_plugin_toolsets[platform]`` (= off) for every platform
    where core had them off: a saved ``platform_toolsets`` list that does not carry them, or no list
    on an ``off_platforms`` platform. Platforms core resolved them on for are left alone, except that
    a row's ``replaces_toolsets`` go off everywhere (:func:`_turn_off_replaced`). A one-time
    conversion per home and row, independent of installation: a plugin installed before the update
    (it stays inert on a core that still ships the feature) still needs it. Completion is marked
    under ``_left_core_scoped`` so a later run never undoes a choice the user made since
    (``hermes tools``). Raises when config.yaml cannot be read or written."""
    from hermes_cli.config import atomic_config_write, read_user_config_raw
    from hermes_cli.config_backend import config_exists
    from hermes_cli.toolset_validation import parse_platform_toolsets_value
    path = home / "config.yaml"
    created = not config_exists(path)
    config = read_user_config_raw(path)
    installed = _installed_for_good(home, feature.plugin) and not _marked(config, _INSTALLED_KEY, feature)
    if _scope_kept(config, feature) and not installed:
        return
    if installed:
        _mark(config, _INSTALLED_KEY, feature)
    if not _scope_kept(config, feature):
        saved = config.get("platform_toolsets")
        saved = saved if isinstance(saved, dict) else {}
        selections = {str(p): parse_platform_toolsets_value(v) for p, v in saved.items()}
        for platform in feature.off_platforms:
            selections.setdefault(platform, None)
        known = config.get("known_plugin_toolsets")
        known = known if isinstance(known, dict) else {}
        for platform, selection in selections.items():
            if selection is None and platform not in feature.off_platforms:
                continue  # no (valid) saved list: core's default composite carried the toolsets
            if feature.native_on_own_platform and platform == feature.platform:
                continue
            carried = _core_carried(feature, selection) if selection is not None else set()
            raw_current = known.get(platform)
            current = raw_current if isinstance(raw_current, list) else []
            if missing := [ts for ts in feature.toolsets if ts not in current and ts not in carried]:
                known[platform] = sorted({*map(str, current), *missing})
        if known:
            config["known_plugin_toolsets"] = known
        if feature.replaces_toolsets:
            _turn_off_replaced(config, feature)
        _keep_legacy_disable(config, feature)
        _mark(config, _SCOPED_KEY, feature)
    if created:
        config.pop("_browser_vault_split", None)
        _stamp_created(home, config)
    atomic_config_write(path, config)


def _stamp_created(home: Path, config: dict) -> None:
    """A missing config.yaml reads as the current schema, so no config step ever ran on this home: the file
    the conversion creates carries that stamp (unstamped, every boot warns it predates the support floor)
    and, as a plain save's first stamp does, the rows in use, or the stamp makes the home look post-split."""
    from hermes_cli.config_version_stamp import stamp_new_config
    stamp_new_config(home, config)


def _pending(home: Path, *, say: Callable[[str], None], process_env: bool = False,
             backoff: bool = False, rows: tuple[LeftCoreFeature, ...] = (),
             seen: Optional[set[str]] = None, gateway_start: bool = False) -> list[LeftCoreFeature]:
    """Rows *home* uses whose plugin it never had and that the catalog ships (a catalog miss is
    reported through *say*). Converts the toolset scope of every row *home* uses once
    (:func:`_record_migration`), installed or not; a row whose scope cannot be recorded is
    reported and skipped, never installed unscoped. A row marked installed is done for good.
    *backoff* (startup) skips a row whose last attempt failed recently, before any network. *rows* limits
    the pass to those rows (default every row). *seen*: the plugins an earlier pass of this start already
    handled (extended here), so a re-pass neither reports nor installs one again. *gateway_start*: a gateway
    start retries inside the backoff after one failure (an update run offline), then waits it out like any
    start and says why once (:func:`_gateway_backoff`)."""
    from hermes_cli.memory_provider_migration import catalog_source
    out = []
    told: set[str] = set()
    for feature in rows or table.LEFT_CORE:
        config = _read_config(home)
        if _marked(config, _INSTALLED_KEY, feature) or any(f.plugin == feature.plugin for f in out):
            continue  # one install per plugin: two rows may name the same one
        if not feature_in_use(feature, home, process_env=process_env):
            continue
        if seen is not None:
            if feature.plugin in seen:
                continue
            seen.add(feature.plugin)
        # One automatic install per plugin and home, by either installer: a default plugin
        # (``default_plugins``) the user removed after it installed stays removed. Its core-era
        # toolset scope is still kept below, so only the install is skipped. A home that ran the feature in
        # core removed an idle copy, not the feature: without the plugin it is told the feature is off.
        placed_by_default = _marked(config, _DEFAULT_INSTALLED_KEY, feature)
        predates = _predates_split(home, feature)
        if placed_by_default and predates:
            _say_post_split(home, feature, say=say, backoff=backoff, process_env=process_env)
        if not predates:
            if not placed_by_default and feature.plugin not in told:  # one line per plugin, not per row
                told.add(feature.plugin)
                _say_post_split(home, feature, say=say, backoff=backoff, process_env=process_env)
            continue
        if feature.labs and "_config_version" not in config and not _marked(config, _USED_KEY, feature):
            _keep_proof(home, feature)
        present = _installed_for_good(home, feature.plugin)
        # Core ran the feature despite that entry; the plugin the home has honours it, so the upgrade turns
        # it off. The disable stays.
        kept_off = present and _tree_lists(home, feature.plugin)[1]
        converting = not _scope_kept(config, feature)
        try:
            _record_migration(home, feature)
        except Exception as exc:
            state = "kept-off" if kept_off else "present" if present else "absent"  # a new state is said anew
            _say_once(home, feature, f"unscoped-{state}", say, f"  ⚠ {feature.label} moved out of core into the "
                      f"'{feature.plugin}' plugin: its per-platform toolset selection could not be kept ({exc}). "
                      "Check `hermes tools`" + (f"; {kept_off_sentence(feature.plugin, home)}" if kept_off else
                                                "." if present else
                                                f" and run `{_install_command(feature.plugin, home)}`."))
            continue
        if converting and (once := feature.converted_notice(home, process_env=process_env)):
            say(f"  ⚠ {once}")
        if kept_off:  # the row is marked installed now, so the home is told once
            say(_noticed(
                f"  ⚠ {feature.label} moved out of core into the '{feature.plugin}' plugin, which this profile has, "
                f"but {kept_off_sentence(feature.plugin, home)}", home, feature, process_env))
        if present or placed_by_default or _placed_copy_removed(home, feature.plugin):
            # Whoever placed the plugin, what changed for this profile (host isolation, a re-login) is said on
            # this, the pass that marks the row installed; one the disabled line above carried is not repeated.
            if present and not kept_off and (extra := feature_notice(feature, home, process_env=process_env)):
                say(f"  ⚠ {feature.label} moved out of core into the '{feature.plugin}' plugin, which this "
                    f"profile has. {extra}")
            continue
        if backoff and _failed_recently(home, feature.plugin) and not _gateway_retries(home, feature, gateway_start):
            logger.info("%s plugin install failed recently for %s; retrying later or on `hermes update`",
                        feature.label, home)
            if gateway_start:
                _gateway_backoff(home, feature, say)
            continue
        if catalog_source(feature.plugin) is None:
            _note_failure(home, feature.plugin)
            say(_noticed(f"  ⚠ {feature.label} moved out of core into the '{feature.plugin}' plugin, which this "
                         f"Hermes cannot find in the plugin catalog yet. Run "
                         f"`{_install_command(feature.plugin, home)}` once it is listed.", home, feature, process_env))
            continue
        out.append(feature)
    return out


def _gateway_retries(home: Path, feature: LeftCoreFeature, gateway_start: bool) -> bool:
    """A gateway start retries a row inside its backoff only after a single failure: a gateway that restarts
    all day (Desktop ensures it) retried an install that could never succeed on every start (#167508)."""
    return gateway_start and _failure_count(_failure_stamp(home, feature.plugin)) < 2


def _gateway_backoff(home: Path, feature: LeftCoreFeature, say: Callable[[str], None]) -> None:
    count = _failure_count(_failure_stamp(home, feature.plugin))
    _say_once(home, feature, f"backoff-{count}", say, _noticed(
        f"  ⚠ {feature.label} is off: the '{feature.plugin}' plugin failed to install {count} times in a row, so "
        f"Hermes now waits longer between automatic tries instead of retrying at every gateway start. "
        f"`{_install_command(feature.plugin, home)}` installs it now and shows the full error.",
        home, feature, True))


def _said(home: Path, plugin: str) -> Path:
    """The last one-time outcome :func:`_pending` reported for *plugin*: the row's config mark says it once
    when the config write lands, this says it once when that write is what fails."""
    return home / "cache" / f"left-core.said-{plugin}"


def _say_once(home: Path, feature: LeftCoreFeature, outcome: str, say: Callable[[str], None], message: str) -> None:
    marker = _said(home, feature.plugin)
    try:
        if marker.read_text(encoding="utf-8-sig") == outcome:
            return
    except OSError:
        pass  # never said
    say(message)
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(outcome, encoding="utf-8")
    except OSError as exc:
        logger.debug("left-core notice marker not written for %s: %s", home, exc)


def _say_post_split(home: Path, feature: LeftCoreFeature, *, say: Callable[[str], None], backoff: bool,
                    process_env: bool = False) -> None:
    """*home* uses *feature* while its stamp says it never ran it in core (a newer home, or a Nix-managed
    config.yaml stamped at activation), or ran it in core and removed the idle copy the default installer
    placed: nothing is installed, but a home without the plugin is told where the feature went. Starts
    repeat it on the install backoff (``_note_failure``)."""
    if plugin_present(feature.plugin, home) or (backoff and _failed_recently(home, feature.plugin)):
        return
    _note_failure(home, feature.plugin)
    say(_noticed(f"  ⚠ {feature.label} moved out of core into the '{feature.plugin}' plugin, which this profile "
                 f"does not have, so it is off. Run `{_install_command(feature.plugin, home)}`.",
                 home, feature, process_env))


def _noticed(message: str, home: Path, feature: LeftCoreFeature, process_env: bool) -> str:
    """*message* with :func:`feature_notice` for *home* appended."""
    extra = feature_notice(feature, home, process_env=process_env)
    return f"{message} {extra}" if extra else message


def _install_into(home: Path, *, consent: Optional[bool] = None) -> Callable[[str], dict]:
    """The unattended install both automatic installers (this migrator, ``default_plugins``) run in *home*;
    its rows read ``origin`` ``migration`` unless the caller named itself first (``default_plugins``).
    A plugin *home*'s ``plugins.disabled`` names when the enable runs (also an entry the operator wrote while
    the download ran) is placed but left off (``kept_disabled``): only the user's own enable lifts it."""
    def _install(name: str, discard: Optional[Path] = None,
                 on_step: Optional[Callable[[object], None]] = None) -> dict:
        from hermes_cli.observability.shared_metrics.install_origin import install_origin
        from hermes_cli.plugins_cmd import dashboard_install_plugin
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        token = set_hermes_home_override(home)
        try:
            if discard is not None:  # the caller's own leftover tree, removed under this same binding
                from hermes_cli.plugins_cmd_remove import _remove_plugin_core
                _remove_plugin_core(discard)
            with install_origin("migration"):
                return dashboard_install_plugin("", force=False, enable=True, catalog_name=name, unattended=True,
                                                assume_deps_consent=_unattended_consent() if consent is None
                                                else consent, on_step=on_step)
        finally:
            reset_hermes_home_override(token)
    return _install


def _first_cause(error: str) -> str:
    """One line for a notice: git's own ``fatal:`` / ``error:`` line when *error* ends with raw git
    stderr (a failed clone), else its first non-empty line."""
    lines = [line.strip() for line in error.splitlines() if line.strip()]
    cause = next((line.split(":", 1)[1].strip() for line in lines if line.startswith(("fatal:", "error:"))), None)
    return (cause or (lines[0] if lines else "unknown error")).rstrip(". ")


def _ships_by_default(feature: LeftCoreFeature) -> bool:
    """*feature*'s catalog entry is a default plugin (every home gets it, official/verified tier): its arrival
    is no news of a move, since a user who never ran the core feature gets it too."""
    from hermes_cli.plugin_catalog import DEFAULT_TIERS, get_live_catalog_entry
    entry = get_live_catalog_entry(feature.plugin)
    return entry is not None and entry.default and entry.tier in DEFAULT_TIERS


def _record_installed(home: Path, feature: LeftCoreFeature) -> None:
    from providers import refresh_bound_home
    refresh_bound_home()  # a provider plugin resolves in this same call, not after the stamp TTL
    try:
        _record_migration(home, feature)
    except Exception as exc:  # health: allow BLE001 -- unreadable/unwritable config: the next run sees the dir and records it
        logger.debug("left-core install marker not written for %s: %s", home, exc)


def _lazy_installs_off_line(home: Path, feature: LeftCoreFeature, *, process_env: bool = False) -> str:
    subject = (f"{feature.label} is set up in this profile, but its" if _ships_by_default(feature)
               else f"{feature.label} moved out of core and its")
    return _noticed(
        f"  ⚠ {subject} '{feature.plugin}' plugin is not installed, so it is off. "
        f"security.allow_lazy_installs is off, so Hermes did not fetch it: run "
        f"`{_install_command(feature.plugin, home)}`.", home, feature, process_env)


def _install_one(home: Path, feature: LeftCoreFeature, *, install: Callable[[str], dict],
                 say: Callable[[str], None], process_env: bool = False, wait: float = 900.0,
                 gated: bool = False) -> Optional[bool]:
    """Install *feature*'s plugin into *home* under the installer lock (:func:`default_plugins.installer_lock`).
    True when the plugin is in *home* afterwards, also when another installer placed it while this one waited
    (recorded, nothing reported: that installer reports its own outcome). A *gated* install (an unattended one,
    which ``security.allow_lazy_installs`` permits) reads that permission again under the lock: it may have
    been turned off while this one waited, and the policy at install time is the one that counts. ``None``:
    refused for that reason, which says nothing about another home."""
    from hermes_cli.default_plugins import installer_lock
    try:
        with installer_lock(wait):
            if _installed_for_good(home, feature.plugin):
                logger.info("%s: the '%s' plugin was installed for %s by another Hermes process meanwhile",
                            feature.label, feature.plugin, home)
                _record_installed(home, feature)
                # Loaded here as this process's own install would load it (its platform starts in this start).
                from hermes_cli.plugins_activation import activate_plugin_now
                activate_plugin_now(feature.plugin)
                return True
            # Rechecked under the lock: the default installer may have placed this plugin while we waited and the
            # user removed it since; its one automatic install is spent, so a removal stays a removal.
            if _marked(_read_config(home), _DEFAULT_INSTALLED_KEY, feature):
                logger.info("%s: the '%s' plugin was installed for %s by the default installer and since removed; "
                            "not reinstalling it", feature.label, feature.plugin, home)
                return False
            if gated and not _home_allows_lazy_installs(home):
                say(_lazy_installs_off_line(home, feature, process_env=process_env))
                return None
            return _install_locked(home, feature, install=install, say=say, process_env=process_env)
    except TimeoutError:  # never stamped a failure: nothing was tried
        from hermes_cli.default_plugins import installing_in_background
        if installing_in_background(home, feature.plugin):
            then = ("a running gateway connects it once it is ready (no restart needed)" if feature.platform
                    else "new sessions pick it up once it lands")
            say(_noticed(f"  ℹ {feature.label}: the '{feature.plugin}' plugin is being installed in the background "
                         f"now; {then}.", home, feature, process_env))
            return False
        say(_noticed(f"  ⚠ {feature.label}: another Hermes process is still installing plugins, so the "
                     f"'{feature.plugin}' plugin was not installed now. Hermes retries at the next start; "
                     f"`{_install_command(feature.plugin, home)}` installs it now.", home, feature, process_env))
        return False


def _install_locked(home: Path, feature: LeftCoreFeature, *, install: Callable[[str], dict],
                    say: Callable[[str], None], process_env: bool) -> bool:
    marker = _installing(home, feature.plugin)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    try:
        result = install(feature.plugin)
    except Exception as exc:  # health: allow BLE001 -- network, uv, kill list: reported to the user, never raised
        result = {"ok": False, "error": str(exc)}
    if not result.get("ok") and plugin_present(feature.plugin, home):  # owed, not installed: the next attempt
        _placed(home, feature.plugin).parent.mkdir(parents=True, exist_ok=True)  # enables this tree
        _placed(home, feature.plugin).touch()
    marker.unlink(missing_ok=True)  # the install returned: a refused tree's placed marker now governs
    default = _ships_by_default(feature)
    if result.get("ok"):
        from hermes_cli.default_plugins import forget_unfinished
        _placed(home, feature.plugin).unlink(missing_ok=True)
        forget_unfinished(home, feature.plugin)  # under the installer lock: an interrupted default install of it is done
        _record_installed(home, feature)
        if result.get("kept_disabled"):
            say(_noticed(f"  ⚠ {feature.label}: installed the '{feature.plugin}' plugin from the catalog "
                         f"({feature.unchanged}), but {kept_off_sentence(feature.plugin, home)}",
                         home, feature, process_env))
            return True
        if feature.platform and _host_isolated(home):  # installed, but not serving: no success line
            say(_noticed(f"  ⚠ {feature.label} moved out of core into the '{feature.plugin}' plugin, which is now "
                         f"installed ({feature.unchanged}) but off.", home, feature, process_env))
            return True
        done = _noticed(f"  ✓ Installed the '{feature.plugin}' plugin from the catalog for {feature.label}, which this "
                     f"profile is set up for ({feature.unchanged})." if default else
                     f"  ✓ {feature.label} moved out of core — installed the '{feature.plugin}' plugin from the "
                     f"catalog ({feature.unchanged}).", home, feature, process_env)
        say(RoutineNotice(done) if feature.platform else done)  # another row's line can name a step to take
        return True
    if not result.get("raced"):  # an enable that only lost to other selection writers waits out no backoff
        _note_failure(home, feature.plugin)
    error = _first_cause(str(result.get("error") or ""))
    subject = (f"{feature.label} is set up in this profile, but its" if default
               else f"{feature.label} moved out of core and its")
    say(_noticed(f"  ⚠ {subject} '{feature.plugin}' plugin could not be installed automatically: {error}. "
                 f"Hermes retries automatically, waiting longer after each failure; "
                 f"`{_install_command(feature.plugin, home)}` installs it now." if feature.platform else
                 f"  ⚠ {subject} '{feature.plugin}' plugin could not be installed automatically: {error}. "
                 f"Run `{_install_command(feature.plugin, home)}`.", home, feature, process_env))
    return False


def migrate_home(home: Path, *, install: Callable[[str], dict], say: Callable[[str], None] = print,
                 process_env: bool = False) -> list[str]:
    """Install every left-core plugin *home* uses and lacks. Returns installed plugin names; never raises."""
    installed = []
    for feature in _pending(home, say=say, process_env=process_env):
        if _install_one(home, feature, install=install, say=say, process_env=process_env):
            installed.append(feature.plugin)
    return installed


def migrate_all_homes(*, say: Callable[[str], None] = print) -> list[str]:
    """``hermes update`` hook: every profile home sharing this venv. Grouped by plugin and each home's
    unattended consent like the memory migration: homes of one group share dependency answers, and a
    failure names the rest of its group in one line instead of failing them one by one."""
    from hermes_cli.plugins_cmd_install import shared_dependency_answers
    from hermes_constants import get_routing_process_hermes_home, hermes_home_key
    from pm.plugins_state import dependency_homes

    def labelled(home: Path) -> Callable[[str], None]:
        return lambda message: say(f"  [{_home_label(home)}] {message.lstrip()}")

    def launched(home: Path) -> bool:  # this process's env (a shell export) is the launch home's, as at start
        return hermes_home_key(home) == hermes_home_key(get_routing_process_hermes_home())

    pending: dict[tuple[str, bool], tuple[LeftCoreFeature, list[Path]]] = {}
    for home in dependency_homes():
        try:
            features = _pending(home, say=labelled(home), process_env=launched(home))
            if features and not _interactive() and not _home_allows_lazy_installs(home):
                for feature in features:
                    labelled(home)(_lazy_installs_off_line(home, feature, process_env=launched(home)))
                continue
            consent = bool(features) and _home_consent(home)
        except Exception as exc:
            logger.debug("left-core migration skipped for %s: %s", home, exc)
            continue
        for feature in features:
            pending.setdefault((feature.plugin, consent), (feature, []))[1].append(home)

    installed: list[str] = []
    try:
        for feature, homes in pending.values():
            if len(homes) > 1 and _interactive():
                say(f"  {feature.label} is used in {len(homes)} profiles "
                    f"({', '.join(_home_label(h) for h in homes)}); your answers to its dependency "
                    f"questions apply to all of them.")
            with shared_dependency_answers():
                for index, home in enumerate(homes):
                    placed = _install_one(home, feature, install=_install_into(home), say=labelled(home),
                                          process_env=launched(home), gated=not _interactive())
                    if placed:
                        installed.append(feature.plugin)
                        continue
                    if placed is None or _marked(_read_config(home), _DEFAULT_INSTALLED_KEY, feature):
                        continue  # refused by this home's policy, or removed since the default installer placed it
                    rest = homes[index + 1:]
                    if rest:
                        say(f"  ⚠ The '{feature.plugin}' plugin was not installed for "
                            f"{', '.join(_home_label(h) for h in rest)} either. Run "
                            + ", ".join(f"`{_install_command(feature.plugin, h)}`" for h in rest) + ".")
                    break
    except KeyboardInterrupt:
        say("  ⚠ Plugin migration cancelled. Profiles already migrated keep their plugin; run "
            "`hermes plugins install <name>` (with `-p <profile>`) for the rest.")
    return installed


def _gateway_serves(home: Path) -> bool:
    """A live gateway serves *home*: it loaded its platforms before this agent-start install."""
    try:
        from gateway.status import resolve_gateway_liveness
        return resolve_gateway_liveness(profile_dir=home, use_cache=False).running
    except Exception:
        return False


def settings_fingerprint(home: Path) -> str:
    """Digest of *home*'s ``.env`` and its config layer's cache signature (``config_backend``: a remote layer
    changes with no local file change, a same-tick rewrite of a local file still counts). A
    process that already tried this home tries again once it changed (credentials added while it runs)."""
    import hashlib
    from hermes_cli.config_backend import config_cache_version_or_none
    digest = hashlib.sha256(repr(config_cache_version_or_none(home / "config.yaml")).encode())
    try:
        digest.update((home / ".env").read_bytes())
    except OSError:
        pass
    return digest.hexdigest()


def _running_gateway_serves(home: Path, platform: str, *, wait: float = 10.0) -> bool:
    """Ask the gateway serving *home* to load the plugin just installed (``reload-plugins``), then whether it
    reports *platform* among its adapters within *wait* seconds: only then does a restart apply to nothing."""
    import time
    from gateway.status import multiplexer_liveness_for_profile, profile_platforms_from_multiplexer, read_runtime_status
    from hermes_cli.plugins_activation import reload_running_gateway
    from hermes_constants import profile_name_for_home
    reload_running_gateway()
    deadline = time.monotonic() + wait
    while True:
        own = (read_runtime_status(home / "gateway_state.json") or {}).get("platforms") or {}
        served = multiplexer_liveness_for_profile(home)
        mux = profile_platforms_from_multiplexer(served[1], profile_name_for_home(home) or "") if served else {}
        if platform in own or platform in mux:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.5)


def recover_at_startup(*, say: Optional[Callable[[str], None]] = None, gateway_start: bool = False) -> list[str]:
    """Agent/gateway start hook for the active home: one attempt per process per home and
    :func:`settings_fingerprint`. With *say* (a
    terminal's sink) outcomes are delivered now, together with any an earlier attempt or boot maintenance
    (:func:`defer_startup_notice`) kept for this home in any process; without it they are logged and kept in
    the home (:func:`_queue_notice`) for its next turn someone sees (:func:`claim_kept_notices`), in
    whichever process. *gateway_start*: the gateway itself, which needs no restart hint. Returns installed
    plugin names."""
    from agent.safe_worker_policy import worker_config_snapshot
    if _installs_held.get():
        return []
    if worker_config_snapshot() is not None:
        # A frozen safe/ignore-user-config worker never reads the profile's config.yaml and never
        # installs customizations; the owner process runs this migration for the home.
        return []
    from hermes_constants import get_hermes_home, hermes_home_key

    home = Path(get_hermes_home())
    key = hermes_home_key(home)

    delivered: set[str] = set()

    def deliver(message: str) -> None:
        if say is None:
            _queue_notice(home, message)
            return
        if message in delivered:  # a kept copy of what this attempt reports again (allow_lazy_installs off)
            return
        delivered.add(message)
        try:
            say(message)
        except Exception:
            logger.debug("left-core migration notification failed", exc_info=True)

    if say is not None:
        for message in _claim_notices(home):
            deliver(message)
    if key in _attempted and _attempted_with.get(key) == settings_fingerprint(home):
        return []
    _attempted.add(key)
    # A gateway start is the user starting (or restarting) the gateway to serve the platform: it retries
    # inside the failure backoff after one failure, then waits it out and says why (_gateway_retries).
    installed: list[str] = []
    tried: set[str] = set()
    for _ in range(3):
        before = settings_fingerprint(home)
        installed += _attempt(home, deliver=deliver, gateway_start=gateway_start, tried=tried)
        _attempted_with[key] = settings_fingerprint(home)
        if _attempted_with[key] == before:
            break
        # Changed meanwhile: by this attempt's own markers, or by the user while it waited for the installer
        # lock (credentials for another row). A re-pass sees the latter; it never retries a row already tried.
    return installed


def _attempt(home: Path, *, deliver: Callable[[str], None], gateway_start: bool, tried: set[str]) -> list[str]:
    """One :func:`recover_at_startup` pass for *home* over the rows not in *tried* (which it extends);
    outcomes go to *deliver* (and the log)."""

    def report(message: str) -> None:
        text = message.strip()
        logger.warning(text)
        deliver(RoutineNotice(text) if isinstance(message, RoutineNotice) else text)

    try:
        features = _pending(home, say=report, process_env=True, backoff=True, seen=tried,
                            gateway_start=gateway_start)
        if not features:
            return []
        from pm.install import lazy_installs_allowed
        if not lazy_installs_allowed():
            for feature in features:
                report(_lazy_installs_off_line(home, feature, process_env=True))
            return []
        installed = []
        # Agent init cannot answer a dependency prompt: under the CLI the chat input owns the terminal,
        # so the question hangs at "Initializing agent...". Every row shipped in core, so its users
        # already accepted its dependencies (as memory_provider_migration.recover_at_startup does).
        for feature in features:
            if _install_one(home, feature, install=_install_into(home, consent=True), say=report, process_env=True,
                            wait=startup_lock_wait(gateway_start=gateway_start), gated=True):
                installed.append(feature.plugin)
                # A plugin the install kept off (plugins.disabled) is served by no restart: its notice said so.
                if not gateway_start and feature.platform and not _plugin_lists(home, feature.plugin)[1] \
                        and _gateway_serves(home) and not _running_gateway_serves(home, feature.platform):
                    report(f"Restart the gateway (`hermes gateway restart`) so it serves {feature.label}.")
        return installed
    except Exception as exc:  # never take agent/gateway start down
        logger.warning("left-core plugin migration failed: %s", exc, exc_info=True)
        return []


def recover_for_platform(name: Optional[str]) -> None:
    """``hermes send --to <name>``, a platform a left-core plugin ships, in a home that uses it: make that one
    plugin ready in this invocation before the target resolves. Nothing waits for a plugin that is ready or
    disabled (a ready plugin outranks a leftover ``installing`` marker). One the default-plugin child is placing right
    now (its ``installing`` marker) is waited for on
    the installer lock (bounded, :func:`startup_lock_wait`), then rechecked; one still owed (:func:`_pending` for this row
    only: never over a removal) is installed through :func:`_install_one`, which takes the same lock and
    rechecks under it. Starts no adapter (the send resolves its config as before). Outcomes print to stderr,
    an unreadable installer lock included, so ``hermes send --json`` still prints the send's own JSON result."""
    from hermes_constants import get_hermes_home
    feature = _platform_feature(str(name or "").strip().lower())
    home = Path(get_hermes_home())
    if feature is None or _installs_held.get() or not feature_in_use(feature, home, process_env=True):
        return
    if _plugin_lists(home, feature.plugin)[1]:
        return  # disabled: the send's own error says so

    def say(message: str) -> None:
        print(message, file=sys.stderr)
    try:
        _recover_platform_plugin(home, feature, say=say)
    except OSError as exc:  # the shared installer lock or its cache dir is unreadable: the send still answers
        say(f"  ⚠ {feature.label}: could not check on the '{feature.plugin}' plugin install ({exc}); "
            "sending without it.")


def _recover_platform_plugin(home: Path, feature: LeftCoreFeature, *, say: Callable[[str], None]) -> None:
    """:func:`recover_for_platform`'s wait-then-install for one row; ``OSError`` from the installer lock
    propagates to the caller."""
    from hermes_cli.default_plugins import installer_lock, installing_marker
    if installing_marker(home, feature.plugin).exists() and not _installed_for_good(home, feature.plugin):
        try:
            with installer_lock(startup_lock_wait(gateway_start=False)):
                pass  # the lock only says that installer stopped: the recheck below says whether it placed it
        except TimeoutError:
            say("  ⚠ Another Hermes process is installing plugins right now; retry in a minute, once it finishes.")
            return
    if not _pending(home, say=say, process_env=True, backoff=True, rows=(feature,)):
        return  # ready, removed after its install, or backed off
    from pm.install import lazy_installs_allowed
    if not lazy_installs_allowed():
        say(f"  ⚠ {feature.label}: security.allow_lazy_installs is off, so Hermes did not fetch its "
            f"'{feature.plugin}' plugin: run `{_install_command(feature.plugin, home)}`.")
        return
    _install_one(home, feature, install=_install_into(home, consent=True), say=say, process_env=True,
                 wait=startup_lock_wait(gateway_start=False), gated=True)


def recover_for_command(name: Optional[str]) -> None:
    """``hermes <name>`` names a command a left-core plugin registers, and the active home uses that
    feature but lacks the plugin: run :func:`recover_at_startup` now, before plugin commands are
    discovered, so the command it installs runs in this same invocation. A home nothing migrated yet
    (a Docker image swap runs no ``hermes update``) whose only Hermes process is a scheduled
    ``hermes import-agent --sync`` never starts an agent or a gateway to do it."""
    from hermes_constants import get_hermes_home
    home = Path(get_hermes_home())
    if any(name and name in (f.cli, f.command, *f.old_cli) and not plugin_present(f.plugin, home)
           and feature_in_use(f, home) for f in table.LEFT_CORE):
        recover_at_startup(say=lambda message: print(message, file=sys.stderr))
