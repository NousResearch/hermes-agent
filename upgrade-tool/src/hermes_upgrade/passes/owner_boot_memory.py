"""What gateway authority initialization knows before it touches a home's session store.

Shared by every routine of owner-boot: the launch proof, the store's derived owner, and the
compression-lineage SQL the tagged authority code reads through (one copy, so the five routines
cannot drift apart).
"""

import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import PurePath

from hermes_upgrade import RELEASES
from hermes_upgrade.engine.api import HomeView, StepContext
from hermes_upgrade.passes import launch
from hermes_upgrade.passes.api import Member, PassState
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.owner_boot_desktop import desktop_stamp

POLICY_PREFIX = "gateway.local_policy.v1:"
LEGACY_PREFIX = "gateway.local_legacy.v1:"
CHAIN_CAP = 1000
_PROFILE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


@dataclass(frozen=True, slots=True)
class Boot:
    """``state.invocation``: one represented gateway start over this home's store.

    ``served`` is the launch proof: without it no routine of this pass writes. ``owner`` is the
    tagged ``_own_profile_name`` of the store (None: no derivable owner). ``profile_id`` is the
    authority's ``str(home)``, the resolved home directory. ``launch`` says whether this home is the
    serving process's own launch home (its authority has no origin profile) rather than a secondary
    the process serves (v0.22.3:gateway/session_authorities.py:58-62; v1.0.2 :83-87). ``process`` is that
    launch home itself: its store and sessions directory hold the one routing index of every home the
    process serves (v1.0.2:gateway/session.py:945-953). ``desktop`` is the owner a stock Desktop start
    writes into this store before 0.22.1 (owner_boot_desktop). ``swept`` names the slots whose single
    tagged sweep this start already ran; the binding's re-probe must not make it a second one.
    """

    served: bool
    owner: str | None
    profile_id: str
    launch: bool = True
    process: HomeView | None = None
    desktop: str | None = None
    swept: set[str] = field(default_factory=set, compare=False)


@dataclass(frozen=True, slots=True)
class Memory:
    """Nothing is kept between slots: every tagged step re-reads the store."""


type State = PassState[Memory]


# Original: the class (a) gate every routine of the pass tests first.
def served(state: State) -> bool:
    """Whether a represented gateway start initializes this home's authority (class (a) gate)."""
    boot = state.invocation
    return isinstance(boot, Boot) and boot.served


# Original: the home whose process builds this authority; a launch home is its own.
def serving_home(state: State) -> HomeView | None:
    """The launch home of the serving process, None when it is not known."""
    boot = state.invocation
    if not isinstance(boot, Boot) or not boot.served:
        return None
    return state.home if boot.launch else boot.process


# The launch process's HERMES_HOME is the launch home, whose profile suffix strips to the installation
# root (:234), so only "inside the platform default home" (:232) can move the root. The platform default
# is v0.22.1 hermes_constants.py:51-58 under the stock launch environment (account home, no LOCALAPPDATA
# override, no data-directory suffix); nothing outside the home is resolved.
# Supplemental: v1.0.2 hermes_constants.py:73-80,134-148,357-369 (same rule, ``profile_layout_root``).
# Copied from hermes-agent v0.22.1 hermes_constants.py:219-236; changes: stock launch environment.
def default_root(root: str, machine: Machine) -> PurePath:
    here = PurePath(root)
    account = machine.expand_user("~")
    if account is None:
        return here
    native = (
        PurePath(account) / "AppData" / "Local" / "hermes" if machine.family == "win32"
        else PurePath(account) / ".hermes"
    )
    return native if here != native and here.is_relative_to(native) else here


# The pattern is the literal one; v1.0.2 persistence/sqlite/conversation/_store/sessions.py:367-383 uses
# hermes_constants.PROFILE_ID_RE, the same pattern.
# Copied from hermes-agent v0.22.1 hermes_state_sessions.py:332-347; changes: both paths arrive resolved.
def own_profile_name(parent: PurePath, root: PurePath) -> str | None:
    if parent == root:
        return "default"
    is_profile_dir = parent.parent == root / "profiles"
    if is_profile_dir and _PROFILE.fullmatch(parent.name):
        return parent.name
    return None


# The launch resolver decides whether a gateway start is represented (never an assumed default-home
# boot); the store must be the reserved home's own (v0.22.1:gateway/run_runtime.py:44-47,
# v1.0.2:gateway/run_runtime.py:49-55), else no authority is built.
# Original: the invocation value.
def boot(ctx: StepContext, member: Member, machine: Machine) -> Boot:
    home = member.home
    here = home.location("")
    try:
        process = launch.gateway_launch_home(home, ctx.target, homes=ctx.homes, machine=machine)
    except ValueError:  # the resolver needs the complete installation
        process = None
    parent = PurePath(home.location(member.key)).parent
    own = parent == PurePath(here)
    owner = own_profile_name(parent, default_root(ctx.root.location(""), machine))
    return Boot(process is not None and own, owner, here, process is home, process,
                desktop_stamp(ctx, home, owner))


# Original: state-open owns creation; an absent store has no reader.
def store_reader(home: HomeView, key: str) -> sqlite3.Connection | None:
    """A reader of an existing store, None when there is none (state-open owns creation)."""
    return home.store_reader(key) if home.store_exists(key) else None


# Copied from hermes-agent v0.22.3 hermes_state_common.py:84-91; changes: fixed marker names only.
def marker(col: str, name: str) -> str:
    return f"json_extract((CASE WHEN json_valid({col}) THEN {col} ELSE json_object() END), '$.{name}')"


# With v0.22.3 hermes_state_common.py:179-180,236-237. Unchanged through v1.0.2
# persistence/sqlite/_schema_ddl.py:55-71.
# Copied from hermes-agent v0.22.3 hermes_state_common.py:214-220; changes: inlined reason list.
def reset_child_sql(alias: str) -> str:
    return (
        f"{marker(f'{alias}.model_config', '_reset_from')} IS NOT NULL OR EXISTS ("
        f"SELECT 1 FROM sessions p WHERE p.id = {alias}.parent_session_id AND p.end_reason IN ("
        "'session_reset', 'session_switch', 'idle', 'daily', 'suspended', 'resume_pending_expired')"
        f" AND {alias}.session_key IS NOT NULL AND {alias}.session_key != ''"
        f" AND {alias}.session_key = p.session_key)"
    )


# The window is v0.22.3 hermes_cli/timefmt.py:18-19.
# Copied from hermes-agent v0.22.3 hermes_state_common.py:250-274; changes: inlined window constants.
def last_active(alias: str) -> str:
    window = "BETWEEN 0.0 AND 4200000000.0"
    message = (
        "(SELECT MAX(_act_m.timestamp) FROM messages _act_m INDEXED BY idx_messages_session"
        f" WHERE _act_m.session_id = {alias}.id AND _act_m.timestamp {window})"
    )
    return (
        f"COALESCE((SELECT MAX(_act_v.v) FROM (SELECT {alias}.last_activity_at AS v UNION ALL "
        f"SELECT {message}) _act_v WHERE _act_v.v {window}), "
        f"(SELECT _win.v FROM (SELECT {alias}.started_at AS v) _win WHERE _win.v {window}))"
    )


# Copied from hermes-agent v0.22.3 hermes_state_common.py:223-231; changes: none (formatting).
def non_continuation_child_sql(child: str = "", parent: str = "?") -> str:
    return "".join(
        f"  AND COALESCE({marker(f'{child}model_config', name)}, '') != {parent}\n"
        for name in ("_branched_from", "_delegate_from", "_reset_from")
    ) + f"  AND COALESCE({child}source, '') != 'tool'\n"


# Copied from hermes-agent v0.23.6 persistence/sqlite/conversation/_store/compression.py:31-36 and
# _store/sql_common.py:143-146; changes: joined into one clause.
_SUBAGENT_CHILD_CLAUSE = (
    "AND NOT (NOT ((COALESCE(parent.created_source, '') = 'subagent'"
    " OR COALESCE(parent.source, '') = 'subagent'"
    f" OR COALESCE({marker('parent.model_config', '_delegate_from')}, '') <> '')"
    f" AND {marker('parent.model_config', '_chat_adopted')} IS NULL)"
    f" AND ((COALESCE({marker('child.model_config', '_delegate_from')}, '') <> ''"
    " OR COALESCE(child.created_source, '') = 'subagent')"
    f" AND {marker('child.model_config', '_reset_from')} IS NULL"
    f" AND {marker('child.model_config', '_chat_adopted')} IS NULL))"
)


# The worker guard of v0.23.6 persistence/sqlite/conversation/_store/compression.py:36-58 is selected
# by the caller's variant.
# Copied from hermes-agent v0.22.3 hermes_state_compression.py:30-50; changes: optional worker guard.
def chain_step_sql(*, worker_guard: bool) -> str:
    return f"""
        SELECT child.id
        FROM sessions parent
        JOIN sessions child ON child.parent_session_id = parent.id
        WHERE parent.id = ?
          AND parent.end_reason = 'compression'
          AND {marker('child.model_config', '_branched_from')} IS NULL
          AND {marker('child.model_config', '_delegate_from')} IS NULL
          AND NOT ({reset_child_sql('child')})
          AND COALESCE(child.source, '') != 'tool'
          {_SUBAGENT_CHILD_CLAUSE if worker_guard else ''}
        ORDER BY
          CASE
            WHEN child.end_reason = 'compression' THEN 0
            WHEN child.ended_at IS NULL THEN 1
            ELSE 2
          END,
          {last_active('child')} DESC,
          child.started_at DESC,
          child.id DESC
        LIMIT 1
    """


# Copied from hermes-agent v0.22.3 hermes_state_compression.py:90-106; changes: takes the step SQL.
def walk_chain(db: sqlite3.Connection, session_id: str, step_sql: str) -> list[str]:
    current = session_id
    chain = [current] if current else []
    seen = set(chain)
    for _ in range(CHAIN_CAP):
        row = db.execute(step_sql, (current,)).fetchone()
        child_id = row[0] if row is not None else None
        if not child_id or child_id in seen:
            return chain
        seen.add(child_id)
        current = child_id
        chain.append(child_id)
    return chain


# Copied from hermes-agent v0.22.6 gateway/config.py:217-241; changes: the values only, as a set.
# Changes of the enumeration in data order: v0.23.1 gateway/config.py:217-240 drops ``yuanbao``;
# v0.23.6 gateway/config.py:247-265 drops dingtalk, feishu, wecom, wecom_callback, weixin and qqbot.
# Unchanged at every other target through v1.0.2 gateway/config.py:247-265.
_ENUM_0_22_6 = frozenset({
    "local", "telegram", "discord", "whatsapp", "whatsapp_cloud", "slack", "signal", "mattermost", "matrix",
    "email", "sms", "dingtalk", "api_server", "webhook", "msgraph_webhook", "feishu", "wecom",
    "wecom_callback", "weixin", "bluebubbles", "qqbot", "yuanbao", "relay",
})
# Copied from hermes-agent v0.22.6 plugins/platforms/*/{__init__.py,plugin.yaml}; changes: the directory
# names ``Platform._scan_bundled_plugin_platforms`` (v0.22.6 gateway/config.py:279-298) accepts, as a set.
# Every manifest ``name:`` is ``<directory>-platform`` at every tag from v0.22.6 through v1.0.2.
_BUNDLED_0_22_6 = frozenset({
    "a2a", "bluebubbles", "buzz", "dingtalk", "discord", "email", "feishu", "google_chat", "irc", "line",
    "matrix", "mattermost", "ntfy", "photon", "qqbot", "raft", "signal", "simplex", "slack", "sms", "teams",
    "telegram", "wecom", "weixin", "whatsapp", "whatsapp_cloud", "yuanbao",
})
_LEFT_0_23_1 = frozenset({"yuanbao"})
_LEFT_0_23_6 = frozenset({"dingtalk", "feishu", "wecom", "wecom_callback", "weixin", "qqbot"})
_NOT_MESSAGING = frozenset({"local", "api_server"})
# Sources Hermes itself writes that never name a platform. ``a2a`` and ``webhook`` are platforms of the
# vocabulary above; ``homeassistant`` is a platform that left core and a plugin can register again.
# Copied from hermes-agent v1.0.2 persistence/authority/vocabulary.py:39-47; changes: those three left out.
_INTERNAL = frozenset({
    "cli", "tui", "gui", "desktop", "oneshot", "tool", "acp", "cron", "subagent", "kanban", "bot_room",
    "import", "recovered", "curator", "batch", "webui", "unknown",
})


# Original: the tagged vocabulary of one target: enumeration values and bundled platform directories.
def _vocabulary(target: str) -> tuple[frozenset[str], frozenset[str]]:
    at = RELEASES.index(target)
    if at < RELEASES.index("0.22.6"):
        raise ValueError(f"no messaging lane vocabulary before 0.22.6: {target}")
    left = frozenset()
    if at >= RELEASES.index("0.23.1"):
        left |= _LEFT_0_23_1
    if at >= RELEASES.index("0.23.6"):
        left |= _LEFT_0_23_6
    return _ENUM_0_22_6 - left, _BUNDLED_0_22_6 - left


# The registry holds the bundled registrations only (MACHINE-FACTS.md ``python_entry_points``, stock);
# no alias of a lane is dropped because every alias resolves to a messaging member. First form:
# v0.23.3 gateway/session_local_recovery.py:441-448.
# Copied from hermes-agent v1.0.2 gateway/session_local_recovery.py:516-523; changes: stock registry.
def lane_labels(target: str) -> frozenset[str]:
    """Every exact source label that names a messaging lane at the target (the 0.23.3 set form)."""
    enum, bundled = _vocabulary(target)
    return (enum - _NOT_MESSAGING) | bundled | frozenset(f"{name}-platform" for name in bundled)


# With ``Platform._missing_`` (v0.22.6 gateway/config.py:245-267; v0.23.6 :268-293 with the retired keys of
# hermes_cli/left_core_migration/hints.py:160-165). Beyond the enumeration and the bundled directories the
# answer is ``platform_registry.is_registered``: a plugin that loaded and registered the name in that
# process. An installed manifest does not prove that and its absence is not stored evidence of the opposite,
# so any other label is unresolved (never written on, reported as G09), whether an earlier release shipped
# the platform or none ever did. Only the sources Hermes writes for itself are known to be no lane.
# Copied from hermes-agent v0.22.6 gateway/session_route_recovery.py:32-39; changes: three-valued.
def messaging_lane(label: object, target: str) -> bool | None:
    """``_messaging_platform(label) is not None``: True, False, or None when registration is unresolved."""
    if not isinstance(label, str) or not label.strip():
        return False
    value = label.strip().lower()
    if value in _NOT_MESSAGING:
        return False
    if value in lane_labels(target):
        return True
    return False if value in _INTERNAL else None
