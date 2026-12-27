"""Bind a runtime scope and the profile state derived from it.

The value types and the state slot live in ``hermes_scope`` (stdlib-only). This module is the one
place that turns a scope into profile state: the ``HERMES_HOME`` override, the secret scope and
the terminal policy, installed as ONE change to the scope state so they cannot describe different
profiles. Code that needs another profile's state uses :func:`bind_profile_scope`, not the legacy
setters (``set_hermes_home_override``, ``set_secret_scope``, ``install_profile_terminal_scope``);
code-health rule HX016 blocks new direct calls to them outside this module. With a scope bound
those setters cannot split it: a call that names another profile rebinds the whole scope
(:func:`legacy_switch`) on a local install and refuses in a hosted scope.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional

from hermes_scope import (
    LOCAL_OWNER,
    LOCAL_TENANT,
    BoundSecrets,
    Fence,
    Scope,
    ScopeSwitchRefused,
    StateToken,
    TurnScope,
    carry,
    current_scope,
    current_state,
    push_state,
)
from hermes_cli.profile_env import is_process_home

if TYPE_CHECKING:
    from hermes_cli.config_store import ConfigStore
    from hermes_cli.home_layout import HomeLayout, ProfileState
    from hermes_cli.secret_snapshot import ProfileSecretSnapshot
    from terminal_backends.terminal_scope import DeferredTerminalPolicy

__all__ = [
    "Profile", "bind_profile_scope", "bind_state", "bind_terminal_policy", "bind_turn", "carry",
    "claim_fence", "legacy_switch", "scope_for_profile",
]


def _same_home(a: str | Path, b: str | Path) -> bool:
    from hermes_constants import hermes_home_key
    return hermes_home_key(a) == hermes_home_key(b)


def _identity(scope: Scope) -> tuple[Any, ...]:
    return scope.tenant, scope.agent, scope.actor, scope.owner, scope.can_administer


def _refuse_inside_hosted(what: str, *, unless: Scope | None = None) -> None:
    """Refuse inside a hosted scope, unless *unless* is the same tenant, agent, actor, owner and
    administration right (a turn of it): a hosted activity cannot change whom it acts for or what
    it may do."""
    current = current_scope()
    if current is None or current.is_local:
        return
    if unless is not None and _identity(unless) == _identity(current):
        return
    raise ScopeSwitchRefused(
        f"{what} inside a hosted scope (tenant={current.tenant!r}, agent={current.agent!r}); "
        "a hosted activity's agent is fixed by its signed inbound frame")


def scope_for_profile(home: str | Path) -> Scope:
    """The scope a local activity for profile *home* runs under.

    Re-entering the bound profile returns the bound scope, so a turn's session, turn id and fence
    survive the nested profile binds the gateway makes inside a turn. The actor is the bound
    scope's, else the local owner (a local install has one person), and owns the agent. Raises
    :class:`~hermes_scope.ScopeSwitchRefused` inside a hosted scope."""
    _refuse_inside_hosted("a local profile bind")
    current = current_scope()
    if current is not None and _same_home(current.agent, home):
        return current
    return Scope(LOCAL_TENANT, str(home), current.actor if current is not None else LOCAL_OWNER)


def bind_state(
    scope: Scope,
    *,
    secrets: Optional[Mapping[str, str]] = None,
    hydrate_secrets: bool = True,
    stamp_home: bool = True,
    env_overlay: Optional[dict[str, str]] = None,
    home_override: bool = True,
    terminal: bool = True,
    terminal_policy: Any = None,
    defer_terminal: bool = False,
) -> StateToken:
    """Bind *scope* and the profile state derived from its home as one change; return its token
    (``reset()`` or use it as a context manager).

    A hosted scope binds the scope with no home, secrets or terminal policy: its state lives
    behind the storage ports, not in a directory. For a local scope: the home override names the
    agent's home; the secret scope is *secrets*, or ``owner_secret_scope`` (the launch home's
    frozen env plus ``.env``, any other home's own files) with external sources hydrated first
    unless ``hydrate_secrets=False``, stamped with the home unless ``stamp_home=False`` (unstamped marks the process's own profile); the terminal policy
    is built from the profile's config over *env_overlay* (the refusal scope if it cannot be
    read), or *terminal_policy* when the caller already built it off the event loop
    (``terminal_backends.terminal_scope.prepare_profile_terminal_scope``), or built on its first read with
    ``defer_terminal=True`` (a legacy setter's switch: see ``DeferredTerminalPolicy``). ``home_override=False`` /
    ``terminal=False`` keep that piece as currently bound, for the
    one host that deliberately binds less (a single-profile launch turn keeps a routed request's
    home override, as it always has). The kept value is copied into this bind, so the bind is whole
    on its own: removing the earlier change it was copied from cannot take the piece away. Every
    piece is computed before anything is installed, so a failure leaves nothing bound.

    Inside a hosted scope, only a bind of the same tenant, agent, actor, owner and administration
    right is allowed; anything else raises :class:`~hermes_scope.ScopeSwitchRefused`. Inside a
    hosted turn such a bind keeps the bound turn, so its session, turn id and fence survive; a
    newer turn (a :class:`~hermes_scope.TurnScope`) is bound as given."""
    _refuse_inside_hosted("a bind of another scope", unless=scope)
    current = current_scope()
    if isinstance(current, TurnScope) and not current.is_local and not isinstance(scope, TurnScope):
        scope = current
    home = scope.home()
    if home is None:
        return push_state(scope=scope, home=None, secrets=None, terminal=None)
    from terminal_backends.terminal_scope import prepare_profile_terminal_scope
    from tui_gateway.launch_profile_policy import owner_secret_scope

    # On the event loop, inside a body that prepared this home off it (``agent.prepared_scopes``),
    # the pieces left unbuilt here are bound from that record instead of re-reading files (#153063).
    fill_terminal = terminal_policy is None and terminal and not defer_terminal and env_overlay is None
    if secrets is None or fill_terminal:
        from agent.prepared_scopes import prepared_for
        prepared = prepared_for(home) or (secrets, terminal_policy)
        secrets = prepared[0] if secrets is None else secrets
        terminal_policy = prepared[1] if fill_terminal else terminal_policy
    if secrets is None:
        # Built under the target's home, as main's per-turn loader did: hydration reads the
        # profile's ``secrets:`` config through ``get_hermes_home()``, which would otherwise still
        # name whichever profile is bound now. Only the home moves, for these reads alone.
        with push_state(home=home):
            if hydrate_secrets:
                from hermes_cli.env_loader import hydrate_profile_secret_sources
                hydrate_profile_secret_sources(Path(home))
            secrets = owner_secret_scope(Path(home))
    kept = current_state()
    bound_secrets = BoundSecrets(secrets, home if stamp_home else None)
    if terminal_policy is not None:
        policy = terminal_policy
    elif terminal and defer_terminal:
        from terminal_backends.terminal_scope import DeferredTerminalPolicy
        overlay = dict(env_overlay) if env_overlay is not None else None  # the bind's value, not the caller's dict
        policy = DeferredTerminalPolicy(lambda: prepare_profile_terminal_scope(Path(home), env_overlay=overlay))
    elif terminal:
        # Under the target's home and secrets: a managed ``${VAR}`` in ``terminal:`` resolves
        # against the profile being bound, never the one bound now or the launch environment.
        with push_state(home=home, secrets=bound_secrets):
            policy = prepare_profile_terminal_scope(Path(home), env_overlay=env_overlay)
    else:
        policy = kept.terminal
    return push_state(scope=scope, home=home if home_override else kept.home,
                      secrets=bound_secrets, terminal=policy)


def _bind_whole_profile(
    scope: Scope, *, secrets: Optional[Mapping[str, str]] = None, hydrate_secrets: bool = True,
    env_overlay: Optional[dict[str, str]] = None, defer_terminal: bool = False,
) -> StateToken:
    """Home, secrets and terminal policy for local *scope*, together. The process's own home keeps
    its launch semantics (environment over ``.env``, the frozen launch ``TERMINAL_*`` overlay,
    unstamped), so systemd / ``op run`` injection still resolves; any other home gets its own
    ``.env`` and sources only, stamped as routed. A caller's *env_overlay* replaces the default."""
    if is_process_home(Path(scope.agent)):  # the pinned launch identity, not a mirrored HERMES_HOME
        from tui_gateway.launch_profile_policy import launch_secret_scope, launch_terminal_env
        return bind_state(scope, secrets=launch_secret_scope(Path(scope.agent)) if secrets is None else secrets,
                          stamp_home=False, env_overlay=launch_terminal_env() if env_overlay is None else env_overlay,
                          defer_terminal=defer_terminal)
    return bind_state(scope, secrets=secrets, hydrate_secrets=hydrate_secrets, env_overlay=env_overlay,
                      defer_terminal=defer_terminal)


@contextmanager
def bind_profile_scope(home: str | Path, *, hydrate_secrets: bool = True,
                       defer_terminal: bool = False) -> Iterator[Scope]:
    """Run a body for local profile *home*: home, secrets and terminal policy bound together.

    The replacement for calling the legacy setters directly. A turn inside it is marked with
    :func:`bind_turn`. ``defer_terminal`` is :func:`bind_state`'s. Refuses inside a hosted scope."""
    scope = scope_for_profile(home)
    with _bind_whole_profile(scope, hydrate_secrets=hydrate_secrets, defer_terminal=defer_terminal):
        yield scope


def claim_fence(row: Mapping[str, Any]) -> Fence:
    """The fence of a claimed ``session_admissions`` row: the owner epoch and runtime generation
    the claim stamped on it."""
    return Fence(row["owner_epoch"], row["generation"])


@contextmanager
def bind_turn(session_id: str, turn_id: str, fence: Fence) -> Iterator[Scope | None]:
    """Mark the body as one turn of the bound scope, claimed under *fence*: the scope becomes a
    :class:`~hermes_scope.TurnScope` with the same tenant, agent, actor, owner and administration
    right; nothing else changes. With no scope bound (a single-profile gateway keeps its ambient
    scope) this binds nothing."""
    current = current_scope()
    if current is None:
        yield None
        return
    turn = current.for_turn(session_id, turn_id, fence)
    with push_state(scope=turn):
        yield turn


def legacy_switch(
    home: str | Path | None, *, secrets: Optional[Mapping[str, str]] = None,
    env_overlay: Optional[dict[str, str]] = None,
) -> StateToken | None:
    """What a legacy setter does with a scope bound. ``home=None`` means the process home.

    Returns ``None`` to pass through: no scope is bound, or the call names the bound profile.
    Otherwise, on a local install, binds the whole scope for *home* (keeping the actor) and
    returns its token; the caller's *secrets* win when it passed some, else the profile's own are
    built, not hydrated (a legacy caller that needs external sources hydrates them itself, as it
    always did). In a hosted scope it raises :class:`~hermes_scope.ScopeSwitchRefused`."""
    current = current_scope()
    if current is None:
        return None
    _refuse_inside_hosted("a legacy profile setter tried to switch profiles")
    from hermes_constants import get_process_hermes_home
    target = home if home is not None else get_process_hermes_home()
    if _same_home(current.agent, target):
        return None
    # The policy is built on first read: most legacy callers only redirect file paths, and one that
    # is part of the target's first config load must not read that config here.
    return _bind_whole_profile(Scope(LOCAL_TENANT, str(target), current.actor), secrets=secrets,
                               hydrate_secrets=False, env_overlay=env_overlay, defer_terminal=True)


def owns_bound_scope(home: str | Path | None) -> bool:
    """Whether *home* is the bound local scope's agent (a raw terminal policy's declared owner)."""
    current = current_scope()
    return current is not None and current.is_local and home is not None and _same_home(current.agent, home)


def bind_terminal_policy(policy: Mapping[str, str] | DeferredTerminalPolicy, *, profile_home: str | Path | None) -> StateToken:
    """Run under *policy*, a terminal policy owned by *profile_home* (a session's frozen policy, or one
    built from a profile's config); returns its token. With no scope bound it just installs the
    policy. Inside a bound scope the policy must belong to the bound agent: anything else raises
    :class:`~hermes_scope.ScopeSwitchRefused`, since the scope's home and secrets would stay behind
    with another profile's backend. To run under another profile's policy, bind that profile."""
    from terminal_backends.terminal_scope import DeferredTerminalPolicy, set_terminal_scope
    deferred = isinstance(policy, DeferredTerminalPolicy)  # built, or refused, on the first terminal read
    return set_terminal_scope(policy if deferred else dict(policy), profile_home=profile_home)


@dataclass(frozen=True, slots=True)
class Profile:
    """Unified owner for one local Hermes profile (#151791 Step 11).

    Composes :class:`~hermes_cli.home_layout.HomeLayout` (paths & lifecycle state),
    :class:`~hermes_cli.config_store.ConfigStore` (config reads & atomic key-level writes),
    :class:`~hermes_cli.secret_snapshot.ProfileSecretSnapshot` (layered secret resolution),
    and :func:`bind_profile_scope` (runtime binding for the process or a routed gateway turn).
    """

    name: str
    layout: HomeLayout
    config: ConfigStore

    @property
    def home(self) -> Path:
        return self.layout.home

    @classmethod
    def for_home(cls, home: str | Path) -> Profile:
        from hermes_cli.config_store import ConfigStore
        from hermes_cli.home_layout import HomeLayout
        from hermes_constants import profile_name_for_home

        layout = HomeLayout.for_home(home)
        return cls(
            name=profile_name_for_home(layout.home) or "default",
            layout=layout,
            config=ConfigStore.for_home(layout.home),
        )

    @classmethod
    def for_name(cls, name: str, *, root: str | Path | None = None) -> Profile:
        from hermes_cli.config_store import ConfigStore
        from hermes_cli.home_layout import HomeLayout
        from hermes_cli.profiles import normalize_profile_name

        canonical = normalize_profile_name(name)
        layout = HomeLayout.for_profile(canonical, root=root)
        return cls(name=canonical, layout=layout, config=ConfigStore.for_home(layout.home))

    @classmethod
    def current(cls) -> Profile:
        """The currently bound local profile, or the active ``get_hermes_home()`` when unbound."""
        _refuse_inside_hosted("Profile.current()")
        scope = current_scope()
        if scope is not None and (home := scope.home()) is not None:
            return cls.for_home(home)
        from hermes_constants import get_hermes_home

        return cls.for_home(get_hermes_home())

    def state(self) -> ProfileState:
        return self.layout.profile_state()

    def is_live(self) -> bool:
        from hermes_cli.home_layout import ProfileState

        return self.state() is ProfileState.LIVE

    def secrets(
        self,
        *,
        process_home: Optional[bool] = None,
        template_env: Optional[dict[str, str]] = None,
        launch_env: Optional[Mapping[str, str]] = None,
    ) -> ProfileSecretSnapshot:
        from hermes_cli.secret_snapshot import build_profile_secret_snapshot

        return build_profile_secret_snapshot(
            self.home,
            process_home=process_home,
            template_env=template_env,
            launch_env=launch_env,
        )

    def scope(self) -> Scope:
        return scope_for_profile(self.home)

    @contextmanager
    def bind(self, *, hydrate_secrets: bool = True) -> Iterator[Scope]:
        with bind_profile_scope(self.home, hydrate_secrets=hydrate_secrets) as bound:
            yield bound
