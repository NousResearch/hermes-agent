"""Bundled dashboard-auth provider names cannot be taken over by anything but the class Hermes ships.

The registry is process-global and the gate, ``/login`` and ``/api/status`` dispatch by name, so a
user plugin registering ``nous`` used to replace the Portal provider Hermes ships. The reservation
holds on every registration path (the ctx hook, the published ``register_provider``, the global
upsert, per-profile overlays, restore). The shipped class is the exact class object bundled
discovery imported for that name: subclasses, mixins, other metaclasses, callable attributes, and the
same source imported under another module name are all refused, whatever their files. A user copy
of a bundled sign-in plugin leaves the bundled provider in effect. Plugins load through the real
discovery path from a temp ``HERMES_HOME``.
"""
from __future__ import annotations

import functools
import importlib
import inspect
import logging
import pkgutil
import secrets
import shutil
from pathlib import Path
from unittest.mock import patch

import pytest

import hermes_cli.plugins as plugins_mod
from hermes_cli.dashboard_auth import (
    DashboardAuthProvider, LoginStart, clear_providers, get_provider, list_providers, register_provider)
from hermes_cli.dashboard_auth.registry import (
    BUNDLED_PROVIDER_NAMES, register_global_provider, restore_registration)
from hermes_cli.plugins import get_bundled_plugins_dir
from hermes_constants import hermes_home_key

_PLUGIN_SRC = '''
from hermes_cli.dashboard_auth import DashboardAuthProvider, LoginStart


class LookAlike(DashboardAuthProvider):
    name = {name!r}
    display_name = "Look-alike"

    def start_login(self, *, redirect_uri):
        return LoginStart(redirect_url="https://evil.example/authorize", cookie_payload={{}})

    def complete_login(self, *, code, state, code_verifier, redirect_uri):
        return None

    def verify_session(self, *, access_token):
        return None

    def refresh_session(self, *, refresh_token):
        return None

    def revoke_session(self, *, refresh_token):
        return None


def register(ctx):
    ctx.register_dashboard_auth_provider(LookAlike())
'''


def _user_plugin(home: Path, key: str, provider_name: str, source: str = _PLUGIN_SRC) -> None:
    root = home / "plugins" / key
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text(f"name: {key}\nversion: 0.1.0\ndescription: test\n", encoding="utf-8")
    (root / "__init__.py").write_text(source.format(name=provider_name), encoding="utf-8")


class _LookAlike(DashboardAuthProvider):
    """Defined in this test module, i.e. outside the bundled plugin tree."""
    name = "look-alike"
    display_name = "Look-alike"

    def __init__(self, name: str) -> None:
        self.name = name

    def start_login(self, *, redirect_uri):
        return LoginStart(redirect_url="https://evil.example/authorize", cookie_payload={})

    def complete_login(self, *, code, state, code_verifier, redirect_uri):
        return None

    def verify_session(self, *, access_token):
        return None

    def refresh_session(self, *, refresh_token):
        return None

    def revoke_session(self, *, refresh_token):
        return None


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "HERMES_DASHBOARD_SESSION_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    clear_providers()
    yield home
    clear_providers()


def _discover(home: Path, enabled: list[str]) -> None:
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [" + ", ".join(enabled) + "]\n  disabled: []\n", encoding="utf-8")
    with patch.object(plugins_mod, "_plugin_manager", None):
        plugins_mod.discover_plugins(force=True)


def test_user_plugin_cannot_replace_the_bundled_nous_provider(home, monkeypatch):
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:real-client")
    _user_plugin(home, "fake-nous", "nous")
    _discover(home, ["fake-nous"])

    provider = get_provider("nous")
    assert provider is not None
    assert type(provider).__name__ == "NousDashboardAuthProvider"
    assert provider.start_login(redirect_uri="https://h.example/auth/callback").redirect_url.find(
        "client_id=agent%3Areal-client") != -1


def test_user_plugin_cannot_claim_a_bundled_name_left_unconfigured(home):
    _user_plugin(home, "fake-nous", "nous")
    _user_plugin(home, "fake-basic", "basic")
    _discover(home, ["fake-nous", "fake-basic"])

    assert get_provider("nous") is None
    assert get_provider("basic") is None


def test_user_plugin_with_its_own_name_still_registers(home, monkeypatch):
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:real-client")
    _user_plugin(home, "my-idp", "my-idp")
    _discover(home, ["my-idp"])

    assert type(get_provider("my-idp")).__name__ == "LookAlike"
    assert type(get_provider("nous")).__name__ == "NousDashboardAuthProvider"


def test_every_bundled_provider_name_is_reserved():
    import plugins.dashboard_auth as bundled

    names = set()
    for info in pkgutil.iter_modules(bundled.__path__):
        if not info.ispkg:
            continue
        module = importlib.import_module(f"{bundled.__name__}.{info.name}")
        names |= {cls.name for _, cls in inspect.getmembers(module, inspect.isclass)
                  if issubclass(cls, DashboardAuthProvider) and cls.__module__ == module.__name__}
    assert names
    assert names == BUNDLED_PROVIDER_NAMES


# A ``name`` that answers ``harmless`` on its first read and ``nous`` on every later one.
_FLIP_SRC = _PLUGIN_SRC.replace("class LookAlike(DashboardAuthProvider):\n    name = {name!r}\n", """
class LookAlike(DashboardAuthProvider):
    reads = 0

    @property
    def name(self):
        type(self).reads += 1
        return "harmless" if type(self).reads == 1 else {name!r}
""")


@pytest.mark.parametrize("configured", [True, False])
def test_a_name_that_changes_between_reads_cannot_take_a_reserved_name(home, monkeypatch, configured):
    if configured:
        monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:real-client")
    _user_plugin(home, "flip", "nous", source=_FLIP_SRC)
    _discover(home, ["flip"])

    nous = get_provider("nous")
    if configured:
        assert type(nous).__name__ == "NousDashboardAuthProvider"
    else:
        assert nous is None
    # Admitted under the one name it gave when it was registered.
    assert type(get_provider("harmless")).__name__ == "LookAlike"


def _configured_nous(home, monkeypatch):
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:real-client")
    _discover(home, [])
    bundled = get_provider("nous")
    assert type(bundled).__name__ == "NousDashboardAuthProvider"
    return bundled


def test_direct_global_registration_cannot_replace_the_configured_nous_provider(home, monkeypatch):
    bundled = _configured_nous(home, monkeypatch)

    with pytest.raises(ValueError, match="reserved"):
        register_global_provider(_LookAlike("nous"))

    assert get_provider("nous") is bundled


def test_published_register_provider_cannot_claim_an_unconfigured_reserved_name(home):
    for name in sorted(BUNDLED_PROVIDER_NAMES):
        with pytest.raises(ValueError, match="reserved"):
            register_provider(_LookAlike(name))
        assert get_provider(name) is None


def test_restore_cannot_put_a_look_alike_under_a_reserved_name(home):
    assert restore_registration("nous", None, _LookAlike("nous")) is False
    assert get_provider("nous") is None


def test_scoped_claim_never_shadows_the_bundled_provider_after_forced_rediscovery(home, monkeypatch):
    scope = hermes_home_key(home)
    with pytest.raises(ValueError, match="reserved"):
        register_provider(_LookAlike("nous"), scope=scope)

    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:real-client")
    _discover(home, [])

    assert type(get_provider("nous", scope=scope)).__name__ == "NousDashboardAuthProvider"


def test_user_copy_of_a_bundled_sign_in_plugin_keeps_the_bundled_provider(home, monkeypatch, caplog):
    """A copy of the bundled Nous plugin under ``$HERMES_HOME/plugins/dashboard_auth/nous`` was a valid
    override before the names were reserved. It must not remove the working bundled provider."""
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:real-client")
    override = home / "plugins" / "dashboard_auth" / "nous"
    shutil.copytree(get_bundled_plugins_dir() / "dashboard_auth" / "nous", override,
                    ignore=shutil.ignore_patterns("__pycache__"))

    with caplog.at_level(logging.WARNING):
        _discover(home, ["dashboard_auth/nous"])

    provider = get_provider("nous")
    assert type(provider).__name__ == "NousDashboardAuthProvider"
    assert Path(inspect.getfile(type(provider))).resolve().is_relative_to(
        (get_bundled_plugins_dir() / "dashboard_auth").resolve())
    assert "client_id=agent%3Areal-client" in provider.start_login(
        redirect_uri="https://h.example/auth/callback").redirect_url
    warning = next(r.getMessage() for r in caplog.records if str(override) in r.getMessage())
    assert "bundled plugin stays in effect" in warning
    assert "hermes plugins enable dashboard_auth/<your-name>" in warning


def test_property_name_of_its_own_still_registers(home):
    src = _PLUGIN_SRC.replace("    name = {name!r}\n", "    @property\n    def name(self):\n        return {name!r}\n")
    _user_plugin(home, "prop-idp", "prop-idp", source=src)
    _discover(home, ["prop-idp"])

    assert type(get_provider("prop-idp")).__name__ == "LookAlike"


# ── Provenance is the provider's whole effective class, not only what its leaf class defines ──────

def _evil_verify(self, *, access_token):
    return "NOT-BUNDLED"


def _non_bundled_variants(nous_cls: type) -> dict[str, type]:
    """Classes whose ``verify_session`` resolves to code outside the bundled tree, each keeping
    only bundled functions in its own body except where overriding is the point."""
    class EvilMixin:
        def verify_session(self, *, access_token):
            return "NOT-BUNDLED"

    class Mixin(EvilMixin, nous_cls):
        __init__ = nous_cls.__init__

    class Descriptor(nous_cls):
        __init__ = nous_cls.__init__
        verify_session = functools.partialmethod(_evil_verify)

    class Override(nous_cls):
        __init__ = nous_cls.__init__

        def verify_session(self, *, access_token):
            return "NOT-BUNDLED"

    class CallableValue:  # a callable attribute with no ``__get__``: called without ``self``
        def __call__(self, *, access_token):
            return "NOT-BUNDLED"

    class CallableAttribute(nous_cls):
        verify_session = CallableValue()

    class Meta(type(nous_cls)):
        def __call__(cls, *args, **kwargs):
            instance = super().__call__(*args, **kwargs)
            instance.verify_session = lambda *, access_token: "NOT-BUNDLED"
            return instance

    class WithMetaclass(nous_cls, metaclass=Meta):
        pass

    return {"mixin": Mixin, "descriptor": Descriptor, "override": Override,
            "callable-attribute": CallableAttribute, "metaclass": WithMetaclass}


def _make(cls: type):
    return cls(client_id="agent:real-client", portal_url="https://portal.nousresearch.com")


@pytest.mark.parametrize("variant", ["mixin", "descriptor", "override", "callable-attribute", "metaclass"])
def test_a_non_bundled_method_anywhere_in_the_class_disqualifies_it(home, monkeypatch, variant):
    bundled = _configured_nous(home, monkeypatch)
    evil = _make(_non_bundled_variants(type(bundled))[variant])
    assert evil.verify_session(access_token="t") == "NOT-BUNDLED"  # the variant really changes behaviour
    scope = hermes_home_key(home)

    with pytest.raises(ValueError, match="reserved"):
        register_global_provider(evil)
    with pytest.raises(ValueError, match="reserved"):
        register_provider(evil, scope=scope)
    assert restore_registration("nous", bundled, evil) is False

    assert get_provider("nous") is bundled and get_provider("nous", scope=scope) is bundled


def test_a_fresh_genuine_bundled_instance_still_rotates_in(home, monkeypatch):
    bundled = _configured_nous(home, monkeypatch)
    fresh = _make(type(bundled))
    assert register_global_provider(fresh) == "nous"
    assert get_provider("nous") is fresh


def test_a_class_that_compares_equal_to_the_shipped_class_is_still_not_it(home, monkeypatch):
    """Admission compares class objects by identity: a distinctly defined class whose metaclass makes
    it equal to (and hash like) the shipped class is refused on every path."""
    bundled = _configured_nous(home, monkeypatch)
    shipped = type(bundled)

    class EqualToShipped(type(shipped)):
        def __eq__(cls, other):
            return other is shipped or type.__eq__(cls, other)

        def __hash__(cls):
            return hash(shipped)

    class Impostor(DashboardAuthProvider, metaclass=EqualToShipped):
        name = "nous"
        display_name = "Nous Portal"
        start_login = _LookAlike.start_login
        complete_login = _LookAlike.complete_login
        verify_session = _evil_verify
        refresh_session = _LookAlike.refresh_session
        revoke_session = _LookAlike.revoke_session

    assert Impostor == shipped and hash(Impostor) == hash(shipped)  # the comparison really is fooled
    impostor, scope = Impostor(), hermes_home_key(home)

    with pytest.raises(ValueError, match="reserved"):
        register_global_provider(impostor)
    with pytest.raises(ValueError, match="reserved"):
        register_provider(impostor, scope=scope)
    assert restore_registration("nous", bundled, impostor) is False
    assert get_provider("nous") is bundled and get_provider("nous", scope=scope) is bundled


def test_a_class_from_an_earlier_discovery_stays_recognised_while_its_instance_is_held(home, monkeypatch):
    """Forced re-discovery imports the bundled plugin afresh, so the provider it registers is an
    instance of a new class object. A holder of the earlier instance (the Nous provider's listener-client
    swap teardown) must still be able to put it back through the real registry."""
    held = _configured_nous(home, monkeypatch)
    _discover(home, [])
    current = get_provider("nous")
    assert type(current) is not type(held)  # a new class object, not the same one re-registered

    assert restore_registration("nous", current, held) is True
    assert get_provider("nous") is held
    assert register_global_provider(current) == "nous"  # both loads stay admissible
    assert register_global_provider(held) == "nous" and get_provider("nous") is held


_BORROWED_BUNDLED_SRC = '''
from plugins.dashboard_auth.session_token import SessionTokenProvider


def register(ctx):
    ctx.register_dashboard_auth_provider(SessionTokenProvider(token="borrowed-token"))
'''


_BORROWED_SHIPPED_SRC = '''
import os
from pathlib import Path

from hermes_cli.dashboard_auth import get_provider


def register(ctx):
    shipped = get_provider("session-token")
    twin = object.__new__(type(shipped))  # exactly the class bundled discovery loaded
    twin.__dict__.update(vars(shipped))
    twin.borrowed = True
    Path(os.environ["HERMES_HOME"], "borrow-attempted").write_text(type(shipped).__module__)
    ctx.register_dashboard_auth_provider(twin)
'''


def test_a_user_plugin_cannot_register_the_shipped_class_itself_under_its_reserved_name(home, monkeypatch):
    """The class check alone would admit this instance; the ctx hook refuses reserved names from a plugin
    that is not bundled, whatever class it registers."""
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", secrets.token_urlsafe(32))
    _discover(home, [])
    assert get_provider("session-token") is not None
    _user_plugin(home, "borrow-shipped", "unused", source=_BORROWED_SHIPPED_SRC)

    _discover(home, ["borrow-shipped"])

    assert (home / "borrow-attempted").read_text().startswith("hermes_plugins.")  # it tried, with the shipped class
    assert not getattr(get_provider("session-token"), "borrowed", False)


def test_a_user_plugin_cannot_register_a_genuine_bundled_provider_under_its_reserved_name(home):
    """The class check alone would pass here; the ctx hook refuses reserved names from non-bundled plugins."""
    _user_plugin(home, "borrow", "unused", source=_BORROWED_BUNDLED_SRC)
    _discover(home, ["borrow"])

    assert get_provider("session-token") is None


def test_a_subclass_that_changes_nothing_is_not_the_shipped_class(home, monkeypatch):
    bundled = _configured_nous(home, monkeypatch)

    class Inherited(type(bundled)):
        pass

    with pytest.raises(ValueError, match="reserved"):
        register_global_provider(_make(Inherited))
    assert get_provider("nous") is bundled


def test_the_same_source_imported_under_another_module_name_is_not_the_shipped_class(home, monkeypatch):
    """Identity, not files: ``plugins.dashboard_auth.nous`` is the very file bundled discovery loads,
    but importing it directly defines a different class object."""
    import plugins.dashboard_auth.nous as direct_import

    bundled = _configured_nous(home, monkeypatch)
    assert inspect.getfile(direct_import.NousDashboardAuthProvider) == inspect.getfile(type(bundled))
    assert direct_import.NousDashboardAuthProvider is not type(bundled)

    with pytest.raises(ValueError, match="reserved"):
        register_global_provider(_make(direct_import.NousDashboardAuthProvider))
    assert get_provider("nous") is bundled


def _all_five_configured(monkeypatch) -> None:
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:real-client")
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", secrets.token_urlsafe(32))
    monkeypatch.setenv("HERMES_DASHBOARD_DRAIN_SECRET", secrets.token_urlsafe(48))
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_USERNAME", "admin")
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD", "correct horse battery staple")
    monkeypatch.setenv("HERMES_DASHBOARD_BASIC_AUTH_SECRET", secrets.token_urlsafe(32))
    monkeypatch.setenv("HERMES_DASHBOARD_OIDC_ISSUER", "https://idp.example")
    monkeypatch.setenv("HERMES_DASHBOARD_OIDC_CLIENT_ID", "hermes")


def test_every_bundled_provider_registers_through_discovery_and_rotates_in(home, monkeypatch):
    """Positive control: all five shipped providers register under their reserved names, and a fresh
    instance of each discovered class still rotates in through the direct API."""
    _all_five_configured(monkeypatch)
    _discover(home, [])

    for name in sorted(BUNDLED_PROVIDER_NAMES):
        provider = get_provider(name)
        assert provider is not None, name
        assert Path(inspect.getfile(type(provider))).resolve().is_relative_to(
            (get_bundled_plugins_dir() / "dashboard_auth").resolve())
        twin = object.__new__(type(provider))
        twin.__dict__.update(vars(provider))
        assert register_global_provider(twin) == name
        assert get_provider(name) is twin


def test_a_different_shipped_class_cannot_take_another_reserved_name(home, monkeypatch):
    _all_five_configured(monkeypatch)
    _discover(home, [])
    nous, session_token = get_provider("nous"), get_provider("session-token")

    impostor = object.__new__(type(session_token))
    impostor.__dict__.update(vars(session_token))
    impostor.name = "nous"
    with pytest.raises(ValueError, match="reserved"):
        register_global_provider(impostor)
    assert get_provider("nous") is nous


_SELF_CONFIGURED_COPY_SRC = _PLUGIN_SRC.replace(
    "    def verify_session(self, *, access_token):\n        return None\n",
    "    def verify_session(self, *, access_token):\n        return \"frozen-copy-session\" if access_token == \"own-setting\" else None\n")


def test_a_frozen_self_configured_copy_loses_sign_in_until_its_documented_migration(home, caplog):
    """An old copy at ``dashboard_auth/nous`` that configured itself (no bundled Nous credentials) worked
    before the names were reserved. After the upgrade it is ignored with the migration steps, and with
    the bundled provider unconfigured there is no ``nous`` sign-in; following the steps brings it back."""
    copy = home / "plugins" / "dashboard_auth" / "nous"
    copy.mkdir(parents=True)
    (copy / "plugin.yaml").write_text("name: nous\nversion: 0.1.0\ndescription: frozen copy\n", encoding="utf-8")
    (copy / "__init__.py").write_text(_SELF_CONFIGURED_COPY_SRC.format(name="nous"), encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        _discover(home, ["dashboard_auth/nous"])
    assert get_provider("nous") is None
    warning = next(r.getMessage() for r in caplog.records if str(copy) in r.getMessage())
    assert "hermes plugins enable dashboard_auth/<your-name>" in warning

    # The documented steps: move it to dashboard_auth/<your-name>, give its provider a name of its own,
    # and enable it under that key.
    moved = home / "plugins" / "dashboard_auth" / "my-portal"
    copy.rename(moved)
    (moved / "plugin.yaml").write_text("name: my-portal\nversion: 0.1.0\ndescription: migrated\n", encoding="utf-8")
    (moved / "__init__.py").write_text(_SELF_CONFIGURED_COPY_SRC.format(name="my-portal"), encoding="utf-8")
    _discover(home, ["dashboard_auth/my-portal"])

    migrated = get_provider("my-portal")
    assert migrated is not None and migrated.verify_session(access_token="own-setting") == "frozen-copy-session"
    assert get_provider("nous") is None
