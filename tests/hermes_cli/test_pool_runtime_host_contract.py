"""A hosted provider plugin's typed pool credential crosses the plugin host as the SDK type.

The SDK import sits in a fixture, so on a core without ``PoolRuntimeCredential`` each test fails
on its own. A hosted plugin sees a copy of the selected row, never the live one, and a plain mapping
never becomes a credential.
"""

import os
import sys
from dataclasses import dataclass

import pytest

from hermes_cli.plugin_host_profiles import is_hosted_profile

pytestmark = pytest.mark.platforms("any")  # The host subprocess resolves its home on each OS.

PLUGIN = '''
import os
from dataclasses import dataclass
from providers import register_provider
from providers.base import PoolRuntimeCredential, ProviderProfile


@dataclass
class DifferentCredential:
    api_key: str


class PoolHost(ProviderProfile):
    def build_extra_body(self, **context):
        return {"pid": os.getpid()}

    def prepare_pool_entry(self, entry, api_key):
        if entry.id == "legacy":
            return api_key
        if entry.id == "mapping":
            return {"api_key": api_key, "base_url": "https://account.example"}
        if entry.id == "wrong-record":
            return DifferentCredential(api_key)
        entry.access_token = "host-only-mutation"
        return PoolRuntimeCredential(f"prepared-{entry.id}-{api_key}", "https://account.example")

    def refresh_pool_runtime_credentials(self, entry, *, reason):
        if entry.id == "decline":
            return None
        if entry.id == "mapping":
            return {"__record__": "PoolRuntimeCredential", "fields": {"api_key": entry.access_token}}
        return PoolRuntimeCredential(f"{reason}-{entry.id}-{entry.access_token}")


register_provider(PoolHost(name="poolcontract", base_url="https://gateway.example",
                           credential_pool_base_urls=("https://gateway.example", "https://account.example")))
'''


@dataclass
class SelectedRow:
    id: str
    access_token: str = "fixture-grant"


@pytest.fixture
def credential_type():
    from providers.base import PoolRuntimeCredential

    return PoolRuntimeCredential


@pytest.fixture
def hosted_profile(tmp_path, monkeypatch, credential_type):
    import providers
    from hermes_cli import plugins

    home = tmp_path / "hermes"
    plugin_dir = home / "plugins" / "model-providers" / "poolcontract"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text("name: poolcontract\nkind: model-provider\n", encoding="utf-8")
    (plugin_dir / "__init__.py").write_text(PLUGIN, encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  isolation: host\n", encoding="utf-8")
    user_home = tmp_path / "user"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    try:
        profile = providers.get_provider_profile("poolcontract")
        assert profile is not None and is_hosted_profile(profile)
        assert profile.build_extra_body()["pid"] != os.getpid()
        assert not any(name.endswith("_poolcontract") for name in sys.modules)
        yield profile
    finally:
        host = getattr(plugins.get_plugin_manager(), "_plugin_host_instance", None)
        if host is not None:
            host.shutdown()


def test_hosted_prepare_restores_the_runtime_credential_union_arm(hosted_profile, credential_type):
    row = SelectedRow("account-a")
    result = hosted_profile.prepare_pool_entry(row, "fixture-key")
    assert type(result) is credential_type
    assert result == credential_type("prepared-account-a-fixture-key", "https://account.example")
    assert row == SelectedRow("account-a")  # Hosted plugins cannot mutate the parent row.


def test_hosted_prepare_preserves_legacy_string(hosted_profile):
    assert hosted_profile.prepare_pool_entry(SelectedRow("legacy"), "fixture-key") == "fixture-key"


def test_hosted_pool_endpoint_hints_keep_the_declared_tuple(hosted_profile):
    assert hosted_profile.credential_pool_base_urls == ("https://gateway.example", "https://account.example")


def test_hosted_refresh_restores_the_optional_row_credential(hosted_profile, credential_type):
    result = hosted_profile.refresh_pool_runtime_credentials(SelectedRow("account-b"), reason="unauthorized")
    assert type(result) is credential_type
    assert result == credential_type("unauthorized-account-b-fixture-grant")
    assert hosted_profile.refresh_pool_runtime_credentials(SelectedRow("decline"), reason="stale") is None


def test_hosted_plain_mappings_do_not_become_credentials(hosted_profile, credential_type):
    result = hosted_profile.prepare_pool_entry(SelectedRow("mapping"), "fixture-key")
    assert type(result) is dict
    assert result == {"api_key": "fixture-key", "base_url": "https://account.example"}

    # A dict carrying a wire tag is still plain data, even if its fields fit the SDK type.
    result = hosted_profile.refresh_pool_runtime_credentials(SelectedRow("mapping"), reason="stale")
    assert type(result) is dict
    assert result == {"__record__": "PoolRuntimeCredential", "fields": {"api_key": "fixture-grant"}}
    wrong = hosted_profile.prepare_pool_entry(SelectedRow("wrong-record"), "fixture-key")
    assert not isinstance(wrong, credential_type)
