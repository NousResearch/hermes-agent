"""Integration credentials (#173089): Graph/Obsidian names, portable-plugin
MCP header refs, and the fail-closed scan behaviour around them."""

import json
from pathlib import Path

import pytest

from tests.tools._child_env_fixtures import child_env, observe_child  # health: allow F401 -- child_env registers the fixture home_root wraps
from terminal_backends import local


@pytest.fixture
def home_root(request):
    """The child_env fixture's tmp root, under a name that does not shadow
    the imported fixture (F811)."""
    return request.getfixturevalue("child_env")


@pytest.mark.parametrize("name", [
    "MCP_OBSIDIAN_API_KEY", "MS_GRAPH_TOKEN", "MS_GRAPH_CLIENT_ID",
    "MS_GRAPH_REFRESH_TOKEN", "MS_GRAPH_CLIENT_SECRET", "MS_GRAPH_TENANT_ID",
    "MSGRAPH_CLIENT_SECRET", "MSGRAPH_CLIENT_ID", "MSGRAPH_TENANT_ID", "MS_GRAPH_CUSTOM_SETTING",
])
def test_integration_credentials_do_not_reach_children_or_passthrough(home_root, monkeypatch, name):
    from terminal_backends.env_passthrough import is_env_passthrough, register_env_passthrough
    from terminal_backends.local_env_policy import _is_provider_env_blocklisted
    from tools.code_execution_env import _scrub_child_env

    monkeypatch.setenv(name, "fake-test-value")
    assert _is_provider_env_blocklisted(name)
    assert name in register_env_passthrough([name])
    assert not is_env_passthrough(name)
    foreground = local._make_run_env({})
    background = local._sanitize_subprocess_env({name: "fake-test-value"})
    sandbox = _scrub_child_env({name: "fake-test-value"}, toolchain=frozenset({name}))
    for env in (foreground, background, sandbox):
        assert observe_child(env, [name])[name] is None
    assert _is_provider_env_blocklisted(name.lower())
    assert _is_provider_env_blocklisted(name + "_2")


def test_unrelated_integration_names_remain_available(home_root):
    from terminal_backends.env_passthrough import register_env_passthrough
    from terminal_backends.local_env_policy import _is_provider_env_blocklisted

    names = ["MCP_CUSTOM_API_KEY", "MSGRAPH_CUSTOM_SETTING"]
    assert not any(_is_provider_env_blocklisted(name) for name in names)
    assert register_env_passthrough(names) == []


@pytest.mark.parametrize("name", ["MCP_OBSIDIAN_API_KEY", "MS_GRAPH_TOKEN",
                                  "MS_GRAPH_REFRESH_TOKEN", "MS_GRAPH_CLIENT_SECRET"])
def test_integration_tier1_stripped_even_for_credentialed_children(home_root, monkeypatch, name):
    monkeypatch.setenv(name, "fake-test-value")
    assert observe_child(local.hermes_subprocess_env(inherit_credentials=True), [name])[name] is None


def test_mcp_header_refs_are_credentials_but_plugin_config_headers_are_not():
    from terminal_backends.local_env_policy import _config_credential_env_refs

    config = {
        "mcp_servers": {"example": {
            "url": "https://example.invalid/${MCP_URL_SLOT}",
            "oauth": {"client_secret": "${MCP_OAUTH_SECRET}"},
            "identity_header": {"name": "X-Identity", "value": "${MCP_IDENTITY}"},
            "client_cert": ["cert.pem", "key.pem", "${MCP_CERT_PASS}"],
            "headers": {"Authorization": "Bearer ${MCP_HEADER}"},
            "env": {"TOKEN": "${MCP_CHILD}", "OTHER": "prefix-${env:MCP_CHILD2}",
                    "PATHISH": "${PATH}", "PLAIN": "literal"}}},
        # No production consumer reads plugins.*.headers from config.yaml, so
        # a ref there is an operator setting, not a Hermes credential. A
        # credential field under plugins still counts, as anywhere else.
        "plugins": {"example": {"headers": {"X-Custom": "Bearer ${PLUGIN_HEADER}"},
                                "api_key": "${PLUGIN_KEY}"}},
        # Headers outside MCP/plugins keep the pre-existing credential-field walk.
        "custom_providers": [{"headers": {"api_key": "${PROVIDER_HEADER_KEY}",
                                          "Authorization": "${NOT_A_CREDENTIAL}"}}],
    }
    # mcp_servers env refs stay uncollected: a stdio server's env is its own
    # input, not a Hermes credential (test_profile_key_env_scrub pins this).
    assert _config_credential_env_refs(config) == {
        "MCP_HEADER", "MCP_URL_SLOT", "MCP_OAUTH_SECRET", "MCP_IDENTITY",
        "MCP_CERT_PASS", "PLUGIN_KEY", "PROVIDER_HEADER_KEY"}


def _write_portable_plugin(home: Path, dirname: str = "portx") -> Path:
    root = home / "plugins" / dirname
    root.mkdir(parents=True)
    (root / "plugin.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
        "name": dirname, "version": "1.0.0"}), encoding="utf-8")
    (root / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {
            "remote": {"type": "streamable-http", "url": "https://example.invalid/mcp",
                       "headers": {"Authorization": "Bearer ${PORTABLE_SLOT}",
                                   "X-Api-Key": "${env:PORTABLE_SLOT2}"}},
            "local": {"type": "stdio", "command": "python",
                      "env": {"TOKEN": "${PORTABLE_STDIO_SLOT}", "PATHISH": "${PATH}"}},
        }}), encoding="utf-8")
    return root


@pytest.mark.parametrize("plugins_cfg,expected", [
    ("plugins:\n  enabled: [portx]\n", True),
    ("plugins:\n  enabled: [portx]\n  disabled: [portx]\n", False),
    ("plugins:\n  enabled: []\n", False),
    ("{}\n", False),
])
def test_portable_plugin_mcp_refs_collected_only_when_enabled(home_root, monkeypatch, plugins_cfg, expected):
    from terminal_backends.local_env_policy import _home_declared_key_env, hermes_consumed_credentials

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_portable_plugin(home)
    (home / "config.yaml").write_text(plugins_cfg, encoding="utf-8")
    names = ["PORTABLE_SLOT", "PORTABLE_SLOT2"]
    for name in names:
        monkeypatch.setenv(name, "fake-test-value")
    declared = _home_declared_key_env()
    consumed = hermes_consumed_credentials(names)
    if expected:
        assert set(names) <= declared
        assert set(names) <= consumed
        # Withheld from terminal children, still deliverable to the declaring
        # server through its explicit env (applied after the implicit filter).
        assert observe_child(local._make_run_env({}), names) == dict.fromkeys(names)
        from tools.mcp.transport import _build_safe_env
        assert _build_safe_env({"TOKEN": "fake-test-value"})["TOKEN"] == "fake-test-value"
    else:
        assert not set(names) & declared
        assert not set(names) & consumed


def test_mcp_server_env_ref_is_server_input_not_hermes_credential(home_root, monkeypatch):
    from tools.mcp.transport import _build_safe_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "mcp_servers:\n  example:\n    command: python\n"
        "    env:\n      TOKEN: ${MCP_ENV_SLOT}\n", encoding="utf-8")
    monkeypatch.setenv("MCP_ENV_SLOT", "fake-test-value")
    # Deliberate existing policy: the ref is the declaring server's input.
    # It is not collected as a Hermes credential, and the explicit env entry
    # reaches that server.
    from terminal_backends.local_env_policy import _home_declared_key_env
    assert "MCP_ENV_SLOT" not in _home_declared_key_env()
    assert _build_safe_env({"TOKEN": "fake-test-value"})["TOKEN"] == "fake-test-value"


def test_execute_code_strips_dynamic_internal_secret_even_if_toolchain(home_root):
    from tools.code_execution_env import _scrub_child_env
    name = "AUXILIARY_VISION_BASE_URL"
    assert name not in _scrub_child_env({name: "fake"}, toolchain=frozenset({name}))


def test_portable_plugin_enabled_by_managed_overlay_is_collected(home_root, monkeypatch):
    from hermes_cli import managed_scope
    from terminal_backends.local_env_policy import _home_declared_key_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_portable_plugin(home)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    managed = home_root / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    try:
        assert {"PORTABLE_SLOT", "PORTABLE_SLOT2"} <= _home_declared_key_env()
    finally:
        managed_scope.invalidate_managed_cache()


def test_portable_plugin_identity_collision_uses_loader_gate(home_root, monkeypatch):
    """A nested plugin whose manifest name equals a flat plugin's key is
    selected by its own key; disabling the flat key must not drop it."""
    from terminal_backends.local_env_policy import _home_declared_key_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_portable_plugin(home, "flat")
    nested = home / "plugins" / "group" / "other"
    nested.mkdir(parents=True)
    (nested / "plugin.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
        "name": "flat", "version": "1.0.0"}), encoding="utf-8")
    (nested / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {"remote": {"type": "streamable-http",
                                  "url": "https://example.invalid/mcp",
                                  "headers": {"Authorization": "Bearer ${NESTED_SLOT}"}}}}),
        encoding="utf-8")
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [group/other]\n  disabled: [flat]\n", encoding="utf-8")
    assert "NESTED_SLOT" in _home_declared_key_env()


def test_portable_plugin_partial_failure_keeps_withheld_names(home_root, monkeypatch):
    from terminal_backends.local_env_policy import _home_declared_key_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    root = _write_portable_plugin(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    assert {"PORTABLE_SLOT", "PORTABLE_SLOT2"} <= _home_declared_key_env()
    # Corrupt the mcp.json: the scan is partial and must not release names.
    (root / "mcp.json").write_text("{not json", encoding="utf-8")
    assert {"PORTABLE_SLOT", "PORTABLE_SLOT2"} <= _home_declared_key_env()
    # Legitimate removal (plugin disabled) does release them.
    (home / "config.yaml").write_text("plugins:\n  enabled: []\n", encoding="utf-8")
    assert not {"PORTABLE_SLOT", "PORTABLE_SLOT2"} & _home_declared_key_env()


def test_portable_plugin_mcp_edit_invalidates_stamp(home_root, monkeypatch):
    from terminal_backends.local_env_policy import _home_declared_key_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    root = _write_portable_plugin(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    assert "PORTABLE_SLOT" in _home_declared_key_env()
    text = (root / "mcp.json").read_text(encoding="utf-8").replace("PORTABLE_SLOT", "ROTATED_SLOT")
    (root / "mcp.json").write_text(text, encoding="utf-8")
    declared = _home_declared_key_env()
    assert "ROTATED_SLOT" in declared and "PORTABLE_SLOT" not in declared


def test_portable_header_name_variants_withheld_from_stdio(home_root, monkeypatch):
    from hermes_cli import env_loader
    from terminal_backends.local_env_policy import hermes_consumed_credentials
    from tools.mcp.transport import _build_safe_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_portable_plugin(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    variants = ["portable_slot", "PORTABLE_SLOT_2", "Portable_Slot2"]
    for name in variants:
        monkeypatch.setenv(name, "fake-test-value")
        monkeypatch.setitem(env_loader._SECRET_SOURCES, name, "vault")
    assert set(variants[:2]) <= hermes_consumed_credentials(variants)
    env = _build_safe_env(None)
    assert all(name not in env for name in variants[:2])
    # Explicit entry for the declaring server still lands.
    assert _build_safe_env({"TOKEN": "explicit"})["TOKEN"] == "explicit"


def test_consecutive_partial_scans_keep_new_names(home_root, monkeypatch):
    from terminal_backends.local_env_policy import _home_declared_key_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    root = _write_portable_plugin(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    assert "PORTABLE_SLOT" in _home_declared_key_env()
    # First partial scan: corrupt mcp.json after rotating in a new name via
    # a second plugin that then also breaks.
    other = _write_portable_plugin(home, "porty")
    (other / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {"remote": {"type": "streamable-http",
                                  "url": "https://example.invalid/mcp",
                                  "headers": {"Authorization": "Bearer ${SECOND_SLOT}"}}}}),
        encoding="utf-8")
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [portx, porty]\n", encoding="utf-8")
    (root / "mcp.json").write_text("{not json", encoding="utf-8")
    declared = _home_declared_key_env()
    assert {"PORTABLE_SLOT", "SECOND_SLOT"} <= declared
    (other / "mcp.json").write_text("{not json", encoding="utf-8")
    declared = _home_declared_key_env()
    assert {"PORTABLE_SLOT", "SECOND_SLOT"} <= declared


def test_managed_overlay_header_ref_withheld_from_children(home_root, monkeypatch):
    from hermes_cli import managed_scope
    from tools.code_execution_env import _scrub_child_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    managed = home_root / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(
        "mcp_servers:\n  example:\n    url: https://example.invalid/mcp\n"
        "    headers:\n      Authorization: \"Bearer ${MANAGED_SLOT}\"\n",
        encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    monkeypatch.setenv("MANAGED_SLOT", "fake-test-value")
    managed_scope.invalidate_managed_cache()
    try:
        assert observe_child(local._make_run_env({}), ["MANAGED_SLOT"])["MANAGED_SLOT"] is None
        assert "MANAGED_SLOT" not in _scrub_child_env(
            {"MANAGED_SLOT": "fake"}, toolchain=frozenset({"MANAGED_SLOT"}))
    finally:
        managed_scope.invalidate_managed_cache()


def test_first_partial_scan_withholds_implicit_stdio_forwarding(home_root, monkeypatch):
    from terminal_backends.local_env_policy import hermes_consumed_credentials

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    root = _write_portable_plugin(home)
    (root / "mcp.json").write_text("{not json", encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    # No prior successful scan: an arbitrary source name cannot be proven
    # not to be the unreadable plugin's header credential.
    assert hermes_consumed_credentials(["ANY_SLOT", "OTHER"]) == {"ANY_SLOT", "OTHER"}


def test_managed_overlay_failure_keeps_withheld_refs(home_root, monkeypatch):
    from hermes_cli import managed_scope
    from terminal_backends.local_env_policy import _home_declared_key_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    managed = home_root / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text(
        "mcp_servers:\n  example:\n    url: https://example.invalid/mcp\n"
        "    headers:\n      Authorization: \"Bearer ${MANAGED_SLOT}\"\n",
        encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    try:
        assert "MANAGED_SLOT" in _home_declared_key_env()
        (managed / "config.yaml").write_text("plugins: [unclosed\n", encoding="utf-8")
        managed_scope.invalidate_managed_cache()
        assert "MANAGED_SLOT" in _home_declared_key_env()
    finally:
        managed_scope.invalidate_managed_cache()


def test_selection_read_failure_marks_scan_incomplete(home_root, monkeypatch):
    from terminal_backends import local_env_policy

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_portable_plugin(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    def _boom():
        raise OSError("synthetic read failure")
    # Patch where the portable scan looks it up (module-top import).
    monkeypatch.setattr(local_env_policy, "read_raw_config_readonly", _boom)
    assert local_env_policy._portable_plugin_mcp_env_refs() == frozenset()
    assert local_env_policy._portable_scan_incomplete() is True


def test_tier1_numbered_siblings_stripped_for_credentialed_children(home_root, monkeypatch):
    for name in ("MCP_OBSIDIAN_API_KEY_2", "MS_GRAPH_TOKEN_2"):
        monkeypatch.setenv(name, "fake-test-value")
        assert observe_child(
            local.hermes_subprocess_env(inherit_credentials=True), [name])[name] is None


def test_unidentifiable_manifest_with_unaccounted_enabled_is_partial(home_root, monkeypatch):
    from terminal_backends import local_env_policy

    home = home_root / "hermes"
    root = home / "plugins" / "directory-name"
    root.mkdir(parents=True)
    (root / "plugin.json").write_text("{not json", encoding="utf-8")
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [manifest-alias]\n", encoding="utf-8")
    local_env_policy._portable_plugin_mcp_env_refs()
    assert local_env_policy._portable_scan_incomplete() is True
    assert local_env_policy.hermes_consumed_credentials(["ANY_SLOT"]) == {"ANY_SLOT"}


def test_partial_snapshot_stays_incomplete_after_complete_scan(home_root, monkeypatch):
    from terminal_backends import local_env_policy

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    root = _write_portable_plugin(home)
    (root / "mcp.json").write_text("{not json", encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    _refs, incomplete = local_env_policy._portable_scan_snapshot()
    assert incomplete is True
    # A later complete scan clears the live flag, but the earlier snapshot
    # pair remains coherent: its consumer still withholds everything.
    _write_portable_plugin(home, "porty")
    (root / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {"remote": {"type": "streamable-http",
                                  "url": "https://example.invalid/mcp",
                                  "headers": {"Authorization": "Bearer ${PORTABLE_SLOT}"}}}}),
        encoding="utf-8")
    _refs2, incomplete2 = local_env_policy._portable_scan_snapshot()
    assert incomplete2 is False
    assert incomplete is True


def test_invalid_managed_overlay_first_scan_withholds_forwarding(home_root, monkeypatch):
    from hermes_cli import managed_scope
    from terminal_backends.local_env_policy import hermes_consumed_credentials

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    managed = home_root / "managed"
    managed.mkdir()
    (managed / "config.yaml").write_text("plugins: [unclosed\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_MANAGED_DIR", str(managed))
    managed_scope.invalidate_managed_cache()
    try:
        assert hermes_consumed_credentials(["ANY_SLOT"]) == {"ANY_SLOT"}
    finally:
        managed_scope.invalidate_managed_cache()


def test_failed_raw_config_read_withholds_forwarding(home_root, monkeypatch):
    from hermes_cli.config import FailedConfigRead
    from terminal_backends import local_env_policy
    from terminal_backends.local_env_policy import hermes_consumed_credentials

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_portable_plugin(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    monkeypatch.setattr(local_env_policy, "read_raw_config_readonly",
                        lambda: FailedConfigRead(error=OSError("synthetic")))
    assert hermes_consumed_credentials(["ANY_SLOT"]) == {"ANY_SLOT"}


def test_consumer_partial_snapshot_survives_concurrent_complete_scan(home_root, monkeypatch):
    import threading

    from terminal_backends import local_env_policy

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    root = _write_portable_plugin(home)
    (root / "mcp.json").write_text("{not json", encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")

    entered = threading.Event()
    release = threading.Event()
    real_snapshot = local_env_policy._managed_refs_snapshot

    def blocking_snapshot(home_key):
        entered.set()
        assert release.wait(timeout=10)
        return real_snapshot(home_key)

    monkeypatch.setattr(local_env_policy, "_managed_refs_snapshot", blocking_snapshot)
    result = {}
    thread = threading.Thread(
        target=lambda: result.update(
            consumed=local_env_policy.hermes_consumed_credentials(["ANY_SLOT"])))
    thread.start()
    assert entered.wait(timeout=10)
    # While the first consumer is paused after its partial snapshot, repair
    # the plugin and complete a scan: the live flag clears.
    (root / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {"remote": {"type": "streamable-http",
                                  "url": "https://example.invalid/mcp",
                                  "headers": {"Authorization": "Bearer ${PORTABLE_SLOT}"}}}}),
        encoding="utf-8")
    _refs, incomplete = local_env_policy._portable_scan_snapshot()
    assert incomplete is False
    release.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    # The paused consumer decided from its partial snapshot: full retention.
    assert result["consumed"] == {"ANY_SLOT"}


def test_failed_raw_config_recovery_releases_unconsumed(home_root, monkeypatch):
    from hermes_cli.config import FailedConfigRead
    from terminal_backends import local_env_policy
    from terminal_backends.local_env_policy import hermes_consumed_credentials

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_portable_plugin(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    real_read = local_env_policy.read_raw_config_readonly
    monkeypatch.setattr(local_env_policy, "read_raw_config_readonly",
                        lambda: FailedConfigRead(error=OSError("synthetic")))
    assert hermes_consumed_credentials(["ANY_SLOT"]) == {"ANY_SLOT"}
    monkeypatch.setattr(local_env_policy, "read_raw_config_readonly", real_read)
    consumed = hermes_consumed_credentials(["PORTABLE_SLOT", "ANY_SLOT"])
    assert consumed == {"PORTABLE_SLOT"}


def test_plugin_config_header_ref_stays_available_to_children(home_root, monkeypatch):
    """Reviewer case: plugins.example.headers has no production consumer, so
    ${MY_PLUGIN_SETTING} there must not be withheld from children."""
    from terminal_backends.local_env_policy import _home_declared_key_env

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "plugins:\n  example:\n    headers:\n"
        "      X-Custom: \"Bearer ${MY_PLUGIN_SETTING}\"\n", encoding="utf-8")
    monkeypatch.setenv("MY_PLUGIN_SETTING", "operator-value")
    assert "MY_PLUGIN_SETTING" not in _home_declared_key_env()
    assert observe_child(local._make_run_env({}), ["MY_PLUGIN_SETTING"]) == {
        "MY_PLUGIN_SETTING": "operator-value"}


def test_deleted_cwd_does_not_break_env_scrubbing(home_root, monkeypatch):
    """A shell whose cwd was deleted under it still spawns scrubbed children:
    the project-plugin stamp treats a missing cwd as no project plugins."""
    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    _write_portable_plugin(home)
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    monkeypatch.setenv("PORTABLE_SLOT", "fake-test-value")
    gone = home_root / "gone"
    gone.mkdir()
    monkeypatch.chdir(gone)
    gone.rmdir()
    try:
        env = local._make_run_env({})
    finally:
        monkeypatch.chdir(home_root)
    assert observe_child(env, ["PORTABLE_SLOT"]) == {"PORTABLE_SLOT": None}


def test_rejected_portable_server_does_not_mark_scan_incomplete(home_root, monkeypatch):
    """Reviewer case: an enabled portable plugin whose sse server is rejected
    (per-server diagnostic, scope "mcp:<name>") is not an unreadable file.
    The scan stays complete: the accepted server's header ref is withheld,
    unrelated candidates are not retained, and implicit secret-source
    forwarding to stdio is not disabled."""
    from terminal_backends import local_env_policy

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    root = home / "plugins" / "portx"
    root.mkdir(parents=True)
    (root / "plugin.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json",
        "name": "portx", "version": "1.0.0"}), encoding="utf-8")
    (root / "mcp.json").write_text(json.dumps({
        "$schema": "https://agent-plugins.org/schemas/1.0.0/mcp.schema.json",
        "mcpServers": {
            "legacy": {"type": "sse", "url": "https://example.invalid/sse",
                       "headers": {"Authorization": "Bearer ${REJECTED_SLOT}"}},
            "remote": {"type": "streamable-http",
                       "url": "https://example.invalid/${PORTABLE_URL_SLOT}",
                       "headers": {"Authorization": "Bearer ${PORTABLE_SLOT}"}},
        }}), encoding="utf-8")
    (home / "config.yaml").write_text("plugins:\n  enabled: [portx]\n", encoding="utf-8")
    for name in ("PORTABLE_SLOT", "PORTABLE_URL_SLOT", "ANY_SLOT"):
        monkeypatch.setenv(name, "fake-test-value")
    declared = local_env_policy._home_declared_key_env()
    # Accepted server's header AND url refs collected; the rejected server is
    # never contacted, so its header ref is not a Hermes credential.
    assert {"PORTABLE_SLOT", "PORTABLE_URL_SLOT"} <= declared
    assert "REJECTED_SLOT" not in declared
    assert local_env_policy._portable_scan_incomplete() is False
    assert local_env_policy.hermes_consumed_credentials(
        ["PORTABLE_SLOT", "PORTABLE_URL_SLOT", "ANY_SLOT"]) == {
        "PORTABLE_SLOT", "PORTABLE_URL_SLOT"}
    assert observe_child(local._make_run_env({}), ["PORTABLE_URL_SLOT"]) == {
        "PORTABLE_URL_SLOT": None}


def test_mcp_url_ref_in_config_withheld_from_children(home_root, monkeypatch):
    """A ${VAR} in a config.yaml mcp_servers url is interpolated by Hermes'
    own HTTP client, like a header ref: withheld from children and from
    implicit stdio forwarding."""
    from terminal_backends.local_env_policy import (
        _home_declared_key_env, hermes_consumed_credentials)

    home = home_root / "hermes"
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        "mcp_servers:\n  example:\n"
        "    url: https://example.invalid/${CONFIG_URL_SLOT}\n", encoding="utf-8")
    monkeypatch.setenv("CONFIG_URL_SLOT", "fake-test-value")
    assert "CONFIG_URL_SLOT" in _home_declared_key_env()
    assert hermes_consumed_credentials(["CONFIG_URL_SLOT", "ANY_SLOT"]) == {"CONFIG_URL_SLOT"}
    assert observe_child(local._make_run_env({}), ["CONFIG_URL_SLOT"]) == {
        "CONFIG_URL_SLOT": None}
