"""An upgrade resets old LSP choices once, not on every startup."""
from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.config_migrations import plan_migrations


def test_lsp_upgrade_requires_fresh_consent():
    custom = {"ty": {"command": ["my-ty", "server"]}}
    old = {"lsp": {"enabled": True, "install_strategy": "auto", "servers": custom}}
    for version, unstamped in ((59, False), (0, True)):
        updated = plan_migrations(old, version, unversioned=unstamped, target_ver=60).document["lsp"]
        assert updated == {"enabled": False, "install_strategy": "manual", "servers": custom}
    assert DEFAULT_CONFIG["lsp"]["enabled"] is False
    assert plan_migrations(old, 60, target_ver=60).document == old
