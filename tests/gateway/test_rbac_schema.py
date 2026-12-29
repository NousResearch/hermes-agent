"""Schema, activation and role validation of the toolset_rbac policy core.

Covers requirements 2 (config block), 3 (activation: empty/invalid = deny), 19
(default_role never owner/wildcard) and 20 (OS-equal roles and the non-owner
positive list). Every rejected configuration must produce an active deny policy
and exactly one WARNING.
"""

import logging

import pytest

from gateway.toolset_access import (
    NON_OWNER_ALLOWED_TOOLSETS,
    NON_OWNER_POSITIVE_TOOLSETS,
    AccessSubject,
    apply_role,
    load_toolset_policy,
    permits,
)

LOGGER = "gateway.toolset_access"

OWNER = AccessSubject("telegram", "999", True, "messaging")
MEMBER = AccessSubject("telegram", "123456789", True, "messaging")
TUI_OWNER = AccessSubject("tui", 'auth:v1:["basic","hermes","frank"]', True, "dashboard-login")


def _warnings(caplog):
    return [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]


def _valid_config():
    return {
        "toolset_rbac": {
            "toolset_roles": {
                "owner": ["*"],
                "member": ["web", "vision", "todo", "clarify", "tts", "image_gen", "memory", "skills"],
            },
            "subjects": {
                "telegram": {"999": "owner", "123456789": "member"},
                "tui": {'auth:v1:["basic","hermes","frank"]': "owner"},
            },
            "default_role": "member",
        }
    }


def test_missing_block_means_no_gating():
    assert load_toolset_policy({}) is None
    assert load_toolset_policy({"gateway": {"platforms": {}}}) is None
    assert load_toolset_policy(None) is None
    assert load_toolset_policy([]) is None


def test_valid_config_parses_without_warning(caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(_valid_config())
    assert policy is not None and policy.invalid is False
    assert policy.default_role == "member"
    assert policy.roles["owner"] == frozenset({"*"})
    assert policy.subjects["telegram"]["999"] == "owner"
    assert policy.subjects["tui"]['auth:v1:["basic","hermes","frank"]'] == "owner"
    assert _warnings(caplog) == []


@pytest.mark.parametrize("block", [{}, None, [], "member", 3])
def test_present_but_empty_or_malformed_block_denies_once(block, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy({"toolset_rbac": block})
    assert policy is not None
    assert policy.invalid is True
    assert policy.roles == {} and policy.subjects == {} and policy.default_role is None
    assert len(_warnings(caplog)) == 1
    assert apply_role(policy, TUI_OWNER, "tui", ["web", "terminal"]) == []


def test_unknown_block_key_is_rejected(caplog):
    config = _valid_config()
    config["toolset_rbac"]["default_roles"] = "member"
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("roles", [
    {"owner": ["*"]},                                       # missing member role
    {"owner": ["*"], "member": "web"},                      # wrong type (str, not list)
    {"owner": ["*"], "member": []},                         # empty role
    {"owner": ["*"], "member": ["web", "nonexistent_ts"]},  # unknown toolset name
    {"owner": ["*"], "member": ["web", 7]},                 # wrong element type
    {"owner": ["*"], "not a role": ["web"]},                # invalid role name
    {"owner": ["*"], "member": [{"name": "web"}]},          # malformed entry
])
def test_fail_closed_role_table(roles, caplog):
    config = _valid_config()
    config["toolset_rbac"]["toolset_roles"] = roles
    config["toolset_rbac"]["default_role"] = None
    config["toolset_rbac"]["subjects"] = {"telegram": {"999": "owner", "123456789": "member"}}
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True
    assert len(_warnings(caplog)) == 1


def test_missing_toolset_roles_is_rejected(caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy({"toolset_rbac": {"subjects": {"telegram": {"999": "owner"}}}})
    assert policy.invalid is True
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("role_entry", [
    {"telegram": {"123456789": "ghost"}},  # unknown role
    {"telegram": {"123456789": 1}},        # wrong role type
    {"telegram": ["123456789"]},           # not a mapping
    {"telegram": {"123456789": "member"}},
])
def test_subject_entries_are_validated(role_entry, caplog):
    config = _valid_config()
    if role_entry == {"telegram": {"123456789": "member"}}:
        config["toolset_rbac"]["subjects"]["telegram"]["555"] = "ghost"
    else:
        config["toolset_rbac"]["subjects"] = role_entry
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("role_name", ["owner", "*"])
def test_default_role_may_not_be_owner_or_wildcard_name(role_name, caplog):
    config = _valid_config()
    config["toolset_rbac"]["toolset_roles"][role_name] = ["web"]
    config["toolset_rbac"]["default_role"] = role_name
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True and policy.default_role is None
    assert len(_warnings(caplog)) == 1


def test_default_role_may_not_point_to_a_wildcard_role(caplog):
    config = _valid_config()
    config["toolset_rbac"]["toolset_roles"]["guest"] = ["*"]
    config["toolset_rbac"]["default_role"] = "guest"
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True
    assert len(_warnings(caplog)) == 1


def test_default_role_must_exist(caplog):
    config = _valid_config()
    config["toolset_rbac"]["default_role"] = "nobody"
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True


@pytest.mark.parametrize("os_equal", ["terminal", "file", "code_execution"])
def test_os_equal_role_is_not_assignable_to_a_non_owner(os_equal, caplog):
    config = _valid_config()
    config["toolset_rbac"]["toolset_roles"]["member"] = ["web", os_equal]
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True
    assert len(_warnings(caplog)) == 1
    assert apply_role(policy, MEMBER, "telegram", ["web", os_equal]) == []


@pytest.mark.parametrize("os_equal", ["terminal", "file", "code_execution"])
def test_os_equal_toolsets_are_fine_in_an_owner_role(os_equal):
    config = _valid_config()
    config["toolset_rbac"]["toolset_roles"]["owner"] = ["web", os_equal]
    del config["toolset_rbac"]["subjects"]["telegram"]["123456789"]
    policy = load_toolset_policy(config)
    assert policy is not None and policy.invalid is False
    assert apply_role(policy, OWNER, "telegram", ["web", os_equal, "browser"]) == ["web", os_equal]


def test_positive_list_matches_requirement_20():
    assert NON_OWNER_POSITIVE_TOOLSETS == frozenset({"web", "vision", "todo", "clarify", "tts", "image_gen"})
    assert NON_OWNER_ALLOWED_TOOLSETS == NON_OWNER_POSITIVE_TOOLSETS | {"memory", "skills"}


def test_positive_list_member_role_is_usable(caplog):
    policy = load_toolset_policy(_valid_config())
    assert policy.invalid is False
    assert apply_role(policy, MEMBER, "telegram", ["web", "terminal", "memory", "browser"]) == ["web", "memory"]
    for allowed in sorted(NON_OWNER_ALLOWED_TOOLSETS):
        assert permits(policy, MEMBER, allowed) is True
    assert permits(policy, MEMBER, "browser") is False


@pytest.mark.parametrize("forbidden", [
    "browser", "session_search", "delegation", "cronjob", "moa", "rl", "homeassistant",
    "kanban", "computer_use", "mcp-github", "hermes-cli", "connections", "project",
])
def test_toolsets_outside_the_positive_list_are_not_assignable_to_non_owners(forbidden, caplog):
    config = _valid_config()
    config["toolset_rbac"]["toolset_roles"]["member"] = ["web", forbidden]
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True
    assert len(_warnings(caplog)) == 1


def test_mcp_and_plugin_toolset_names_are_valid_for_owner_roles():
    config = _valid_config()
    config["toolset_rbac"]["toolset_roles"]["owner"] = ["*", "mcp-github", "my_plugin_toolset"]
    policy = load_toolset_policy(config, known_toolsets={"my_plugin_toolset"})
    assert policy.invalid is False
    assert permits(policy, OWNER, "mcp-github") is True
    assert permits(policy, OWNER, "my_plugin_toolset") is True


def test_apply_role_never_widens_the_base_toolsets():
    policy = load_toolset_policy(_valid_config())
    assert apply_role(policy, OWNER, "telegram", ["web", "terminal"]) == ["web", "terminal"]
    assert apply_role(policy, MEMBER, "telegram", ["web", "terminal"]) == ["web"]
    assert apply_role(policy, MEMBER, "telegram", []) == []


def test_empty_subject_table_is_allowed():
    config = _valid_config()
    config["toolset_rbac"]["subjects"] = {}
    policy = load_toolset_policy(config)
    assert policy.invalid is False
    # default_role carries verified strangers, never owner rights
    assert apply_role(policy, MEMBER, "telegram", ["web", "terminal"]) == ["web"]
    assert permits(policy, MEMBER, "web") is True
