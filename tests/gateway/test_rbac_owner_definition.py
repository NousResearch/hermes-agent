"""Owner definition tests (requirement 14, design §3).

``is_owner`` needs all three: a verified identity, an EXPLICIT
``subjects.<surface>.<id>`` entry and a role that is ``owner``, ``*`` or carries
``*``. ``default_role`` never grants ownership and nothing falls back to the
local OS user. Without an active policy gating is off and every check passes.
"""

import logging

import pytest

from gateway.toolset_access import (
    AccessSubject,
    OwnerRequired,
    ToolsetPolicy,
    is_owner,
    load_toolset_policy,
    permits,
    permits_profile_write,
    require_owner,
    requires_owner_write,
)

LOGGER = "gateway.toolset_access"
LOGIN = 'auth:v1:["basic","hermes","frank"]'
OWNER = AccessSubject("tui", LOGIN, True, "dashboard-login")
MEMBER = AccessSubject("telegram", "777", True, "messaging")


def _warnings(caplog):
    return [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]


def _config():
    return {
        "toolset_rbac": {
            "toolset_roles": {
                "owner": ["*"],
                "member": ["web", "memory"],
            },
            "subjects": {
                "tui": {LOGIN: "owner"},
                "telegram": {"777": "member"},
                "local": {"local:Frank": "owner"},
            },
            "default_role": "member",
        }
    }


def test_verified_explicit_owner_role_is_owner(caplog):
    policy = load_toolset_policy(_config())
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, OWNER) is True
    assert _warnings(caplog) == []


def test_unverified_identity_is_never_owner(caplog):
    policy = load_toolset_policy(_config())
    unverified = AccessSubject("tui", LOGIN, False, "legacy-token")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, unverified) is False
    assert len(_warnings(caplog)) == 1


@pytest.mark.parametrize("subject", [None, "tui:frank", {"surface": "tui", "subject_id": LOGIN}])
def test_missing_or_foreign_subject_is_never_owner(subject, caplog):
    policy = load_toolset_policy(_config())
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, subject) is False
    assert len(_warnings(caplog)) == 1


def test_empty_subject_id_is_not_owner(caplog):
    policy = load_toolset_policy(_config())
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, AccessSubject("telegram", "", True, "messaging")) is False
    assert len(_warnings(caplog)) == 1


def test_default_role_never_makes_an_owner(caplog):
    policy = load_toolset_policy(_config())
    stranger = AccessSubject("telegram", "888", True, "messaging")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, stranger) is False
    assert len(_warnings(caplog)) == 1


def test_member_role_is_not_owner(caplog):
    policy = load_toolset_policy(_config())
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, MEMBER) is False
    assert len(_warnings(caplog)) == 1


def test_local_subject_is_owner_only_via_explicit_entry(caplog):
    policy = load_toolset_policy(_config())
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, AccessSubject("local", "local:Frank", True, "os-process")) is True
    assert _warnings(caplog) == []

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, AccessSubject("local", "local:Other", True, "os-process")) is False
    assert len(_warnings(caplog)) == 1


def test_no_fallback_to_host_owner_or_similar_labels(caplog):
    policy = load_toolset_policy(_config())
    labels = [
        AccessSubject("tui", "frank", True, "host-owner"),
        AccessSubject("tui", 'auth:v1:["basic","hermes","admin"]', True, "dashboard-login"),
        AccessSubject("telegram", "local:Frank", True, "messaging"),
    ]
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert [is_owner(policy, subject) for subject in labels] == [False, False, False]
    assert len(_warnings(caplog)) == 3


def test_default_role_pointing_at_a_wildcard_role_rejects_the_config(caplog):
    config = _config()
    config["toolset_rbac"]["toolset_roles"]["guest"] = ["*"]
    config["toolset_rbac"]["default_role"] = "guest"
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(config)
    assert policy.invalid is True
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        assert is_owner(policy, OWNER) is False


@pytest.mark.parametrize("role_name", ["owner", "*", "chief"])
def test_role_name_or_wildcard_grants_owner(role_name):
    config = _config()
    if role_name == "*":
        config["toolset_rbac"]["toolset_roles"]["*"] = ["web"]
        config["toolset_rbac"]["subjects"]["tui"][LOGIN] = "*"
    elif role_name == "owner":
        config["toolset_rbac"]["toolset_roles"]["owner"] = ["web"]
    else:
        config["toolset_rbac"]["toolset_roles"]["chief"] = ["*"]
        config["toolset_rbac"]["subjects"]["tui"][LOGIN] = "chief"
    policy = load_toolset_policy(config)
    assert policy.invalid is False
    assert is_owner(policy, OWNER) is True


def test_deny_policy_owns_nobody():
    policy = ToolsetPolicy(invalid=True)
    assert is_owner(policy, OWNER) is False


def test_no_policy_means_gating_off():
    assert is_owner(None, OWNER) is True
    assert is_owner(None, AccessSubject("telegram", "irrelevant", False, "")) is True


def test_require_owner_raises_for_non_owner(caplog):
    policy = load_toolset_policy(_config())
    require_owner(policy, OWNER)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        with pytest.raises(OwnerRequired):
            require_owner(policy, MEMBER)
    assert len(_warnings(caplog)) == 1
    require_owner(None, AccessSubject("local", "local:Anyone", False, ""))


def test_profile_write_is_owner_only_while_memory_stays_readable():
    policy = load_toolset_policy(_config())
    assert permits(policy, MEMBER, "memory") is True
    assert permits_profile_write(policy, MEMBER) is False
    assert permits_profile_write(policy, OWNER) is True
    assert permits_profile_write(None, MEMBER) is True


def test_requires_owner_write_marks_profile_wide_surfaces():
    assert requires_owner_write("memory") is True
    assert requires_owner_write("skills") is True
    assert requires_owner_write("web") is False
    assert requires_owner_write(None) is False
