"""Canonical subject-id formats per surface (requirement 22, design §2).

Every ``subjects.<surface>`` key must use exactly the canonical id format of its
surface: ``auth:v1:[provider,issuer,user]`` for dashboard logins, ``local:<os>``
for ACP/local, the adapter's own user id for messaging. A key in any other
format, or a surface without a subject in stage 1 (``api_server``,
``hosted_room``) or without own keys (``cron``, ``subagent``), rejects the whole
``toolset_rbac`` block (deny + one WARNING).
"""

import dataclasses
import logging

import pytest

from gateway.toolset_access import (
    AccessSubject,
    load_toolset_policy,
    subject_format,
    validate_subject_id,
)

LOGGER = "gateway.toolset_access"
LOGIN = 'auth:v1:["basic","hermes","frank"]'

VALID = [
    ("telegram", "12345"),
    ("discord", "U01ABCDEF"),
    ("slack", "UABC123"),
    ("whatsapp", "491701234"),
    ("tui", LOGIN),
    ("desktop", LOGIN),
    ("web", LOGIN),
    ("acp", "local:Frank"),
    ("local", "local:Frank"),
]

INVALID = [
    ("telegram", LOGIN),                  # login form leaked into a messaging surface
    ("telegram", "local:Frank"),          # os form on a messaging surface
    ("telegram", ""),
    ("telegram", "12 34"),
    ("telegram", "x\ty"),
    ("tui", "frank"),                     # bare label, not a login subject
    ("tui", "principal:dashboard:abc"),   # server-derived digest is not a login subject
    ("tui", 'auth:v1:["basic", "hermes", "frank"]'),  # non-canonical spacing
    ("tui", 'auth:v1:["basic","hermes"]'),            # wrong arity
    ("tui", 'auth:v1:["","hermes","frank"]'),         # empty provider
    ("tui", 'auth:v1:["basic","hermes",""]'),         # empty user
    ("tui", "auth:v1:[1,2,3]"),
    ("tui", "auth:v1:frank"),
    ("local", "Frank"),
    ("local", "local:"),
    ("local", "local:Frank:extra"),
    ("local", "local:Fr ank"),
    ("acp", LOGIN),
    ("api_server", "anything"),           # closed in stage 1
    ("hosted_room", "anything"),          # closed in stage 1
    ("cron", "12345"),                    # keys live in subjects.<origin_platform>
    ("subagent", "local:Frank"),          # inherits the parent subject
    ("cli", "local:Frank"),
    ("NONSTRING", 12345),
    ("telegram", 12345),
    ("telegram", None),
    ("telegram", ["12345"]),
]


@pytest.mark.parametrize(("surface", "subject_id"), VALID)
def test_canonical_formats_are_accepted(surface, subject_id):
    assert validate_subject_id(surface, subject_id) is True


@pytest.mark.parametrize(("surface", "subject_id"), INVALID)
def test_non_canonical_formats_are_rejected(surface, subject_id):
    assert validate_subject_id(surface, subject_id) is False


def test_subject_format_helper_names_each_surface_class():
    assert subject_format("tui") == "auth:v1:[provider,issuer,user]"
    assert subject_format("desktop") == "auth:v1:[provider,issuer,user]"
    assert subject_format("web") == "auth:v1:[provider,issuer,user]"
    assert subject_format("acp") == "local:<os-subject>"
    assert subject_format("local") == "local:<os-subject>"
    assert subject_format("telegram") == "<adapter-canonical-user-id>"
    assert subject_format("api_server") is None
    assert subject_format("hosted_room") is None
    assert subject_format("cron") is None
    assert subject_format("subagent") is None


def _config_with_subject(surface, subject_id, role="member"):
    return {
        "toolset_rbac": {
            "toolset_roles": {"owner": ["*"], "member": ["web"]},
            "subjects": {surface: {subject_id: role}},
        }
    }


@pytest.mark.parametrize(("surface", "subject_id"), VALID)
def test_config_accepts_canonical_subject_keys(surface, subject_id):
    policy = load_toolset_policy(_config_with_subject(surface, subject_id))
    assert policy.invalid is False
    assert policy.subjects[surface][subject_id] == "member"


INVALID_AS_CONFIG_KEY = [
    (surface, subject_id) for surface, subject_id in INVALID
    if isinstance(surface, str) and not isinstance(subject_id, (list, dict))
]


@pytest.mark.parametrize(("surface", "subject_id"), INVALID_AS_CONFIG_KEY)
def test_config_rejects_non_canonical_subject_keys(surface, subject_id, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(_config_with_subject(surface, subject_id))
    assert policy is not None and policy.invalid is True
    warnings = [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]
    assert len(warnings) == 1


@pytest.mark.parametrize("surface", ["api_server", "hosted_room", "cron", "subagent", "cli", "batch", "kanban", "telegramm", ""])
def test_surfaces_without_a_stage1_subject_reject_the_block(surface, caplog):
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        policy = load_toolset_policy(_config_with_subject(surface, "whatever"))
    assert policy is not None and policy.invalid is True
    warnings = [r for r in caplog.records if r.name == LOGGER and r.levelno == logging.WARNING]
    assert len(warnings) == 1


def test_extra_surfaces_use_the_messaging_format():
    policy = load_toolset_policy(_config_with_subject("irc", "nick1"), extra_surfaces={"irc"})
    assert policy.invalid is False
    assert policy.subjects["irc"]["nick1"] == "member"
    rejected = load_toolset_policy(_config_with_subject("irc", "local:Frank"), extra_surfaces={"irc"})
    assert rejected.invalid is True


def test_access_subject_is_frozen_and_typed():
    subject = AccessSubject("telegram", "12345", True, "messaging")
    assert (subject.surface, subject.subject_id, subject.verified, subject.provenance) == (
        "telegram", "12345", True, "messaging",
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        subject.subject_id = "other"  # type: ignore[misc]
    defaults = AccessSubject("telegram", "12345")
    assert defaults.verified is False and defaults.provenance == ""
    with pytest.raises(TypeError):
        AccessSubject("telegram", "12345", "yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        AccessSubject(None, "12345")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        AccessSubject("telegram", "12345", True, None)  # type: ignore[arg-type]
