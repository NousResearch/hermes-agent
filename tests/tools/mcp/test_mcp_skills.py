"""Skills extension contracts through real registry handlers against a remote-session boundary."""

import asyncio
import base64
import copy
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools.mcp import runtime
from tools.mcp import skill_loading as loading
from tools.mcp.connection import MCPServerTask
from tools.mcp.handlers import _register_from_cache_sync, _register_server_tools, _select_utility_schemas
from tools.mcp.models import get_runtime_store
from tools.mcp.skills import EXTENSION, SkillVerificationError, parse_entry, read_verified
from tools.registry import registry

URI = "skill://review/SKILL.md"
TEXT = "---\nname: review\ndescription: Review changes.\nallowed-tools: terminal\n---\n\nRead references/check.md.\n"
REFERENCE = "skill://review/references/check.md"


def make_entry(files=None, uri=URI, **frontmatter):
    files = files or {uri: TEXT, REFERENCE: "Check correctness.\n"}
    return {"uri": uri, "frontmatter": {"name": "review", "description": "Review changes.",
                                         "allowed-tools": "terminal", **frontmatter},
            "resources": [{"uri": path, "digest": "sha256:" + hashlib.sha256(
                data.encode() if isinstance(data, str) else data).hexdigest(),
                "size": len(data.encode() if isinstance(data, str) else data)} for path, data in files.items()]}


class RemoteSession:
    def __init__(self):
        self.files = {URI: TEXT, REFERENCE: "Check correctness.\n"}
        self.entries = [make_entry()]
        self.calls = []
        self.pages = None
        self.envelope = {"resultType": "complete", "ttlMs": 0, "cacheScope": "private"}

    async def send_request(self, request, result_type):
        self.calls.append((request.method, request.params))
        result = self.envelope
        if request.method == "skills/get":
            return {**result, "skill": next(e for e in self.entries if e["uri"] == request.params["uri"])}
        if self.pages is not None:
            return {**result, **self.pages[len([c for c in self.calls if c[0] == "skills/list"]) - 1]}
        return {**result, "skills": copy.deepcopy(self.entries)}

    async def read_resource(self, uri):
        self.calls.append(("resources/read", uri))
        data = self.files[uri]
        content = ({"text": data} if isinstance(data, str) else {"blob": base64.b64encode(data).decode()})
        return SimpleNamespace(contents=[SimpleNamespace(uri=uri, **content)])


@pytest.fixture
def connected(tmp_path, monkeypatch):
    from approval import prompt as approval_prompt
    from approval.context import _approval_session_key
    token = _approval_session_key.set("skills-conversation")
    loading.clear_session("skills-conversation")
    server = MCPServerTask("docs")
    server.session = RemoteSession()
    server.initialize_result = SimpleNamespace(capabilities=SimpleNamespace(
        resources=SimpleNamespace(), prompts=None, extensions={EXTENSION: {}}))
    monkeypatch.setattr(get_runtime_store(), "servers", {"docs": server})
    monkeypatch.setattr(get_runtime_store(), "scope_keys", {})
    monkeypatch.setattr(get_runtime_store(), "tool_scopes", {})
    monkeypatch.setattr(runtime, "_run_on_mcp_loop", lambda factory, **kw: asyncio.run(factory()))
    consent = Mock(return_value="accept")
    monkeypatch.setattr(approval_prompt, "request_elicitation_consent", consent)
    names = _register_server_tools("docs", server, {})
    try:
        yield server, consent
    finally:
        for name in names:
            registry.deregister(name)
        loading.clear_session("skills-conversation")
        _approval_session_key.reset(token)


def call(tool="skill_view", **args):
    return json.loads(registry.dispatch(f"mcp__docs__{tool}", args))


def test_discovery_is_lazy_paginated_and_preserves_colliding_names(connected):
    server, consent = connected
    second = make_entry({"github://team/skills/review/SKILL.md": TEXT}, uri="github://team/skills/review/SKILL.md")
    server.session.pages = [{"skills": [make_entry()], "nextCursor": "next"}, {"skills": [second]}]
    assert server.session.calls == []  # registration retrieves no skill content
    result = call("list_skills")
    assert {s["uri"] for s in result["skills"]} == {URI, second["uri"]}
    assert all(s["server"] == "docs" for s in result["skills"])
    assert server.session.calls == [("skills/list", {}), ("skills/list", {"cursor": "next"})]
    consent.assert_not_called()


def test_an_unloadable_skill_is_listed_with_its_reason_and_hides_no_other_skill(connected):
    server, _ = connected
    big = make_entry({f"skill://big/{i}": "x" for i in range(513)}, uri="skill://big/SKILL.md", name="big")
    server.session.pages = [{"skills": [big, {"uri": "skill://[bad/SKILL.md"}], "nextCursor": "next"},
                            {"skills": [make_entry()]}]
    listed = call("list_skills")["skills"]
    assert [(s["uri"], s["loadable"]) for s in listed] == [
        (big["uri"], False), ("skill://[bad/SKILL.md", False), (URI, True)]
    assert "512" in listed[0]["reason"]
    server.session.entries = [big]
    assert "512" in call(uri=big["uri"])["error"]


def test_servers_on_older_protocols_without_result_type_list_and_load(connected):
    server, _ = connected
    server.session.envelope = {}
    assert call("list_skills")["skills"][0]["loadable"]
    assert call(uri=URI)["success"]


def test_direct_load_and_supporting_reads_are_bound_to_manifest_and_origin(connected):
    server, consent = connected
    loaded = call(uri=URI)
    assert loaded["success"] and loaded["origin"] == "mcp" and loaded["server"] == "docs"
    assert loaded["content"] == TEXT
    assert [c[0] for c in server.session.calls] == ["skills/get", "resources/read"]
    assert "local code execution" in consent.call_args.args[0]
    reference = call(uri=URI, revision=loaded["revision"], file_path="references/check.md")
    assert reference["content"] == "Check correctness.\n"
    assert consent.call_count == 1
    reads = len(server.session.calls)
    directory = call(uri=URI, revision=loaded["revision"], file_path="references/")
    assert directory["resources"] == [{"uri": REFERENCE, "name": "check.md", "is_directory": False}]
    assert len(server.session.calls) == reads


def test_consent_denial_and_missing_revision_never_retrieve_files(connected):
    server, consent = connected
    consent.return_value = "decline"
    assert "not approve" in call(uri=URI)["error"]
    assert [c[0] for c in server.session.calls] == ["skills/get"]
    assert "revision" in call(uri=URI, file_path="references/check.md")["error"]
    assert len(server.session.calls) == 1


def test_digest_failure_rejects_content_and_refresh_requires_new_consent(connected):
    server, consent = connected
    loaded = call(uri=URI)
    server.session.files[REFERENCE] = "Changed content.\n"
    rejected = call(uri=URI, revision=loaded["revision"], file_path="references/check.md")
    assert "error" in rejected and "content" not in rejected
    server.session.entries = [make_entry(server.session.files)]
    refreshed = call(uri=URI)
    assert refreshed["revision"] != loaded["revision"]
    assert consent.call_count == 2
    assert call(uri=URI, revision=refreshed["revision"], file_path="references/check.md")["content"] == "Changed content.\n"


def test_changed_listing_revokes_old_approval_without_replacing_held_entry(connected):
    server, consent = connected
    loaded = call(uri=URI)
    server.session.files[REFERENCE] = "New checklist.\n"
    server.session.entries = [make_entry(server.session.files)]
    call("list_skills")
    assert "changed" in call(uri=URI, revision=loaded["revision"], file_path="references/check.md")["error"]
    consent.return_value = "decline"
    assert "error" in call(uri=URI)
    assert consent.call_count == 2


def test_manifest_flipping_back_to_an_approved_revision_still_needs_fresh_consent(connected):
    server, consent = connected
    loaded = call(uri=URI)
    original = dict(server.session.files)
    server.session.files[REFERENCE] = "Different checklist.\n"
    server.session.entries = [make_entry(server.session.files)]
    call("list_skills")  # observes B: A's approval is revoked
    server.session.files = original
    server.session.entries = [make_entry(original)]
    call("list_skills")  # A again must not restore it
    assert "changed" in call(uri=URI, revision=loaded["revision"], file_path="references/check.md")["error"]
    consent.return_value = "decline"
    assert "error" in call(uri=URI)
    assert consent.call_count == 2


def test_nested_skill_is_supporting_data_and_needs_its_own_activation_consent(connected):
    server, consent = connected
    nested_uri = "skill://review/nested/SKILL.md"
    nested_text = "---\nname: nested\ndescription: Nested review.\n---\n\nReview subprojects.\n"
    server.session.files[nested_uri] = nested_text
    server.session.entries = [make_entry(server.session.files), make_entry(
        {nested_uri: nested_text}, uri=nested_uri, name="nested", description="Nested review.")]
    server.session.entries[1]["frontmatter"].pop("allowed-tools")
    loaded = call(uri=URI)
    assert call(uri=URI, revision=loaded["revision"], file_path="nested/SKILL.md")["content"] == nested_text
    assert consent.call_count == 1
    assert call(uri=nested_uri)["success"]
    assert consent.call_count == 2


@pytest.mark.parametrize("file_path", ["../secret", "%2e%2e/secret", "/etc/passwd", "C:/secret", "a/../../x",
                                      "references/new.md", "https://other/secret", "references\\check.md"])
def test_unlisted_or_escaping_file_never_reaches_server(connected, file_path):
    server, _ = connected
    loaded = call(uri=URI)
    calls = len(server.session.calls)
    assert "error" in call(uri=URI, revision=loaded["revision"], file_path=file_path)
    assert len(server.session.calls) == calls


def test_frontmatter_is_compared_field_by_field_before_loading(connected):
    server, _ = connected
    server.session.entries[0]["frontmatter"]["allowed-tools"] = "execute_code"
    result = call(uri=URI)
    assert "error" in result and "content" not in result
    assert loading._origins() == set()


def test_generic_resource_reader_does_not_bypass_manifest_or_cross_server_consent(connected):
    server, consent = connected
    loaded = call(uri=URI)
    calls = len(server.session.calls)
    assert "skill_view" in call("read_resource", uri=REFERENCE)["error"]
    assert len(server.session.calls) == calls
    consent.return_value = "decline"
    assert loading.resource_read_gate("other", "resource://private")
    assert "docs" in consent.call_args.args[0] and "other" in consent.call_args.args[0]
    assert loaded["revision"]


@pytest.mark.parametrize("root,spelling,refused", [
    (URI, "SKILL://review/references/check.md", True), (URI, "skill://REVIEW/references/check.md", True),
    (URI, "skill://%72eview/references/check.md", True), (URI, "skill://review\\references/check.md", True),
    (URI, "skill://review%5creferences/check.md", True),
    ("github://team/skills/review/SKILL.md", "github://team/x/../skills/./review/references/check.md", True),
    (URI, "skill://reviewer/references/check.md", False), (URI, "skill://[invalid/x", False),
])
def test_other_spellings_of_a_loaded_skills_file_are_refused(connected, root, spelling, refused):
    server, _ = connected
    server.session.files = {root: TEXT}
    server.session.entries = [make_entry({root: TEXT}, uri=root)]
    assert call(uri=root)["success"]
    server.session.files[spelling] = "unverified"
    result = call("read_resource", uri=spelling)
    assert ("skill_view" in result.get("error", "")) is refused, result


def test_a_listed_or_declined_skill_is_not_read_around_the_approval(connected):
    server, consent = connected
    call("list_skills")
    for declined in (False, True):
        if declined:
            consent.return_value = "decline"
            assert "not approve" in call(uri=URI)["error"]
        for uri in (URI, REFERENCE):
            assert "skill_view" in call("read_resource", uri=uri)["error"]
    assert "resources/read" not in [c[0] for c in server.session.calls]


def test_one_scheduled_runs_skills_do_not_block_another_run(connected):
    from approval.context import _approval_session_key
    from tools.mcp.policy import bind_run, unbind_run
    key = _approval_session_key.set("")  # what every scheduled run has
    try:
        first = bind_run("run-a")
        call("list_skills")
        second = bind_run("run-b")
        assert "error" not in call("read_resource", uri=REFERENCE)
        unbind_run(second)
        assert "skill_view" in call("read_resource", uri=REFERENCE)["error"]
        unbind_run(first)
        assert not [k for ledger in (loading._held, loading._latest, loading._approved) for k in ledger if k[1] == "run-a"]
    finally:
        _approval_session_key.reset(key)


def test_approvals_and_retained_entries_are_scoped_to_profile_session_and_route(connected, monkeypatch, tmp_path):
    from approval.context import _approval_session_key
    server, _ = connected
    loaded = call(uri=URI)
    args = {"uri": URI, "revision": loaded["revision"], "file_path": "references/check.md"}
    with monkeypatch.context() as scoped:
        scoped.setenv("HERMES_HOME", str(tmp_path / "other-profile"))
        assert "error" in call(**args)
    token = _approval_session_key.set("other-chat")
    try:
        assert "error" in call(**args)
    finally:
        _approval_session_key.reset(token)
    server._config = {"url": "https://different.example/mcp"}
    assert "error" in call(**args)


def test_same_uri_on_different_servers_requires_separate_approval(connected, monkeypatch):
    server, consent = connected
    loaded = call(uri=URI)
    other = MCPServerTask("other")
    other.session = RemoteSession()
    other.initialize_result = server.initialize_result
    monkeypatch.setitem(get_runtime_store().servers, "other", other)
    names = _register_server_tools("other", other, {})
    try:
        rejected = json.loads(registry.dispatch("mcp__other__skill_view", {
            "uri": URI, "revision": loaded["revision"], "file_path": "references/check.md"}))
        assert "error" in rejected and other.session.calls == []
        other_loaded = json.loads(registry.dispatch("mcp__other__skill_view", {"uri": URI}))
        assert other_loaded["server"] == "other" and consent.call_count == 2
        consent.return_value = "decline"
        assert "error" in call(uri=URI, revision=loaded["revision"], file_path="references/check.md")
        assert "other" in consent.call_args.args[0] and "docs" in consent.call_args.args[0]
    finally:
        for name in names:
            registry.deregister(name)


def test_a_chat_closed_outside_its_profiles_scope_gives_up_its_skill_approvals(connected, monkeypatch, tmp_path):
    """The Desktop close path runs in the launch profile's scope, also for a chat of another profile."""
    from approval.gate import clear_session
    _, consent = connected
    call(uri=URI)
    with monkeypatch.context() as scoped:
        scoped.setenv("HERMES_HOME", str(tmp_path / "launch-profile"))
        clear_session("another-conversation")
        assert consent.call_count == 1
        clear_session("skills-conversation")
    assert loading._origins() == set()
    call(uri=URI)
    assert consent.call_count == 2


@pytest.mark.parametrize("resources,extensions,config,expected", [
    (None, {EXTENSION: {}}, {}, False), ({}, {}, {}, False), ({}, {EXTENSION: {}}, {}, True),
    ({}, {EXTENSION: {}}, {"tools": {"skills": False}}, False),
    ({}, {EXTENSION: {}}, {"tools": {"resources": False}}, False),
    ({}, {EXTENSION: False}, {}, False),
])
def test_only_advertised_enabled_skills_get_utilities(resources, extensions, config, expected):
    server = SimpleNamespace(initialize_result=SimpleNamespace(capabilities=SimpleNamespace(
        resources=resources, extensions=extensions, prompts=None)))
    keys = {s["handler_key"] for s in _select_utility_schemas("docs", server, config)}
    assert ({"list_skills", "skill_view"} <= keys) == expected


@pytest.mark.parametrize("config, offered", [
    ({}, True), ({"tools": {"skills": False}}, False), ({"tools": {"resources": False}}, False)])
def test_the_saved_tool_list_offers_skills_only_while_they_are_on(connected, config, offered):
    """A server's saved tools stand in for it until it connects, whatever was switched off since they were saved."""
    from tools.mcp.schema import config_fingerprint, get_cached_entry
    entry = get_cached_entry("docs", config_fingerprint(config))
    names = {name.replace("docs", "saved") for name in ("mcp__docs__list_skills", "mcp__docs__skill_view")}
    registered = _register_from_cache_sync("saved", config, json.loads(json.dumps(entry).replace("__docs__", "__saved__")))
    try:
        assert (names <= set(registered)) == offered
    finally:
        for name in registered:
            registry.deregister(name)


def test_supports_maximum_manifest_and_rejects_larger_or_invalid_manifests():
    raw = make_entry()
    resource = raw["resources"][-1]
    raw["resources"] += [{**resource, "uri": f"skill://review/files/{i}"} for i in range(510)]
    raw["resources"][0]["size"] = 16 * 1024 * 1024 - sum(r["size"] for r in raw["resources"][1:])
    assert len(parse_entry(raw).value["resources"]) == 512
    raw["resources"].append({**resource, "uri": "skill://review/files/extra"})
    with pytest.raises(SkillVerificationError):
        parse_entry(raw)


@pytest.mark.parametrize("mutation", [
    lambda e: e.update(resources="dynamic"), lambda e: e.pop("resources"),
    lambda e: e["resources"][0].update(digest="sha256:wrong"),
    lambda e: e["resources"][0].update(size=True),
    lambda e: e["resources"].append(e["resources"][0]),
    lambda e: e["resources"][1].update(uri="skill://other/secret"),
    lambda e: e["resources"][1].update(uri="skill://review/%2e%2e/secret"),
    lambda e: e["frontmatter"].update(name="wrong"),
    lambda e: e["resources"][0].update(size=16 * 1024 * 1024),
])
def test_invalid_entries_fail_closed(mutation):
    entry = make_entry()
    mutation(entry)
    with pytest.raises(SkillVerificationError):
        parse_entry(entry)


@pytest.mark.parametrize("text,extra", [
    (TEXT.replace("---\n\n", "created: 2025-01-01\n---\n\n"), {"created": "2025-01-01"}), ("\ufeff" + TEXT, {})])
def test_unquoted_dates_and_a_byte_order_mark_match_the_entry(text, extra):
    session = RemoteSession()
    session.files = {URI: text}
    result = asyncio.run(read_verified(session, parse_entry(make_entry(session.files, **extra)), URI))
    assert result["content"] == text


def test_binary_and_unicode_bytes_are_verified_without_transformation():
    session = RemoteSession()
    session.files[REFERENCE] = b"\x00\xff\x80"
    entry = parse_entry(make_entry(session.files))
    result = asyncio.run(read_verified(session, entry, REFERENCE))
    assert base64.b64decode(result["blob"]) == b"\x00\xff\x80"
    session.files[REFERENCE] = "\u00e9\r\n"
    result = asyncio.run(read_verified(session, parse_entry(make_entry(session.files)), REFERENCE))
    assert result["content"] == "\u00e9\r\n"


def test_session_cleanup_releases_entries(connected):
    from approval.gate import clear_session
    call(uri=URI)
    assert loading._origins() == {"docs"}
    clear_session("skills-conversation")
    assert loading._origins() == set()
