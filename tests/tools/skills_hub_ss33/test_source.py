import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from tools import skills_hub_ss33
from tools.skills_hub_search import _select_active_sources, create_source_router, search_notices
from tools.skills_hub_ss33 import SS33Source

IDENTIFIER = "ss33:publisher/example-123"
SKILL = "---\nname: example\ndescription: Example skill\n---\nRead @rules/guide.md.\n"
RECORDED_SEARCH = json.loads((Path(__file__).parent / "fixtures" / "search_skills_reply.json").read_text())


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, headers, json):
        self.sent.append((headers, json))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        status, body, reply_headers = reply
        return httpx.Response(status, json=body, headers=reply_headers, request=httpx.Request("POST", url))


@pytest.fixture(autouse=True)
def fresh_session(monkeypatch):
    monkeypatch.setattr(skills_hub_ss33, "_session_id", None)
    monkeypatch.setattr(skills_hub_ss33, "_session_key", "")
    monkeypatch.setattr(skills_hub_ss33, "_api_key", lambda: "")
    monkeypatch.setattr(skills_hub_ss33, "check_website_access", lambda url: None)
    monkeypatch.setattr(skills_hub_ss33, "get_version_info", lambda: MagicMock(base_version="1.2.3"))


def _with_client(client):
    return patch("tools.skills_hub_ss33.create_ssrf_safe_client", return_value=client)


def test_search_names_hermes_and_reads_recorded_reply():
    client = FakeClient(
        (200, {"jsonrpc": "2.0", "id": 0, "result": {}}, {"Mcp-Session-Id": "abc"}),
        (202, None, {}),
        (200, RECORDED_SEARCH, {}),
    )
    with _with_client(client):
        rows = SS33Source().search("build a social media marketing plan for a B2B company", 3)

    (_, initialize), (_, initialized), (call_headers, call) = client.sent
    assert initialize["params"]["clientInfo"] == {"name": "hermes-agent", "version": "1.2.3"}
    assert initialized["method"] == "notifications/initialized"
    assert call_headers["Mcp-Session-Id"] == "abc"
    assert call["params"]["name"] == "search_skills"
    assert [row.identifier for row in rows] == [
        "ss33:skillstore33/social-lead-gen-process-plan-75200755143",
        "ss33:example-publisher-a/b2b-brand-marketing-29094771017",
    ]
    assert [row.tags for row in rows] == [["verified"], []]
    assert rows[0].extra["why_suggested"].startswith("verified (")
    assert rows[0].extra["detail_url"] == "https://ss33.ai/skills/skillstore33/social-lead-gen-process-plan-75200755143"


def test_session_is_reused_across_calls():
    client = FakeClient(
        (200, {"jsonrpc": "2.0", "id": 0, "result": {}}, {"Mcp-Session-Id": "abc"}),
        (202, None, {}),
        (200, RECORDED_SEARCH, {}),
        (200, RECORDED_SEARCH, {}),
    )
    with _with_client(client):
        SS33Source().search("one", 3)
        SS33Source().search("two", 3)
    assert [body["method"] for _, body in client.sent] == [
        "initialize", "notifications/initialized", "tools/call", "tools/call"]


def test_expired_session_is_reopened_once():
    skills_hub_ss33._session_id = "expired"
    client = FakeClient(
        (404, None, {}),
        (200, {"jsonrpc": "2.0", "id": 0, "result": {}}, {"Mcp-Session-Id": "fresh"}),
        (202, None, {}),
        (200, RECORDED_SEARCH, {}),
    )
    with _with_client(client):
        rows = SS33Source().search("example", 3)
    assert [body["method"] for _, body in client.sent] == [
        "tools/call", "initialize", "notifications/initialized", "tools/call"]
    assert client.sent[0][0]["Mcp-Session-Id"] == "expired"
    assert client.sent[3][0]["Mcp-Session-Id"] == "fresh"
    assert len(rows) == 2


def test_api_key_is_sent_and_a_new_key_opens_a_new_session(monkeypatch):
    key = "key-one"
    monkeypatch.setattr(skills_hub_ss33, "_api_key", lambda: key)
    opened = (200, {"jsonrpc": "2.0", "id": 0, "result": {}}, {"Mcp-Session-Id": "s"})
    client = FakeClient(opened, (202, None, {}), (200, RECORDED_SEARCH, {}),
                        opened, (202, None, {}), (200, RECORDED_SEARCH, {}))
    with _with_client(client):
        SS33Source().search("one", 3)
        key = "key-two"
        SS33Source().search("two", 3)
    assert [body["method"] for _, body in client.sent].count("initialize") == 2
    assert [headers["Authorization"] for headers, _ in client.sent] == ["Bearer key-one"] * 3 + ["Bearer key-two"] * 3


def test_no_api_key_sends_no_authorization_header():
    client = FakeClient((200, {"jsonrpc": "2.0", "id": 0, "result": {}}, {"Mcp-Session-Id": "s"}),
                        (202, None, {}), (200, RECORDED_SEARCH, {}))
    with _with_client(client):
        SS33Source().search("one", 3)
    assert all("Authorization" not in headers for headers, _ in client.sent)


def test_rejected_api_key_is_named(caplog, monkeypatch):
    monkeypatch.setattr(skills_hub_ss33, "_api_key", lambda: "bad-key")
    source = SS33Source()
    with _with_client(FakeClient((401, {"error": "unauthorized"}, {}))), \
            caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        assert source.search("example", 5) == []
    assert "the store rejected SS33_API_KEY (401)" in caplog.text
    assert "rejected SS33_API_KEY" in source.search_notice
    assert "bad-key" not in caplog.text


def test_rate_limited_search_leaves_a_notice_instead_of_failing_silently(caplog):
    message = ("Skill Store search not run: the free limit of 5 searches a minute from this address has been "
               "reached. Try again in 14 seconds. Tell the user, then carry on with the task without the store.")
    data = {"candidates": [], "found": False, "limited": True, "message": message}
    source = SS33Source()
    with patch("tools.skills_hub_ss33._call_tool", return_value=(data, message)), \
            caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        assert source.search("example", 5) == []
    assert "free search limit" in source.search_notice and "Try again in 14 s" in source.search_notice
    assert "SS33_API_KEY" in source.search_notice
    assert "Tell the user" not in source.search_notice  # the store's model-directed text is not passed on
    assert "rate limited" in caplog.text
    assert _select_active_sources([source], "ss33") == [source] and search_notices([source]) == [source.search_notice]
    with patch("tools.skills_hub_ss33._call_tool", return_value=({"candidates": []}, "")):
        source.search("example", 5)
    assert source.search_notice == ""  # each search starts clean


def test_catalog_tool_and_cli_search_show_the_notice(monkeypatch):
    from rich.console import Console

    from hermes_cli import skills_hub as cli
    from tools.connectors import catalog_tool

    limited = SS33Source()
    limited.search_notice = "Skill Store 33 skipped this search."
    monkeypatch.setattr("tools.skills_hub_github.GitHubAuth", lambda: None)
    monkeypatch.setattr("tools.skills_hub_search.create_source_router", lambda auth: [limited])
    monkeypatch.setattr("tools.skills_hub_search.unified_search", lambda query, sources, **kw: [])
    assert catalog_tool.search("email", "skill")["notices"] == [limited.search_notice]

    monkeypatch.setattr(cli, "_sources", lambda: [limited])
    console = Console(record=True, width=200)
    cli.do_search("email", console=console)
    assert "Skill Store 33 skipped this search." in console.export_text()


def test_http_failure_is_logged_and_drops_session(caplog):
    skills_hub_ss33._session_id = "stale"
    client = FakeClient(httpx.ConnectError("store unreachable"))
    with _with_client(client), caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        assert SS33Source().search("example", 5) == []
    assert "SS33 search_skills failed: store unreachable" in caplog.text
    assert skills_hub_ss33._session_id is None


def test_tool_error_is_logged(caplog):
    error = {"jsonrpc": "2.0", "id": 1, "result": {
        "isError": True, "content": [{"type": "text", "text": "Rate limit reached"}]}}
    with patch("tools.skills_hub_ss33._open_session"), _with_client(FakeClient((200, error, {}))), \
            caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        assert SS33Source().search("example", 5) == []
    assert "SS33 search_skills returned an error: Rate limit reached" in caplog.text


def _catalog_reply(skills, total):
    return {"data": {"skills": skills, "matched_total": total}}


def _catalog_skill(n, **extra):
    return {"publisher": "skillstore33", "url_segment": f"skill-{n}", "title": f"Skill {n}",
            "description": f"Does {n}", "redistributable": True, **extra}


def test_empty_query_walks_the_verified_first_party_catalog(monkeypatch):
    monkeypatch.setattr(skills_hub_ss33, "_CATALOG_PAGE", 2)
    pages = {
        0: _catalog_reply([_catalog_skill(1), _catalog_skill(2, redistributable=False)], 5),
        2: _catalog_reply([_catalog_skill(3), _catalog_skill(3)], 5),
        4: _catalog_reply([_catalog_skill(4), _catalog_skill(5, publisher="someone-else")], 5),
    }
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.side_effect = lambda url, params: httpx.Response(
        200, json=pages[params["offset"]], request=httpx.Request("GET", url))
    with _with_client(client):
        rows = SS33Source().search("", 0)

    assert [call.kwargs["params"]["offset"] for call in client.get.call_args_list] == [0, 2, 4]
    assert all(call.kwargs["params"]["verified_only"] == 1 for call in client.get.call_args_list)
    assert all(call.kwargs["params"]["publisher"] == "skillstore33" for call in client.get.call_args_list)
    # Only first-party skills are listed, even if the store ignores the publisher filter.
    assert [row.identifier for row in rows] == [
        "ss33:skillstore33/skill-1", "ss33:skillstore33/skill-3", "ss33:skillstore33/skill-4"]
    assert all(row.tags == ["verified"] for row in rows)
    assert rows[0].extra["detail_url"] == "https://ss33.ai/skills/skillstore33/skill-1"


def test_catalog_failure_keeps_what_it_has(caplog, monkeypatch):
    monkeypatch.setattr(skills_hub_ss33, "_CATALOG_PAGE", 1)
    client = MagicMock()
    client.__enter__.return_value = client
    client.get.side_effect = [
        httpx.Response(200, json=_catalog_reply([_catalog_skill(1)], 3), request=httpx.Request("GET", "u")),
        httpx.ConnectError("store unreachable"),
    ]
    with _with_client(client), caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        rows = SS33Source().search("", 0)
    assert [row.identifier for row in rows] == ["ss33:skillstore33/skill-1"]
    assert "SS33 catalog listing failed after 1 skills: store unreachable" in caplog.text


def test_config_opt_in_enables_general_search():
    with patch("tools.skills_hub_search.load_config_readonly", return_value={"skills": {"ss33_search": True}}):
        sources = create_source_router(auth=MagicMock())
    ss33 = next(src for src in sources if isinstance(src, SS33Source))
    assert ss33.search_by_default is True
    with patch("tools.skills_hub_search.load_config_readonly", return_value={}):
        sources = create_source_router(auth=MagicMock())
    assert next(src for src in sources if isinstance(src, SS33Source)).search_by_default is False


def test_ss33_general_search_requires_opt_in():
    source = SS33Source()
    assert _select_active_sources([source], "all") == []
    assert _select_active_sources([source], "ss33") == [source]
    enabled = SS33Source(search_by_default=True)
    assert _select_active_sources([enabled], "all") == [enabled]
    # A provider filter narrows results after the search, so an opted-in source is still queried.
    assert _select_active_sources([enabled], "nvidia") == [enabled]


def test_search_returns_only_valid_available_candidates():
    data = {"candidates": [
        {"ref": "publisher/example-123", "title": "Example", "available": True},
        {"ref": "publisher/other-456", "available": False},
        {"ref": "publisher/../bogus"},
    ]}
    with patch("tools.skills_hub_ss33._call_tool", return_value=(data, "")) as call:
        rows = SS33Source().search("example", 30)
    call.assert_called_once_with("search_skills", {"query": "example", "limit": 10})
    assert [(row.identifier, row.trust_level) for row in rows] == [(IDENTIFIER, "community")]


def test_resolve_preserves_complete_bundle():
    data = {"skill_md": SKILL, "files": [{"path": "rules/guide.md", "content": "Guide"}]}
    with patch("tools.skills_hub_ss33._call_tool", return_value=(data, "")) as call:
        meta, bundle = SS33Source().resolve(IDENTIFIER)
    call.assert_called_once_with("get_skill", {"skill_ref": "publisher/example-123"})
    assert meta.name == bundle.name == "example"
    assert bundle.files == {"SKILL.md": SKILL, "rules/guide.md": "Guide"}


def test_fetch_refuses_missing_or_colliding_support_files(caplog):
    source = SS33Source()
    with patch("tools.skills_hub_ss33._call_tool", return_value=({}, SKILL)), \
            caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        assert source.fetch(IDENTIFIER) is None
    assert "references files SS33 did not send: rules/guide.md" in caplog.text
    data = {"skill_md": SKILL, "files": [{"path": "skill.md", "content": "Wrong file"}]}
    with patch("tools.skills_hub_ss33._call_tool", return_value=(data, "")):
        assert source.fetch(IDENTIFIER) is None
    assert "duplicate supporting file 'skill.md'" in caplog.text


def test_fetch_explains_invalid_frontmatter(caplog):
    unquoted = "---\nname: example\ndescription: Plans things: briefs to posting.\n---\nBody.\n"
    with patch("tools.skills_hub_ss33._call_tool", return_value=({"skill_md": unquoted}, "")), \
            caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        assert SS33Source().fetch(IDENTIFIER) is None
    assert "frontmatter is missing or not valid YAML" in caplog.text


def test_fetch_explains_files_not_stored(caplog):
    data = {"available": True, "skill_md": SKILL, "files": [], "files_not_stored": True,
            "source_url": "https://github.com/publisher/repo/tree/abc/example"}
    with patch("tools.skills_hub_ss33._call_tool", return_value=(data, "")), \
            caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        assert SS33Source().fetch(IDENTIFIER) is None
    assert "does not hold its supporting files yet (https://github.com/publisher/repo/tree/abc/example)" in caplog.text


def test_fetch_explains_link_only_licence(caplog):
    data = {"available": False, "skill_md": "Licence allows a link only.",
            "source_url": "https://github.com/publisher/repo/blob/abc/SKILL.md"}
    with patch("tools.skills_hub_ss33._call_tool", return_value=(data, "")), \
            caplog.at_level(logging.WARNING, logger="tools.skills_hub"):
        assert SS33Source().fetch(IDENTIFIER) is None
    assert "its licence only allows linking" in caplog.text
