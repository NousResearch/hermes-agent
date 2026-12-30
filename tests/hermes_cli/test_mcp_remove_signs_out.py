"""Removing an MCP server signs this agent out of it on every surface, as ``hermes mcp remove`` does; editing the
whole server list does not."""

from __future__ import annotations

import pytest

from hermes_cli.mcp_config import _get_mcp_servers, _save_mcp_server
from tools.mcp.auth import HermesTokenStorage


def _signed_in(name: str) -> HermesTokenStorage:
    assert _save_mcp_server(name, {"url": f"https://{name.replace('_', '-')}.example.com/mcp", "auth": "oauth"})
    storage = HermesTokenStorage(name)
    storage._tokens_path().parent.mkdir(parents=True, exist_ok=True)
    storage._tokens_path().write_text('{"access_token": "a", "refresh_token": "r"}', encoding="utf-8")
    storage._client_info_path().write_text('{"client_id": "c"}', encoding="utf-8")
    return storage


def _client():
    from starlette.testclient import TestClient
    from hermes_cli.web_server import _SESSION_HEADER_NAME, _SESSION_TOKEN, app

    return TestClient(app, headers={_SESSION_HEADER_NAME: _SESSION_TOKEN})


def _remove_over_rest(name: str) -> None:
    assert _client().delete(f"/api/mcp/servers/{name}").status_code == 200


def _remove_over_rpc(name: str) -> None:
    from tui_gateway import server

    response = server.handle_request({"id": "1", "method": "mcp.servers.remove", "params": {"name": name}})
    assert response["result"]["removed"] is True, response


@pytest.mark.parametrize("remove", [_remove_over_rest, _remove_over_rpc])
def test_removing_a_server_deletes_its_sign_in_and_no_other(_isolate_hermes_home, remove) -> None:
    gone, other = _signed_in("reports"), _signed_in("docs_prod")
    assert _save_mcp_server("docs.prod", {"command": "docs-bin"})  # shares docs_prod's token file name
    remove("reports")
    remove("docs.prod")
    assert list(_get_mcp_servers()) == ["docs_prod"]
    assert not gone._tokens_path().exists() and not gone._client_info_path().exists()
    assert other._tokens_path().exists() and other._client_info_path().exists()


def test_a_local_command_with_a_matching_name_does_not_keep_the_sign_in(_isolate_hermes_home) -> None:
    storage = _signed_in("docs_prod")
    assert _save_mcp_server("docs.prod", {"command": "docs-bin"})
    _remove_over_rpc("docs_prod")
    assert not storage._tokens_path().exists()


def test_a_sign_in_that_could_not_be_deleted_is_reported(_isolate_hermes_home, monkeypatch) -> None:
    storage = _signed_in("reports")

    def refuse(self) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(HermesTokenStorage, "remove", refuse)
    response = _client().delete("/api/mcp/servers/reports")
    assert response.status_code == 500 and "sign-in could not be deleted" in response.json()["detail"]
    assert _get_mcp_servers() == {} and storage._tokens_path().exists()


def test_saving_the_whole_server_list_keeps_the_sign_in(_isolate_hermes_home) -> None:
    storage = _signed_in("reports")
    assert _client().put("/api/mcp/servers", json={"servers": {}}).status_code == 200
    assert _get_mcp_servers() == {} and storage._tokens_path().exists()
