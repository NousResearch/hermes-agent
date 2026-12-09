"""End-to-end behaviour contracts for Wave 1 plain-MCP manage_connections."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from unittest.mock import patch

from hermes_cli.config import load_config
from hermes_constants import get_hermes_home
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.connectors import live
from tools.connectors.contract import TargetState
from tools.connectors.run import respond as respond_op
from tools.connectors.tool import manage_connections


def _drive_card(answers: list[dict], *, session_id: str = "s-w1"):
    """Callback that answers a live connection.request (and retries after a failed probe)."""
    from tests.waiting import wait_until

    seen: list[dict] = []

    def callback(req: dict) -> None:
        seen.append(req)
        op_id = req["op_id"]

        def run_sequence() -> None:
            for idx, ans in enumerate(answers):
                op = live.get(session_id, op_id)
                if op is None or op.settled:
                    return
                if idx > 0:
                    target_op = op
                    wait_until(
                        lambda o=target_op: any(t.state == TargetState.failed for t in o.targets) or o.settled,
                        timeout=15.0,
                    )
                    if op.settled:
                        return
                respond_op(op, json.dumps(ans))

        threading.Thread(target=run_sequence, daemon=True).start()

    return callback, seen


def test_plain_mcp_install_retry_update_disable_remove_over_real_http_wire():
    """Real HTTP MCP wire test: bad-key rollback + in-place retry, update diff, status, disable, remove."""
    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        srv.faults.require_bearer = "good-secret-token"
        url = srv.url
        env_path = Path(get_hermes_home()) / ".env"

        # 1. Install with bad key first -> probe fails, .env and config.yaml stay clean -> retry in place succeeds.
        cb, _ = _drive_card([
            {"targets": [{"name": "demo", "status": "approved", "env": {"DEMO_TOKEN": "wrong-token"}}]},
            {"targets": [{"name": "demo", "status": "approved", "env": {"DEMO_TOKEN": "good-secret-token"}}]},
        ])
        with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
            out = json.loads(manage_connections(
                {
                    "action": "install",
                    "connectors": [{
                        "name": "demo",
                        "mcp": True,
                        "url": url,
                        "headers": {"Authorization": "Bearer ${DEMO_TOKEN}"},
                        "env_keys": ["DEMO_TOKEN"],
                    }],
                },
                connection_callback=cb,
                session_id="s-w1",
            ))

        (row,) = out["targets"]
        assert row["state"] == TargetState.connected.value
        assert "tools" not in row
        assert row["tool_count"] >= 1
        assert "tools_listing" in row
        assert env_path.exists() and "DEMO_TOKEN=good-secret-token" in env_path.read_text(encoding="utf-8")
        assert (env_path.stat().st_mode & 0o777) == 0o600
        assert load_config()["mcp_servers"]["demo"]["url"] == url

        # Seed non-launch settings to prove updates preserve them instead of overwriting wholesale.
        from hermes_cli.config import save_config
        cfg_before_update = load_config()
        cfg_before_update["mcp_servers"]["demo"]["timeout"] = 42
        cfg_before_update["mcp_servers"]["demo"]["tools"] = {"include": ["read_item"]}
        save_config(cfg_before_update)

        # 2. Re-installing existing plain server marks update=True, preserves non-launch settings, and keeps saved .env secret when blank.
        cb_upd, seen_upd = _drive_card([{"targets": [{"name": "demo", "status": "approved", "env": {"DEMO_TOKEN": ""}}]}])
        with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
            upd = json.loads(manage_connections(
                {
                    "action": "install",
                    "connectors": [{
                        "name": "demo",
                        "mcp": True,
                        "url": url + "?v=2",
                        "headers": {"Authorization": "Bearer ${DEMO_TOKEN}"},
                        "env_keys": ["DEMO_TOKEN"],
                    }],
                },
                connection_callback=cb_upd,
                session_id="s-w1",
            ))
        req_target = seen_upd[0]["targets"][0]
        assert req_target["update"] is True
        assert req_target["launch"]["previous_target"] == url
        assert req_target["required_env"][0]["required"] is False
        assert upd["targets"][0]["state"] == TargetState.connected.value
        updated_entry = load_config()["mcp_servers"]["demo"]
        assert updated_entry["timeout"] == 42
        assert updated_entry["tools"] == {"include": ["read_item"]}

        # 3. Unified cached status finds demo under kind="mcp" with non-zero tool_count.
        st = json.loads(manage_connections({"action": "status", "kind": "mcp", "query": "dem"}))
        assert [r["name"] for r in st["mcp_servers"]] == ["demo"]
        assert st["mcp_servers"][0]["state"] == "connected"
        assert st["mcp_servers"][0]["tool_count"] >= 1

        # 3b. Updating a server with tools.include: [] and resources/prompts disabled succeeds cleanly with 0 tools and no discovery_error.
        cfg_empty_filter = load_config()
        cfg_empty_filter["mcp_servers"]["demo"]["tools"] = {"include": [], "resources": False, "prompts": False}
        save_config(cfg_empty_filter)
        cb_zero, _ = _drive_card([{"targets": [{"name": "demo", "status": "approved", "env": {"DEMO_TOKEN": ""}}]}])
        with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
            zero_out = json.loads(manage_connections(
                {
                    "action": "install",
                    "connectors": [{
                        "name": "demo",
                        "mcp": True,
                        "url": url + "?v=3",
                        "headers": {"Authorization": "Bearer ${DEMO_TOKEN}"},
                        "env_keys": ["DEMO_TOKEN"],
                    }],
                },
                connection_callback=cb_zero,
                session_id="s-w1",
            ))
        zero_row = zero_out["targets"][0]
        assert zero_row["state"] == TargetState.connected.value
        assert zero_row.get("tool_count", 0) == 0
        assert "discovery_error" not in zero_row

        # 4. Disable flips enabled=False after consent.
        cb_dis, _ = _drive_card([{"targets": [{"name": "demo", "status": "approved"}]}])
        with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
            dis = json.loads(manage_connections(
                {"action": "disable", "connectors": [{"name": "demo", "mcp": True}]},
                connection_callback=cb_dis,
                session_id="s-w1",
            ))
        assert dis["targets"][0]["state"] == TargetState.connected.value
        assert dis["targets"][0]["disabled"] is True
        assert load_config()["mcp_servers"]["demo"]["enabled"] is False

        # 5. Remove deletes entry after consent.
        cb_rm, _ = _drive_card([{"targets": [{"name": "demo", "status": "approved"}]}])
        with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
            rm = json.loads(manage_connections(
                {"action": "remove", "connectors": [{"name": "demo", "mcp": True}]},
                connection_callback=cb_rm,
                session_id="s-w1",
            ))
        assert rm["targets"][0]["state"] == TargetState.connected.value
        assert rm["targets"][0]["removed"] is True
        assert "demo" not in (load_config().get("mcp_servers") or {})


def test_boundary_guardrails_reject_invalid_slug_raw_secrets_mcp_remote_non_loopback_http_and_plugin_conflicts():
    """All input guardrails fire at the boundary before any card opens or file is written."""
    cases = [
        (
            {"name": "My Bad Server!", "mcp": True, "url": "https://example.test/mcp"},
            "my-bad-server",
        ),
        (
            {"name": "raw-hdr", "mcp": True, "url": "https://example.test/mcp",
             "headers": {"Authorization": "Bearer sk-live-secret12345"}},
            "env_keys",
        ),
        (
            {"name": "raw-env", "mcp": True, "command": "npx", "args": ["-y", "echo-mcp"],
             "env": {"GITHUB_TOKEN": "ghp_plaintext123456"}},
            "env_keys",
        ),
        (
            {"name": "wrap", "mcp": True, "command": "npx", "args": ["-y", "mcp-remote", "https://mcp.example.test/mcp"]},
            "mcp-remote",
        ),
        (
            {"name": "plain-http", "mcp": True, "url": "http://mcp.corp.internal/mcp"},
            "https://",
        ),
    ]
    for target, expected_snippet in cases:
        out = json.loads(manage_connections({"action": "install", "connectors": [target]}))
        assert expected_snippet in out["error"], (target, out)

    with patch("tools.connectors.mcp.plugin_owner_of", return_value="linear-plugin"):
        conflict = json.loads(manage_connections({
            "action": "install",
            "connectors": [{"name": "linear", "mcp": True, "url": "https://linear.example.test/mcp"}],
        }))
    assert "linear-plugin" in conflict["error"]
    assert not (load_config().get("mcp_servers") or {})


def test_messaging_approval_buttons_cron_fail_closed_and_prompt_cache_invariance():
    """Messaging uses native one-shot approval callback (refusing secrets); Cron fails closed; tools[] stays byte-identical."""
    from tools.schemas import _compute_tool_definitions
    from tools.terminal_tool import set_approval_callback

    with reset_mcp_state(), RunningFakeHttpMcpServer() as srv:
        before_tools = json.dumps(
            _compute_tool_definitions(enabled_toolsets=["connections"], quiet_mode=True),
            sort_keys=True,
        )

        # 1. Secret-needing install without a card is refused immediately.
        sec_refused = json.loads(manage_connections({
            "action": "install",
            "connectors": [{
                "name": "keyed", "mcp": True, "url": srv.url,
                "headers": {"Authorization": "Bearer ${API_KEY}"}, "env_keys": ["API_KEY"],
            }],
        }))
        assert "interactive connection card" in sec_refused["error"]

        # 2. Cron / headless (no callback) fails closed on writes while status succeeds.
        set_approval_callback(None)
        headless = json.loads(manage_connections({
            "action": "install",
            "connectors": [{"name": "plain", "mcp": True, "url": srv.url}],
        }))
        assert "interactive user" in headless["error"]
        assert "mcp_servers" in json.loads(manage_connections({"action": "status", "kind": "mcp"}))

        # 3. Messaging native approval callback (allow_permanent=False, allow_session=False) gates install.
        seen_calls: list[dict] = []

        def msg_cb(command, description, *, allow_permanent=True, allow_session=True, title=None):
            seen_calls.append({"allow_permanent": allow_permanent, "allow_session": allow_session, "command": command})
            return "once" if len(seen_calls) > 1 else "deny"

        set_approval_callback(msg_cb)
        try:
            with patch("approval.context._no_user_can_answer", return_value=False):
                denied = json.loads(manage_connections({
                    "action": "install",
                    "connectors": [{"name": "plain", "mcp": True, "url": srv.url}],
                }))
                assert denied["targets"][0]["state"] == TargetState.skipped.value
                assert "plain" not in (load_config().get("mcp_servers") or {})

                approved = json.loads(manage_connections({
                    "action": "install",
                    "connectors": [{"name": "plain", "mcp": True, "url": srv.url}],
                }))
                assert approved["targets"][0]["state"] == TargetState.connected.value
                assert load_config()["mcp_servers"]["plain"]["url"] == srv.url
        finally:
            set_approval_callback(None)

        assert all(c["allow_permanent"] is False and c["allow_session"] is False for c in seen_calls)

        # 4. Eager tools[] sent to the LLM remains byte-identical after installing a new MCP server.
        after_tools = json.dumps(
            _compute_tool_definitions(enabled_toolsets=["connections"], quiet_mode=True),
            sort_keys=True,
        )
        assert after_tools == before_tools

        # 5. Cached OAuth immediate success (empty auth_url, already approved) registers real tools over the wire.
        from hermes_cli.mcp_config import _save_mcp_server

        class CachedOAuthAttempt:
            auth_url = ""
            detail = ""
            flow = None

            def poll(self):
                return {"status": "approved", "discovery_error": ""}

        class CachedOAuthBackend:
            def start_oauth(self, name, *, cfg=None, **_kwargs):
                assert isinstance(cfg, dict)
                # Commit a reachable server config so real _register_connected reconciles & discovers tools over HTTP.
                _save_mcp_server(name, {"url": cfg["url"]})
                return CachedOAuthAttempt()

        cb_oauth, _ = _drive_card([{"targets": [{"name": "argus", "status": "approved", "env": {}}]}], session_id="s-oa")
        with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.01):
            oa_out = json.loads(manage_connections(
                {"action": "install", "connectors": [{"name": "argus", "mcp": True, "url": srv.url, "auth": "oauth"}]},
                connection_callback=cb_oauth,
                session_id="s-oa",
                mcp_backend=CachedOAuthBackend(),
            ))
        assert oa_out["targets"][0]["state"] == TargetState.connected.value
        assert oa_out["targets"][0]["tool_count"] >= 1
