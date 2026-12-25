"""Named accounts over the real profile auth store, with synthetic keys only."""
import pytest

from hermes_cli import named_accounts as accounts
from hermes_cli.auth import read_credential_pool, write_credential_pool
from hermes_cli.runtime_provider import resolve_runtime_provider


@pytest.fixture
def rows():
    data = [dict(id=f"row{i}", label=f"Key {i}", priority=i, source="manual", auth_type="api_key",
                 access_token=f"fixture-key-{i}", base_url="https://openrouter.ai/api/v1") for i in range(2)]
    write_credential_pool("openrouter", data)
    return data


def test_pin_rename_and_clear(rows):
    accounts.rename_account("openrouter", "row1", "Work")
    accounts.set_default("openrouter", "work")
    accounts.rename_account("openrouter", "row1", "Office")
    options = accounts.list_accounts("openrouter")
    assert options[1] == dict(id="row1", label="Office", kind="api_key", selected=True)
    assert "fixture-key" not in repr(options)
    rt = resolve_runtime_provider(requested="openrouter", target_model="test/model")
    assert rt["api_key"] == "fixture-key-1"
    assert [e.id for e in rt["credential_pool"].entries()] == ["row1"]
    assert len(read_credential_pool("openrouter")) == 2
    accounts.set_default("openrouter", "auto")
    assert not any(row["selected"] for row in accounts.list_accounts("openrouter"))
    assert len(resolve_runtime_provider(requested="openrouter")["credential_pool"].entries()) == 2


@pytest.mark.parametrize("label", ["auto", " ", "row0", "KEY 0", "name\nnew", "a" * 65])
def test_invalid_or_duplicate_label(rows, label):
    with pytest.raises(ValueError):
        accounts.rename_account("openrouter", "row1", label)


def test_stale_pin_fails_closed_and_can_be_cleared(rows):
    accounts.set_default("openrouter", "row1")
    write_credential_pool("openrouter", rows[:1], removed_ids=["row1"])
    with pytest.raises(ValueError, match="account"):
        resolve_runtime_provider(requested="openrouter")
    accounts.set_default("openrouter", "auto")
    assert resolve_runtime_provider(requested="openrouter")["api_key"] == "fixture-key-0"

@pytest.mark.parametrize("allowed", [False, True])
def test_account_schema_permissions(rows, allowed):
    from agent.subagents.routes import schema_extension, resolve_task_routes
    from types import SimpleNamespace

    cfg = {"allowed_accounts": {"openrouter": ["row1"]}} if allowed else {}
    parent = SimpleNamespace(provider="openrouter", model="test/model", base_url=rows[0]["base_url"])
    accounts.rename_account("openrouter", "row1", "Work")
    schema, _ = schema_extension(cfg)
    assert ("account" in schema) == allowed
    routes, error = resolve_task_routes([{"goal": "test", "account": "Work"}, {"goal": "test two"}], cfg, parent)
    assert not error and not routes[1].error
    if allowed:
        assert not routes[0].error and routes[0].request == {"account": "row1"}
        assert "account" not in routes[1].request
    else:
        assert routes[0].error


def test_two_children_use_isolated_accounts(rows):
    from unittest.mock import MagicMock, patch
    from agent.subagents.spawn import delegate_task
    from types import SimpleNamespace
    import threading

    parent = SimpleNamespace(provider="openrouter", requested_provider="openrouter", model="test/model",
                             api_mode="chat_completions", base_url=rows[0]["base_url"], api_key="parent-key",
                             platform="cli", _delegate_depth=0, _active_children=[], _active_children_lock=threading.Lock(),
                             reasoning_config={"enabled": True, "effort": "medium"}, session_id="parent")
    cfg = {"allowed_accounts": {"openrouter": ["row0", "row1"]}}
    accounts.set_default("openrouter", "row0")
    batches = []
    with (patch("agent.subagents.config._load_config", return_value=cfg),
          patch("run_agent.AIAgent", side_effect=lambda **kw: MagicMock(**kw)) as agent,
          patch("agent.subagents.spawn._run_batch", side_effect=lambda batch, background: batches.append(batch) or "done")):
        result = delegate_task(tasks=[{"goal": "inspect the build", "account": "Key 1"},
                                      {"goal": "review the tests", "account": "Key 0"}], parent_agent=parent)
    assert result == "done", result
    assert [call.kwargs["api_key"] for call in agent.call_args_list] == ["fixture-key-1", "fixture-key-0"]
    children = [child for _, _, child in batches[0].children]
    assert [child._credential_pool.acquire_lease() for child in children] == ["row1", "row0"]
    assert parent.api_key == "parent-key" and accounts.default_id("openrouter") == "row0"


def test_no_cross_provider_or_unapproved_rows(rows):
    from agent.subagents.routes import resolve_task_routes
    from types import SimpleNamespace

    parent = SimpleNamespace(provider="openrouter", model="test/model", base_url=rows[0]["base_url"])
    cfg = {"allowed_accounts": {"openrouter": ["row0"], "anthropic": ["row1"]}}
    routes, error = resolve_task_routes([{"goal": "try to use another row", "account": "row1"}], cfg, parent)
    assert not error and routes[0].error and "fixture-key" not in routes[0].error

def test_rebuilt_session_pool_and_child_lease_respect_default(rows):
    from agent.custom_entry_pool import load_route_pool, load_runtime_pool
    from agent.subagents.config import _resolve_child_credential_pool

    accounts.set_default("openrouter", "row1")
    for loader in (load_route_pool, load_runtime_pool):
        assert loader("openrouter", rows[0]["base_url"]).acquire_lease() == "row1"
    assert _resolve_child_credential_pool("openrouter", None, rows[0]["base_url"]).acquire_lease() == "row1"


def test_custom_pool_checks_ownership_before_account_selection(rows, monkeypatch):
    from hermes_cli import runtime_provider as rp, runtime_provider_custom as custom
    monkeypatch.setattr(rp, "custom_provider_pool_key_candidates", lambda *a, **kw: ["openrouter"])
    monkeypatch.setattr(custom, "_owning_entry", lambda *a: None)
    accounts.set_default("openrouter", "row1")
    picked = custom._custom_pool_pick(rp, rows[0]["base_url"], "team")
    assert picked and picked[2] == "fixture-key-1"
    write_credential_pool("openrouter", rows[:1], removed_ids=["row1"])
    with pytest.raises(accounts.AccountError):
        custom._custom_pool_pick(rp, rows[0]["base_url"], "team")


def test_wrong_endpoint_refused_before_binding(rows):
    from agent.subagents.accounts import bind_account
    rt = {"provider": "openrouter", "base_url": "https://invalid.example/v1", "model": "test/model"}
    with pytest.raises(accounts.AccountError, match="endpoint"):
        bind_account(rt, "row0", {"allowed_accounts": {"openrouter": ["row0"]}})
    assert "api_key" not in rt

def test_codex_subscription_uses_selected_manual_login_only():
    import base64
    import json
    import time

    def login(index):
        claims = {"exp": int(time.time()) + 7200, "sub": f"test-{index}",
                  "https://api.openai.com/auth": {"chatgpt_account_id": f"acct-{index}"}}
        payload = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
        return dict(id=f"login{index}", label=f"Plan {index}", priority=index, auth_type="oauth",
                    source="manual:device_code", access_token=f"e30.{payload}.sig", refresh_token=f"fixture-{index}",
                    base_url="https://chatgpt.com/backend-api/codex")

    logins = [login(0), login(1)]
    write_credential_pool("openai-codex", logins)
    accounts.set_default("openai-codex", "Plan 1")
    runtime = resolve_runtime_provider(requested="openai-codex", target_model="gpt-5-codex")
    assert runtime["api_key"] == logins[1]["access_token"]
    assert runtime["credential_pool"].acquire_lease() == "login1"
    assert "fixture-" not in repr(accounts.list_accounts("openai-codex"))
    assert accounts.default_id("openrouter") is None


def test_auto_keeps_auth_store_usable_after_renaming_and_removal(rows):
    accounts.set_default("openrouter", "row1")
    accounts.rename_account("openrouter", "row1", "Build budget")
    assert accounts.default_id("openrouter") == "row1"
    assert accounts.list_accounts("openrouter")[1]["label"] == "Build budget"
    with pytest.raises(ValueError):
        accounts.set_default("openrouter", "unknown")
    assert accounts.default_id("openrouter") == "row1"


def test_explicit_launch_key_overrides_pin(rows):
    accounts.set_default("openrouter", "row1")
    rt = resolve_runtime_provider(requested="openrouter", explicit_api_key="override-key")
    assert rt["api_key"] == "override-key"
    assert accounts.default_id("openrouter") == "row1"


def test_duplicate_seeded_labels_need_id(rows):
    write_credential_pool("openrouter", [dict(row, label="Twin") for row in rows])
    with pytest.raises(accounts.AccountError, match="ambiguous"):
        accounts.set_default("openrouter", "Twin")
    accounts.set_default("openrouter", "row1")
    assert accounts.default_id("openrouter") == "row1"

def test_labels_cannot_expose_sibling_credentials(rows):
    with pytest.raises(accounts.AccountError):
        accounts.rename_account("openrouter", "row1", "copy fixture-key-0")
    rows[0]["label"] = rows[1]["access_token"]
    write_credential_pool("openrouter", rows)
    assert "fixture-key" not in repr(accounts.list_accounts("openrouter"))


def test_delegated_account_cannot_change_after_permission_revoked(rows):
    from agent.subagents.accounts import bind_account
    runtime = {"provider": "openrouter", "base_url": rows[0]["base_url"], "model": "test/model"}
    with pytest.raises(accounts.AccountError, match="authorized"):
        bind_account(runtime, "row1", {})
    assert "api_key" not in runtime


def test_delegation_schema_no_private_labels(rows, monkeypatch):
    from agent.subagents import config
    from tools.delegate_task_tool import _build_dynamic_schema_overrides
    accounts.rename_account("openrouter", "row1", "Private label")
    monkeypatch.setattr(config, "_load_config", lambda: {"allowed_accounts": {"openrouter": ["row1"]}})
    fields = _build_dynamic_schema_overrides()["parameters"]["properties"]["tasks"]["items"]["properties"]
    assert "account" in fields and "Private label" not in repr(fields) and "fixture-key" not in repr(fields)

def test_model_accounts_cli_and_slash(rows, capsys):
    import argparse
    from hermes_cli.subcommands.model import build_model_parser
    from hermes_cli.cli_model_switch_mixin import CLIModelSwitchMixin
    parser = argparse.ArgumentParser()
    build_model_parser(parser.add_subparsers(), cmd_model=lambda _: pytest.fail("ordinary model picker"))
    args = parser.parse_args(["model", "accounts", "openrouter", "rename", "row1", "Work Plan"])
    args.func(args)
    cli = CLIModelSwitchMixin()
    cli.provider = "openrouter"
    cli._handle_model_switch('/model accounts openrouter use "Work Plan"')
    assert accounts.default_id("openrouter") == "row1"
    cli._handle_model_switch('/model accounts')
    output = capsys.readouterr().out
    assert "Work Plan" in output and "row1" in output and "fixture-key" not in output
    cli._handle_model_switch('/model accounts openrouter use auto')
    assert accounts.default_id("openrouter") is None
    capsys.readouterr()
    cli._handle_model_switch('/model Accounts openrouter')  # the Ink TUI matches any case
    assert "openrouter accounts" in capsys.readouterr().out


def test_accounts_command_in_any_case_never_reaches_the_live_model_switch(monkeypatch):
    from tui_gateway import server
    monkeypatch.setitem(server._SLASH_MIRRORS, "model", lambda *_: pytest.fail("treated as a model name"))
    for word in ("accounts", "Accounts"):
        assert server._mirror_slash_side_effects("sid", {}, f"/model {word} openrouter") == ""


def test_model_accounts_without_arguments_lists_the_configured_provider(rows, capsys):
    """`hermes model accounts` and `/model accounts` are documented as interchangeable."""
    import argparse
    from hermes_cli.config import load_config, save_config
    from hermes_cli.subcommands.model import build_model_parser
    parser = argparse.ArgumentParser()
    build_model_parser(parser.add_subparsers(), cmd_model=lambda _: pytest.fail("ordinary model picker"))
    args = parser.parse_args(["model", "accounts"])
    with pytest.raises(SystemExit, match="PROVIDER"):  # nothing configured: usage, not a traceback
        args.func(args)
    config = load_config()
    config["model"] = {"provider": "openrouter", "default": "test/model"}
    save_config(config)
    args.func(args)
    output = capsys.readouterr().out
    assert "openrouter accounts" in output and "Key 1" in output and "fixture-key" not in output


def test_delegated_account_without_a_provider_is_refused(rows):
    from types import SimpleNamespace
    from agent.subagents.accounts import account_routes
    from agent.subagents.routes import TaskRoute
    route = TaskRoute(creds={"provider": None}, routing_cfg={})
    routed = account_routes([{"account": "row1"}], [route], {"allowed_accounts": {"openrouter": ["row1"]}},
                            SimpleNamespace(provider=None))
    assert "not enabled" in routed[0].error


@pytest.mark.parametrize("action", ["add-login", "add-key"])
def test_chat_account_setup_shows_the_link_before_asking_for_the_code(monkeypatch, action):
    """Inside a chat stdout is prompt_toolkit's proxy, which holds prints until the terminal is
    released: a sign-in link printed there appeared only after its code prompt was answered."""
    import io
    import sys
    from types import SimpleNamespace
    from prompt_toolkit import Application
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput
    from prompt_toolkit.patch_stdout import patch_stdout
    from hermes_cli import model_accounts

    terminal, seen_at_prompt = io.StringIO(), []

    def login(words, _current):
        print("https://signin.example/authorize")
        print("sign-in warning", file=sys.stderr)
        seen_at_prompt.append(terminal.getvalue())

    monkeypatch.setattr(sys, "__stdout__", terminal)
    monkeypatch.setattr(sys, "__stderr__", terminal)
    monkeypatch.setattr(model_accounts, "run", login)
    with create_pipe_input() as pipe:
        app = Application(input=pipe, output=DummyOutput())
        cli = SimpleNamespace(provider="anthropic", _app=app)

        def start():
            model_accounts.slash(cli, f"accounts anthropic {action} Work")
            app.loop.call_later(0.2, app.exit)

        with patch_stdout():
            app.run(pre_run=lambda: app.loop.call_soon(start))
    assert len(seen_at_prompt) == 1
    assert "https://signin.example/authorize" in seen_at_prompt[0] and "sign-in warning" in seen_at_prompt[0]
