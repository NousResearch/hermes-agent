"""The first chat on a computer says which credential Hermes found there and how to stop using it (#168041)."""
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from persistence_assembly import open_persistence, profile_scope

KEY = "sk-found-deepseek-fixture"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / ".claude"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / ".codex"))
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "hermes").mkdir()
    return tmp_path / "hermes"


@pytest.fixture
def store(home):
    with open_persistence(profile_scope(home=home)) as handle:
        yield handle


def _chat(store, provider="deepseek", platform="tui", session_id="first", history=None, **runtime):
    """One turn of a real agent on the credential Hermes resolves; returns the notices its viewer got."""
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from run_agent import AIAgent
    route = {**resolve_runtime_provider(requested=provider), **runtime}
    notices = []
    with (patch("model_tools.get_tool_definitions", return_value=[]),
          patch("model_tools.check_toolset_requirements", return_value={})):
        agent = AIAgent(model="m", platform=platform, session_id=session_id, persistence=store, quiet_mode=True,
                        skip_context_files=True, skip_memory=True, notice_callback=notices.append,
                        **{k: route.get(k) for k in ("provider", "api_key", "base_url", "api_mode", "credential_pool")})
    reply = SimpleNamespace(model="m", usage=None, id="r", choices=[SimpleNamespace(
        finish_reason="stop", message=SimpleNamespace(content="hello", tool_calls=None, reasoning_content=None))])
    with (patch.object(agent, "_interruptible_api_call", return_value=reply),
          patch.object(agent, "_interruptible_streaming_api_call", return_value=reply)):
        agent.run_conversation("hi", conversation_history=history)
    return [n.text for n in notices if "Hermes is using" in n.text]


def test_first_chat_names_the_environment_key_and_the_command_that_stops_it(home, store, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    (notice,) = _chat(store)
    assert "DEEPSEEK_API_KEY" in notice and "`hermes auth remove deepseek DEEPSEEK_API_KEY`" in notice
    assert KEY not in notice
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert _chat(store, history=history) == []  # the same chat goes on
    assert _chat(store) == []  # also when a rebuilt surface sends no history
    assert _chat(store, session_id="second") == []

    from hermes_cli.auth import AuthError
    from hermes_cli.auth_commands import auth_remove_command
    from hermes_cli.runtime_provider import resolve_runtime_provider
    auth_remove_command(SimpleNamespace(provider="deepseek", target="DEEPSEEK_API_KEY"))
    with pytest.raises(AuthError):
        resolve_runtime_provider(requested="deepseek")


@pytest.mark.parametrize("platform,told", [("cli", False), ("desktop", True), ("telegram", False), ("cron", False),
                                           ("subagent", False)])
def test_only_the_owners_surfaces_are_told(home, store, monkeypatch, capsys, platform, told):
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    notices = _chat(store, platform=platform)
    assert bool(notices) is told
    assert ("Hermes is using DEEPSEEK_API_KEY" in capsys.readouterr().out) is (platform == "cli")  # the CLI prints it


def test_a_key_the_user_gave_hermes_is_not_reported(home, store, monkeypatch, caplog):
    from agent.credential_pool import seeding
    monkeypatch.setattr(seeding, "_ENV_INGESTION_WARNED", set())
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    (home / ".env").write_text(f"DEEPSEEK_API_KEY={KEY}\n", encoding="utf-8")
    assert _chat(store) == []
    assert "Ingested DEEPSEEK_API_KEY" not in caplog.text
    from agent.credential_pool import load_pool
    from agent.credential_sources import found_credential_notice
    (home / ".env").unlink()  # the same key is reported once only the environment has it
    agent = SimpleNamespace(provider="deepseek", api_key=KEY, _credential_pool=load_pool("deepseek"))
    assert "DEEPSEEK_API_KEY" in found_credential_notice(agent)


def _claude_login(home, token="sk-ant-" + "oat01-found-fixture"):
    claude = home.parent / ".claude"
    claude.mkdir()
    (claude / ".credentials.json").write_text(json.dumps({"claudeAiOauth": {
        "accessToken": token, "refreshToken": "r", "expiresAt": int((time.time() + 3600) * 1000)}}), encoding="utf-8")
    return token


@pytest.mark.parametrize("configured", [True, False])
def test_first_chat_names_a_borrowed_claude_code_login(home, store, monkeypatch, configured):
    from agent import anthropic_credentials
    from hermes_cli.auth import AuthError
    monkeypatch.setattr(anthropic_credentials, "_read_claude_code_credentials_from_keychain", lambda: None)
    _claude_login(home)
    if configured:
        (home / "config.yaml").write_text("model: {provider: anthropic}\n", encoding="utf-8")
    (notice,) = _chat(store, provider="anthropic")
    assert "Claude Code login" in notice and "`hermes config set auth.adopt_external_logins false`" in notice
    (home / "config.yaml").write_text("auth: {adopt_external_logins: false}\n", encoding="utf-8")
    with pytest.raises(AuthError):
        _chat(store, provider="anthropic", session_id="second")


@pytest.mark.parametrize("name", ["ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"])
def test_a_key_of_hermes_own_never_reads_the_claude_code_login(home, monkeypatch, name):
    """Not even one equal to that login's token: the row Hermes resolved says where the key came from."""
    from agent import anthropic_credentials, credential_sources
    from hermes_cli.runtime_provider import resolve_runtime_provider
    monkeypatch.setattr(anthropic_credentials, "_read_claude_code_credentials_from_keychain", lambda: None)
    token = _claude_login(home)
    (home / "config.yaml").write_text("model: {provider: anthropic}\n", encoding="utf-8")
    (home / ".env").write_text(f"{name}={token}\n", encoding="utf-8")
    monkeypatch.setenv(name, token)
    route = resolve_runtime_provider(requested="anthropic")
    monkeypatch.setattr(anthropic_credentials, "read_claude_code_credentials", lambda *a, **k: pytest.fail("read"))
    agent = SimpleNamespace(provider="anthropic", api_key=token, _credential_pool=route["credential_pool"])
    assert route["api_key"] == token and credential_sources.found_credential_notice(agent) == ""
    agent._credential_pool = None  # a route resolved before anthropic is configured carries no rows
    assert credential_sources.found_credential_notice(agent) == ""


def _pool(provider, key, *sources):
    from agent.credential_pool import CredentialPool, PooledCredential
    return CredentialPool(provider, [PooledCredential.from_dict(provider, {
        "id": source, "label": source, "auth_type": "api_key", "priority": n, "source": source, "access_token": key})
        for n, source in enumerate(sources)])


def test_a_login_added_with_hermes_auth_never_reads_the_claude_code_login(monkeypatch):
    from agent import anthropic_credentials, credential_sources
    monkeypatch.setattr(anthropic_credentials, "read_claude_code_credentials", lambda *a, **k: pytest.fail("read"))
    token = "sk-ant-" + "oat01-own-fixture"
    pool = _pool("anthropic", token, "manual:hermes_pkce")
    agent = SimpleNamespace(provider="anthropic", api_key=token, _credential_pool=pool)
    assert credential_sources.found_credential_notice(agent) == ""


@pytest.mark.parametrize("managed", [True, False])
def test_a_key_from_an_administrators_or_a_projects_env_file_is_not_reported(home, store, monkeypatch, caplog, managed):
    from agent.credential_pool import load_pool, seeding
    from hermes_cli import env_loader
    monkeypatch.setattr(seeding, "_ENV_INGESTION_WARNED", set())
    monkeypatch.setenv("DEEPSEEK_API_KEY", "")  # restored after the test; the loader sets the value
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    folder = home.parent / "elsewhere"
    folder.mkdir()
    (folder / ".env").write_text(f"DEEPSEEK_API_KEY={KEY}\n", encoding="utf-8")
    if managed:
        monkeypatch.setenv("HERMES_MANAGED_DIR", str(folder))
    env_loader.load_hermes_dotenv(hermes_home=home, project_env=None if managed else folder / ".env")
    assert [e.runtime_api_key for e in load_pool("deepseek").entries()] == [KEY]  # Hermes does use it
    assert _chat(store) == []
    assert "Ingested DEEPSEEK_API_KEY" not in caplog.text


def test_a_project_env_key_a_child_process_inherited_is_not_reported(home, monkeypatch, caplog):
    """The parent published it, so the child finds it already set and its own load skips the line."""
    from agent.credential_pool import load_pool, seeding
    from agent.credential_sources import found_credential_notice
    from hermes_cli import env_loader
    monkeypatch.setattr(seeding, "_ENV_INGESTION_WARNED", set())
    (home / ".env").write_text("OTHER=1\n", encoding="utf-8")  # with a home file the project file only fills gaps
    project = home.parent / "project.env"
    project.write_text(f"DEEPSEEK_API_KEY={KEY}\n", encoding="utf-8")

    def noticed(exported):
        monkeypatch.setenv("DEEPSEEK_API_KEY", exported)
        env_loader.load_hermes_dotenv(hermes_home=home, project_env=project)
        pool = load_pool("deepseek")
        assert [e.runtime_api_key for e in pool.entries()] == [exported]  # Hermes does use it
        return bool(found_credential_notice(SimpleNamespace(provider="deepseek", api_key=exported, _credential_pool=pool)))

    assert not noticed(KEY)
    assert "Ingested DEEPSEEK_API_KEY" not in caplog.text
    assert noticed("sk-another-key-from-the-shell")  # the shell's own key wins over the project file
    assert "Ingested DEEPSEEK_API_KEY" in caplog.text


@pytest.mark.parametrize("exported", ["{}", " {} "])
def test_a_key_read_without_a_pool_row_is_not_reported(home, monkeypatch, exported):
    """`hermes auth remove`, which the notice names, does not stop the key on an azure.com endpoint."""
    from agent import anthropic_credentials
    from agent.credential_sources import found_credential_notice
    from hermes_cli.auth_commands import auth_remove_command
    from hermes_cli.runtime_provider import resolve_runtime_provider
    monkeypatch.setattr(anthropic_credentials, "_read_claude_code_credentials_from_keychain", lambda: None)
    key = _claude_login(home)  # equal to that login's token, which must not be named instead
    (home / "config.yaml").write_text(
        "model: {provider: anthropic, base_url: 'https://x.services.ai.azure.com/anthropic'}\n", encoding="utf-8")
    monkeypatch.setenv("ANTHROPIC_API_KEY", exported.format(key))
    auth_remove_command(SimpleNamespace(provider="anthropic", target="ANTHROPIC_API_KEY"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", exported.format(key))  # the next start from the same shell
    route = resolve_runtime_provider(requested="anthropic")
    assert route["api_key"] == key and not route.get("credential_pool")
    assert found_credential_notice(SimpleNamespace(provider="anthropic", api_key=key)) == ""


def _stored(store, session_id, source, surface="", prompt=""):
    """A session row as its surface writes it; the gateway relabels its own chats ``local`` and keeps the *surface*."""
    from persistence.conversation.messages import NewMessage
    from persistence.conversation.sessions import NewSession
    store.sessions.create(NewSession(session_id=session_id, source=surface or source))
    if surface:
        store.routing.record_session_peer(session_id, source=source, session_key=session_id)
        row = store.sessions.get(session_id)
        assert (row.source, row.created_source) == (source, surface)
    for role in ("user", "assistant") if prompt else ():
        store.messages.append(session_id, NewMessage(role=role, content=prompt))


@pytest.mark.parametrize("source,surface,prompt,told", [
    ("tui", None, "", True),  # a titled draft, or a remote workspace that was only opened
    ("oneshot", None, "hi", True), ("cron", None, "hi", True), ("telegram", None, "hi", True),
    ("api_server", None, "hi", True), ("local", "acp", "hi", True),  # an editor shows no notices
    ("tui", None, "hi", False), ("cli", None, "hi", False), ("local", "desktop", "hi", False)])
def test_only_an_earlier_chat_that_could_show_the_notice_uses_it_up(
        home, store, monkeypatch, source, surface, prompt, told):
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    _stored(store, "earlier", source, surface, prompt)
    assert bool(_chat(store)) is told
    assert _chat(store, session_id="second") == []


@pytest.mark.parametrize("source,surface,kind", [
    ("tui", None, "model_switch"), ("local", "tui", "model_switch"), ("tui", None, "personality_switch")])
def test_a_switch_before_the_first_message_is_not_a_conversation(home, store, monkeypatch, source, surface, kind):
    from persistence.conversation.messages import NewMessage
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    marker = {"role": "user", "content": "[System: switched]", "display_kind": kind}
    _stored(store, "abandoned", source, surface)
    store.messages.append("abandoned", NewMessage(role="user", content=marker["content"], display_kind=kind))
    _stored(store, "first", source, surface)
    for _ in range(2):  # each model switch writes a row and only hides the one before
        store.messages.append("first", NewMessage(role="user", content=marker["content"], display_kind=kind))
    assert len(_chat(store, history=[marker])) == 1
    talk = [marker, {"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert _chat(store, history=talk) == []


def test_the_selected_row_says_where_a_key_held_twice_came_from(monkeypatch):
    from agent.credential_sources import found_credential_notice
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    sources = ("env:DEEPSEEK_API_KEY", "manual")
    for order, told in ((sources, True), (sources[::-1], False)):
        pool = _pool("deepseek", KEY, *order)
        assert pool.select().source == order[0]
        pool._entries.reverse()  # the row in use is not always the first one
        agent = SimpleNamespace(provider="deepseek", api_key=KEY, _credential_pool=pool)
        assert bool(found_credential_notice(agent)) is told


def test_a_conversation_carried_in_from_elsewhere_is_not_a_first_chat(home, store, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", KEY)
    history = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    assert _chat(store, history=history) == []


def _codex_cli_login(home):
    codex = home.parent / ".codex"
    codex.mkdir()
    (codex / "auth.json").write_text(
        json.dumps({"tokens": {"access_token": "codex-cli-fixture", "refresh_token": "r"}}), encoding="utf-8")


def test_a_codex_login_the_user_agreed_to_import_is_not_reported(home, monkeypatch):
    from agent.credential_sources import found_credential_notice
    from hermes_cli import auth, auth_codex
    from hermes_cli.runtime_provider import resolve_runtime_provider

    def noticed():
        route = resolve_runtime_provider(requested="openai-codex")
        return bool(found_credential_notice(SimpleNamespace(
            provider="openai-codex", api_key=route["api_key"], _credential_pool=route.get("credential_pool"))))

    _codex_cli_login(home)
    monkeypatch.setattr(auth, "_prompt_yes_no", lambda *a, **k: True)
    auth_codex._login_openai_codex(SimpleNamespace(), auth.PROVIDER_REGISTRY["openai-codex"])
    assert not noticed()
    adopted = auth_codex._recover_codex_tokens_from_cli("test", observed_access_token="codex-cli-fixture")
    assert adopted and noticed()
    auth_codex._save_codex_tokens({**adopted, "access_token": "rotated"}, write_through=True)
    assert noticed()  # a refresh keeps the origin
    auth_codex._save_codex_tokens(adopted)
    assert not noticed()  # a login of the user's own replaces it


def test_an_adopted_codex_login_in_an_older_pool_row_is_reported(home):
    """Adoption also writes the login into a ``manual:device_code`` row that held the previous one."""
    from agent.credential_pool import load_pool
    from agent.credential_sources import found_credential_notice
    from hermes_cli import auth_codex
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_commands import auth_logout_command
    from hermes_cli.runtime_provider import resolve_runtime_provider

    def row(n, token):
        return {"id": f"row{n}", "label": f"row{n}", "auth_type": "oauth", "priority": n, "source": "manual:device_code",
                "access_token": token, "refresh_token": "r"}

    _codex_cli_login(home)
    (home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {"openai-codex": {"tokens": {"access_token": "old", "refresh_token": "r"}}},
        "credential_pool": {"openai-codex": [row(0, "old"), row(1, "another-account")]}}), encoding="utf-8")
    assert auth_codex._recover_codex_tokens_from_cli("test", observed_access_token="old")
    pool = load_pool("openai-codex")

    assert pool.select().id == "row0"  # beside the ``device_code`` row holding the same login

    def notice(key):
        return found_credential_notice(SimpleNamespace(provider="openai-codex", api_key=key, _credential_pool=pool))

    assert "Codex CLI login" in notice("codex-cli-fixture")
    assert notice("another-account") == ""  # an account the user added
    (home / "config.yaml").write_text("auth: {adopt_external_logins: false}\n", encoding="utf-8")
    auth_logout_command(SimpleNamespace(provider="openai-codex"))
    with pytest.raises(AuthError):
        resolve_runtime_provider(requested="openai-codex")


def test_the_codex_notice_names_the_commands_that_stop_the_adopted_login(home):
    from agent.credential_sources import found_credential_notice
    from hermes_cli.auth import AuthError
    from hermes_cli.auth_commands import auth_logout_command
    from hermes_cli.runtime_provider import resolve_runtime_provider
    _codex_cli_login(home)
    (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {
        "openai-codex": {"tokens": {"refresh_token": "expired"}}}}), encoding="utf-8")
    route = resolve_runtime_provider(requested="openai-codex")
    notice = found_credential_notice(SimpleNamespace(provider="openai-codex", api_key=route["api_key"]))
    assert "Codex CLI login" in notice and "`hermes auth logout openai-codex`" in notice
    assert "`hermes config set auth.adopt_external_logins false`" in notice
    (home / "config.yaml").write_text("auth: {adopt_external_logins: false}\n", encoding="utf-8")
    auth_logout_command(SimpleNamespace(provider="openai-codex"))
    with pytest.raises(AuthError):
        resolve_runtime_provider(requested="openai-codex")


@pytest.mark.parametrize("provider,name", [("deepseek", "DEEPSEEK_API_KEY"), ("anthropic", "ANTHROPIC_API_KEY")])
def test_picking_up_an_environment_key_is_logged_for_every_provider(home, monkeypatch, caplog, provider, name):
    from agent.credential_pool import load_pool, seeding
    monkeypatch.setattr(seeding, "_ENV_INGESTION_WARNED", set())
    monkeypatch.setenv(name, KEY)
    with caplog.at_level(logging.WARNING, logger=seeding.logger.name):
        load_pool(provider)
        load_pool(provider)
    lines = [r.getMessage() for r in caplog.records if name in r.getMessage()]
    assert len(lines) == 1 and provider in lines[0] and KEY not in lines[0]
