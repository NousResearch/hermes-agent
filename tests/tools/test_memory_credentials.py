"""The model reads saved memory with credentials masked; ordinary facts and the file stay as written."""

import json
from types import SimpleNamespace

import pytest

from agent import redact
from agent.memory_delta import stage_memory_note
from tools.memory_tool import memory_tool
from tools.memory_tool_store import MemoryStore, mask_credentials, mask_memory_reply

SECRET = "Zq9Xw7Lk2Vb8Nm4Rt6Yp"
FACTS = ("Build host: ssh://deployuser@build.example.com", "Call Ann on +14155551234",
         "Password: stored in the 1Password vault", "DB_PASSWORD=<ask Bob>", "https://h.example.com/a?tab=readme&key=intro", "deploy@build.example.com has MAX_TOKENS=4096")


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", True)
    monkeypatch.setattr("tools.memory_tool.get_memory_dir", lambda: tmp_path)
    return MemoryStore()


@pytest.mark.parametrize("entry", [
    f"deploy key ghp_{SECRET}", f"Staging DB_PASSWORD={SECRET}, port 5432", f"Service https://user:{SECRET}@host.example.com/x",
    f"Feed https://h.example.com/x?page=2&api_key={SECRET}"])
def test_a_saved_credential_never_reaches_the_model_and_stays_editable(store, tmp_path, entry):
    assert json.loads(memory_tool("add", "memory", entry, store=store))["success"]
    store.load_from_disk()
    shown = store.format_for_system_prompt("memory")
    assert SECRET not in shown and entry.split()[0] in shown
    assert SECRET in (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    # The model only knows the masked form, so that form selects the entry.
    masked = store.saved_entries("memory", [])[0]
    reply = mask_memory_reply(memory_tool("remove", "memory", old_text=masked, store=store))
    assert json.loads(reply)["success"] and SECRET not in reply


def test_ordinary_facts_are_saved_and_shown_unchanged(store):
    for fact in FACTS:
        assert json.loads(memory_tool("add", "memory", fact, store=store))["success"]
    store.load_from_disk()
    assert store.saved_entries("memory", []) == list(FACTS)
    assert all(fact in store.format_for_system_prompt("memory") for fact in FACTS)


def test_the_masked_text_selects_its_own_entry_and_a_preview_is_masked_before_it_is_cut(store):
    real, copy = f"Service https://user:{SECRET}@host.example.com/x", "Backup: Service https://user:***@host.example.com/x"
    long = f"Service {'y' * 50} https://user:{SECRET}@host.example.com/x"
    for entry in (copy, real, long):
        assert json.loads(memory_tool("add", "memory", entry, store=store))["success"]
    assert SECRET[:6] not in memory_tool("remove", "memory", old_text="Service", store=store)
    assert json.loads(memory_tool("remove", "memory", old_text="Service https://user:***@host.example.com/x", store=store))["success"]
    assert store._entries_for("memory") == [copy, long]


def test_a_chat_that_saves_and_rotates_a_credential_gets_no_change_note(store):
    def call(**args):
        messages.append({"tool_calls": [{"id": str(len(messages)), "function": {"name": "memory", "arguments": json.dumps(args)}}]})
        messages.append({"role": "tool", "tool_call_id": str(len(messages) - 1), "content": mask_memory_reply(memory_tool(**args, store=store))})
        assert json.loads(messages[-1]["content"])["success"]
        stage_memory_note(agent, prompt, messages)
        return agent._memory_note

    store.load_from_disk()
    prompt, messages = store.format_for_system_prompt("memory") or "none", []
    agent = SimpleNamespace(_memory_store=store)
    keys = [f"deploy key ghp_{SECRET}{n}" for n in "123"]
    assert not call(action="add", target="memory", content=keys[0])
    assert not call(action="patch", target="memory", old_text="deploy key", content=f"{keys[1]} rotated")
    assert not call(action="add", target="memory", content=keys[2])
    assert not call(action="remove", target="memory", old_text=keys[2])


@pytest.mark.parametrize("setting", [
    "AUTH_PROVIDER=google-oauth2-corp-2025", "SECRET_BACKEND=vault", "PASSWORD_MIN_LENGTH=12",
    "CACHE_KEY=build-cache-v2-linux-x64", "AUTH_MODE=oauth2-device-Code", "PASSWORD_POLICY=strict",
    "TOKEN_URL=https://auth.example.com/oauth2/token"])
def test_a_setting_named_after_a_credential_stays_readable(setting):
    assert mask_credentials(f"Staging has {setting}, port 5432") == f"Staging has {setting}, port 5432"


@pytest.mark.parametrize("pair", [
    f"AUTH_PROVIDER=ghp_{SECRET}", f"API_KEY_PROD={SECRET}", f"DEPLOY_KEY={SECRET}", f"GITHUB_TOKEN_2={SECRET}",
    f"VAULT_SECRET_ID={SECRET}", f"DB_PASSWORD_PROD={SECRET}", f"COSMOS_PRIMARY_KEY={SECRET}", f"AUTH_HEADER={SECRET}"])
def test_a_credential_in_an_assignment_is_still_masked(pair):
    assert SECRET not in mask_credentials(pair)


@pytest.mark.parametrize("user", ["svc_build_2025", "john.smith123", "a1b2c3d4e5f6a7b8c9d0e1f2"])
def test_an_ssh_user_name_stays_readable_and_a_token_in_its_place_does_not(user):
    note = f"Deploy with ssh://{user}@build.example.com and ssh://ghp_{SECRET}@git.example.com"
    shown = mask_credentials(note)
    assert f"ssh://{user}@build.example.com" in shown and SECRET not in shown
    assert SECRET not in mask_credentials(f"ssh://{user}:{SECRET}@build.example.com")
