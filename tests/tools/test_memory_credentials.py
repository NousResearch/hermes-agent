"""The model reads saved memory with credentials masked; ordinary facts and the file stay as written."""

import json
from types import SimpleNamespace

import pytest

from agent import redact
from agent.inline_tool_executors import _memory
from agent.memory_delta import stage_memory_note
from tools.memory_tool import apply_memory_pending, memory_tool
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


HIDDEN = (f"Staging DB_PASSWORD={SECRET}, port 5432", f"Service https://user:{SECRET}@host.example.com/x",
          f"Header Authorization: Bearer {SECRET} for staging")


def _ask(store, *operations):
    """One ``memory`` call as the model makes it, and the reply it reads."""
    agent = SimpleNamespace(_memory_store=store, _memory_manager=None)
    reply = _memory(agent, {"target": "memory", "operations": list(operations)}, None)
    assert SECRET not in reply
    return json.loads(reply)


def _shown(store):
    store.load_from_disk()
    return store.format_for_system_prompt("memory").splitlines()[3]


@pytest.mark.parametrize("entry", HIDDEN)
@pytest.mark.parametrize("route", ["add", "one batch", "remove then add"])
def test_text_copied_from_the_prompt_is_not_saved_with_its_mask(store, tmp_path, entry, route):
    assert _ask(store, {"action": "add", "content": entry})["success"]
    masked = _shown(store)
    assert _ask(store, {"action": "add", "content": "Likes tea"})["success"]
    remove, add = {"action": "remove", "old_text": masked}, {"action": "add", "content": f"{masked} (moved)"}
    if route == "remove then add":
        assert _ask(store, remove)["success"]
    reply = _ask(store, *([remove, add] if route == "one batch" else [add]))
    assert not reply["success"] and "real value" in reply["error"]
    saved = (tmp_path / "MEMORY.md").read_text(encoding="utf-8")
    assert saved == ("Likes tea" if route == "remove then add" else f"{entry}\n§\nLikes tea")


def test_a_patch_never_writes_a_mask_and_a_hidden_span_is_not_advised_to_be_added_again(store, tmp_path):
    entry = HIDDEN[0]
    assert _ask(store, {"action": "add", "content": entry})["success"]
    reply = _ask(store, {"action": "patch", "old_text": "port 5432", "content": "DB_PASSWORD=«redacted-secret»"})
    assert not reply["success"]
    reply = _ask(store, {"action": "patch", "old_text": "=«redacted-secret», port 5432", "content": ", port 5433"})
    assert not reply["success"] and "add it again" not in reply["error"]
    assert (tmp_path / "MEMORY.md").read_text(encoding="utf-8") == entry
    assert _ask(store, {"action": "patch", "old_text": "port 5432", "content": "port 5433"})["success"]
    assert (tmp_path / "MEMORY.md").read_text(encoding="utf-8") == entry.replace("5432", "5433")


def test_a_mask_the_user_wrote_is_an_ordinary_fact_beside_a_real_credential(store):
    assert _ask(store, {"action": "add", "content": HIDDEN[1]})["success"]
    assert _ask(store, {"action": "add", "content": FACTS[0]})["success"]
    assert _ask(store, {"action": "patch", "old_text": "Build host", "content": "CI host"})["success"]
    assert store._entries_for("memory") == [HIDDEN[1], FACTS[0].replace("Build", "CI")]


@pytest.mark.parametrize("entry", HIDDEN)
@pytest.mark.parametrize("batch", [False, True])
def test_quoting_the_whole_masked_entry_replaces_it(store, entry, batch):
    assert _ask(store, {"action": "add", "content": entry})["success"]
    masked = _shown(store)
    patch = {"action": "patch", "old_text": masked, "content": "Staging uses SSO"}
    refused = _ask(store, {**patch, "content": f"{masked}, moved"})
    assert not refused["success"] and store._entries_for("memory") == [entry]
    prompt, operations = store.format_for_system_prompt("memory"), [patch, {"action": "add", "content": "Likes tea"}][:1 + batch]
    reply = _ask(store, *operations)
    assert reply["success"] and store._entries_for("memory") == ["Staging uses SSO", "Likes tea"][:1 + batch]
    # The prompt keeps its bytes for the whole chat, and the chat is not told about its own write.
    agent = SimpleNamespace(_memory_store=store)
    arguments = json.dumps({"target": "memory", "operations": operations})
    stage_memory_note(agent, prompt, [
        {"tool_calls": [{"id": "1", "function": {"name": "memory", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "1", "content": json.dumps(reply)}])
    assert store.format_for_system_prompt("memory") == prompt and not agent._memory_note


def test_a_masked_form_two_entries_share_replaces_neither(store):
    entries = [f"Staging DB_PASSWORD={SECRET}{n}, port 5432" for n in "12"]
    for entry in entries:
        assert _ask(store, {"action": "add", "content": entry})["success"]
    assert not _ask(store, {"action": "patch", "old_text": _shown(store), "content": "Staging uses SSO"})["success"]
    assert store._entries_for("memory") == entries


@pytest.mark.parametrize("action", ["patch", "remove"])
def test_literal_and_generated_masks_share_one_selector(store, tmp_path, action):
    literal = "Service https://user:***@host.example.com/x"
    entries = [literal, HIDDEN[1]]
    path = tmp_path / "MEMORY.md"
    path.write_text("\n§\n".join(entries), encoding="utf-8")
    assert _shown(store) == mask_credentials(entries[1]) == literal
    op = {"action": action, "old_text": literal}
    if action == "patch":
        op["content"] = "Service uses SSO"
    reply = _ask(store, op)
    assert not reply["success"]
    assert path.read_text(encoding="utf-8") == "\n§\n".join(entries)


def test_duplicate_add_then_patch_does_not_announce_our_own_edit(store):
    add = {"action": "add", "content": "Build host: use *** for emphasis"}
    assert _ask(store, add)["success"]
    store.load_from_disk()
    operations = [add, {"action": "patch", "old_text": "Build host", "content": "CI host"}]
    reply = _ask(store, *operations)
    assert reply["success"] and reply["unchanged_operations"] == [1]
    agent = SimpleNamespace(_memory_store=store)
    arguments = json.dumps({"target": "memory", "operations": operations})
    stage_memory_note(agent, store.format_for_system_prompt("memory"), [
        {"tool_calls": [{"id": "1", "function": {"name": "memory", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "1", "content": json.dumps(reply)}])
    assert not agent._memory_note


def test_a_staged_replacement_by_masked_form_is_reviewed_as_it_will_be_saved(store):
    assert _ask(store, {"action": "add", "content": HIDDEN[0]})["success"]
    op = {"action": "patch", "old_text": _shown(store), "content": "Staging uses SSO", "matched_entry": HIDDEN[0]}
    assert store.preview_pending_operations("memory", [op])[0]["after"] == "Staging uses SSO"
    assert apply_memory_pending({"action": "batch", "target": "memory", "operations": [op]}, store)["success"]
    assert store._entries_for("memory") == ["Staging uses SSO"]


@pytest.mark.parametrize("masked", [False, True])
def test_full_remove_and_add_after_lowering_the_limit(store, tmp_path, monkeypatch, masked):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", masked)
    entry = HIDDEN[0]
    assert store.add("memory", entry)["success"]
    store.memory_char_limit = 24
    shown = _shown(store)
    assert (shown != entry) == masked
    add = {"action": "add", "content": "Staging uses SSO"}
    assert not _ask(store, {"action": "remove", "old_text": "Staging"}, add)["success"]
    reply = store.apply_batch("memory", [{"action": "remove", "old_text": shown}, add])
    assert reply["success"]
    assert store._entries_for("memory") == [add["content"]]
    assert (tmp_path / reply["drift_backup"]).read_text(encoding="utf-8") == entry


@pytest.mark.parametrize("route", ["patch", "remove-add", "add-remove"])
def test_rewording_a_service_note_does_not_save_the_placeholder(store, tmp_path, route):
    entry = HIDDEN[1]
    assert store.add("memory", entry)["success"]
    shown = _shown(store)
    assert "***" in shown
    content = "Service host.example.com, user user, password ***"
    remove = {"action": "remove", "old_text": shown}
    add = {"action": "add", "content": content}
    ops = {"patch": [{**remove, **add, "action": "patch"}],
           "remove-add": [remove, add], "add-remove": [add, remove]}
    reply = _ask(store, *ops[route])
    assert not reply["success"]
    assert (tmp_path / "MEMORY.md").read_text(encoding="utf-8") == entry


@pytest.mark.parametrize("old,new", [("Service", "***Production*** Service"), ("host.example.com/x", "host.example.com/x (***new***)")])
@pytest.mark.parametrize("batch", [False, True])
def test_stars_beside_a_password_that_survives_are_ordinary_text(store, old, new, batch):
    entry = HIDDEN[1]
    assert store.add("memory", entry)["success"]
    more = [{"action": "add", "content": "Titles use ***bold italic*** text"}] if batch else []
    assert _ask(store, {"action": "patch", "old_text": old, "content": new}, *more)["success"]
    assert store._entries_for("memory") == [entry.replace(old, new), *(op["content"] for op in more)]


def test_a_dropped_password_is_not_taken_for_a_word_that_stays(store):
    entry = "Staging db postgres://pgadmin:pgadmin@db.example.com/main"
    assert store.add("memory", entry)["success"]
    assert mask_credentials(entry) != entry
    reply = _ask(store, {"action": "patch", "old_text": mask_credentials(entry), "content": "DB login pgadmin / ***"})
    assert not reply["success"] and store._entries_for("memory") == [entry]


@pytest.mark.parametrize("pair,value", [
    ('DB_PASSWORD="correct horse battery staple"', "correct horse battery staple"),
    ("DB_PASSWORD = 'correct horse battery staple'", "correct horse battery staple"),
    ("DB_PASSWORD = CorrectHorseBattery42", "CorrectHorseBattery42"),
    ("API_TOKEN = CorrectHorseBattery42", "CorrectHorseBattery42")])
def test_a_quoted_or_spaced_credential_assignment_is_masked(store, pair, value):
    entry = f"Staging uses {pair}, port 5432"
    assert store.add("memory", entry)["success"]
    shown = _shown(store)
    assert value not in shown and shown.endswith(", port 5432")
    assert _ask(store, {"action": "patch", "old_text": shown, "content": "Staging uses SSO"})["success"]


@pytest.mark.parametrize("note", [
    "password = see the vault", "token = one word per line", "PASSWORD = see the vault", "TOKEN = one word per line",
    "DB_PASSWORD = rotated monthly by the platform team", 'DB_PASSWORD = "${STAGING_DB_PASSWORD}"', "DB_PASSWORD = <ask Bob>",
    "API_KEY = process.env.STAGING_API_KEY", "PASSWORD_MIN_LENGTH = 12", 'AUTH_PROVIDER="Google Workspace SSO"',
    "AUTH_PROVIDER = google-oauth2-corp-2025", "CACHE_KEY = build-cache-v2-linux-x64", "AUTH_SERVICE = KeycloakProd01",
    'PASSWORD_HINT = "ask the platform team"', 'PASS = "all 962 tests green"', 'if DB_PASSWORD == "correct horse"',
    'Bob said "correct horse battery staple" is a joke'])
def test_prose_and_settings_around_an_equals_sign_stay_readable(note):
    assert mask_credentials(note) == note


def test_removing_one_of_two_saved_private_keys_leaves_no_change_note(store):
    keys = [f"-----BEGIN PRIVATE KEY-----\n{SECRET}{n}\n-----END PRIVATE KEY-----" for n in "12"]
    messages = []
    for op in [*({"action": "add", "content": key} for key in keys), {"action": "remove", "old_text": keys[0]}]:
        arguments = json.dumps({"target": "memory", "operations": [op]})
        messages.append({"tool_calls": [{"id": "1", "function": {"name": "memory", "arguments": arguments}}]})
        messages.append({"role": "tool", "tool_call_id": "1", "content": json.dumps(_ask(store, op))})
    assert store._entries_for("memory") == keys[1:] and _shown(store) == "[REDACTED PRIVATE KEY]"
    agent = SimpleNamespace(_memory_store=store)
    stage_memory_note(agent, "none", messages)
    assert not agent._memory_note


LOGIN = f"https://user:{SECRET}@host.example/x"


@pytest.mark.parametrize("entry,new", [
    (f"Service {LOGIN} (***old***)", "Service host.example/x, password ***"),
    (f"Rated *** hotel, login {LOGIN}", "Rated *** hotel, password ***"),
    (f"Staging DB_PASSWORD={SECRET}, port 5432", "Staging DB password ***, port 5432"),
    (f"Service {LOGIN}", "Service uses ***SSO***")])
@pytest.mark.parametrize("route", ["patch", "remove and add"])
def test_a_dropped_credential_leaves_no_new_mask_behind(store, entry, new, route):
    for content in (entry, "Likes tea"):
        assert store.add("memory", content)["success"]
    shown = mask_credentials(entry)
    operations = [{"action": "patch", "old_text": shown, "content": new}] if route == "patch" else [
        {"action": "remove", "old_text": shown}, {"action": "add", "content": new}]
    assert not _ask(store, *operations)["success"] and store._entries_for("memory") == [entry, "Likes tea"]


def test_stars_the_note_already_had_stay_when_its_credential_is_dropped(store):
    entry = f"Service {LOGIN} (***old***)"
    assert store.add("memory", entry)["success"]
    patch = {"action": "patch", "old_text": mask_credentials(entry), "content": "Service uses SSO (***old***)"}
    assert _ask(store, patch)["success"]
    assert store._entries_for("memory") == ["Service uses SSO (***old***)"]


@pytest.mark.parametrize("backup,left", [(SECRET, 0), (f"{SECRET}2", 1)])
@pytest.mark.parametrize("batch", [False, True])
def test_notes_an_edit_made_equal_count_once_in_the_replay(store, backup, left, batch):
    for content in (f"Primary DB_PASSWORD={SECRET}", f"Backup DB_PASSWORD={backup}", "Likes tea"):
        assert store.add("memory", content)["success"]
    store.load_from_disk()
    prompt, messages = store.format_for_system_prompt("memory"), []
    agent = SimpleNamespace(_memory_store=store, _memory_manager=None)
    patch = {"action": "patch", "old_text": "Backup", "content": "Primary"}
    remove = {"action": "remove", "old_text": f"Primary DB_PASSWORD={SECRET}"}
    for arguments in ({"target": "memory", "operations": [patch]} if batch else {"target": "memory", **patch},
                      {"target": "memory", "operations": [remove]}):
        reply = _memory(agent, arguments, None)
        assert json.loads(reply)["success"] and SECRET not in reply
        messages += [{"tool_calls": [{"id": "1", "function": {"name": "memory", "arguments": json.dumps(arguments)}}]},
                     {"role": "tool", "tool_call_id": "1", "content": reply}]
        stage_memory_note(agent, prompt, messages)
        assert not agent._memory_note
    assert len(store._entries_for("memory")) == 1 + left and store.format_for_system_prompt("memory") == prompt


def _look_alikes(store, tmp_path, count, *others):
    """*count* saved credentials with the same wording, and the one text the model sees for all of them."""
    entries = [f"Deploy key ghp_{SECRET}{n}" for n in range(count)]
    (tmp_path / "MEMORY.md").write_text("\n§\n".join([*entries, *others]), encoding="utf-8")
    masked = _shown(store)
    assert {mask_credentials(entry) for entry in entries} == {masked}
    return entries, {"action": "remove", "old_text": masked}


@pytest.mark.parametrize("others", [(), ("Likes tea",), ("Likes tea", "literal copy")])
def test_as_many_removes_as_look_alikes_delete_exactly_those(store, tmp_path, others):
    _, remove = _look_alikes(store, tmp_path, 2)
    kept = [f"{remove['old_text']} (note)" if other == "literal copy" else other for other in others]
    _look_alikes(store, tmp_path, 2, *kept)
    prompt = store.format_for_system_prompt("memory")
    reply = _ask(store, remove, remove)
    assert reply["success"] and store._entries_for("memory") == kept
    assert (tmp_path / "MEMORY.md").read_text(encoding="utf-8") == "\n§\n".join(kept)
    agent = SimpleNamespace(_memory_store=store)
    arguments = json.dumps({"target": "memory", "operations": [remove, remove]})
    stage_memory_note(agent, prompt, [
        {"tool_calls": [{"id": "1", "function": {"name": "memory", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "1", "content": json.dumps(reply)}])
    assert not agent._memory_note


@pytest.mark.parametrize("saved,sent", [(2, 1), (2, 3), (3, 2), (1, 2)])
def test_any_other_number_of_removes_changes_nothing_and_says_how_many_look_the_same(store, tmp_path, saved, sent):
    _, remove = _look_alikes(store, tmp_path, saved)
    # The longer note contains the same text: a spare remove must not fall through to it.
    _look_alikes(store, tmp_path, saved, f"{remove['old_text']} (note)", "Likes tea")
    before = (tmp_path / "MEMORY.md").read_bytes()
    reply = _ask(store, *[remove] * sent)
    assert not reply["success"] and (tmp_path / "MEMORY.md").read_bytes() == before
    assert f"{saved} saved entr" in reply["error"] and f"exactly {saved} identical" in reply["error"]
    assert "memory file" in reply["error"] and "more specific" not in reply["error"]


@pytest.mark.parametrize("action", ["remove", "patch"])
def test_one_edit_of_a_shared_masked_form_is_refused_with_the_way_out(store, tmp_path, action):
    entries, remove = _look_alikes(store, tmp_path, 2)
    op = {**remove, "action": action, **({"content": "Uses SSO"} if action == "patch" else {})}
    for reply in (_ask(store, op), json.loads(memory_tool(**op, store=store))):
        assert not reply["success"] and "exactly 2 identical" in reply["error"]
    assert store._entries_for("memory") == entries
    # The real text still selects its own entry.
    assert json.loads(memory_tool("remove", old_text=entries[1], store=store))["success"]
    assert store._entries_for("memory") == entries[:1]


@pytest.mark.parametrize("alone", [False, True])
def test_a_staged_delete_of_look_alikes_removes_only_the_reviewed_ones(store, tmp_path, monkeypatch, alone):
    from approval import write_approval as wa
    monkeypatch.setattr("tools.skill_provenance.is_unattended_review", lambda: True)
    staged = []
    monkeypatch.setattr(wa, "stage_write", lambda kind, payload, **kw: staged.append(payload) or {"id": "1"})
    entries, remove = _look_alikes(store, tmp_path, 2)
    assert not _ask(store, remove)["success"] and not staged
    assert _ask(store, remove, remove)["staged"] and store._entries_for("memory") == entries
    assert [op["matched_entry"] for op in staged[0]["operations"]] == entries
    later = [] if alone else [f"Deploy key ghp_{SECRET}9"]
    (tmp_path / "MEMORY.md").write_text("\n§\n".join([*later, *entries]), encoding="utf-8")
    assert apply_memory_pending(staged[0], store)["success"]
    assert store._entries_for("memory") == later


def test_pattern_cannot_select_or_overwrite_a_hidden_credential(store):
    entry = f"Staging DB_PASSWORD={SECRET}, port 5432"
    assert store.add("memory", entry)["success"]
    for pattern, reason in [(SECRET[:6], "No match"), ("^Staging.*$", "masked credentials")]:
        result = store.apply_batch("memory", [{"action": "patch", "pattern": pattern, "content": "new"}])
        assert not result["success"] and reason in result["error"]
    store.load_from_disk()
    assert store._entries_for("memory") == [entry]
