"""Printing one of Hermes' own stores shows no secret, also where no key name says that it is one."""

import json

import pytest

from agent.redact import redact_terminal_output

TOKEN = "q7Rk2LmZ9xWc4VbN8sTd3HfJ6gPy1AeU"
OTHER = "mB5tY8uK1pQe6RzX"


def shown(text, command):
    return redact_terminal_output(text, command, force=True)


@pytest.mark.parametrize("command, text", [
    ("cat ~/.hermes/proxy_token", f"{TOKEN}\n"),
    ("cat ~/.hermes/proxy_token", f"{TOKEN}\r\n"),
    ("head -c 20 $HERMES_HOME/proxy_token", TOKEN[:20]),
    ("cat -n ~/.hermes/proxy_token", f"     1\t{TOKEN}\n"),
    ("grep -n . ~/.hermes/proxy_token", f"1:{TOKEN}\n"),
    ("cat ~/.hermes/skills/../proxy_token", TOKEN),
    ("cat ~/.hermes/webapp/session-token", TOKEN),
    ("cat ~/.hermes/profiles/work/vault/vault.key", TOKEN),
])
def test_a_bare_token_file_shows_nothing_of_the_token(command, text):
    out = shown(text, command)
    assert "***" in out
    assert TOKEN[:6] not in out and TOKEN[14:20] not in out


@pytest.mark.parametrize("command", ["cat ~/.hermes/proxy_token notes.txt", "cat notes.txt ~/.hermes/proxy_token"])
def test_a_file_printed_beside_a_token_keeps_its_sentences(command):
    texts = {"notes.txt": "Restart the proxy after an update.\n", "~/.hermes/proxy_token": f"{TOKEN}\n"}
    out = shown("".join(texts[name] for name in command.split()[1:]), command)
    assert TOKEN not in out
    assert "Restart the proxy after an update." in out


def test_a_missing_token_file_is_still_reported():
    text = "cat: /home/me/.hermes/proxy_token: No such file or directory"
    assert shown(text, "cat ~/.hermes/proxy_token") == text


CACHE = json.dumps({"key": "fp|project", "secrets": {"GITHUB_PAT": TOKEN, "PLAIN": f'a"{OTHER}'}, "fetched_at": 1.5})


@pytest.mark.parametrize("name", ["bws_cache.json", "op_cache.json", "cache/bws_cache.json", "cache/op_cache.json"])
def test_every_value_of_a_secret_cache_is_masked(name):
    out = shown(CACHE, f"cat ~/.hermes/{name}")
    assert TOKEN not in out and OTHER not in out
    assert json.loads(out)["secrets"].keys() == {"GITHUB_PAT", "PLAIN"}
    assert json.loads(out)["fetched_at"] == 1.5


def test_a_part_of_a_secret_cache_is_masked():
    end = CACHE.index(TOKEN) + 12
    assert TOKEN[:6] not in shown(CACHE[:end], f"head -c {end} ~/.hermes/bws_cache.json")
    assert TOKEN[14:20] not in shown(CACHE[end:], f"tail -c +{end + 1} ~/.hermes/bws_cache.json")
    for start in range(CACHE.index("GITHUB_PAT"), CACHE.index(TOKEN) + 1):
        assert TOKEN not in shown(CACHE[start:], f"tail -c +{start + 1} ~/.hermes/bws_cache.json")
    pretty = json.dumps(json.loads(CACHE), indent=2)
    line = next(row for row in pretty.splitlines() if "GITHUB_PAT" in row)
    assert TOKEN not in shown(line, "cat ~/.hermes/bws_cache.json | python -m json.tool | grep PAT")


def test_a_pending_google_sign_in_hides_the_verifier_only():
    text = json.dumps({"state": "st-1", "code_verifier": TOKEN, "redirect_uri": "http://localhost:1"}, indent=2)
    out = json.loads(shown(text, "cat ~/.hermes/google_oauth_pending.json"))
    assert out == {"state": "st-1", "code_verifier": "***", "redirect_uri": "http://localhost:1"}


@pytest.mark.parametrize("home", ["~/.hermes", "$HERMES_HOME", "/home/me/.hermes/profiles/work"])
def test_credential_directories_count_as_secret_files(home):
    assert TOKEN not in shown(f"SOME_API_KEY={TOKEN}\n", f"cat {home}/backend_migration/env.bak")
    creds = json.dumps({"advSecretKey": TOKEN, "noiseKey": {"private": {"type": "Buffer", "data": OTHER}}})
    assert TOKEN not in shown(f"env.bak:SOME_API_KEY={TOKEN}\n", f"grep -r KEY {home}/backend_migration/")
    for folder in ("whatsapp/session", "platforms/whatsapp/session"):
        out = shown(creds, f"cat {home}/{folder}/creds.json")
        assert TOKEN not in out and OTHER not in out


@pytest.mark.parametrize("name", ["data", ".hermes/scratch/data"])
def test_credential_directories_of_a_home_with_another_name(tmp_path, monkeypatch, name):
    home = tmp_path / name
    monkeypatch.setenv("HERMES_HOME", str(home))
    text = f"SOME_API_KEY={TOKEN}\n"
    assert TOKEN not in shown(text, f"cat {home}/backend_migration/env.bak")
    assert TOKEN not in shown(TOKEN, f"cat {home}/proxy_token")
    assert shown(text, f"cat {home}/skills/backend_migration/env.bak") == text


def test_mcp_tokens_count_at_any_depth_of_a_home():
    assert TOKEN not in shown(f"SOME_API_KEY={TOKEN}\n", "cat ~/.hermes/skills/x/mcp-tokens/a.txt")


@pytest.mark.parametrize("path", [
    "/srv/app/proxy_token", "/srv/app/backend_migration/env.bak", "/srv/app/whatsapp/session/creds.json",
    "/srv/app/bws_cache.json", "~/.hermes/skills/x/vault/notes.txt", "~/.hermes/hermes-agent/webapp/main.ts",
    "~/.hermes/skills/x/profiles/y/webapp/main.ts",
])
def test_other_files_keep_their_text(path):
    text = f'SOME_API_KEY={TOKEN}\n{{"name": "{OTHER}"}}\n{OTHER}\n'
    assert shown(text, f"cat {path}") == text


@pytest.mark.parametrize("path", ["skills/x/proxy_token", "hermes-agent/tests/fixtures/op_cache.json"])
def test_a_file_with_a_store_name_deeper_in_a_home_keeps_its_plain_text(path):
    text = 'ready\n{"color": "blue"}\n'
    assert shown(text, f"cat ~/.hermes/{path}") == text


def test_a_home_reached_through_a_link(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "data")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "data"))
    assert TOKEN not in shown(TOKEN, f"cat {tmp_path}/link/proxy_token")


@pytest.mark.parametrize("path", ["/srv/app/proxy_token", "fixtures/proxy_token", "proxy_token"])
def test_a_store_name_outside_a_home_changes_nothing_beside_a_config(path):
    text = f"model: gpt-5\n{OTHER}\n"
    assert shown(text, f"cat ~/.hermes/config.yaml {path}") == text


def test_the_setting_that_turns_masking_off_still_does(monkeypatch):
    monkeypatch.setattr("agent.redact._redact_enabled", lambda: False)
    assert redact_terminal_output(f"{TOKEN}\n", "cat ~/.hermes/proxy_token") == f"{TOKEN}\n"
