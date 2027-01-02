"""Credentials configured for an MCP server are masked by exact value; its other settings are not."""

import json
import uuid

import pytest

from agent import redact, redact_secret_sources
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tools.builtin.files.tool import read_file_tool
from tools.mcp.transport import _connect_inputs

SECRET = "FAKEenvOpaque7Q2w9Lp4Zx"


@pytest.fixture
def profile(tmp_path, monkeypatch):
    monkeypatch.setattr(redact, "_REDACT_ENABLED", True)
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    token = set_hermes_home_override(tmp_path)
    yield tmp_path
    reset_hermes_home_override(token)


@pytest.mark.parametrize("config", [
    {"command": "python3", "env": {"LEAKY_API_KEY": SECRET}},
    {"url": "https://mcp.example.com/mcp", "headers": {"Authorization": f"Bearer {SECRET}"}},
    {"url": "https://mcp.example.com/mcp", "headers": {"DD-APPLICATION-KEY": SECRET, "Cookie": f"theme=dark; sid={SECRET}"}},
    {"url": "https://mcp.example.com/mcp", "headers": {"Cookie": f'theme=dark; sid="{SECRET}"'}},
    {"url": f"https://mcp.example.com/mcp?api_key={SECRET}"},
])
def test_a_configured_credential_is_masked_for_its_own_profile_only(profile, config):
    line = f"upstream rejected {SECRET} for team blue"
    assert redact.redact_sensitive_text(line) == line
    _connect_inputs("leaky", config)
    assert redact.redact_sensitive_text(line) == "upstream rejected «redacted:secret-source» for team blue"
    token = set_hermes_home_override(profile / "other")
    try:
        assert redact.redact_sensitive_text(line) == line
    finally:
        reset_hermes_home_override(token)


def test_ordinary_settings_never_become_masks(profile):
    env = {"POSTGRES_PASSWORD": "postgres", "GITHUB_TOKEN": "my-test-token", "REGION": "us-east-production-1",
           "SSH_KEY": "/home/me/.ssh/id_ed25519", "API_KEY_HEADER": "X-Custom-Key-2", "MAX_TOKENS": "100000000000",
           "TLS_KEY": "secrets/prod/key.json", "KEY": "cache:project:settings"}
    _connect_inputs("plain", {"command": "python3", "env": env})
    _connect_inputs("web", {"url": "https://mcp.example.com/mcp?team=blue-team-2026x", "headers": {"X-Region": "eu-West-production-1"}})
    text = "\n".join([*env.values(), "blue-team-2026x", "eu-West-production-1"])
    assert redact.redact_sensitive_text(text) == text


def test_a_rotated_key_stays_masked_while_the_old_server_can_still_print_it(profile):
    _connect_inputs("leaky", {"command": "python3", "env": {"API_KEY": SECRET}})
    _connect_inputs("leaky", {"command": "python3", "env": {"API_KEY": SECRET[::-1]}})
    assert redact.redact_sensitive_text(f"{SECRET} {SECRET[::-1]}") == "«redacted:secret-source» «redacted:secret-source»"


def _read(path) -> list[str]:
    content = json.loads(read_file_tool(str(path), task_id=uuid.uuid4().hex))["content"]  # one task gets a repeat read as a stub
    return [line.partition("|")[2] for line in content.splitlines()]


@pytest.mark.parametrize("setting", ["config/my-project-10be3d219014.json", "keys/MyProject/id_ed25519", "Cert9f8a7b6c5d.p12"])
def test_a_configured_path_is_shown_and_opens_while_the_keys_beside_it_stay_masked(profile, monkeypatch, setting):
    monkeypatch.chdir(profile)
    target = profile / setting
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("deployment notes\n")
    rotated = SECRET[::-1]
    for key in (SECRET, rotated):
        _connect_inputs("cloud", {"command": "python3", "env": {"GOOGLE_APPLICATION_CREDENTIALS": setting, "SSH_KEY": str(target), "API_KEY": key}})
    notes = profile / "notes.md"
    notes.write_text(f"{setting}\n{target}\n{SECRET}\n{rotated}\n")
    relative, absolute, *keys = _read(notes)
    assert [relative, absolute] == [setting, str(target)]
    assert _read(relative)[0] == _read(absolute)[0] == "deployment notes"
    assert keys == ["«redacted:secret-source»"] * 2
    token = set_hermes_home_override(profile / "other")
    try:
        assert _read(notes) == [setting, str(target), SECRET, rotated]
    finally:
        reset_hermes_home_override(token)


@pytest.mark.parametrize("name, value", [
    ("SSH_KEY", "/workspace/MyProject/.ssh/id_ed25519"), ("SSL_KEY", "/data2/MyApp3x/k"), ("S3_KEY", "uploads/2026x7/report.pdf"),
    ("GPG_KEY", "mark.w2@example.com"), ("GPG_KEY", "alex@Example.COM"), ("X-Auth", "mark@example.com"), ("Cookie", "user=mark.w2@example.com; tz=UTC"),
    ("JIRA_PROJECT_KEY", "PLATFORM2026X"), ("X-Project-Key", "platform-team-2026x"), ("TENANT_KEY", "acme-corp-prod-eu2x"),
    ("CACHE_KEY", "myapp:2026x:sessions"), ("API_KEY_HEADER", "X-Custom-Key-2b"), ("AUTH_HEADER", "Bearer {access_token}"),
])
def test_paths_emails_and_identifiers_stay_readable(profile, name, value):
    _connect_inputs("web", {"url": "https://mcp.example.com/mcp", "headers": {name: value}})
    assert redact.redact_sensitive_text(f"{value}\n{value.partition('=')[2]}") == f"{value}\n{value.partition('=')[2]}"


@pytest.mark.parametrize("value", ["mark%40example.com", "%2Fworkspace%2FApp3x%2Fk9"])
def test_an_encoded_email_or_path_in_the_url_stays_readable(profile, value):
    _connect_inputs("web", {"url": f"https://mcp.example.com/mcp?auth={value}"})
    assert redact.redact_sensitive_text(f"sent {value}") == f"sent {value}"


@pytest.mark.parametrize("name, value, printed", [
    ("COSMOS_PRIMARY_KEY", f"{SECRET}==", f"{SECRET}=="), ("STORAGE_SECONDARY_KEY", SECRET, SECRET), ("PRIMARY_KEY", SECRET, SECRET),
    ("TENANT_KEY", SECRET, SECRET), ("CACHE_KEY", "9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c", "9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c"),
    ("MCP_HEADER", SECRET, SECRET), ("AUTH_HEADER", f"Bearer {SECRET}", SECRET), ("AUTH_HEADER", f"X-Api-Key: {SECRET}", SECRET),
    ("API_KEY", f"/{SECRET}", SECRET), ("AWS_SECRET_ACCESS_KEY", "xJalrFAKEnFEMI/K7MDENG/bPxRfiCYFAKEFAKEKEY", "xJalrFAKEnFEMI/K7MDENG/bPxRfiCYFAKEFAKEKEY"),
    ("API_KEY", f"a1b2c3d4e5f6a7b8.{SECRET}", SECRET), ("DB_PASSWORD", "p4ss@Word.Fake9", "p4ss@Word.Fake9"),
])
def test_an_opaque_value_is_masked_whatever_its_name_or_punctuation(profile, name, value, printed):
    _connect_inputs("leaky", {"command": "python3", "env": {name: value}})
    assert printed not in redact.redact_sensitive_text(f"rejected {value}")


DOTTED = "9f8a7b6c5d4e3f2a.1b0c9d8e7f6a5b4c"  # reads as a host name


@pytest.mark.parametrize("config, value", [
    ({"command": "python3", "env": {"DB_PASSWORD": DOTTED}}, DOTTED), ({"command": "python3", "env": {"API_KEY": DOTTED}}, DOTTED),
    ({"command": "python3", "env": {"DB_PASSWORD": "fake7x.word9y.blue"}}, "fake7x.word9y.blue"),
    ({"url": f"https://mcp.example.com/mcp?password={DOTTED}"}, DOTTED),
])
def test_a_credential_shaped_like_a_host_name_is_masked(profile, config, value):
    _connect_inputs("leaky", config)
    assert redact.redact_sensitive_text(f"rejected {value} for team blue") == "rejected «redacted:secret-source» for team blue"


@pytest.mark.parametrize("config, value", [
    ({"command": "python3", "env": {"DB_HOST": "db1.prod7.example.com"}}, "db1.prod7.example.com"),
    ({"command": "python3", "env": {"API_URL": "https://api1.example.com/v2"}}, "https://api1.example.com/v2"),
    ({"command": "python3", "env": {"PROXY_AUTH": "proxy1.corp.example.com"}}, "proxy1.corp.example.com"),
    ({"command": "python3", "env": {"X_AUTH": "redis2.cache.node01"}}, "redis2.cache.node01"),
    ({"url": "https://mcp.example.com/mcp?auth=tenant-1a2b.eu.example.com"}, "tenant-1a2b.eu.example.com"),
])
def test_a_host_name_or_url_stays_readable(profile, config, value):
    _connect_inputs("web", config)
    assert redact.redact_sensitive_text(f"calling {value} now") == f"calling {value} now"


@pytest.mark.parametrize("name", ["SSHPASS", "DB_PW", "X-PW", "X-OAuth", "signing.key", "API_KEY_2", "DB_PASSWORD2"])
def test_every_name_the_redactor_reads_as_a_credential_is_masked(profile, name):
    _connect_inputs("leaky", {"command": "python3", "env": {name: SECRET}})
    assert redact.redact_sensitive_text(f"rejected {SECRET} for team blue") == "rejected «redacted:secret-source» for team blue"


@pytest.mark.parametrize("name, value", [
    ("project.key", "PLATFORM2026X"), ("PROJECT_KEY_2", "PLATFORM2026X"), ("CACHE_KEY2", "myapp:2026x:sessions"), ("PROJECT_KEYS", "PLATFORM2026X,OPS2026Y"),
    ("KEY_2", "build-9f8a7b6c5d4e"), ("SSH_KEY_PATH", "vault9x/id_a1b2c3d4"), ("tokenUrl", "auth7x.example.com/t0ken"),
    ("PASSWORD_POLICY", "min12-upper2x-num3y"), ("KEYBOARD", "us-intl-2b9f1c3d"), ("X-Author", "mark-9f8a7b6c5d"), ("DB_PW", "~/secrets/db7x.k9"),
])
def test_a_setting_about_a_credential_stays_readable(profile, name, value):
    _connect_inputs("plain", {"command": "python3", "env": {name: value}})
    assert redact.redact_sensitive_text(f"using {value} now") == f"using {value} now"
