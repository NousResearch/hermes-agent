"""Credential-folder contents through the registered file tools and terminal output."""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest

from agent.redact import redact_terminal_output
from agent.runtime_scope import bind_state
from hermes_scope import Principal, Scope
from tools.builtin.files import tool

VALUE = "Zq8vK2mX9pTESTsampleW3yB6cD1fG5hJ0aS"
HEX = "A1B2C3D4E5F60789" * 4
URL = "https://example.test/api?token=roundtrip"
MASK = "«redacted-secret»"


@pytest.fixture
def home(tmp_path, monkeypatch):
    for key in ("HOME", "USERPROFILE", "TERMINAL_CWD"):
        monkeypatch.setenv(key, str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return tmp_path


def _output(path, method="read_file"):
    args = {"path": str(path)}
    if method == "search_files":
        args["pattern"] = "."
    result = json.loads(tool.registry.dispatch(method, args, task_id="folder-read"))
    assert not result.get("error"), result
    if method == "search_files":
        if "matches_text" in result:
            return result["matches_text"]
        return "\n".join(m["content"] for m in result["matches"])
    return "\n".join(line.partition("|")[2] for line in result["content"].splitlines())


def _store(home, name, text):
    path = home / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path


@pytest.mark.parametrize("method", ["read_file", "search_files"])
@pytest.mark.parametrize("name,keys", [
    (".docker/config.json", "auth identitytoken registrytoken password"),
    (".aws/sso/cache/x.json", "accessToken refreshToken clientSecret"),
    (".aws/cli/cache/x.json", "accessToken"),
    (".azure/accessTokens.json", "accessToken"),
    (".azure/service_principal_entries.json", "clientSecret"),
    (".kube/staging", "password"),
    ("AppData/Roaming/GitHub CLI/hosts.yml", "oauth_token"),
    ("AppData/Roaming/gnupg/private-keys-v1.d/x.key", "d"),
    *[(f"{root}/{name}", "refresh_token") for root in (".config/gcloud", "AppData/Roaming/gcloud")
      for name in ("legacy_credentials/ana/adc.json", "application_default_credentials.json")
      if not (root.startswith(".") and name.startswith("application"))],
    (".azure/msal_token_cache.json", "secret"),
    (".codex/auth.json", "refresh_token access_token id_token"),
    (".config/gcloud/application_default_credentials.json", "client_secret refresh_token"),
    (".config/gh/hosts.yml", "oauth_token"),
    (".kube/config", "password token client-key-data id-token refresh-token client-secret"),
    (".gnupg/private-keys-v1.d/x.key", "d"),
])
def test_store_fields(home, method, name, keys):
    fields = dict.fromkeys(keys.split(), VALUE)
    if name.endswith(".json"):
        text = json.dumps({"auths": {URL: fields}} if name.startswith(".docker") else fields)
    elif name.endswith(".key"):
        text = f"  (d #{HEX}#)"
    else:
        header = "github.com:" if name.endswith(".yml") else f"server: {URL}"
        text = header + "".join(f"\n    {key}: {VALUE}" for key in fields)
    out = _output(_store(home, name, text), method)
    assert VALUE not in out and HEX not in out
    assert out.count(MASK) == len(fields)
    if URL in text:
        assert URL in out


@pytest.mark.parametrize("name,text", [
    (".codex/config.toml", 'bearer_token_env_var = "GITHUB_TOKEN"\ncli_auth_credentials_store = "keyring"\npreferred_auth_method = "apikey"'),
    (".codex/skills/deploy/SKILL.md", "password: ask the user"),
    (".ssh/known_hosts", "2001:db8:0:1::5 ssh-ed25519 AAAA...\n[2001:db8::7]:2222 ssh-ed25519 AAAA..."),
    (".ssh/config", "Host build\n  IdentityFile ~/.ssh/id_ed25519\n  PasswordAuthentication no\n  ProxyCommand ssh jump -W %h:%p"),
    (".ssh/known_hosts", f"build.example ssh-ed25519 AAAA{VALUE}"),
    (".ssh/id_ed25519.pub", f"ssh-ed25519 AAAA{VALUE} ana@build"),
    (".kube/config", f"server: {URL}\ncertificate-authority-data: {VALUE}\nclient-certificate-data: {VALUE}\ncluster: prod\nuser: ana"),
    (".docker/config.json", '{"credsStore": "desktop", "currentContext": "default"}'),
    (".codex/config.toml", 'model = "gpt-5"\nmodel_max_output_tokens = 16384\napproval_policy = "on-request"'),
    (".config/gh/config.yml", "git_protocol: https\neditor: vim"),
    (".config/gcloud/configurations/config_default", "[core]\naccount = ana@example.test\nproject = builds"),
    ("project/.codex/config.toml", f"password={VALUE}"),
    ("project/.docker/compose.yml", f"password: {VALUE}"),
    ("project/config.json", json.dumps({"auth": VALUE, "password": VALUE})),
    (".bashrc", "export SSH_AUTH_SOCK=$HOME/.ssh/agent.sock"),
    (".bashrc", "echo '(d #ABCD#)'"),
    (".hermes/config.yaml", 'example: \'"auth": "local"\''),
    (".hermes/config.yaml", "auth: local\nidentitytoken: true\nregistrytoken: false"),
])
def test_readable(home, name, text):
    assert _output(_store(home, name, text)) == text


@pytest.mark.parametrize("name,sep", [(".env", "="), (".hermes/config.yaml", ": ")])
def test_url_on_another_line(home, name, sep):
    text = f"server{sep}{URL}\npassword{sep}{VALUE}"
    if name == ".env":  # Direct .env file-tool reads are denied.
        out = redact_terminal_output(text + "\nMODE=local\nLABEL='(d #ABCD#)'", "cat .env")
        assert "LABEL='(d #ABCD#)'" in out
        assert URL in out and VALUE not in out and "MODE=local" in out
        return
    out = _output(_store(home, name, text))
    assert URL in out and VALUE not in out and MASK in out


@pytest.mark.parametrize("prefix", [
    "~", "$HOME", "${HOME}", "/root", "/home/ana", "/Users/ana", "C:/Users/Ana",
    "/c/Users/Ana", "/mnt/c/Users/Ana", "/cygdrive/c/Users/Ana",
])
def test_terminal_home(prefix):
    out = redact_terminal_output(f"server: {URL}\ntoken: {VALUE}", f"cat {prefix}/.kube/config")
    assert VALUE not in out and URL in out


@pytest.mark.parametrize("path", [
    ".kube/config", "/srv/app/.docker/compose.yml", "/home/ana/project/.codex/config.toml",
    "/c/Users/ana/project/.kube/config", "/mnt/c/Users/ana/project/.kube/config", "/data/c/Users/ana/.kube/config",
])
def test_terminal_project(path):
    text = f"password: {VALUE}"
    assert redact_terminal_output(text, f"cat {path}") == text


@pytest.mark.parametrize("root", [".config/gcloud", "AppData/Roaming/gcloud"])
@pytest.mark.parametrize("name", ["credentials.db", "access_tokens.db"])
def test_sqlite_preview(home, root, name):
    path = home / root / name
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE credentials (account_id TEXT, value TEXT)")
        db.execute("INSERT INTO credentials VALUES (?, ?)", ("ana", json.dumps({"refresh_token": VALUE})))
        db.commit()
    out = _output(path)
    assert "ana" in out and VALUE not in out and MASK in out, out

@pytest.mark.parametrize("name", [
    ".codex/sessions/2026/r.jsonl", ".docker/contexts/meta/x/meta.json",
    ".kube/cache/discovery/x/servergroups.json", ".aws/models/x.json",
])
def test_compact_metadata(home, name):
    text = '{"timestamp":"2026-01-01T10:20:30Z","type":"event","data":{}}'
    if name.endswith("jsonl"):
        text += "\n" + text
    assert _output(_store(home, name, text)) == text


def test_hosted_store():
    owner = Principal("alice")
    with bind_state(Scope("acme", "build", owner, owner=owner, can_administer=True)):
        out = redact_terminal_output(f"password: {VALUE}", "cat /home/ana/sub/../.kube/config")
        assert VALUE not in out


def test_redact_import_leaves_backends_unloaded():
    code = "import sys, agent.redact; assert 'terminal_backends' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


@pytest.mark.parametrize("text", [
    f'{{"u": "https://a.test", "password":\n   "{VALUE}",\n "x": 1}}',
    f'{{"password":\n   "https://a.test/{VALUE}"}}',
])
def test_split_json(text):
    assert VALUE not in redact_terminal_output(text, "cat .env")


@pytest.mark.parametrize("line", [
    f"API_TOKEN={VALUE}", f"password={VALUE}", f"password: {VALUE}",
    f'{{"password": "{VALUE}"}}', f"password = {VALUE}",
])
def test_assignment_masks_with_url(home, line):
    path = _store(home, ".hermes/config.yaml", line)
    plain = _output(path)
    terminal = redact_terminal_output(line, "cat .env")
    assert MASK in plain and VALUE not in terminal
    if line.startswith(("password=", "password:", "{")):
        assert "Zq8vK2...J0aS" in terminal
    mixed = URL + "\n" + line
    assert _output(_store(home, ".hermes/config.yaml", mixed)) == URL + "\n" + plain
    # With a URL the uppercase pass runs without the overlapping config pass.
    expected = "API_TOKEN=Zq8vK2...J0aS" if line.startswith("API_TOKEN=") else terminal
    assert redact_terminal_output(mixed, "cat .env") == URL + "\n" + expected


@pytest.mark.parametrize("text", [
    '"auth": "oauth"', '[{"auth": "none"}]', "'{\"auth\": \"${TOKEN}\"}'",
    '# e.g. {"auth": "<your token>"}', '"identitytoken": "<your token>"',
])
def test_auth_examples(home, text):
    assert _output(_store(home, ".hermes/config.yaml", text)) == text


@pytest.mark.parametrize("method", ["read_file", "search_files"])
def test_wrapped_parameters(home, method):
    first = HEX[:24] if method == "read_file" else HEX
    text = f"Key: (private-key (rsa\n (d\n  #{first}\n  {HEX}\n  {HEX}#)))"
    out = _output(_store(home, ".gnupg/private-keys-v1.d/x.key", text), method)
    assert first not in out and out.count(MASK) == 3


@pytest.mark.parametrize("name", [".env", ".bashrc", ".hermes/config.yaml"])
def test_hash_literals(home, name):
    sha = HEX[:40]
    text = f"# comment\nCOLOR=#A1B2C3\n# {sha}\nREV={sha}\nrev: {sha}"
    if name == ".env":
        assert redact_terminal_output(text, "cat .env") == text
    else:
        assert _output(_store(home, name, text)) == text


@pytest.mark.parametrize("prefix", ["", "12:", "    12\t", "12|", "12-"])
@pytest.mark.parametrize("digest", [HEX[:40], HEX])
@pytest.mark.parametrize("source", ["terminal", "read_file"])
def test_bare_digest(home, prefix, digest, source):
    text = "PORT=8080\n" + prefix + digest
    if source == "terminal":
        assert redact_terminal_output(text, "grep PORT .env && git rev-parse HEAD") == text
    else:
        assert _output(_store(home, ".hermes/config.yaml", text)) == text


def test_adjacent_parameters(home):
    text = f"Key: (private-key (rsa\n (d #{HEX}\n  {HEX}\n  {HEX[:24]}#)(p #{HEX}\n  {HEX}#)))"
    out = _output(_store(home, ".gnupg/private-keys-v1.d/x.key", text))
    assert HEX[:16] not in out and out.count(MASK) == 5


@pytest.mark.parametrize("prefix", ["", "12:", "    12\t", "12|", "12-"])
def test_final_parameter_chunk(prefix):
    text = prefix + "  " + HEX[:24] + "#)(p #ABCD#)"
    assert HEX[:16] not in redact_terminal_output(text, "cat .env")


@pytest.mark.parametrize("value", [
    "client-credentials-grant", "service-account-impersonation",
    "GITHUB_ENTERPRISE_TOKEN", "config/auth/default.json",
])
def test_auth_labels(home, value):
    text = json.dumps({"auth": value})
    assert _output(_store(home, ".hermes/config.yaml", text)) == text


@pytest.mark.parametrize("key,value", [
    ("auth", "dXNlcjp0ZXN0cGFzcw=="), ("auth", "dXNlcjp0ZXN0cGFzcw"),
    ("identitytoken", "test-token_123.456"), ("registrytoken", "test-token_123.456"),
])
def test_docker_values(home, key, value):
    text = json.dumps({key: value})
    assert _output(_store(home, ".docker/config.json", text)) == json.dumps({key: MASK}, ensure_ascii=False)


@pytest.mark.parametrize("name", [
    ".codex/.credentials.json", ".aws/login/cache/x.json", ".aws/boto/cache/x.json",
    ".kube/cache/oidc-login/x", ".kube/configs/staging", ".kube/config.d/staging",
])
def test_store_locations(home, name):
    text = json.dumps({"refresh_token": VALUE})
    assert _output(_store(home, name, text)) == json.dumps({"refresh_token": MASK}, ensure_ascii=False)


@pytest.mark.parametrize("command", [
    r'cat "C:\Users\ana\AppData\Roaming\GitHub CLI\hosts.yml"',
    r"cat 'C:\Users\ana\AppData\Roaming\GitHub CLI\hosts.yml'",
    r'Get-Content -Path:"C:\Users\ana\AppData\Roaming\GitHub CLI\hosts.yml"',
    r'grep oauth_token "C:\Users\ana\AppData\Roaming\GitHub CLI\hosts.yml"',
    r"cat /c/Users/ana/AppData/Roaming/GitHub\ CLI/hosts.yml",
    'cat ~/"AppData/Roaming/GitHub CLI"/hosts.yml',
    r"type C:\Users\ana\.env",
])
def test_terminal_path_with_space(command):
    assert VALUE not in redact_terminal_output(f"oauth_token: {VALUE}", command)


def test_terminal_pattern_with_space():
    text = f"oauth_token: {VALUE}"
    assert redact_terminal_output(text, 'grep "~/AppData/Roaming/GitHub CLI/hosts.yml" app.py') == text


def test_second_secret_on_a_masked_line(home):
    line = f"export API_TOKEN={VALUE} openai_key={VALUE}"
    out = redact_terminal_output(f"SERVER={URL}\n{line}\nDB_TOKEN={VALUE}", "cat ~/.bashrc")
    assert out == f"SERVER={URL}\nexport API_TOKEN=*** openai_key=Zq8vK2...J0aS\nDB_TOKEN=Zq8vK2...J0aS"
    out = _output(_store(home, ".bashrc", f"SERVER={URL}\n{line}"))
    assert out == f"SERVER={URL}\nexport API_TOKEN={MASK} openai_key={MASK}"


@pytest.mark.parametrize("method", ["read_file", "search_files"])
@pytest.mark.parametrize("url", ["", f"base_url: {URL}\n"])
def test_plain_settings(home, method, url):
    text = url + """api_key_env: MY_GATEWAY_KEY
  access_token_env: "BWS_ACCESS_TOKEN"
  service_account_token_env: OP_SERVICE_ACCOUNT_TOKEN
  min_secret_chars: 43
  credential_source: bitwarden
  password_store: kwallet6
credential_pool_strategies: {}
credential_pool_strategies: {openrouter: round_robin}"""
    out = _output(_store(home, ".hermes/config.yaml", text), method)
    assert MASK not in out and all(line in out for line in text.splitlines())


@pytest.mark.parametrize("key", [
    "api_key_env", "access_token_env", "min_secret_chars", "credential_source", "password_store",
    "credential_pool_strategies", "password",
])
def test_secret_in_plain_setting(home, key):
    text = f"base_url: {URL}\n{key}: {VALUE}"
    assert _output(_store(home, ".hermes/config.yaml", text)) == f"base_url: {URL}\n{key}: {MASK}"


@pytest.mark.parametrize("value", ["x_env=SOME_NAME", "x.min_secret_chars=43"])
def test_setting_shaped_password(home, value):
    assert _output(_store(home, ".hermes/config.yaml", f"password: {value}")) == f"password: {MASK}"


@pytest.mark.parametrize("method", ["read_file", "search_files"])
def test_kube_preferences(home, method):
    """Any top-level ~/.kube file may be a kubeconfig, so its password fields are masked."""
    text = "password_prompt: interactive\ntoken_cache: keyring\nauth_mode: browser"
    masked = text.replace("interactive", MASK)
    assert _output(_store(home, ".kube/preferences.yaml", text), method) == masked
    assert _output(_store(home, "project/.kube/preferences.yaml", text), method) == text
