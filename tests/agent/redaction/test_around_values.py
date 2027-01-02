"""A registered value that also occurs inside another credential does not leave the rest of that credential shown."""

import base64
import re

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output
from agent.redact_secret_sources import publish_secret_source_values
from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value
from agent.redaction.exact_stream import redact_exact_values
from hermes_constants import get_hermes_home

HEAD, TAIL = "Ab3dEf9hIj", "kLm5nOp8qRs1tUv4wXy7z"
USER_ID = base64.b64encode(b"123456789012345678").decode()  # a Discord token starts with the bot's id


@pytest.fixture(params=["vault", "secret source"])
def register(request):
    def _register(value):
        if request.param == "vault":
            register_vault_redaction_value(value)
        else:
            publish_secret_source_values(get_hermes_home(), {"SUDO_PASSWORD": value}, origin="test", min_chars=4)
    yield _register
    clear_vault_redaction_values()
    publish_secret_source_values(get_hermes_home(), {}, origin="test")


@pytest.mark.parametrize("key", [
    f"ghp_{HEAD}0127{TAIL}", f"ghp_0127{HEAD}{TAIL}", f"ghp_{HEAD}{TAIL}0127", f"sk-proj-{HEAD}0127{HEAD}0127{TAIL}",
    f"backup-sk-{HEAD}0127{TAIL}", f"eyJ{HEAD}0127{TAIL}.eyJ{HEAD}{TAIL}.{TAIL}", f"eyJ{HEAD}{TAIL}.eyJ{HEAD}0127{TAIL}.{TAIL}0127",
])
@pytest.mark.parametrize("flags", [{}, {"file_read": True}, {"code_file": True}])
def test_a_key_with_a_registered_value_inside_is_masked_whole(register, key, flags):
    register("0127")
    for text in (f"key {key} end", redact_exact_values(f"key {key} end")):  # the terminal scrubs before it cuts
        out = redact_sensitive_text(text, force=True, **flags)
        assert re.fullmatch("key (?:backup-)?«redacted[^«» ]*» end", out)


def test_a_key_whose_id_is_registered(register):
    key_id = "50aaed1234567890abcdef1234567890"
    register(key_id)
    out = redact_sensitive_text(f"key {key_id}.{TAIL}. Next", force=True)
    assert TAIL not in out and TAIL[-4:] not in out and out.endswith(". Next")


@pytest.mark.parametrize("secret", [f"0127{TAIL}", f"{TAIL[:12]}0127{TAIL[12:]}", f"{TAIL}0127{TAIL}"])
def test_a_key_whose_id_is_registered_and_another_value_is_inside(register, secret):
    key_id = "50aaed1234567890abcdef1234567890"
    register_vault_redaction_value(key_id)
    register_vault_redaction_value("0127")
    out = redact_sensitive_text(f"key {key_id}.{secret} end", force=True)
    assert out == "key «redacted-secret» end"


@pytest.mark.parametrize("text", [
    f"bot token 1234012789:{HEAD}{HEAD}{TAIL} end", f"bot token 123456789:{HEAD}0127{HEAD}{TAIL} end",
    f"line\\nbot123456789:{HEAD}0127{HEAD}{TAIL} end", f"https://api.telegram.org/bot123456789:0127{HEAD}{HEAD}{TAIL}/getMe",
    f"token {USER_ID}.GAbCdE.{HEAD}0127{HEAD}{TAIL} end", f"token {USER_ID}.G0127E.{HEAD}-_{HEAD}{TAIL} end",
    f"token {USER_ID[:9]}0127{USER_ID[13:]}.GAbCdE.{HEAD}{HEAD}{TAIL} end",
    f"https://discord.com/api/webhooks/123456789012345678/{HEAD}0127{HEAD}{TAIL}",
    f"https://discord.com/api/webhooks/123401279012345678/{HEAD}{HEAD}{TAIL}",
    f"https://hooks.slack.com/services/T0127ABC/B0AAAA/{HEAD}{TAIL}", f"https://hooks.slack.com/services/T0AAAA/B0AAAA/Ab30127{TAIL}",
    f"https://hooks.slack.com/workflows/T0AAAA/A0AAAA/123456/{HEAD}0127{TAIL} https://discord.com/api/webhooks/1234/{HEAD}0127{TAIL}",
    f"https://discord.com/api/webhooks/1234/{HEAD}0127{TAIL} https://hooks.slack.com/workflows/T0AAAA/A0AAAA/123456/{HEAD}0127{TAIL}",
    f"https://example.org/#hermes-session={HEAD}0127{HEAD}{TAIL}", f"https://example.org/webapp/launch#a=b&ticket={HEAD}0127{HEAD}{TAIL}",
])
def test_a_token_known_by_what_stands_around_it(register, text):
    register("0127")
    out = redact_sensitive_text(text, force=True)
    assert not [part for part in (HEAD, HEAD[:3], TAIL, TAIL[-4:]) if part in out]
    assert out.count("«redacted-secret»") == max(1, text.count("https://"))
    assert out.endswith((" end", "/getMe", "«redacted-secret»"))
    assert redact_sensitive_text(out, force=True) == out


def test_a_token_with_a_long_value_inside(register):
    register(f"{HEAD}{TAIL[:2]}")
    out = redact_sensitive_text(f"bot token 123456789:AA{HEAD}{TAIL[:2]}{TAIL[2:]}z end", force=True)
    assert out == "bot token 123456789:«redacted-secret» end"


def test_a_short_webhook_secret_with_a_long_value_inside(register):
    register(TAIL[:12])
    url = "https://hooks.slack.com/services/T0AAAA/B0AAAA/"
    assert redact_sensitive_text(f"{url}{HEAD}{TAIL[:12]}Zz", force=True) == f"{url}«redacted-secret»"


@pytest.mark.parametrize("value", [f"0127{HEAD}{TAIL}", f"0127/{HEAD}{TAIL}", f"0127_{HEAD}{TAIL}", f"0127${HEAD}{TAIL}"])
@pytest.mark.parametrize("template", [
    "SERVICE_TOKEN={}", '{{"X-API-Key": "{}"}}', '{{"Cookie": "{}"}}', "session_cookie={}", "{{'api_key': '{}'}}",
    '{{"Authorization": "Bearer {}"}}', '{{"Authorization": "{}"}}', "Authorization: Bearer {}",
])
def test_a_field_that_starts_with_a_registered_value(register, template, value):
    register("0127")
    out = redact_sensitive_text(template.format(value), force=True)
    assert HEAD not in out and TAIL not in out
    again = redact_sensitive_text(out, force=True)
    assert HEAD not in again and TAIL not in again


def test_a_quoted_authorization_with_a_registered_value_in_the_middle(register):
    register("0127")
    out = redact_sensitive_text(f'{{"Authorization": "Bearer {HEAD}0127{TAIL}"}}', force=True)
    assert HEAD not in out and TAIL not in out


@pytest.mark.parametrize("line", [
    "machine example.org login me password {}", "db.example.org:5432:app:me:{}", "//registry.example.org/:_authToken={}",
    "password = {}",
])
def test_a_credential_store_line_that_starts_with_a_registered_value(register, line):
    register("0127")
    out = redact_sensitive_text(line.format("0127-horse"), force=True, secret_file=True)
    assert "horse"[-4:] not in out
    for marker in ("«redacted:ghp_…»", "«redacted-secret»", "0127"):
        done = redact_exact_values(line.format(marker))
        assert redact_sensitive_text(done, force=True, secret_file=True) == done


@pytest.mark.parametrize("template", [
    '{{"X-API-Key": "{}"}}', '{{"Cookie": "{}"}}', "{{'api_key': '{}'}}", '{{"Authorization": "Bearer {}"}}',
    'DB_PASSWORD={}","next":"1"', "DB_PASSWORD={};export",
])
def test_a_whole_marker_stays(template):
    for marker in ("«redacted:ghp_…»", "«redacted:secret-source»"):
        assert redact_sensitive_text(template.format(marker), force=True) == template.format(marker)


def test_an_assignment_that_starts_with_a_registered_value(register):
    register("0127")
    assert TAIL not in redact_terminal_output(f"SERVICE_TOKEN=0127{HEAD}{TAIL}", "env", force=True)


@pytest.mark.parametrize(("value", "text"), [
    ("myapp-host", "myapp-host.getElementsByClassName(x)"), ("myapp-host", "myapp-host.internationalization"),
    ("0127", "20270101:0127-my-report"), ("0127", "/docs/sk-0127-notes.md"),
    ("8080", "8080:my-long-container-name-for-the-development-stack"), ("2026", "112026:550e8400-e29b-41d4-a716-446655440000"),
    ("2026", "https://example.org/#hermes-session=2026-example"),
    ("0127", f"\\u0041123456789:{HEAD}0127{HEAD}{TAIL}"), ("0127", "my-sk-learn-v0127-config-file.yaml"), ("0127", "task-sk-model0127-training-run"),
    ("2026", "my-sk-learn2026-config-file.yaml"), ("2026", "AQ.getEnvironmentalReport2026()"), ("2026", "SG.report2026Summary"),
    ("2026", "keyJson2026.template.json"), ("WEST", "CACHE_KEY=WEST_US_COAST"), ("0127", "API_PATH_KEY=0127/usr/bin"),
])
def test_a_name_around_a_registered_value_stays(register, value, text):
    register(value)
    out = redact_sensitive_text(text, force=True)
    assert out == redact_exact_values(text)


@pytest.mark.parametrize("text", ["card 0127 is due", "task-0127-list", "see /docs/sk-0127.md", "fc-0127.csv", "my-sk-learn-0127-config-file.yaml", "a 0127.b", "SERVICE_TOKEN=0127", "x 0127/usr/bin/python3 y"])
def test_only_the_value_is_masked_elsewhere(register, text):
    register("0127")
    out = redact_sensitive_text(text, force=True)
    placeholder = out[out.index("«"):out.index("»") + 1]
    assert out == text.replace("0127", placeholder)
