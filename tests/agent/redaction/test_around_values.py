"""A registered value that also occurs inside another credential does not leave the rest of that credential shown."""

import re

import pytest

from agent.redact import redact_sensitive_text, redact_terminal_output
from agent.redact_secret_sources import publish_secret_source_values
from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value
from agent.redaction.exact_stream import redact_exact_values
from hermes_constants import get_hermes_home

HEAD, TAIL = "Ab3dEf9hIj", "kLm5nOp8qRs1tUv4wXy7z"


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


def test_an_assignment_that_starts_with_a_registered_value(register):
    register("0127")
    assert TAIL not in redact_terminal_output(f"SERVICE_TOKEN=0127{HEAD}{TAIL}", "env", force=True)


@pytest.mark.parametrize("text", ["card 0127 is due", "task-0127-list", "see /docs/sk-0127.md", "fc-0127.csv", "my-sk-learn-0127-config-file.yaml", "a 0127.b", "SERVICE_TOKEN=0127", "x 0127/usr/bin/python3 y"])
def test_only_the_value_is_masked_elsewhere(register, text):
    register("0127")
    out = redact_sensitive_text(text, force=True)
    placeholder = out[out.index("«"):out.index("»") + 1]
    assert out == text.replace("0127", placeholder)
