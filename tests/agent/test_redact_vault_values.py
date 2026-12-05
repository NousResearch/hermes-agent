"""Vault-value redaction registry: short all-digit values must never register.

A payment fill registers card-field values for exact-match scrubbing. A two-digit
expiry month used to register as a "secret", after which every matching
time/price/percentage fragment in all model-facing output was replaced by the
redaction marker — an ambient-collision bomb, not a secret. The registry must
refuse all-digit values shorter than three characters; genuine secrets (3-digit
CSC, 4+ digit OTP/PAN, passwords) still register, CR/LF-normalized forms and all.

Every short digit literal here is built from chr() so that nothing in this file
can ever collide with (or be mangled by) a live redaction registry.
"""

from __future__ import annotations

import agent.redact_vault_values as _rvv
from agent.redact_vault_values import (
    clear_vault_redaction_values,
    redact_registered_vault_values,
    register_vault_redaction_value,
)

MARKER = "«redacted-vault-secret»"
# The classic poison value: a card expiry month, two digits ("ten").
MONTH = chr(49) + chr(48)
SEVEN = chr(55)
CSC = chr(49) * 3
PAN = "".join(str((i * 7) % 9) for i in range(16))


def test_two_digit_expiry_month_is_refused():
    clear_vault_redaction_values()
    register_vault_redaction_value(MONTH)
    text = "Thu 09:45–%s:30, 120%% of £9.50, layer %s of 66, v%s.2" % (MONTH, MONTH, MONTH)
    assert redact_registered_vault_values(text) == text


def test_one_digit_value_is_refused():
    clear_vault_redaction_values()
    register_vault_redaction_value(SEVEN)
    text = "lucky %s, room %s24" % (SEVEN, MONTH)
    assert redact_registered_vault_values(text) == text


def test_short_digit_with_whitespace_is_refused():
    clear_vault_redaction_values()
    register_vault_redaction_value(" " + MONTH + " ")
    text = "09:45–%s:30 ok" % MONTH
    assert redact_registered_vault_values(text) == text


def test_three_digit_csc_still_registers():
    clear_vault_redaction_values()
    register_vault_redaction_value(CSC)
    redacted = redact_registered_vault_values("csc field: %s." % CSC)
    assert MARKER in redacted
    assert CSC not in redacted


def test_long_pan_still_registers():
    clear_vault_redaction_values()
    register_vault_redaction_value(PAN)
    redacted = redact_registered_vault_values("page echoed %s back" % PAN)
    assert MARKER in redacted
    assert PAN not in redacted


def test_crlf_normalized_form_registers():
    clear_vault_redaction_values()
    register_vault_redaction_value("AB12\r\nCD")
    assert MARKER in redact_registered_vault_values("x AB12CD y")
    assert MARKER in redact_registered_vault_values("y AB12\r\nCD z")


def test_clear_drops_everything():
    clear_vault_redaction_values()
    register_vault_redaction_value(PAN)
    register_vault_redaction_value(CSC)
    clear_vault_redaction_values()
    text = "echo %s %s" % (PAN, CSC)
    assert redact_registered_vault_values(text) == text


if __name__ == "__main__":
    failures = 0
    for _name in sorted(n for n in dir() if n.startswith("test_")):
        try:
            globals()[_name]()
        except AssertionError:
            failures += 1
            print("FAIL", _name)
        else:
            print("PASS", _name)
    raise SystemExit(1 if failures else 0)
