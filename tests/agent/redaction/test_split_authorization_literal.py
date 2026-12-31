"""An auth scheme literal and its token in two separate strings are still one header (#180714).

``{"Authorization": "Bearer " + "<token>"}`` splits the scheme word and the credential into two
quoted literals. The quoted-value pass saw only the first string, which holds no credential
opaque enough to mask on its own, so the token came back visible on every redaction path.
"""

import base64

import pytest

from agent.compaction.attempt import _redact_compaction_text
from agent.redact import (
    redact_derived_text,
    redact_for_egress,
    redact_sensitive_text,
)

TOKEN = "Ab3dEf5gHj7kLm9nPq2rSt4uVw6xYz8b"
HEX_TOKEN = "a3d9c0f1e2b4a5c6d7e8f9a0b1c2d3e4"
BASIC_PAIR = base64.b64encode(b"user:password").decode()
SHORT_BASIC_PAIR = base64.b64encode(b"u:p").decode()


@pytest.mark.parametrize(
    "text",
    [
        'headers = {"Authorization": "Bearer " + "' + TOKEN + '"}',
        'headers = {"Authorization": "Bearer %s" % "' + TOKEN + '"}',
        'headers = {"Authorization": "Bearer {}".format("' + TOKEN + '")}',
        'headers = {"Authorization": "Bearer " "' + TOKEN + '"}',
        "headers = {'Authorization': 'Bearer ' + '" + TOKEN + "'}",
        'headers = {"authorization": "bearer " + "' + TOKEN + '"}',
        'headers = {"Proxy-Authorization": "Bearer " + "' + TOKEN + '"}',
        'x = \\"Authorization\\": \\"Bearer \\" + \\"' + TOKEN + '\\"',
        'headers["Authorization"] = "Bearer " + "' + TOKEN + '"',
        'headers["Authorization"] = "Bearer ' + TOKEN + '"',
        "headers['Authorization'] = 'Bearer ' + '" + TOKEN + "'",
        "headers['Authorization'] = 'Bearer " + TOKEN + "'",
        'add_header("Authorization", "Bearer " + "' + TOKEN + '")',
        'add_header("Authorization", "Bearer ' + TOKEN + '")',
        'headers = {"Authorization": "Bearer " + "' + HEX_TOKEN + '"}',
        'headers = {"Authorization": "Basic " + "' + BASIC_PAIR + '"}',
        'headers = {"Authorization": "Basic " + "' + SHORT_BASIC_PAIR + '"}',
        'headers = {"Authorization": "ApiKey " + "' + TOKEN + '"}',
        'headers = {"Authorization": "Hawk " + "' + TOKEN + '"}',
    ],
)
def test_split_scheme_and_token_is_masked_on_every_path(text):
    secret = (
        SHORT_BASIC_PAIR
        if SHORT_BASIC_PAIR in text
        else next(s for s in (TOKEN, HEX_TOKEN, BASIC_PAIR) if s in text)
    )
    assert secret not in redact_sensitive_text(text, force=True)
    assert secret not in redact_sensitive_text(text)
    assert secret not in redact_sensitive_text(text, force=True, code_file=True)
    assert secret not in redact_sensitive_text(text, force=True, file_read=True)
    assert secret not in redact_derived_text(text)
    assert secret not in _redact_compaction_text(text)
    assert secret not in redact_for_egress(text)


def test_masking_keeps_the_scheme_literal_and_is_idempotent():
    text = 'headers = {"Authorization": "Bearer " + "' + TOKEN + '"}'
    once = redact_sensitive_text(text, force=True)
    assert once.startswith('headers = {"Authorization": "Bearer " + "')
    assert redact_sensitive_text(once, force=True) == once


@pytest.mark.parametrize(
    "text",
    [
        'headers = {"Authorization": "Bearer " + token}',
        'headers = {"Authorization": "Bearer " + "${API_TOKEN}"}',
        'headers = {"Authorization": "Bearer " + "YOUR_API_KEY"}',
        'headers = {"Authorization": "Bearer "}',
        'headers = {"Authorization": "Bearer " + "x"}',
        'headers = {"Authorization": "Bearer %s" % token}',
        'headers = {"Authorization": f"Bearer {tok}"}',
        'headers = {"Authorization": "Basic " + token}',
    ],
)
def test_variables_references_samples_and_scheme_only_stay_readable(text):
    assert redact_sensitive_text(text, force=True) == text


def test_an_unrelated_header_value_is_not_masked():
    text = 'headers = {"X-Thing": "Bearer ' + TOKEN + '"}'
    assert redact_sensitive_text(text, force=True) == text


def test_scheme_literal_after_a_masked_repr_value_still_masks_its_token():
    # The Python repr pass masks ``'Bearer '`` to ``'***'`` first; the token next to it must
    # still be masked by the quoted-header pass rather than left visible.
    text = "headers = {'Authorization': 'Bearer ' + '" + TOKEN + "'}"
    result = redact_sensitive_text(text, force=True)
    assert TOKEN not in result
    assert "'***' + '" in result


@pytest.mark.parametrize(
    "pair", [SHORT_BASIC_PAIR, base64.b64encode(b"root:x").decode()]
)
def test_short_basic_pair_after_a_masked_repr_scheme_is_masked(pair):
    # The repr pass masks the single-quoted ``'Basic '`` to ``'***'``; the short ``user:pass``
    # pair beside it is below the generic opaque floor and is recognized by the pair shape.
    text = f"headers = {{'Authorization': 'Basic ' + '{pair}'}}"
    result = redact_sensitive_text(text, force=True)
    assert pair not in result
    assert "'***' + '***'" in result
