"""A credential field keeps its mask however its name is spelt: ``secretValue`` like ``secret_value``,
``x_bearer`` like ``bearer``."""

import json

import pytest

from agent.redact import is_secret_field_name, redact_sensitive_text

# Word-shaped on purpose: no pass may mask it for what the value looks like.
VALUE = "blue-otter-paddles"

EXACT_KEY_SPELLINGS = ["secretValue", "SecretValue", "secretInput", "keyMaterial", "KeyMaterial"]
# The JSON text pass already took ``secretValue`` through its affixed-key rule.
JSON_KEY_SPELLINGS = ["secretInput", "keyMaterial", "KeyMaterial", "keymaterial", "secret.input"]
BEARER_SUFFIXED = ["x_bearer", "authBearer", "X_BEARER", "session_bearer"]
GLUED_KEY_NAMES = ["privatekey", "ssl_privatekey", "secretkey", "aws_secretaccesskey", "masterkey", "signingkey",
                   "encryptionkey", "hmackey", "PRIVATEKEY", "aws_secret_accesskey", "secret_accesskey",
                   "privateAccesskey"]
NOT_CREDENTIALS = ["secretName", "secretComment", "secretary", "tokenCount", "secretInputHint", "key_material_id",
                   "keyMaterialType", "bearerFormat", "bearer_scheme", "valueSecretRef",
                   "hotkey", "monkey", "secret_hotkey", "secret_monkey", "publickey", "sort_key"]


@pytest.mark.parametrize("key", [*EXACT_KEY_SPELLINGS, "secret-value", "secret.input", "Key-Material", *BEARER_SUFFIXED,
                                 *GLUED_KEY_NAMES])
def test_field_name_is_a_credential(key):
    assert is_secret_field_name(key)


@pytest.mark.parametrize("key", NOT_CREDENTIALS)
def test_field_about_a_credential_is_not_one(key):
    assert not is_secret_field_name(key)
    for text in (f"{{'{key}': '{VALUE}'}}", json.dumps({key: VALUE}), json.dumps({"output": json.dumps({key: VALUE})})):
        assert redact_sensitive_text(text, force=True) == text


def test_html_accesskey_attribute_name_is_not_a_credential_field():
    assert not is_secret_field_name("accesskey")
    assert not is_secret_field_name("button_accesskey")
    assert not is_secret_field_name("secretary_accesskey")
    assert redact_sensitive_text("{'accesskey': 's', 'label': 'Save'}", force=True) == "{'accesskey': 's', 'label': 'Save'}"


@pytest.mark.parametrize("key", [*EXACT_KEY_SPELLINGS, *BEARER_SUFFIXED, *GLUED_KEY_NAMES])
def test_python_mapping_repr_field_is_masked(key):
    result = redact_sensitive_text(f"{{'name': 'demo', '{key}': '{VALUE}'}}", force=True)
    assert result == f"{{'name': 'demo', '{key}': '***'}}"


@pytest.mark.parametrize("key", JSON_KEY_SPELLINGS)
def test_json_field_is_masked_in_text_that_is_not_json(key):
    """``Secret retrieved: {…}`` is not parseable, so only the text pass sees the field."""
    text = "Secret retrieved: " + json.dumps({"secretName": "DEMO", key: VALUE})
    result = redact_sensitive_text(text, force=True)
    assert VALUE not in result
    assert '"secretName": "DEMO"' in result


@pytest.mark.parametrize("key", ["secretInput", "keyMaterial", "KeyMaterial"])
def test_json_field_inside_a_json_encoded_string_is_masked(key):
    result = redact_sensitive_text(json.dumps({"output": json.dumps({"secretName": "DEMO", key: VALUE})}), force=True)
    assert VALUE not in result
    assert json.loads(json.loads(result)["output"])["secretName"] == "DEMO"
