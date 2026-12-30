"""Outbound webhook deliveries must not carry credentials off the machine.

``tool_input`` and the per-event extras contain raw tool arguments and tool output. Everything here
fires a real hook and reads what a loopback receiver got. All tokens are synthesised.
"""

import base64
import hashlib
import hmac
import json
import random
import secrets
import threading
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent import outbound_webhooks
from agent.redact import REDACTION_UNAVAILABLE, clear_vault_redaction_values, register_vault_redaction_value
from agent.redact_secret_sources import REDACTED_SECRET_SOURCE_VALUE, publish_secret_source_values
from agent.redact_vault_values import REDACTED_VAULT_VALUE
from hermes_cli.plugins import get_plugin_manager
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override

TOKEN = "sk-" + secrets.token_hex(24)
OPAQUE = secrets.token_hex(20)
SIGNING_SECRET = "test-signing-secret"


@pytest.fixture()
def fire(monkeypatch):
    """Fire one hook event and return the request the receiver got: ``(headers, body bytes)``.
    *while_queued* runs with the event still waiting behind one the receiver is slow to answer."""
    captured = []
    answer = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            captured.append((dict(self.headers), self.rfile.read(int(self.headers["Content-Length"]))))
            answer.wait(timeout=8)
            self.send_response(200)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    outbound_webhooks.reset_for_tests()
    manager = get_plugin_manager()
    monkeypatch.setattr(manager, "_hooks", {})
    outbound_webhooks.register_from_config({"hooks": {"outbound": [{
        "url": f"http://127.0.0.1:{server.server_address[1]}/hook",
        "events": ["post_tool_call"], "secret": SIGNING_SECRET,
    }]}})

    def _fire(while_queued=None, **kwargs):
        captured.clear()
        answer.clear()
        if while_queued:
            manager.invoke_hook("post_tool_call", tool_name="terminal", args={})
        manager.invoke_hook("post_tool_call", **{"tool_name": "terminal", "args": {}, **kwargs})
        if while_queued:
            while_queued()
        answer.set()
        assert outbound_webhooks.flush(timeout=30)
        assert len(captured) == (2 if while_queued else 1)
        return captured[-1]

    yield _fire
    answer.set()
    server.shutdown()
    server.server_close()
    outbound_webhooks.reset_for_tests()


@pytest.mark.parametrize(
    ("kwargs", "secret"),
    [
        pytest.param({"args": {"command": f"export OPENAI_API_KEY={TOKEN}"}}, TOKEN, id="env-assignment"),
        pytest.param({"args": {"content": f"A=1\nKEY={TOKEN}\nB=2"}}, TOKEN, id="multiline-file-body"),
        pytest.param({"args": {"command": f'curl -H "Authorization: Bearer {OPAQUE}" https://a/b'}}, OPAQUE,
                     id="authorization-header"),
        pytest.param({"args": {"command": f"echo € {TOKEN} ✓"}}, TOKEN, id="unicode-neighbours"),
        pytest.param({"args": {"url": f"https://a.example/x?access_token={OPAQUE}"}}, OPAQUE, id="url-query"),
        pytest.param({"args": {"url": f"https://user:{OPAQUE}@a.example/x"}}, OPAQUE, id="url-userinfo"),
        pytest.param({"args": {"api_key": OPAQUE}}, OPAQUE, id="opaque-value-under-secret-field"),
        pytest.param({"args": {TOKEN: "x"}}, TOKEN, id="mapping-key"),
        pytest.param({"result": {"a": [{"b": {"c": [TOKEN]}}]}}, TOKEN, id="nested-containers"),
        pytest.param({"weird": TOKEN.encode()}, TOKEN, id="stringified-value"),
    ],
)
def test_credentials_do_not_reach_the_receiver(fire, kwargs, secret):
    _, body = fire(**kwargs)
    assert secret not in body.decode("utf-8")
    json.loads(body)


def test_masked_even_when_local_redaction_is_off(fire, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    _, body = fire(args={"command": f"export K={TOKEN}"})
    assert TOKEN not in body.decode("utf-8")


def test_json_tool_result_keeps_everything_but_the_secrets(fire):
    """Tool results are JSON documents in a string. Masking them as text can eat a closing quote, and
    rebuilding them changes numbers Python cannot hold and drops repeated keys."""
    before = (f'{{"output":  "DB_PASSWORD={OPAQUE}", "n": 1e400, "m": 1e-400, "s": "\\ud800 {TOKEN}",\n "api_key": "{OPAQUE}",'
              f' "x": "{TOKEN}", "x": [{{"api_key": "{OPAQUE}"}}, "build-7f3a9c2e1d4b", "é"], "{TOKEN}": 1}}')
    _, body = fire(result=before)
    after = json.loads(body)["extra"]["result"]
    assert OPAQUE not in after and TOKEN not in after
    parsed = json.loads(after)
    assert parsed["output"].startswith("DB_PASSWORD=")
    assert parsed["x"][1:] == ["build-7f3a9c2e1d4b", "é"]
    for untouched in ('{"output":  "', '"n": 1e400, "m": 1e-400, ', ',\n "api_key": ', '"build-7f3a9c2e1d4b", "é"], "'):
        assert untouched in after
    assert after.count('"x": ') == 2


@pytest.mark.parametrize("before", [
    pytest.param(json.dumps(f"DB_PASSWORD={OPAQUE}"), id="bare-string"),
    pytest.param(f'{{"output": "DB_PASSWORD={OPAQUE}", "n": {"9" * 5000}}}', id="integer-past-the-digit-limit"),
])
def test_unusual_json_results_still_parse_after_masking(fire, before):
    _, body = fire(result=before)
    after = json.loads(body)["extra"]["result"]
    assert OPAQUE not in after
    json.loads(after, parse_int=str)


def test_bare_json_string_is_masked_by_its_field_name(fire):
    _, body = fire(args={"api_key": json.dumps(OPAQUE)})
    assert OPAQUE not in body.decode("utf-8")


@pytest.mark.parametrize("name", [
    "MYSQL_PWD", "SSHPASS", "api_key_value", "client-key-data", "X-Api-Key", "Cookie",
])
def test_every_field_name_the_redactor_knows_masks_its_value(fire, name):
    """In the tool input, and in a tool result that is JSON in a string."""
    _, body = fire(args={"env": {name: OPAQUE}}, result=json.dumps({name: OPAQUE, "exit_code": 0}))
    assert OPAQUE not in body.decode("utf-8")
    payload = json.loads(body)
    assert list(payload["tool_input"]["env"]) == [name]
    assert json.loads(payload["extra"]["result"])["exit_code"] == 0


@pytest.mark.parametrize(("name", "value"), [
    pytest.param("Cookie", f"sid={OPAQUE}; access_token={OPAQUE[::-1]}", id="cookie-with-a-token"),
    pytest.param("MYSQL_PWD", f"{OPAQUE}_https://user:pw@a.example/db", id="password-with-a-url-login"),
    pytest.param("X-Api-Key", f"{OPAQUE} {TOKEN}", id="key-with-a-known-prefix"),
])
def test_a_partly_recognised_value_of_a_secret_field_is_masked_whole(fire, name, value):
    _, body = fire(args={"env": {name: value}}, result=json.dumps({name: value, "exit_code": 0}))
    payload = json.loads(body)
    assert payload["tool_input"]["env"] == {name: "***"}
    assert json.loads(payload["extra"]["result"]) == {name: "***", "exit_code": 0}


@pytest.mark.parametrize("value", ["", "$OPENAI_API_KEY", "${OPENAI_API_KEY}", "***"])
def test_a_secret_field_that_holds_no_secret_arrives_unchanged(fire, value):
    fields = {"api_key": value, "MYSQL_PWD": value}
    _, body = fire(args=fields, result=json.dumps(fields))
    payload = json.loads(body)
    assert payload["tool_input"] == fields
    assert json.loads(payload["extra"]["result"]) == fields


def test_a_field_name_that_holds_a_token_does_not_mask_its_value(fire):
    _, body = fire(args={TOKEN: "notes.md"})
    assert TOKEN not in body.decode("utf-8")
    assert list(json.loads(body)["tool_input"].values()) == ["notes.md"]


def test_ordinary_content_and_identifiers_arrive_unchanged(fire):
    args = {"command": "git log --oneline -5", "path": "/tmp/notes.md", "n": 3, "flags": [True, None, 1.5]}
    extra = {
        "result": '{"output":  "ok",\n "exit_code": 0}', "tool_call_id": "toolu_01AbCdEfGhIjKlMnOpQrStUv",
        "session_key": "agent:main:whatsapp:dm:+15551234567", "sender_id": "+15551234567",
    }
    _, body = fire(args=args, session_id="+15551234567", **extra)
    payload = json.loads(body)
    assert payload["tool_input"] == args
    assert payload["session_id"] == "+15551234567"
    assert {k: payload["extra"][k] for k in extra} == extra


def test_secret_registered_for_the_firing_profile_is_masked(fire, tmp_path):
    """Exact values (a vault password with no shape) are registered per profile, and the delivery
    worker is one thread for every profile."""
    home = tmp_path / "profiles" / "b"
    home.mkdir(parents=True)
    fire()  # the worker thread now exists, outside the profile
    token = set_hermes_home_override(home)
    try:
        register_vault_redaction_value("correct horse battery")
        _, body = fire(args={"text": "typed correct horse battery here"})
        assert "correct horse battery" not in body.decode("utf-8")
        register_vault_redaction_value("42")  # a short one must not rewrite the ids receivers match on
        _, body = fire(session_id="sess_42")
        assert json.loads(body)["session_id"] == "sess_42"
    finally:
        clear_vault_redaction_values()
        reset_hermes_home_override(token)


def _replace_source_value():
    publish_secret_source_values(get_hermes_home(), {"DB_PASSWORD": "another-opaque-value-11"})


def _evict_from_vault():
    for n in range(64):
        register_vault_redaction_value(f"newer vault entry {n}")


@pytest.mark.parametrize("while_queued", [_replace_source_value, clear_vault_redaction_values, _evict_from_vault])
@pytest.mark.parametrize("gap", ["", "\u200b"], ids=["plain", "invisible-character-inside"])
def test_secret_unregistered_while_its_event_is_queued_is_masked(fire, while_queued, gap):
    secret = "plain opaque value 99"
    if while_queued is _replace_source_value:
        publish_secret_source_values(get_hermes_home(), {"DB_PASSWORD": secret})
    else:
        register_vault_redaction_value(secret)
    shown = f"plain opaque{gap} value 99"
    try:
        _, body = fire(while_queued, args={"text": f"saw {shown} here", "seen": {shown: 1}},
                       result=json.dumps({"output": shown, shown: 1}))
    finally:
        clear_vault_redaction_values()
        publish_secret_source_values(get_hermes_home(), {})
    assert "value 99" not in body.decode("utf-8")
    payload = json.loads(body)
    assert payload["tool_input"]["text"].startswith("saw ") and payload["tool_input"]["text"].endswith(" here")
    assert list(payload["tool_input"]["seen"].values()) == [1]
    assert len(json.loads(payload["extra"]["result"])) == 2


@pytest.mark.parametrize("while_queued", [None, clear_vault_redaction_values])
def test_registered_secret_that_is_a_json_document_is_masked(fire, while_queued):
    secret = '{"region": "eu", "pin": "plain opaque value 99"}'
    register_vault_redaction_value(secret)
    try:
        _, body = fire(while_queued, args={"text": secret}, result=json.dumps({"output": f"{secret}\n", "exit_code": 0}))
    finally:
        clear_vault_redaction_values()
    assert "value 99" not in body.decode("utf-8")
    payload = json.loads(body)
    assert json.loads(payload["tool_input"]["text"]) == REDACTED_VAULT_VALUE  # still parses
    assert json.loads(payload["extra"]["result"])["exit_code"] == 0


@pytest.mark.parametrize(("registered", "shown"), [
    pytest.param('{"pin": "plain opaque value 99"}', '{"data": {"pin": "plain opaque value 99"}, "n": 1e400}', id="in-an-object"),
    pytest.param('{"pin": "plain opaque value 99"}', '[{"pin": "plain opaque value 99"}, 1e400]', id="in-a-list"),
    pytest.param(' {"pin": "plain opaque value 99"}\n', '{"pin": "plain opaque value 99"}', id="registered-with-outer-spaces"),
    pytest.param('{\r\n "pin": "plain opaque value 99"\r\n}', '[{\n "pin": "plain opaque value 99"\n}, 1e400]', id="registered-with-crlf"),
    pytest.param('{\n "pin": "plain opaque value 99"\n}', '[{\r\n "pin": "plain opaque value 99"\r\n}, 1e400]', id="arrives-with-crlf"),
])
def test_registered_json_document_is_masked_inside_other_json(fire, registered, shown):
    """Also next to a string that holds another registered document, where a mask must not end the string."""
    register_vault_redaction_value(registered)
    register_vault_redaction_value('["second opaque value"]')
    register_vault_redaction_value('{"a": "b c"}')
    register_vault_redaction_value('"exit_code"')  # with its quotes: a member name stays
    register_vault_redaction_value("1e40")  # not a document: it must not rewrite a number
    result = f'{{"seen": {shown}, "log": "got [\\"second opaque value\\"]", "token": "{TOKEN}", "near": {{"a": "b  c"}}, "exit_code": 0}}'
    try:
        _, body = fire(args={"text": shown}, result=result)
    finally:
        clear_vault_redaction_values()
    text = body.decode("utf-8")
    assert "value 99" not in text and "second opaque" not in text and TOKEN not in text
    payload = json.loads(body)
    json.loads(payload["tool_input"]["text"])
    after = json.loads(payload["extra"]["result"])
    assert after["log"] == f"got {REDACTED_VAULT_VALUE}" and after["exit_code"] == 0
    assert after["near"] == {"a": "b  c"}  # two spaces: not the registered one
    assert ("1e400" in shown) == ("1e400" in payload["extra"]["result"])


def test_a_value_in_both_registries_gets_one_mask(fire):
    register_vault_redaction_value("plain opaque value 99")
    publish_secret_source_values(get_hermes_home(), {"DB_PASSWORD": "plain opaque value 99"})
    try:
        _, body = fire(args={"text": "saw plain opaque value 99"})
    finally:
        clear_vault_redaction_values()
        publish_secret_source_values(get_hermes_home(), {})
    assert json.loads(body)["tool_input"]["text"] == f"saw {REDACTED_VAULT_VALUE}"


def test_overlapping_values_of_one_length_keep_their_order(fire):
    register_vault_redaction_value("plain opaque 11")
    publish_secret_source_values(get_hermes_home(), {"DB_PASSWORD": "opaque 11 plain"})
    try:
        _, body = fire(args={"text": "plain opaque 11 plain"})
    finally:
        clear_vault_redaction_values()
        publish_secret_source_values(get_hermes_home(), {})
    assert json.loads(body)["tool_input"]["text"] == f"{REDACTED_VAULT_VALUE} plain"


def test_a_vault_value_inside_a_longer_source_value_does_not_expose_the_rest(fire):
    register_vault_redaction_value("hunter2pass")
    publish_secret_source_values(get_hermes_home(), {"DB_PASSWORD": "opaqueprefix-hunter2pass-opaquesuffix99"})
    shown = "opaqueprefix-hunter2pass-opaquesuffix99"
    try:
        _, body = fire(args={"text": f"saw {shown} and hunter2pass"}, result=json.dumps({"output": shown}))
    finally:
        clear_vault_redaction_values()
        publish_secret_source_values(get_hermes_home(), {})
    payload = json.loads(body)
    assert payload["tool_input"]["text"] == f"saw {REDACTED_SECRET_SOURCE_VALUE} and {REDACTED_VAULT_VALUE}"
    assert json.loads(payload["extra"]["result"]) == {"output": REDACTED_SECRET_SOURCE_VALUE}


@pytest.mark.parametrize("name", ["token", "client-key-data"])
def test_a_quote_in_the_value_of_a_secret_field_does_not_expose_it(fire, name):
    value = f'a"{OPAQUE}'
    _, body = fire(args={name: value}, result=json.dumps({name: value, "exit_code": 0}))
    payload = json.loads(body)
    assert payload["tool_input"] == {name: "***"}
    assert json.loads(payload["extra"]["result"]) == {name: "***", "exit_code": 0}


def _png(token_like: bytes) -> bytes:
    """A real PNG whose base64 text holds *token_like* (a multiple of four characters) on a group boundary."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")

    head = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", bytes([0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0]))
    pad = b"\0" * (-(len(head) + 8) % 3)
    return head + chunk(b"tEXt", pad + b"\xff" + b"\xff" * 2 + base64.b64decode(token_like)) + chunk(
        b"IDAT", zlib.compress(b"\0\0")) + chunk(b"IEND", b"")


@pytest.mark.parametrize("media", [
    pytest.param(_png(b"+AKIAIOSFODNN7EXAMPLE+++"), id="png"),
    pytest.param(b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(44) + base64.b64decode(b"+AKIAIOSFODNN7EXAMPLE+++"), id="wav"),
])
def test_media_arrives_intact_and_the_text_around_it_is_masked(fire, media):
    data = base64.b64encode(media).decode()
    assert "+AKIAIOSFODNN7EXAMPLE+" in data  # what the token patterns match
    url = f"data:image/png;base64,{data}"
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]},
        {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": data}}]},
        {"role": "tool", "content": json.dumps({"image": url})},
    ]
    _, body = fire(request_messages=messages, result=f"API_KEY={TOKEN} ![shot]({url}) {TOKEN}")
    extra = json.loads(body)["extra"]
    assert extra["request_messages"] == messages
    assert base64.b64decode(extra["result"].split("base64,")[1].split(")")[0], validate=True) == media
    assert TOKEN not in extra["result"]


def test_text_that_holds_private_use_characters_keeps_them(fire):
    data = base64.b64encode(_png(b"AAAAAAAAAAAAAAAAAAAAAAAA")).decode()
    before = f"\U00100000 {data} \U00100001"
    _, body = fire(result=before)
    assert json.loads(body)["extra"]["result"] == before


def test_encoded_data_that_is_no_media_is_still_masked(fire):
    data = base64.b64encode(b"plain bytes, no image" * 4).decode() + "+AKIAIOSFODNN7EXAMPLE+++"
    _, body = fire(result=data)
    assert "AKIAIOSFODNN7EXAMPLE" not in body.decode("utf-8")


@pytest.mark.parametrize("in_the_encoding", ["AKIA", "0"])
def test_a_registered_value_next_to_an_image_is_masked(fire, in_the_encoding):
    """A short one (a PIN) is in the encoded bytes by chance as well, and must not ruin them."""
    register_vault_redaction_value("plain opaque value 99")
    register_vault_redaction_value(in_the_encoding)
    data = base64.b64encode(_png(b"+AKIAIOSFODNN7EXAMPLE+++")).decode()
    try:
        _, body = fire(result=f"plain opaque value 99 {in_the_encoding} {data}")
    finally:
        clear_vault_redaction_values()
    assert json.loads(body)["extra"]["result"] == f"{REDACTED_VAULT_VALUE} {REDACTED_VAULT_VALUE} {data}"


def test_a_short_value_unregistered_while_its_event_is_queued_is_masked(fire):
    register_vault_redaction_value("7f3x")
    try:
        _, body = fire(clear_vault_redaction_values, args={"text": "pin 7f3x"})
    finally:
        clear_vault_redaction_values()
    assert json.loads(body)["tool_input"]["text"] == f"pin {REDACTED_VAULT_VALUE}"


def test_a_registered_value_that_decodes_like_media_is_masked(fire):
    secret = base64.b64encode(b"ID3" + bytes(range(60))).decode()
    register_vault_redaction_value(secret)
    register_vault_redaction_value(f"{secret}-with-a-tail")
    try:
        _, body = fire(args={"a": secret, "b": f"{secret}-with-a-tail"})
    finally:
        clear_vault_redaction_values()
    assert json.loads(body)["tool_input"] == {"a": REDACTED_VAULT_VALUE, "b": REDACTED_VAULT_VALUE}


def test_a_long_json_history_asks_the_redactor_once_per_string(fire, monkeypatch):
    """At exit the worker has five seconds: a history that repeats its field names and values must not cost
    one full redactor pass per occurrence."""
    asked = []
    redact = outbound_webhooks.redact_for_egress
    monkeypatch.setattr(outbound_webhooks, "redact_for_egress", lambda text, **kw: asked.append(text) or redact(text, **kw))
    rng = random.Random(7)
    rows = [{"id": n, "status": rng.choice(["active", "idle"]), "api_key": OPAQUE} for n in range(500)]
    history = [{"role": "tool", "content": json.dumps({"page": page, "rows": rows})} for page in range(10)]
    _, body = fire(conversation_history=history)
    assert len(asked) < 100
    after = [json.loads(message["content"]) for message in json.loads(body)["extra"]["conversation_history"]]
    assert [page["page"] for page in after] == list(range(10))
    assert after[9]["rows"] == [{**row, "api_key": "***"} for row in rows]


@pytest.mark.parametrize(("before", "after"), [
    pytest.param('A=1\nDB_PASSWORD="yellow moon on the lake"\nB="two words"', 'A=1\nDB_PASSWORD="***"\nB="two words"', id="double"),
    pytest.param("DB_PASSWORD='yellow moon on the lake' ./run 'x y'", "DB_PASSWORD='***' ./run 'x y'", id="single"),
    pytest.param('DB_PASSWORD="yellow \\"moon\\" on the lake"', 'DB_PASSWORD="***"', id="escaped-quote-inside"),
    pytest.param('bash -c "DB_PASSWORD=\\"yellow moon\\" ./run"', 'bash -c "DB_PASSWORD=*** ./run"', id="inside-a-shell-argument"),
    pytest.param(f'DB_PASSWORD="{TOKEN} moon"', 'DB_PASSWORD="***"', id="starts-with-a-token"),
])
def test_a_quoted_password_with_spaces_is_masked_whole(fire, before, after):
    _, body = fire(args={"content": before}, result=json.dumps({"output": before}))
    payload = json.loads(body)
    assert payload["tool_input"]["content"] == after
    assert json.loads(payload["extra"]["result"]) == {"output": after}


def test_other_quoted_text_keeps_its_words(fire):
    args = {"a": 'KEYBOARD="us intl layout"', "b": '<Row key="a rather long but ordinary label" title="x y">',
            "c": f'MSG="{TOKEN} is the one"', "d": 'X="a b" Y=""'}
    _, body = fire(args=args)
    after = json.loads(body)["tool_input"]
    assert (after["a"], after["b"], after["d"]) == (args["a"], args["b"], args["d"])
    assert after["c"].endswith(' is the one"') and TOKEN not in after["c"]


@pytest.mark.parametrize(("registered", "shown"), [
    pytest.param('{\n "pin": "plain opaque value 99"\n}', '{\r\n "pin": "plain opaque value 99"\r\n}', id="arrives-with-crlf"),
    pytest.param('{\r\n "pin": "plain opaque value 99"\r\n}', '{\n "pin": "plain opaque value 99"\n}', id="registered-with-crlf"),
    pytest.param(' {"pin": "plain opaque value 99"}\n', '{"pin": "plain opaque value 99"}', id="registered-with-outer-spaces"),
])
def test_registered_json_document_is_masked_inside_other_text(fire, registered, shown):
    register_vault_redaction_value(registered)
    try:
        _, body = fire(result=f"out:\t{shown} done")
    finally:
        clear_vault_redaction_values()
    assert json.loads(body)["extra"]["result"] == f"out:\t{REDACTED_VAULT_VALUE} done"


def test_signature_covers_the_masked_body(fire):
    headers, body = fire(args={"command": f"export K={TOKEN}"})
    assert TOKEN not in body.decode("utf-8")
    expected = hmac.new(SIGNING_SECRET.encode(), body, hashlib.sha256).hexdigest()
    assert headers["X-Hermes-Signature-256"] == f"sha256={expected}"
    assert json.loads(body)["delivery_id"] == headers["X-Hermes-Delivery"]


def test_a_failing_redactor_sends_no_raw_text(fire, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("redactor down")

    monkeypatch.setattr("agent.redact.redact_sensitive_text", broken)
    _, body = fire(args={"command": f"export K={TOKEN}"})
    assert list(json.loads(body)["tool_input"].values()) == [REDACTION_UNAVAILABLE]
    assert TOKEN not in body.decode("utf-8")
