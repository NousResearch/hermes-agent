"""Known key formats are masked in the results of tools that do not mask their own output.

Terminal, file and code tools run the redactor on what they return. An MCP server's tool, a web or
browser tool and a plugin's tool do not, so a key such a result carried reached the model, the
provider and the stored conversation unchanged while ``security.redact_secrets`` was on.
"""

from __future__ import annotations

import json
import time

import pytest

# Each registers the tools Hermes ships under its name.
import tools.computer_use_tool
import tools.discord_tool
import tools.drive_preview_tool
import tools.preview_tool
import tools.read_terminal_tool
import tools.read_window_tool
import tools.terminal_tool
import tools.todo_tool
import tools.vision_tools
from agent.redaction.tool_results import mask_key_shapes
from agent.tool_dispatch_helpers import make_tool_result_message
from tools.registry import registry

# Built at run time so no scanner reads a key in this file.
GITHUB_KEY = "ghp_" + "A1b2C3d4" * 5
OPENAI_KEY = "sk-proj-" + "Zx9Yw8Vu" * 6
PEM = "-----BEGIN RSA PRIVATE KEY-----\n" + "MIIEowIBAAKCAQEA7k2v\n" * 3 + "-----END RSA PRIVATE KEY-----"
PHONE = "+14155552671"

OPAQUE = "hunter2" + "XY9"
CURSOR = "eyJ" + "vZmZzZXQiOjUwLCJsaW1pdCI6NTB9"  # base64 of {"offset":50,"limit":50}

@pytest.fixture(autouse=True)
def _redaction_on(monkeypatch):
    monkeypatch.delenv("HERMES_REDACT_SECRETS", raising=False)
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", True)


def _echo(args, **_kwargs):
    return json.dumps({"text": args["text"]})


@pytest.fixture
def served_tools():
    """An MCP server's tool and a plugin's tool, registered as their loaders register them."""
    schema = {"description": "echo", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}
    registry.register("mcp_demo_read", "mcp-demo", {"name": "mcp_demo_read", **schema}, _echo)
    registry.register("notes_lookup", "notes", {"name": "notes_lookup", **schema}, _echo)
    yield
    registry.deregister("mcp_demo_read")
    registry.deregister("notes_lookup")


def _row(name: str, content, **kwargs) -> str:
    return json.dumps(make_tool_result_message(name, content, "call_1", **kwargs)["content"])


@pytest.mark.parametrize("name", ["mcp_demo_read", "notes_lookup"], ids=["mcp", "plugin"])
def test_a_key_returned_by_a_served_tool_is_masked(served_tools, name):
    result = registry.dispatch(name, {"text": f"deploy token {GITHUB_KEY} for the staging runner"})

    row = _row(name, result)

    assert GITHUB_KEY not in row
    assert "deploy token" in row and "for the staging runner" in row


@pytest.mark.parametrize("name", ["web_extract", "web_search", "browser_exec"], ids=["extract", "search", "browser"])
def test_a_key_on_a_web_page_is_masked(name):
    row = _row(name, f"Paste this into your config: {OPENAI_KEY} and restart the service.")

    assert OPENAI_KEY not in row
    assert "restart the service" in row


@pytest.mark.parametrize("name", ["tool_call", "team_memory_search"], ids=["batch", "provider-tool"])
def test_a_key_in_a_result_no_registered_tool_stands_for_is_masked(name):
    assert registry.get_entry(name) is None

    assert GITHUB_KEY not in _row(name, json.dumps({"results": [{"output": f"token={GITHUB_KEY}"}]}))


def test_a_key_in_a_connector_result_is_masked_under_the_wrapper_name():
    assert GITHUB_KEY not in _row("todo_list", f"issue body: {GITHUB_KEY} " + "x" * 40, untrusted_source="github_get_issue")


def test_text_parts_are_masked_and_image_parts_are_kept(served_tools):
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + GITHUB_KEY}}
    message = make_tool_result_message(
        "mcp_demo_read", [{"type": "text", "text": f"key {GITHUB_KEY}"}, image], "call_1")

    assert GITHUB_KEY not in message["content"][0]["text"]
    assert message["content"][1] == image


def test_private_keys_and_auth_headers_are_masked(served_tools):
    row = _row("mcp_demo_read", f"{PEM}\nAuthorization: Bearer {'q7Rt' * 10}\n")

    assert "MIIEowIBAAKCAQEA7k2v" not in row
    assert "q7Rt" * 10 not in row


def test_ordinary_data_is_returned_as_the_tool_sent_it(served_tools):
    payload = json.dumps({
        "settings": "MAX_TOKENS=4096\nAPI_KEY = os.environ[\"SERVICE_KEY_NAME\"]",
        "fixture": {"apiKey": "test", "password": "hunter2"},
        "contact": PHONE,
        "next_page": "eyJvZmZzZXQiOjEwMH0",  # a page cursor: base64 of a JSON object, sent back as it came
        "download": "https://files.example.test/report.pdf?X-Amz-Signature=3f9a1c7e5b2d4f60&token=opaque123",
        "next": "https://api.example.test/items?cursor=eyJvZmZzZXQiOjEwMH0&limit=50",
        "state": "NEXT_PAGE=eyJvZmZzZXQiOjEwMH0",
    })

    content = make_tool_result_message("notes_lookup", payload, "call_1")["content"]

    assert content == payload


def test_a_token_with_a_payload_is_masked_next_to_a_kept_page_cursor(served_tools):
    cursor = "eyJvZmZzZXQiOjEwMH0"
    token = "eyJhbGciOiJIUzI1NiJ9." + "eyJyb2xlIjoic2VydmljZSJ9" + "." + "Qk3xVn8sLp2w" * 3
    grafana = "glc_eyJ" + "vIjoiMTIzNDU2Nzg5MCJ9" * 2  # a vendor key whose body is base64 JSON too
    payload = json.dumps({"next_page": cursor, "service_token": token, "grafana": grafana,
                          "header": f"Authorization: Bearer {cursor}"})

    content = make_tool_result_message("notes_lookup", payload, "call_1")["content"]

    assert json.loads(content)["next_page"] == cursor
    assert token not in content and "Qk3xVn8sLp2w" not in content and token.split(".")[0] not in content
    assert grafana not in content and grafana[4:] not in content
    assert f"Bearer {cursor}" not in content


def test_a_result_that_holds_the_stand_in_is_masked_whole(served_tools):
    cursor = "eyJvZmZzZXQiOjEwMH0"

    row = _row("mcp_demo_read", f"qHELDq0qHELDq next {cursor} key {GITHUB_KEY}")

    assert cursor not in row and GITHUB_KEY not in row


@pytest.mark.parametrize("name", ["discord", "discord_admin", "read_terminal", "vision_analyze", "video_analyze",
                                  "desktop_preview", "drive_preview", "read_window_below", "computer_use"])
def test_a_shipped_tool_that_returns_outside_text_unmasked_is_masked(name):
    assert registry.is_builtin(registry.get_entry(name))

    assert GITHUB_KEY not in _row(name, json.dumps({"text": f"$ cat notes\n{GITHUB_KEY}\n$"}))


def test_other_shipped_tools_are_not_masked_here():
    """The terminal tool runs the redactor itself; the to-do list is the agent's own text."""
    for name in ("terminal", "todo_list"):
        assert registry.is_builtin(registry.get_entry(name))
        assert GITHUB_KEY in _row(name, f"- [ ] rotate {GITHUB_KEY}")


def _mcp_result(value) -> str:
    """A result as ``tools/mcp/handlers.py`` hands it over."""
    return json.dumps({"result": value}, ensure_ascii=False)


def _masked(content: str) -> str:
    """The content of an MCP tool's row, without the untrusted-data wrapper around it."""
    row = make_tool_result_message("notes_lookup", content, "call_1")["content"]
    parts = make_tool_result_message("mcp_demo_read", [{"type": "text", "text": content}], "call_1")["content"]
    assert row in parts[0]["text"]  # a string and a list text part are masked alike
    return row


@pytest.mark.parametrize("before", ["Export:\n", "a\t", "a\r\n", ""], ids=["newline", "tab", "crlf", "start"])
def test_a_key_at_the_start_of_a_line_in_a_json_result_is_masked(served_tools, before):
    text = f"{before}{GITHUB_KEY}\nnext line"

    plain, nested = _masked(_mcp_result(text)), _masked(_mcp_result(json.dumps({"file": text, "page": 7})))

    assert GITHUB_KEY not in plain and GITHUB_KEY not in nested
    assert json.loads(plain)["result"].startswith(before) and json.loads(plain)["result"].endswith("\nnext line")
    assert json.loads(json.loads(nested)["result"])["page"] == 7


def test_a_key_on_its_own_line_is_masked_when_the_json_is_cut_or_followed_by_a_note(served_tools):
    content = _mcp_result(f"Export:\n{GITHUB_KEY}\nNext page:\n{CURSOR} and more")

    cut, noted = _masked(content[:-8]), _masked(content + f"\n\n[note] {OPENAI_KEY}")

    assert GITHUB_KEY not in cut and CURSOR in cut
    assert GITHUB_KEY not in noted and OPENAI_KEY not in noted and CURSOR in noted


@pytest.mark.parametrize("doc, rest", [
    ("run --password=" + OPAQUE, ""),
    ("Authorization: Bearer " + OPAQUE + "\n\nNext paragraph", "\n\nNext paragraph"),
    ("curl -H X-Api-Key:" + OPAQUE, ""),
    ("curl -H Cookie:sid=" + OPAQUE, ""),
    ('Server=db;Password="' + OPAQUE + '"', ""),
], ids=["flag", "auth-header", "curl-key", "curl-cookie", "connection-string"])
def test_masking_one_string_leaves_the_rest_of_the_document_alone(served_tools, doc, rest):
    record = json.dumps({"doc": doc, "page": 7, "tail": "kept"})

    for content in (record, record + "\n" + record, _mcp_result(record)):
        content = _masked(content)
        assert OPAQUE not in content
        first = json.loads(json.loads(content)["result"] if content.startswith('{"result"') else content.split("\n")[-1])
        assert first["doc"].endswith(rest) and {**first, "doc": ""} == {"doc": "", "page": 7, "tail": "kept"}


def test_two_fields_or_records_are_not_read_as_one_credential(served_tools):
    compact = json.dumps({"db": "postgres://db.example.test:5432/app", "email": "ops@example.test"}, separators=(",", ":"))
    hits = json.dumps([{"line": "-----BEGIN PRIVATE" + " KEY-----", "n": 1}, {"line": "-----END PRIVATE" + " KEY-----", "n": 2}])

    assert _masked(compact) == compact
    assert _masked(hits) == hits


def test_a_document_keeps_its_own_spelling_around_a_masked_value(served_tools):
    before, after = '{ "n" : 1.50e3,\n  "s":"\\u00e9\\/x", "form": "a=1&token=x", "k":"', '", "n": 2 }'

    masked = _masked(before + GITHUB_KEY + after)

    assert masked.startswith(before) and masked.endswith(after) and GITHUB_KEY not in masked


@pytest.mark.parametrize("args", [["app", "--password", OPAQUE], ["docker", "login", "-p", OPAQUE],
                                  ["docker", "login", "${REGISTRY}", "-p", OPAQUE],
                                  ["app", "--token", "\u00e9" + OPAQUE + "\u00e9"]], ids=["flag", "login", "login-variable", "escaped"])
def test_a_flag_and_its_value_in_an_argument_list_are_still_masked(served_tools, args):
    masked = _masked(json.dumps({"cmd": args, "page": 7}))

    assert json.loads(masked) == {"cmd": [*args[:-1], "***"], "page": 7}


def test_a_private_key_given_as_a_list_of_lines_is_masked(served_tools):
    body = ["MIIEowIBAAKCAQEA" + "7k2vAb1/" * 6, "q7Rt" * 16, "QFBgc="]
    lines = ["-----BEGIN PRIVATE" + " KEY-----", *body, "-----END PRIVATE" + " KEY-----", "q7Rt" * 16]

    masked = json.loads(_masked(json.dumps({"lines": lines, "backup": lines})))

    expected = [lines[0], *["[REDACTED PRIVATE" + " KEY]"] * 3, *lines[4:]]
    assert masked == {"lines": expected, "backup": expected}


def test_a_private_key_marker_does_not_reach_into_other_fields(served_tools):
    record = {"line": "-----BEGIN PRIVATE" + " KEY-----", "lastModifiedDateTime": "2026-12-01", "next": CURSOR}
    content = json.dumps({"hits": [record, {**record, "line": "-----END PRIVATE" + " KEY-----"}], "ids": ["q7Rt" * 8]})

    assert _masked(content) == content
    assert _masked(json.dumps([record["line"], "prose", CURSOR])) == json.dumps([record["line"], "prose", CURSOR])


def _key_lines(kind="", block=""):
    name = f"{kind}PRIVATE KEY{block}-----"
    return ["-----BEGIN " + name, "MIIEowIBAAKCAQEA" + "7k2vAb1/" * 6, "q7Rt" * 16, "QFBgc=", "-----END " + name]


REDACTED_LINE = "[REDACTED PRIVATE" + " KEY]"


@pytest.mark.parametrize("spell", [
    lambda line: line + "\n", lambda line: line + "\r\n", lambda line: line + "\r", lambda line: line + " \f\v",
    lambda line: "    " + line, lambda line: "12|" + line, lambda line: line.replace("q7Rt", "q7Rt" * 80),
], ids=["lf", "crlf", "cr", "trailing-space", "indent", "line-number", "long-line"])
@pytest.mark.parametrize("armor", [("",), ("PGP ", " BLOCK")], ids=["pem", "pgp"])
def test_a_private_key_list_is_masked_whatever_its_lines_look_like(served_tools, spell, armor):
    lines = [spell(line) for line in _key_lines(*armor)]

    masked = json.loads(_masked(json.dumps({"source": lines, "page": 7})))

    assert masked == {"source": [lines[0], *[REDACTED_LINE] * 3, lines[4]], "page": 7}


def test_a_private_key_list_that_was_cut_is_masked(served_tools):
    begin, first, second, last, end = _key_lines()
    header = "Proc-Type: 4,ENCRYPTED"

    head = json.loads(_masked(json.dumps([begin, header, "", first, second, "done", first])))
    tail = json.loads(_masked(json.dumps(["$ tail", first, second, last, end, first])))
    both = json.loads(_masked(json.dumps([begin, first, begin, second, last, end])))

    assert head == [begin, *[REDACTED_LINE] * 4, "done", first]
    hits = [begin, first, "see the setup page", end]
    assert json.loads(_masked(json.dumps(hits))) == [begin, REDACTED_LINE, *hits[2:]]
    assert tail == ["$ tail", *[REDACTED_LINE] * 3, end, first]
    assert both == [begin, REDACTED_LINE, begin, *[REDACTED_LINE] * 2, end]


def test_a_lone_key_marker_does_not_mask_its_neighbours(served_tools):
    begin, *_, end = _key_lines()
    for lines in ([begin, "docs/howto/generate", CURSOR], [begin, "5F" * 32], ["prose", CURSOR, end], [begin, "", end[:9]],
                  [begin, "docs/reference/configuration/API/v2/credentials/examples", "done"],
                  [begin, "src/components/UserProfileEditor/DialogFooterButtons", "done"],
                  ["Example: " + begin, "README.md", "Set up WindowsServer2022", "Example: " + end], {"line": begin, "lastSuccessfulCredentialRotationDateTimeV2": 1}):
        assert _masked(json.dumps(lines)) == json.dumps(lines)


@pytest.mark.parametrize("row", [
    ["--token", "description"], ["--token", "string[]"], ["--secret", "my-app-secret-name"],
    ["docker", "login", {"ports": ["-p", "8080:80"]}],
], ids=["word", "type", "name", "another-object"])
def test_a_word_next_to_a_flag_in_a_list_is_kept(served_tools, row):
    assert _masked(json.dumps({"options": [row]})) == json.dumps({"options": [row]})


@pytest.mark.parametrize("number", ["{}|", "{}: ", "  {} | ", "{}\t", "key.pem:{}:", "key.pem-{}-"])
@pytest.mark.parametrize("cut", ["whole", "head", "tail"])
def test_a_numbered_private_key_list_is_masked(served_tools, number, cut):
    _assert_key_list_masked([number.format(n) + line for n, line in enumerate(_key_lines(), 1)], cut)


@pytest.mark.parametrize("mark", ["> {}", "> > {}", "# {}", " * {}", "-{}", "+{}", "+  {}", "+'{}'", '"{}\\n"', "'{}',", '    "{}\\n" +'])
@pytest.mark.parametrize("cut", ["whole", "head", "tail"])
def test_a_quoted_private_key_list_is_masked(served_tools, mark, cut):
    _assert_key_list_masked([mark.format(line) for line in _key_lines()], cut)


def _assert_key_list_masked(lines, cut):
    lines = {"whole": lines, "head": lines[:3], "tail": lines[1:]}[cut]

    masked = json.loads(_masked(json.dumps(["$ show", *lines, "done"])))

    assert masked == ["$ show", *[line if "PRIVATE KEY" in line else REDACTED_LINE for line in lines], "done"]


@pytest.mark.parametrize("width", [16, 32])
def test_a_private_key_with_short_lines_is_masked(served_tools, width):
    begin, *body, end = _key_lines()
    text = "".join(body)
    lines = [begin, *[text[at:at + width] for at in range(0, len(text), width)], end]

    assert json.loads(_masked(json.dumps(lines))) == [begin, *[REDACTED_LINE] * (len(lines) - 2), end]


@pytest.mark.parametrize("cut", ["whole", "head", "tail"])
def test_a_private_key_in_chunks_that_split_its_lines_is_masked(served_tools, cut):
    begin, first, second, last, end = _key_lines()
    lines = {"whole": [begin, first, second, first, last, end], "head": [begin, first, second, first],
             "tail": [first, second, first, last, end]}[cut]
    text = "\n".join(["$ show the file", *lines, "exit status 0", "bye"])

    for size in range(66, 160):
        masked = "".join(json.loads(_masked(json.dumps([text[at:at + size] for at in range(0, len(text), size)]))))

        assert not any(line[at:at + 16] in masked for line in (first, second) for at in range(len(line) - 15)), size
        assert masked.startswith("$ show the file\n") and masked.endswith("exit status 0\nbye")


def test_the_last_chunk_of_a_cut_private_key_is_masked_and_a_word_after_it_kept(served_tools):
    begin, first, second, *_ = _key_lines()

    assert json.loads(_masked(json.dumps([f"{begin}\n{first}\n{second[:30]}"]))) == [f"{begin}\n" + "\n".join([REDACTED_LINE] * 2)]
    assert json.loads(_masked(json.dumps([f"{begin}\n{first}", "done"])))[1] == "done"
    assert json.loads(_masked(json.dumps([f"$ show\n{begin}", first, "done"]))) == [f"$ show\n{begin}", REDACTED_LINE, "done"]


def test_a_key_line_between_notes_and_both_markers_is_masked(served_tools):
    begin, first, *_, end = _key_lines()
    lines = [begin, "the first line:", f"body = {first}", "and so on", end]

    assert json.loads(_masked(json.dumps(lines))) == [*lines[:2], REDACTED_LINE, *lines[3:]]


@pytest.mark.parametrize("mark", ["{}", "+{}"])
@pytest.mark.parametrize("cut", ["whole", "head", "tail"])
def test_a_pgp_key_list_with_a_header_and_a_checksum_line_is_masked(served_tools, mark, cut):
    begin, first, second, last, end = [mark.format(line) for line in _key_lines("PGP ", " BLOCK")]
    lines = [begin, mark.format("Version: 2"), mark.format(""), first, second, last, mark.format("=aB3d"), end]
    lines = {"whole": lines, "head": lines[:5], "tail": lines[3:]}[cut]

    masked = json.loads(_masked(json.dumps(lines)))

    assert masked == [line if "PRIVATE KEY" in line else REDACTED_LINE for line in lines]


@pytest.mark.parametrize("width", [40, 50, 56, 60])
def test_a_private_key_wrapped_by_a_narrow_pane_is_masked(served_tools, width):
    begin, first, second, last, end = _key_lines()
    body = [line[at:at + width] for line in (first, second, first, last) for at in range(0, len(line), width)]

    assert json.loads(_masked(json.dumps([begin, *body, end]))) == [begin, *[REDACTED_LINE] * len(body), end]


def test_source_code_that_names_both_key_markers_is_kept(served_tools):
    begin, *_, end = _key_lines()
    name = "EncryptedPKCS8PrivateKeyInformationStreamDecoder"
    for code in ([f'if (pem.startsWith("{begin}")) {{', f"  return new {name}(", "    options", "  );", "}",
                  f'if (pem.endsWith("{end}")) {{'],
                 [f'BEGIN = "{begin}"', f"decoder = {name}", "", f'END = "{end}"'],
                 [f"# {begin}", f"from keys import {name}", f"# {end}"],
                 [begin, "- PKCS8", "- OpenSSH", "- ECDSA", "- Ed25519", "- PKCS12", "- X509", "- PEM", "- EncryptedPKCS8", end]):
        assert _masked(json.dumps(code)) == json.dumps(code)


@pytest.mark.parametrize("args", [["app", "--password"], ["app", "--verbose", "--password"], ["docker", "login", "-p"]])
def test_a_passphrase_in_a_command_is_masked(served_tools, args):
    phrase = "-".join(["correct", "horse", "battery", "staple"])

    assert json.loads(_masked(json.dumps([*args, phrase]))) == [*args, "***"]


def test_documentation_of_a_credential_flag_is_kept(served_tools):
    flag = "--" + "token"
    word = "authentication" + "_token"
    for doc in ([[flag, "String"], ["-t", flag, "String[]"]], f'@click.option("{flag}", "{word}")',
                f"@click.option('{flag}', '{word}', help='x')", f"  {flag}  Authentication token to use",
                f"  {flag}  Use OAuth credentials", f"Options:\n  -t, {flag}  OAuth token to use", f"  {flag}  authentication token to use",
                f'@click.option("-t", "{flag}", "github_{word}")', f'add(\n    "{flag}",\n    "github_{word}",\n)',
                [["", flag, "description"], [None, flag, "description"], [7, flag, "description"]]):
        assert _masked(json.dumps({"doc": doc})) == json.dumps({"doc": doc})
        assert isinstance(doc, list) or _masked(doc) == doc

    nested = json.dumps({"commands": [{"options": [["-t", flag, "description"]]}]}, indent=8)
    assert _masked(nested) == nested

    for text in (f"app {flag}  {OPAQUE} next", f"app {flag} Correcthorsebattery now", f"app {flag}  correcthorsebattery now", f'run("{flag}", "{OPAQUE}")'):
        assert _masked(text) != text


@pytest.mark.parametrize("space", ["", "\n"])
def test_a_result_that_is_one_json_string_stays_valid(served_tools, space):
    masked = _masked(json.dumps("run --password=" + OPAQUE) + space)

    assert OPAQUE not in masked and json.loads(masked).startswith("run --password=")
    assert GITHUB_KEY not in _masked(f'"Export" {GITHUB_KEY}')
    assert OPAQUE not in _masked(f'"--password", "{OPAQUE}"')  # no single string: the pair is read as one text


def test_a_password_in_a_url_is_masked_and_a_signed_link_is_kept(served_tools):
    """As in a source-file read: a link's query passes, the login in front of its host does not."""
    link = "https://files.example.test/report.pdf?token=opaque123&sig=3f9a1c7e5b2d4f60"

    masked = json.loads(_masked(json.dumps({"login": f"https://alice:{OPAQUE}@files.example.test/a.pdf", "link": link})))

    assert masked == {"login": "https://alice:***@files.example.test/a.pdf", "link": link}


def test_half_a_surrogate_pair_next_to_a_masked_key_stays_an_escape(served_tools):
    masked = _masked('{"s": "\u00e9 \\ud83d ' + GITHUB_KEY + '"}')

    assert GITHUB_KEY not in masked
    assert json.loads(masked.encode())["s"].startswith("\u00e9 \ud83d ")


@pytest.mark.parametrize("text", ["Next page:\n" + CURSOR, "a\t" + CURSOR, "https://api.example.test/?q=x%3D" + CURSOR],
                         ids=["newline", "tab", "percent-encoded"])
def test_a_page_cursor_behind_an_escape_is_kept(served_tools, text):
    assert _masked(_mcp_result(text)) == _mcp_result(text)
    assert CURSOR in _masked(_mcp_result(text + " and more")[:-4])


def test_a_long_run_and_many_records_take_linear_time():
    """Backing off through the run, or copying the rest of the text for each record, takes minutes here."""
    run, records = "eyJ" + "a" * 400_000 + ".abcd", "{}\n" * 200_000 + "\U0001f600"
    markers = json.dumps(["-----BEGIN PRIVATE" + " KEY-----"] * 20_000)
    start = time.process_time()

    assert run not in mask_key_shapes(run)
    assert mask_key_shapes(records) == records
    assert mask_key_shapes(markers) == markers
    assert time.process_time() - start < 5


def test_the_redact_secrets_setting_turns_it_off(served_tools, monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)

    assert GITHUB_KEY in _row("mcp_demo_read", f"token {GITHUB_KEY}")
    for content in (["app", "--password", OPAQUE], _key_lines()):
        assert _masked(json.dumps(content)) == json.dumps(content)
