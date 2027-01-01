"""``patch`` never writes a mask the agent was shown over the value the mask hides."""

import json
import time
from unittest.mock import MagicMock

import pytest

from agent import redact_secret_sources
from agent.redact import _mask_token, redact_sensitive_text, redact_terminal_output
from agent.redact_vault_values import register_vault_redaction_value
from hermes_constants import get_hermes_home
from tools.builtin.files.fuzzy import fuzzy_find_and_replace
from tools.builtin.files.tool import patch_tool, read_file_tool

OPAQUE = "9f8e7d6c5b4a39281706f5e4d3c2b1a0"
SHORT = "Zk4T9wQx1LmB"
KEY_BLOCK = "\n".join(["-----BEGIN RSA PRIVATE KEY-----", *["MIIEpAIBAAKCAQEA7x9f8e7d6c5b4a39281706f5e4d3c2b1a0ABCDEFGHijklmn"] * 3,
                       "-----END RSA PRIVATE KEY-----"])
GITHUB = "ghp_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9vW1xY3zA5"
CONFIGURED = "plain-configured-value-77"


@pytest.fixture(autouse=True)
def _workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})


def _shown(path) -> str:
    """The file's text as read_file hands it to the agent, without line numbers."""
    content = json.loads(read_file_tool(str(path)))["content"]
    return "\n".join(line.partition("|")[2] for line in content.splitlines())


def _patch(path, old: str, new: str, mode: str) -> dict:
    if mode == "replace":
        return json.loads(patch_tool(mode="replace", path=str(path), old_string=old, new_string=new))
    rows = [f"-{line}" for line in old.split("\n")] + [f"+{line}" for line in new.split("\n")]
    body = "\n".join(["*** Begin Patch", f"*** Update File: {path}", "@@ @@", *rows, "*** End Patch"])
    return json.loads(patch_tool(mode="patch", patch=body))


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("indent", [None, 2])
@pytest.mark.parametrize("name, value, mask", [
    ("Authorization", f"Bearer {OPAQUE}", "9f8e7d...b1a0"),
    ("Authorization", "Bearer Zk4T9wQx1LmB", "***"),
    ("note", GITHUB, "«redacted:ghp_…»"),
    ("note", CONFIGURED, "«redacted:secret-source»"),
])
def test_a_masked_line_copied_from_read_file_never_replaces_the_value(tmp_path, mode, indent, name, value, mask):
    if value == CONFIGURED:
        redact_secret_sources.publish_secret_source_values(get_hermes_home(), {"SERVICE_PASSWORD": CONFIGURED})
    target = tmp_path / "service.json"
    before = json.dumps({"service": "example", name: value, "version": 1}, indent=indent) + "\n"
    target.write_text(before, encoding="utf-8")
    shown = _shown(target).rstrip("\n")
    assert mask in shown and value not in shown

    result = _patch(target, shown, shown.replace('"version": 1', '"version": 2'), mode)

    assert target.read_text(encoding="utf-8") == before
    assert mask in result["error"] and "hidden" in result["error"] and "Nothing was changed" in result["error"]
    assert "smaller part" in result["error"] and value not in result["error"]
    # What the message asks for works, and the value is still there.
    assert not _patch(target, '"version": 1', '"version": 2', "replace").get("error")
    assert json.loads(target.read_text(encoding="utf-8")) == {"service": "example", name: value, "version": 2}


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_a_file_that_really_holds_a_mask_stays_editable(tmp_path, mode):
    target = tmp_path / "example.env"
    target.write_text("API_TOKEN=***\nLOG=9f8e7d...b1a0\nNOTE=«redacted:secret-source»\nLEVEL=1\n", encoding="utf-8")
    old = target.read_text(encoding="utf-8").rstrip("\n")
    assert not _patch(target, old, old.replace("LEVEL=1", "LEVEL=2"), mode).get("error")
    assert target.read_text(encoding="utf-8").endswith("LOG=9f8e7d...b1a0\nNOTE=«redacted:secret-source»\nLEVEL=2\n")


@pytest.mark.parametrize("banner", ["/*** settings ***/", "# ********************", "password = ***"])
def test_a_mask_elsewhere_in_the_file_does_not_vouch_for_the_hidden_one(banner):
    content = f"{banner}\nAuthorization: Bearer {SHORT}\nport = 1\n"
    old = f"{banner}\nAuthorization: Bearer ***\nport = 1"
    out, count, _strategy, error = fuzzy_find_and_replace(content, old, old.replace("port = 1", "port = 2"))
    assert (out, count) == (content, 0) and "hidden" in error


HIDDEN = [
    (f"Authorization: Bearer {OPAQUE}", _mask_token(OPAQUE)),
    (f"Authorization: Bearer {SHORT}", "***"),
    (f"note {GITHUB}", "«redacted:ghp_…»"),
    (f"note {CONFIGURED}", "«redacted:secret-source»"),
    (KEY_BLOCK, "[REDACTED PRIVATE KEY]"),
]


@pytest.mark.parametrize("value, mask", HIDDEN)
@pytest.mark.parametrize("old", ["start\n{}\nend one", "  start\n{}\nend two", "{}"])
def test_every_mask_shape_refuses_similarity_matching(value, mask, old):
    redact_secret_sources.publish_secret_source_values(get_hermes_home(), {"SERVICE_PASSWORD": CONFIGURED})
    content = f"start\n{value}\nend one\n"
    old = old.format(redact_sensitive_text(value, file_read=True))
    assert mask in old
    out, count, _strategy, error = fuzzy_find_and_replace(content, old, f"{old} # changed")
    assert (out, count) == (content, 0) and mask in error and "hidden" in error


def test_similarity_matching_still_places_a_block_whose_mask_is_in_the_file():
    content = "/*** settings ***/\nname = 'first value'\nrange = main...topic\nport = 1\n"
    old = "/*** settings ***/\nname = 'first valu'\nrange = main...topic\nport = 1"
    out, count, strategy, error = fuzzy_find_and_replace(content, old, "replaced")
    assert (out, count, strategy, error) == ("replaced\n", 1, "block_anchor", None)


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_mask_refusal_is_not_already_applied_when_another_server_has_the_target(tmp_path, mode):
    target = tmp_path / "servers.json"
    clean = json.dumps({"Authorization": "Bearer ${API_TOKEN}"}, indent=2)
    before = "[\n" + clean + ",\n" + clean.replace("${API_TOKEN}", OPAQUE) + "\n]\n"
    target.write_text(before, encoding="utf-8")
    old = _shown(target).split(",\n")[1].split("\n]")[0]
    assert _mask_token(OPAQUE) in old

    result = _patch(target, old, clean, mode)

    assert target.read_text(encoding="utf-8") == before
    assert not result.get("success"), result
    assert "hidden" in result["error"]


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("old", ["git diff main...feature", "***Important***", "<p>Loading...</p>"])
def test_replaying_an_edit_that_removed_mask_like_text_is_a_noop(tmp_path, mode, old):
    target = tmp_path / "notes.md"
    target.write_text("head\n" + old + "\ntail\n", encoding="utf-8")
    new = "## Release notes"
    assert not _patch(target, old, new, mode).get("error")
    landed = target.read_bytes()
    replay = _patch(target, old, new, mode)
    assert not replay.get("error"), replay
    assert target.read_bytes() == landed == b"head\n## Release notes\ntail\n"


def test_a_spread_is_not_taken_for_a_mask():
    before, after = "const rows = renderRows( ...items );", "const result = renderRows(...items);"
    assert fuzzy_find_and_replace(before, "const rows = renderRows(...items);", after)[:2] == (after, 1)


def _refused(result: dict, mask: str) -> bool:
    error = result.get("error") or ""
    return not result.get("success") and mask in error and "hidden value" in error and "Nothing was changed" in error


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("indent", [None, 2])
@pytest.mark.parametrize("value, mask", [(OPAQUE, _mask_token(OPAQUE)), (SHORT, "***")])
def test_a_masked_edit_is_refused_until_the_value_is_gone(tmp_path, mode, indent, value, mask):
    """The replacement already stands on another line, as it does when a second server was fixed first."""
    target = tmp_path / "servers.txt"
    clean = json.dumps({"Authorization": "Bearer ${API_TOKEN}"}, indent=indent)
    before = clean + "\n# literal: password = ***\n" + clean.replace("${API_TOKEN}", value) + "\n"
    target.write_text(before, encoding="utf-8")
    old = clean.replace("${API_TOKEN}", mask)
    assert old in _shown(target)

    assert _refused(_patch(target, old, clean, mode), mask)
    assert target.read_text(encoding="utf-8") == before

    # The user removes the token by hand: nothing is hidden any more, so the same edit has landed.
    after = before.replace(value, "${API_TOKEN}")
    target.write_text(after, encoding="utf-8")
    assert _patch(target, old, clean, mode).get("success")
    assert target.read_text(encoding="utf-8") == after


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("value, mask", HIDDEN)
def test_every_mask_shape_is_refused_when_no_line_is_close(tmp_path, mode, value, mask):
    redact_secret_sources.publish_secret_source_values(get_hermes_home(), {"SERVICE_PASSWORD": CONFIGURED})
    target = tmp_path / "notes.txt"
    before = f"value: see the vault\nx {value}\n" if value != KEY_BLOCK else f"value: see the vault\n{value}\n"
    target.write_text(before, encoding="utf-8")
    copied = next(line for line in _shown(target).split("\n") if mask in line)
    assert _refused(_patch(target, copied, "value: see the vault", mode), mask)
    assert target.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_the_file_name_decides_what_is_hidden(tmp_path, mode):
    """read_file hides plain assignments in shell startup files, not in every text file."""
    text = f"# API_TOKEN comes from the vault\nAPI_TOKEN={OPAQUE}\n"
    old, new = "API_TOKEN=«redacted-secret»", "# API_TOKEN comes from the vault"
    for name, hidden in ((".bashrc", True), ("settings.txt", False)):
        target = tmp_path / name
        target.write_text(text, encoding="utf-8")
        assert (old in _shown(target)) is hidden
        result = _patch(target, old, new, mode)
        assert _refused(result, "«redacted-secret»") is hidden, result
        assert bool(result.get("success")) is not hidden
        assert target.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("old", ["git diff main...feature", "***Important***", "<p>Loading...</p>"])
def test_a_landed_edit_does_not_stop_the_other_file_of_a_patch(tmp_path, old):
    done, pending = tmp_path / "done.md", tmp_path / "pending.md"
    done.write_text("## Release notes\n", encoding="utf-8")
    pending.write_text("one\n", encoding="utf-8")
    result = json.loads(patch_tool(mode="patch", patch="\n".join([
        "*** Begin Patch", f"*** Update File: {done}", "@@ @@", f"-{old}", "+## Release notes",
        f"*** Update File: {pending}", "@@ @@", "-one", "+uno", "*** End Patch"])))
    assert result.get("success"), result
    assert (done.read_text(encoding="utf-8"), pending.read_text(encoding="utf-8")) == ("## Release notes\n", "uno\n")


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_an_edit_is_refused_when_the_masked_view_fails(tmp_path, monkeypatch, mode):
    target = tmp_path / "notes.md"
    target.write_text("## Release notes\none\n", encoding="utf-8")

    def fail(*args, **kwargs):
        raise RuntimeError("no view")

    monkeypatch.setattr("agent.redact.redact_sensitive_text", fail)
    assert _refused(_patch(target, "***Important***", "## Release notes", mode), "***")
    # Text without a mask never asks for the view.
    assert _patch(target, "Important", "## Release notes", mode).get("success")
    assert _patch(target, "one", "two", mode).get("success")


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("name, line, value, mask", [
    (".bashrc", "export SERVICE_ACCOUNT_DEPLOYMENT_API_TOKEN={}", SHORT, "***"),
    (".bashrc", "alias api='curl -H \"Authorization: Bearer {}\"'", OPAQUE, _mask_token(OPAQUE)),
    (".env.local", "SERVICE_ACCOUNT_DEPLOYMENT_API_TOKEN={}", SHORT, "***"),
    (".env.local", "# Authorization: Bearer {}", OPAQUE, _mask_token(OPAQUE)),
    ("config.json", '{{"Authorization": "Bearer {}"}}', SHORT, "***"),
    ("config.json", '{{"Authorization": "Bearer {}"}}', OPAQUE, _mask_token(OPAQUE)),
    ("notes.md", "Authorization: Bearer {}", SHORT, "***"),
    ("notes.md", "Authorization: Bearer {}", OPAQUE, _mask_token(OPAQUE)),
])
def test_a_masked_line_copied_from_cat_never_replaces_the_value(tmp_path, mode, name, line, value, mask):
    target = tmp_path / name
    before = f"see the vault\n{line.format(value)}\nLEVEL=1\n"
    target.write_text(before, encoding="utf-8")
    shown = redact_terminal_output(before, f"cat {target}").rstrip("\n")
    assert mask in shown and value not in shown

    assert _refused(_patch(target, shown, shown.replace("LEVEL=1", "LEVEL=2"), mode), mask)
    assert _refused(_patch(target, shown.split("\n")[1], "see the vault", mode), mask)
    assert target.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("name", [".bashrc", ".env.local", "app.py", "config.json", "notes.md"])
@pytest.mark.parametrize("old", ["git diff main...feature", "***Important***", "<p>Loading...</p>", "fn(...args)"])
def test_ordinary_text_stays_ordinary_in_files_that_cat_masks(tmp_path, name, old):
    target = tmp_path / name
    before = json.dumps({"note": "see the vault", "SERVICE_API_TOKEN": OPAQUE}) + "\n"
    if name != "config.json":
        before = f"# see the vault\nSERVICE_API_TOKEN='{OPAQUE}'\n"
    target.write_text(before, encoding="utf-8")
    for mode in ("replace", "patch"):
        assert _patch(target, old, "see the vault", mode).get("success")
    assert target.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("above", ["Authorization: Bearer " + "*" * 6, "# ******\n# *********", "password = ***"])
@pytest.mark.parametrize("value, mask", [(SHORT, "***"), (OPAQUE, _mask_token(OPAQUE))])
def test_stars_above_do_not_cancel_the_mask_of_a_token(tmp_path, mode, above, value, mask):
    target = tmp_path / "notes.txt"
    before = f"{above}\nstart\nAuthorization: Bearer {value}\nport = 1\n"
    target.write_text(before, encoding="utf-8")
    old = f"start\nAuthorization: Bearer {mask}\nport = 1"
    assert old in _shown(target)
    assert _refused(_patch(target, old, old.replace("port = 1", "port = 2"), mode), mask)
    assert target.read_text(encoding="utf-8") == before


KEY_BODY = ["MIIEpAIBAAKCAQEA7x9f8e7d6c5b4a39281706f5e4d3c2b1a0ABCDEFGHijklmn"] * 3
BEGIN, END = (f"-----{word} RSA PRIVATE KEY-----" for word in ("BEGIN", "END"))


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("key", [[BEGIN, *KEY_BODY, END], [BEGIN, *KEY_BODY], [*KEY_BODY, END]],
                         ids=["whole", "head", "tail"])
def test_lines_after_a_private_key_are_compared_with_their_own_line(tmp_path, mode, key):
    """The masked view shows the key as one line, so every later line has another number in it."""
    target = tmp_path / "notes.txt"
    before = "\n".join(["## Release notes", *key, "", "start", f"Authorization: Bearer {SHORT}", "port = 1", ""])
    target.write_text(before, encoding="utf-8")
    shown = redact_terminal_output(before, f"cat {target}")
    assert "[REDACTED PRIVATE KEY]\n\nstart\nAuthorization: Bearer ***\n" in shown
    old = "start\nAuthorization: Bearer ***\nport = 1"
    assert _refused(_patch(target, old, old.replace("port = 1", "port = 2"), mode), "***")
    assert _refused(_patch(target, "[REDACTED PRIVATE KEY]", "## Release notes", mode), "[REDACTED PRIVATE KEY]")
    assert _patch(target, "***Important***", "## Release notes", mode).get("success")
    assert target.read_text(encoding="utf-8") == before


def test_a_view_that_does_not_line_up_with_the_file_is_refused(tmp_path, monkeypatch):
    target = tmp_path / "notes.md"
    target.write_text("## Release notes\none\ntwo\n", encoding="utf-8")
    monkeypatch.setattr("agent.redact.redact_sensitive_text", lambda *args, **kwargs: "## Release notes\ntwo\n")
    assert _refused(_patch(target, "***Important***", "## Release notes", "replace"), "***")


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_a_copied_part_of_a_line_or_a_numbered_line_is_refused(tmp_path, mode):
    target = tmp_path / "notes.txt"
    before = f"see the vault\nserver a, Authorization: Bearer {SHORT}\n"
    target.write_text(before, encoding="utf-8")
    for old in ("Authorization: Bearer ***", "2|server a, Authorization: Bearer ***"):
        assert _refused(_patch(target, old, "see the vault", mode), "***")
    assert target.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("retype", [str.lower, lambda line: line.replace(" ", "  "), lambda line: line.replace(" ", "\t")],
                         ids=["capitals", "spaces", "tab"])
def test_a_retyped_masked_line_never_counts_as_already_applied(tmp_path, mode, retype):
    target = tmp_path / "notes.txt"
    before = f"see the vault\nserver a, Authorization: Bearer {SHORT}\n"
    target.write_text(before, encoding="utf-8")
    shown = next(line for line in _shown(target).split("\n") if "***" in line)
    assert _refused(_patch(target, retype(shown), "see the vault", mode), "***")
    assert target.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_a_masked_json_line_with_other_spacing_never_counts_as_already_applied(tmp_path, mode):
    reference = '{"Authorization":"Bearer ${API_TOKEN}"}'
    target = tmp_path / "headers.jsonl"
    before = f'{reference}\n{{"Authorization":"Bearer {SHORT}"}}\n'
    target.write_text(before, encoding="utf-8")
    assert _refused(_patch(target, '{"Authorization": "Bearer ***"}', reference, mode), "***")
    assert target.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("after", ["", "\n\nend\n", f"\nAuthorization: Bearer {SHORT}\nend\n"], ids=["last", "text", "masked"])
def test_a_configured_secret_with_line_breaks_refuses_only_its_own_mask(tmp_path, mode, after):
    secret = "first-configured-line-77\nsecond-configured-line-88\nthird-configured-line-99"
    redact_secret_sources.publish_secret_source_values(get_hermes_home(), {"SERVICE_KEY": secret})
    target = tmp_path / "notes.txt"
    before = f"## Release notes\nkey: {secret}{after}"
    target.write_text(before, encoding="utf-8")
    assert "key: «redacted:secret-source»" in redact_terminal_output(before, f"cat {target}")
    if SHORT not in after:  # else the two masks touch and nobody can tell the lines apart: refused, nothing lost
        assert _patch(target, "***Important***", "## Release notes", mode).get("success")
    assert _refused(_patch(target, "key: «redacted:secret-source»", "## Release notes", mode), "«redacted:secret-source»")
    assert target.read_text(encoding="utf-8") == before


# ── What patch returns hides what read_file hides ────────────────────────

FAKE_KEY = "sk-" + "proj-" + "Zq8" * 14
OTHER_KEY = "sk-" + "proj-" + "Wk5" * 14
FAKE_OPAQUE = "4c1d9e7a" + "b2f60835d1e4a9c7b6f30218"
RETURNED = [("settings.ini", "  api_key: {}", FAKE_KEY), (".env", "SERVICE_API_TOKEN={}", FAKE_OPAQUE)]
MISS = "qqqzzz wwwxxx jjjkkk\nvvvbbb nnnmmm"


def _v4a(*rows: str) -> dict:
    return json.loads(patch_tool(mode="patch", patch="\n".join(["*** Begin Patch", *rows, "*** End Patch"])))


def _settings(tmp_path, name: str, line: str, copies: int = 1):
    target = tmp_path / name
    target.write_bytes((f"# service settings for staging\n{line}\nlevel: 1\n" * copies).encode())
    return target


def _as_read(target) -> list[str]:
    """The file's lines as read_file's redactor shows them (read_file itself refuses a .env)."""
    text = target.read_text(encoding="utf-8")
    return redact_sensitive_text(text, file_read=True, secret_file=target.name == ".env").split("\n")


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("name, line, value", RETURNED, ids=["config", "env"])
def test_a_no_match_hint_hides_secrets(tmp_path, mode, name, line, value):
    target = _settings(tmp_path, name, line.format(value))
    shown = _as_read(target)[1]
    assert value not in shown

    error = _patch(target, "# service settings for production\n" + MISS, "x", mode)["error"]
    assert "Did you mean" in error and value not in error
    assert f"   2| {shown}\n   3| level: 1" in error

    error = _patch(target, "\t" + line.format(value).strip() + "\n" + MISS, "x", mode)["error"]
    assert "file has:" in error and value not in error


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("name, line, value", RETURNED, ids=["config", "env"])
def test_a_list_of_matches_hides_secrets(tmp_path, mode, name, line, value):
    target = _settings(tmp_path, name, line.format(value), copies=2)
    shown = _as_read(target)[1].strip()

    error = _patch(target, line.format(value), "x", mode)["error"]
    assert "Matches:" in error and value not in error
    assert f"L2: {shown}" in error and f"L5: {shown}" in error


def test_a_long_match_line_is_hidden_before_it_is_cut(tmp_path):
    target = _settings(tmp_path, "notes.txt", "note " + "word " * 12 + FAKE_KEY, copies=2)
    error = _patch(target, "note word", "x", "replace")["error"]
    assert "L2: note word" in error and "Zq8" not in error


@pytest.mark.parametrize("mode", ["replace", "patch"])
@pytest.mark.parametrize("name, line, value", RETURNED, ids=["config", "env"])
def test_a_diff_hides_secrets_and_keeps_its_shape(tmp_path, mode, name, line, value):
    target = _settings(tmp_path, name, line.format(value))
    shown = _as_read(target)[1]

    result = _patch(target, "level: 1", "level: 2", mode)
    assert result["success"] and value not in result["diff"]
    assert result["diff"].split("\n", 2)[2] == (
        f"@@ -1,3 +1,3 @@\n # service settings for staging\n {shown}\n-level: 1\n+level: 2\n")
    assert value in target.read_text(encoding="utf-8")


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_a_changed_key_shows_both_sides_hidden(tmp_path, mode):
    target = tmp_path / "config.yaml"
    target.write_bytes(f"name: demo\r\napi_key: {FAKE_KEY}\r\nlast: {FAKE_KEY}".encode())

    diff = _patch(target, f"api_key: {FAKE_KEY}", f"api_key: {OTHER_KEY}", mode)["diff"]
    assert FAKE_KEY not in diff and OTHER_KEY not in diff
    assert diff.split("\n", 2)[2] == (
        "@@ -1,3 +1,3 @@\n name: demo\r\n-api_key: «redacted:sk-…»\r\n+api_key: «redacted:sk-…»\r\n"
        " last: «redacted:sk-…»\n\\ No newline at end of file\n")
    assert OTHER_KEY.encode() in target.read_bytes()


@pytest.mark.parametrize("hiding_fails", [False, True])
@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_a_hidden_last_line_without_newline_stays_a_row_of_its_own(tmp_path, monkeypatch, mode, hiding_fails):
    target = tmp_path / "config.yaml"
    target.write_bytes(f"name: demo\napi_key: {FAKE_KEY}".encode())
    first, shown = "name: demo", "api_key: «redacted:sk-…»"
    if hiding_fails:
        monkeypatch.setattr("tools.builtin.files.masks._hide_rows", MagicMock(side_effect=RuntimeError("no view")))
        first = shown = "***"

    diff = _patch(target, f"api_key: {FAKE_KEY}", f"api_key: {OTHER_KEY}", mode)["diff"]
    marker = "\\ No newline at end of file\n"
    assert diff.split("\n", 2)[2] == f"@@ -1,2 +1,2 @@\n {first}\n-{shown}\n{marker}+{shown}\n{marker}"


def test_diffs_of_added_and_deleted_files_hide_secrets(tmp_path):
    target = tmp_path / ".env"
    diff = _v4a(f"*** Add File: {target}", f"+SERVICE_API_TOKEN={FAKE_OPAQUE}", "+level: 1")["diff"]
    assert FAKE_OPAQUE not in diff and diff.endswith("\n+level: 1") and "+SERVICE_API_TOKEN=" in diff
    assert FAKE_OPAQUE in target.read_text(encoding="utf-8")

    diff = _v4a(f"*** Delete File: {target}")["diff"]
    assert FAKE_OPAQUE not in diff and "-SERVICE_API_TOKEN=" in diff and diff.endswith("-level: 1\n\\ No newline at end of file\n")


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_the_middle_of_a_private_key_stays_hidden(tmp_path, mode):
    body = [f"MIIEpAIBAAKCAQEA{n:02d}" + "x9f8e7d6c5b4a39281706f5e4d3c2b1a0ABCDEFGH" for n in range(20)]
    body[12] = body[8]
    target = tmp_path / "notes.txt"
    target.write_bytes("\n".join(["head", BEGIN, *body, END, "tail", ""]).encode())

    def hidden(text: str) -> bool:
        return "[REDACTED PRIVATE KEY]" in text and "MIIEpAIBAAKCAQEA" not in text

    error = _patch(target, body[10] + "ZZ\n" + MISS, "x", mode)["error"]
    assert hidden(error) and "  13| [REDACTED PRIVATE KEY]" in error
    error = _patch(target, body[8], "x", mode)["error"]
    assert hidden(error) and "L11: [REDACTED PRIVATE KEY]" in error
    diff = _patch(target, body[10], "edited", mode)["diff"]
    assert hidden(diff) and "@@ -10,7 +10,7 @@" in diff and len(diff.splitlines()) == 11
    assert "edited" in target.read_text(encoding="utf-8")


def test_keys_in_a_long_repetitive_file_are_hidden_quickly(tmp_path):
    """Lining the file up with its masked view must not cost the square of its repeated lines."""
    key = "\n".join([BEGIN, *["MIIEpAIBAAKCAQEAx9f8e7d6c5b4a39281706f5e4d3c2b1a0"] * 8, END])
    rows = "- name: x\n" * 10_000
    target = tmp_path / "notes.txt"
    target.write_bytes(f"{rows}{key}\nlevel: 1\n{rows}{key}\n".encode())

    started = time.process_time()
    diff = _patch(target, "level: 1", "level: 2", "replace")["diff"]
    assert time.process_time() - started < 10  # took minutes; a fraction of a second now
    assert "MIIEpAIBAAKCAQEA" not in diff and " [REDACTED PRIVATE KEY]\n-level: 1\n+level: 2\n" in diff


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_with_redaction_off_only_always_hidden_values_stay_hidden(tmp_path, monkeypatch, mode):
    always = "vault-" + "held-passphrase-42"
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    monkeypatch.setattr("agent.redact_vault_values._VAULT_REDACTION_VALUES", {})
    register_vault_redaction_value(always)
    target = tmp_path / "config.yaml"
    target.write_bytes((f"api_key: {FAKE_KEY}\nnote: {always}\nlevel: 1\n" * 2).encode())

    for old in (f"note: {always}\nlevel: 9\n" + MISS, f"note: {always}"):
        error = _patch(target, old, "x", mode)["error"]
        assert always not in error and "«redacted-vault-secret»" in error
    diff = _patch(target, f"level: 1\napi_key: {FAKE_KEY}", f"level: 2\napi_key: {FAKE_KEY}", mode)["diff"]
    assert always not in diff and f" api_key: {FAKE_KEY}\n" in diff


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_results_for_a_file_without_secrets_are_unchanged(tmp_path, mode):
    target = tmp_path / "app.py"
    target.write_bytes(b"def run():\n    MAX_TOKENS = 100\n    return 1\n\ndef stop():\n    return 1")

    error = _patch(target, "\tMAX_TOKENS = 100\n" + MISS, "x", mode)["error"]
    assert ("   1| def run():\n   2|     MAX_TOKENS = 100\n   3|     return 1\n   4| \n   5| def stop():\n"
            "   6|     return 1") in error
    assert "  file has: ····MAX_TOKENS = 100\n  you sent: →MAX_TOKENS = 100\n" in error
    error = _patch(target, "    return 1", "x", mode)["error"]
    assert error.endswith("Matches:\n  L3: return 1\n  L6: return 1")
    diff = _patch(target, "def stop():", "def halt():", mode)["diff"]
    assert diff.split("\n", 2)[2] == (
        "@@ -2,5 +2,5 @@\n     MAX_TOKENS = 100\n     return 1\n \n-def stop():\n+def halt():\n     return 1\n\\ No newline at end of file\n")


@pytest.mark.parametrize("mode", ["replace", "patch"])
def test_nothing_raw_is_returned_when_hiding_fails(tmp_path, monkeypatch, mode):
    target = _settings(tmp_path, "config.yaml", f"api_key: {FAKE_KEY}", copies=2)
    target.write_bytes(target.read_bytes() + b"tail: 1\n")

    def fail(*args, **kwargs):
        raise RuntimeError("no view")

    monkeypatch.setattr("agent.redact.redact_sensitive_text", fail)
    error = _patch(target, "# service settings for production\n" + MISS, "x", mode)["error"]
    assert "Could not find a match" in error and "Did you mean" not in error
    error = _patch(target, "level: 1", "x", mode)["error"]
    assert "Found 2 matches" in error and "level: 1" not in error
    result = _patch(target, "tail: 1", "tail: 2", mode)
    assert result["success"] and FAKE_KEY not in result["diff"] and "@@ -4,4 +4,4 @@" in result["diff"]
    assert target.read_bytes().endswith(b"tail: 2\n")
