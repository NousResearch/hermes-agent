"""``patch`` never writes a mask the agent was shown over the value the mask hides."""

import json

import pytest

from agent import redact_secret_sources
from agent.redact import _mask_token
from hermes_constants import get_hermes_home
from tools.builtin.files.fuzzy import fuzzy_find_and_replace
from tools.builtin.files.tool import patch_tool, read_file_tool

OPAQUE = "9f8e7d6c5b4a39281706f5e4d3c2b1a0"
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
    content = f"{banner}\ntoken = {OPAQUE}\nport = 1\n"
    old = f"{banner}\ntoken = ***\nport = 1"
    out, count, _strategy, error = fuzzy_find_and_replace(content, old, old.replace("port = 1", "port = 2"))
    assert (out, count) == (content, 0) and "hidden" in error


@pytest.mark.parametrize("mask", [_mask_token(OPAQUE), "***", "«redacted-secret»", "«redacted-vault-secret»",
                                  "«redacted:secret-source»", "[REDACTED]", "[REDACTED PRIVATE KEY]"])
@pytest.mark.parametrize("old", ["start\n{}\nend one", "  start\n{}\nend two", "{}"])
def test_every_mask_shape_refuses_similarity_matching(mask, old):
    content = f"start\nauth {OPAQUE}\nend one\n"
    old = old.format(f"auth {mask}")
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
@pytest.mark.parametrize("old", ["git diff main...feature", "***Important***"])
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
