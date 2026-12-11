"""Cases not present in the golden installations. Expected bytes from tagged call sites in WRITERS §2."""

import json
from datetime import date

import pytest
from ruamel.yaml.constructor import DuplicateKeyError

from hermes_upgrade.lib.writers import Image, atomic_mode, config, dotenv, jsonfiles, text
from hermes_upgrade.lib.writers.relay import relay_toml


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("0.21.4", b"list:\n  - true\n  - false\n  - 8\n  - y\nquote: hey\nempty: null\n"),
        ("0.21.5", b'# yo\nlist: [true, false, 8, y]\nquote: "hey"\nempty:\n'),
        ("0.21.6", b"# yo\nlist: [true, false, !!int '0o10', true]\nquote: \"hey\"\nempty:\n"),
    ],
)
def test_era(target, expected):
    """No reference data for ambiguous words or octal. Preserve bridge semantics separately from layout."""
    src = b'# yo\nlist: [yes, no, 010, y]\nquote: "hey"\nempty: null\n'
    assert config.save(target, config.load(target, src), src, raw=True, old=0o640) == Image(expected, 0o640)


@pytest.mark.parametrize("target", ["0.21.4", "0.21.5", "0.21.6", "1.0.2"])
def test_delete_first_key_with_bom_and_crlf(target):
    raw = b"\xef\xbb\xbf# top\r\nfirst: x\r\nextra: 'off' # keep\r\nlast: 2\r\n"
    changed = {"last": 3, "extra": "off"}
    expected = b"# top\nextra: 'off' # keep\nlast: 3\n"
    if target == "0.21.4":
        expected = b"last: 3\nextra: 'off'\n"
    assert config.save(target, changed, raw, raw=True).data == expected


def test_backup_sweep_before_duplicate_check():
    loose = "config.yaml.corrupt.123.bak"
    existing = "backups/config/config.yaml.good.123"
    user = "config.yaml.bak-notes"
    image = Image(b"\xef\xbb\xbf# note\r\n", 0o644)
    files = dict.fromkeys((loose, existing, user), image)
    assert config.sweep_backups("0.21.1", files) == files
    moved = config.sweep_backups("0.21.2", files)
    assert moved == {"backups/config/" + loose: image, existing: image, user: image}
    assert config.sweep_backups("0.23.2", files, secure=False) == moved
    assert config.sweep_backups("0.23.2", files) == {
        "backups/config/" + loose: Image(image.data, 0o600),
        existing: Image(image.data, 0o640),
        user: image,
    }
    assert config.backup("0.23.2", image.data, image.mode, newest=image.data) is None


def test_desktop_corrupt_copies():
    """No corrupt seed: v1.0.2 hermes_cli/{ui_preferences:336,gateway_connections:150}."""
    bad = Image(b"bad\r\n", 0o640)
    prefs = jsonfiles.preferences("1.0.2", "abc", 1, {}, corrupt=bad, stamp="123")
    assert prefs.siblings == (("ui-preferences.json.corrupt-123", bad),)
    tokens = jsonfiles.gateway_connections("1.0.2", {}, tokens=True, corrupt=bad, stamp="234")
    assert tokens == Image(b"{}", 0o600, (("gateway-connection-tokens.json.corrupt-234", bad),))


def test_duplicate_bridge():
    original = b"k: 1 # first\nk: 2\n"
    data = config.load("0.21.5", original)
    assert data == {"k": 2}
    assert config.save("0.21.5", data, original, raw=True).data == b"k: 2 # first\n"
    with pytest.raises(DuplicateKeyError):
        config.load("0.21.6", original)


def test_projection_and_help():
    original = b"z: 2\nagent:\n  clarify_timeout: 3600\na: 1\nempty: null\n"
    data = config.merged("0.21.4", config.load("0.21.4", original))
    emitted = config.save("0.21.4", data, original).data
    assert emitted.startswith(b"agent:\n  clarify_timeout: 3600\n_config_version: 45\nz: 2\na: 1\n\n# ")
    assert b"empty:" not in emitted
    assert config.save("0.21.5", config.load("0.21.5", original), original).data == original.replace(
        b" null", b""
    )
    assert config.save("1.0.2", {"a": 1}, b"# no boilerplate\n").data == b"a: 1\n"
    full = {"security": {"redact_secrets": False}, "fallback_model": [{"provider": "p", "model": "m"}]}
    assert b"#" not in config.save("1.0.2", full).data
    assert config.save("0.21.5", {"a": 1}, b" \n").data.startswith(b"a: 1\n\n# ")


def test_templates_and_canonicalization():
    original = b"rows:\n  - name: a\n    key: ${env:KEY}\n  - name: b\n"
    data = {
        "rows": [{"name": "b"}, {"name": "a", "key": "secret"}],
        "max_turns": 7,
        "model": {"name": {"provider": "provider", "model": "id"}},
        "api_base": "url",
        "drop": True,
    }
    out = config.save("1.0.2", data, original, env={"KEY": "secret"}, managed={"drop"})
    assert b"secret" not in out.data
    assert config.load("1.0.2", out.data) == {
        "rows": [{"name": "b"}, {"name": "a", "key": "${env:KEY}"}],
        "agent": {"max_turns": 7},
        "model": {"default": "id", "provider": "provider", "base_url": "url"},
    }


def test_editor_layout_and_emitter():
    src = b"a:\n  # hint\n  b: 1\n# tail\nc: 3\n"
    assert config.save("1.0.0", {"a": {}, "c": 3}, src, raw=True).data == b"a: {}\n  # hint\n# tail\nc: 3\n"
    src = b"a: 1 # inline\n# tail\n"
    assert config.save("0.23.6", {"a": 1, "b": True}, src, raw=True).data == src + b"b: true\n"
    assert (
        config.save("1.0.0", {"a": 1, "b": True}, src, raw=True).data == b"a: 1 # inline\nb: true\n# tail\n"
    )
    src = b"a:  # list\n  - {}\n  - false\n  - 1\n"
    assert config.save("1.0.2", {"a": [{}, False, 1]}, src, raw=True).data == src
    assert config.update("1.0.1", b"a.b:\n  c: 1\n", "a.b.c", None, old=0o644) == Image(b"a.b: {}\n", 0o640)
    assert config.update("1.0.1", b"{}", "missing.key", None, old=0o600) is None


def test_strings():
    src = b"q: |\n  hi\n  there\n"
    data = {"q": "hi\nthere\n", "s": "a\nb", "v": "é long " * 100, "items": ["yes", "010", [], {}]}
    out = config.save("1.0.2", data, src, raw=True)
    assert out.data.startswith(src + b's: "a\\nb"\n')
    assert data["v"].encode() in out.data
    assert config.load("1.0.2", out.data) == data
    assert data["v"].encode() not in config.save("0.21.4", data, src, raw=True).data
    assert config.profile("0.21.5", {"a": ["é"], "role": "setup"}, old=0o640) == Image(
        "a:\n  - é\nrole: setup\n".encode(), 0o640
    )


def test_modes_and_copies():
    """No reference data for shrink, corrupt or umask-sensitive writes."""
    assert atomic_mode("0.21.2") == 0o600
    assert atomic_mode("0.21.3", umask=0o027) == 0o640
    assert atomic_mode("0.21.3", 0o644) == 0o600
    assert atomic_mode("0.21.3", 0o644, preserve=True) == 0o644
    assert atomic_mode("0.21.3", 0o644, preserve=True, mode=0o600) == 0o600
    src = b"model: " + b"a" * 1024 + b"\n"
    assert config.save("1.0.1", {}, src, old=0o644).siblings == (
        ("backups/config/config.yaml.pre-shrink.{local_timestamp}", Image(src, 0o600)),
    )
    assert config.backup("0.21.1", src, 0o644, reason="corrupt", stamp="T") == (
        "config.yaml.corrupt.T.bak",
        Image(src, 0o644),
    )
    assert config.backup("0.21.2", src, 0o644, reason="corrupt", stamp="T") == (
        "backups/config/config.yaml.corrupt.T",
        Image(src, 0o644),
    )
    assert jsonfiles.corrupt_auth("1.0.2", b"\xff", 0o640) == ("auth.json.corrupt", Image(b"\xff", 0o640))


def test_retention_and_reader_policies():
    """No reference data for a shrinking good backup set, BOMs or profile metadata."""
    small = Image(b"a", 0o600)
    large = Image(b"x" * 1024, 0o600)
    ring = dict(a=large, b=large, c=small, d=small, e=small, f=small)
    assert config.stale_backups("1.0.0", ("g", small), ring) == ["b", "a"]
    assert config.stale_backups("1.0.1", ("g", small), ring) == ["a"]
    assert config.stale_backups("1.0.1", ("g", small), ring, reason="corrupt") == ["b", "a"]
    assert config.load_profile("0.21.5", b"name: a\nname: b") == {"name": "b"}
    assert config.load_profile("0.21.5", b"[a]") is None
    bom = b"\xef\xbb\xbf{}"
    with pytest.raises(json.JSONDecodeError):
        jsonfiles.load("0.20.0", bom, family="auth")
    assert jsonfiles.load("0.20.1", bom, family="auth") == {}
    with pytest.raises(json.JSONDecodeError):
        jsonfiles.load("1.0.2", bom, family="schema_columns")


def test_credentials():
    """No reference data; auth.py:705-719 at v2026.9.7 and :767-788 at v1.0.2."""
    data = {"z": "é", "a": True}
    old = b'{\n  "z": "\\u00e9",\n  "a": true,\n  "version": 1,\n  "updated_at": "T"\n}\n'
    assert jsonfiles.auth("0.21.2", data, "T") == Image(old, 0o600)
    assert jsonfiles.auth("0.21.3", data, "T") == Image(old[:-1].replace(b"\\u00e9", "é".encode()), 0o600)
    assert jsonfiles.nous("0.21.2", data).data == b'{\n  "a": true,\n  "z": "\\u00e9"\n}'
    assert jsonfiles.anthropic("1.0.2", {"extra": True}).data == (
        b'{\n  "accessToken": "",\n  "refreshToken": null,\n  "expiresAt": null\n}'
    )
    assert jsonfiles.mcp("0.20.2", {"date": date(2000, 1, 1)}).data == b'{\n  "date": "2000-01-01"\n}'
    assert jsonfiles.oauth_clean("0.21.2", {"é": []}).data == '{\n  "é": []\n}'.encode()
    assert jsonfiles.pairing("0.20.1", data, {"a": 2}).data == '{\n  "z": "é",\n  "a": 2\n}'.encode()


def test_gateway_and_cron():
    """No reference data for mirrors, run intent, notices, surrogate fallback, pending or suggestions."""
    data = {"z": "é", "a": "\udcff"}
    assert jsonfiles.pending("1.0.2", data).data == b'{\n  "z": "\\u00e9",\n  "a": "\\udcff"\n}'
    with pytest.raises(UnicodeEncodeError):
        jsonfiles.jobs("1.0.2", [data], "T")
    assert jsonfiles.suggestions("0.21.2", [], "T").data == b'{\n  "suggestions": [],\n  "updated_at": "T"\n}'
    assert jsonfiles.sessions("1.0.2", {}, filtered=True).data == b"{}"
    assert jsonfiles.sessions("0.20.0", {}).data.startswith(b'{\n  "_README": "LEGACY MIRROR ')
    assert jsonfiles.gateway_seed("0.20.1", 3).data == (
        b'{"gateway_state": "running", "desired_state": "running", "timestamp": 3, '
        b'"migrated_from": "legacy-container-cmd"}\n'
    )
    assert jsonfiles.gateway_intent("1.0.2", {"k": "é"}, old=0o640) == Image(
        '{"k":"é","desired_state":"running"}'.encode(), 0o640
    )
    assert jsonfiles.append("1.0.0", b"X\r\n", "é", old=0o644) == Image(b'X\r\n"\\u00e9"\n', 0o644)
    assert jsonfiles.append("1.0.0", b'"\\u00e9"\n', "é") is None
    assert jsonfiles.append("1.0.0", b"", {"k": 1}).data == b'{"k": 1}\n'
    ddl = "CREATE TABLE z(k TEXT PRIMARY KEY NOT NULL, v INT NOT NULL DEFAULT 3);"
    assert json.loads(jsonfiles.build_schema_columns("1.0.2", ddl).data)["tables"] == {
        "z": {"k": "TEXT", "v": "INT NOT NULL DEFAULT 3"}
    }


def test_skills_and_plugins():
    """No reference data for manifest, receipts, sync imports, markers, checkpoint and text copy."""
    assert text.manifest("0.20.4", {}, old=0o640) == Image(b"\n", 0o600)
    assert text.manifest("0.20.5", {}, old=0o640) == Image(b"\n", 0o640)
    assert text.manifest("0.21.1", {}).data == b""
    names = text.read_manifest("0.21.6", b"z:x\n a \nz:y:z\n")
    assert text.manifest("0.21.6", names).data == b"a:\nz:y:z\n"
    assert jsonfiles.sync_state("0.21.3", {"a": "é"}) == Image(
        '{\n  "a": "é",\n  "head": null,\n  "skills": {}\n}'.encode(), 0o644
    )
    assert jsonfiles.plugin_metadata("1.0.2", {"z": {"b": 1, "a": "é"}}, old=0o644) == Image(
        b'{\n  "z": {\n    "a": "\\u00e9",\n    "b": 1\n  }\n}\n', 0o600
    )
    assert text.multiplex_marker("0.21.5").data.endswith(b"`--force`.\n")
    assert text.outcome_marker("1.0.2", "ok").data == b"ok"
    assert text.checkpoint_exclude("0.23.0").data.endswith(b"\n")
    assert text.achievement("0.21.5", b"\xef\xbb\xbf?\r\nx").data == b"\xef\xbb\xbf?\nx"
    assert text.achievement("0.21.6", b"\xef\xbb\xbf?\r\nx").data == b"?\nx"
    src = b"\xef\xbb\xbfHi\r\n## Messaging other agents\ntext\n## End"
    assert text.remove_protocol("0.21.6", src, old=0o640) == Image(b"Hi\n\n## End\n", 0o640)
    assert text.upgrade_soul("1.0.2", src, old=0o600) is None


def test_env():
    """No reference data for edits or seed from an existing root .env."""
    assert dotenv.edit("0.23.5", b"", "A", "aé\n") == Image(b"A=a\n", 0o600)
    assert dotenv.edit("0.23.6", b"", "A", "aé\0") == Image("A=aé\n".encode(), 0o600)
    assert dotenv.edit("0.23.6", b"", "X_TOKEN", "aé\t") == Image(b"X_TOKEN=a\n", 0o600)
    assert dotenv.profile("0.22.5", b"X=1") == Image(b"X=1", 0o600)
    assert dotenv.profile("0.22.6", b"X=1") == dotenv.profile("0.22.6")
    assert dotenv.sanitize("1.0.2", b"\xef\xbb\xbfX=1\r\n") is None
    assert dotenv.sanitize("1.0.2", " K=a\0 ".encode("utf-16"), startup=True) == Image(b"K=a\n", 0o600)
    src = b"  # hi  \r\n export A =a \n A=2\nA=3"
    assert dotenv.edit("0.20.5", src, "A", "").data == b"  # hi  \nexport A =a\nA=\nA=3\n"
    assert dotenv.edit("0.21.0", src, "A", "a #b").data == b'  # hi  \nA="a #b"\nA=2\nA=3\n'
    assert dotenv.edit("0.21.0", src, "A", None).data == b"  # hi  \n"
    assert dotenv.edit("0.20.6", b"a=x", "A", "b", windows=True).data == b"A=b\n"
    src = b'\xef\xbb\xbf# hi\r\n\r\n  export \'A\'="1\n2" # x\nB="1\nA=2"\r\nA=3'
    assert dotenv.edit("0.23.5", src, "A", None, old=0o640) == Image(
        b'\xef\xbb\xbf# hi\r\n\r\nB="1\nA=2"\r\n', 0o640
    )
    with pytest.raises(UnicodeDecodeError):
        dotenv.edit("0.23.5", src + b"\xff", "A", None)


def test_relay():
    """No reference data: v1.0.2 relay_plugin_migrate.py:79-120,181-197 and tomli-w 1.2.0."""
    payload = {"version": 1, "components": [{"name": "é", "active": False}]}
    legacy = relay_toml("0.21.4", payload)
    assert legacy.data.endswith('version = 1\n\n[[components]]\nname = "é"\nactive = false\n'.encode())
    assert relay_toml("0.21.6", payload).data.endswith(
        'version = 1\ncomponents = [\n    { name = "é", active = false },\n]\n'.encode()
    )
    line = b"HERMES_NEMO_RELAY_ATIF_ENABLED=1\n"
    out = dotenv.relay("0.21.4", line, "a b", legacy, old=0o640)
    assert (
        out.data == b"# migrated to relay-plugins.toml: " + line + b'HERMES_NEMO_RELAY_PLUGINS_TOML="a b"\n'
    )
    assert out.siblings == (("relay-plugins.toml", legacy),)
