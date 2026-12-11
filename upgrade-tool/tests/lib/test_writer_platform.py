"""Transport contracts for both systems, independently of the test runner's OS.

No Windows-produced reference data exists. Every WINDOWS expectation is from the tagged
stream choices in writers.Stream, not an observed Windows run. The least certain native
behaviors are Windows CRT fdopen on legacy temp descriptors, mixed-ending dotenv edits,
and read-only attributes (the last are outside the POSIX mode contract).
"""

import ast
import os
from pathlib import Path

import pytest

from hermes_upgrade.lib import release_data, writers
from hermes_upgrade.lib.writers import (
    POSIX,
    WINDOWS,
    Image,
    Platform,
    atomic_mode,
    config,
    direct_mode,
    dotenv,
    jsonfiles,
    text,
)
from hermes_upgrade.lib.writers.relay import relay_toml


def test_host_discovery():
    windows = os.environ.get("WRITER_TEST_WINDOWS") == "1" or os.name == "nt"
    assert Platform.current() == (WINDOWS if windows else POSIX)


def test_only_current_can_discover_the_host():
    for module in (writers, release_data):
        assert module.__file__ is not None
        for path in Path(module.__file__).parent.rglob("*.py"):
            tree = ast.parse(path.read_bytes(), filename=str(path))
            if module is writers and path == Path(module.__file__):
                for cls in tree.body:
                    if isinstance(cls, ast.ClassDef) and cls.name == "Platform":
                        cls.body = [
                            node
                            for node in cls.body
                            if not (isinstance(node, ast.FunctionDef) and node.name == "current")
                        ]
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in {"os", "sys", "platform"}:
                            assert alias.name == "os" and not alias.asname, (path, node.lineno)
                if isinstance(node, ast.ImportFrom):
                    assert node.module not in {"os", "sys", "platform"}, (path, node.lineno)
                if isinstance(node, ast.Call):
                    assert not ast.unparse(node.func).startswith("platform."), (path, node.lineno)
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    assert (node.value.id, node.attr) not in {
                        ("os", "name"),
                        ("os", "linesep"),
                        ("sys", "platform"),
                    }, (path, node.lineno)


@pytest.fixture(params=[POSIX, WINDOWS], ids=["posix", "windows"])
def system(request):
    return request.param


def _image(system, logical, mode=0o600):
    # Translate the independent LF literal only. Never normalize the writer's actual bytes.
    return Image(logical.replace(b"\n", b"\r\n"), None) if system == WINDOWS else Image(logical, mode)


@pytest.mark.parametrize("release", ["0.20.0", "0.21.4", "0.21.5", "0.21.6", "0.23.2", "1.0.2"])
@pytest.mark.parametrize("source_newline", [b"\n", b"\r\n"])
def test_yaml(system, release, source_newline):
    raw = b'\xef\xbb\xbf# keep\nq: "hey"\ncount: 1\n'.replace(b"\n", source_newline)
    early = release in ("0.20.0", "0.21.4")
    expected = b"q: hey\ncount: 2\n" if early else b'# keep\nq: "hey"\ncount: 2\n'
    assert config.save(
        release, {"q": "hey", "count": 2}, raw, raw=True, old=0o640, platform=system
    ) == _image(system, expected, 0o640)
    if release == "0.21.5":
        assert config.profile(release, {"a": [1]}, platform=system) == _image(system, b"a:\n  - 1\n", 0o644)
    if release == "1.0.2":
        assert config.update(release, raw, "count", 2, old=0o644, platform=system) == _image(
            system, expected, 0o640
        )


def test_help_and_strings(system):
    out = config.save("0.21.4", {"z": 2}, platform=system)
    assert out.data.startswith(_image(system, b"z: 2\nagent: {}\n\n# ").data)
    raw = b"q: |\n  hi\n  there\n"
    value = {"q": "hi\nthere\n", "s": "a\nb"}
    assert config.save("1.0.2", value, raw, platform=system) == _image(system, raw + b's: "a\\nb"\n')


def test_verbatim_siblings_and_modes(system):
    old = 0o640 if system == POSIX else None
    assert direct_mode(0o640, 0o022, platform=system) == old
    assert atomic_mode("0.21.3", umask=0o027, platform=system) == old
    assert atomic_mode("0.21.2", 0o640, preserve=True, platform=system) == old
    assert atomic_mode("1.0.2", mode=0o640, platform=system) == old
    raw = b"\xef\xbb\xbf# note\r\nmodel: " + b"x" * 1024 + b"\n"
    expected = Image(raw, old)
    assert config.backup("0.21.3", raw, 0o640, stamp="T", platform=system) == (
        "backups/config/config.yaml.good.T",
        expected,
    )
    assert config.sweep_backups("0.21.3", {"config.yaml.bak.1": Image(raw, 0o640)}, platform=system) == {
        "backups/config/config.yaml.bak.1": expected
    }
    assert config.save("1.0.2", {}, raw, old=old, platform=system).siblings == (
        (
            "backups/config/config.yaml.pre-shrink.{local_timestamp}",
            Image(raw, 0o600 if system == POSIX else None),
        ),
    )
    assert jsonfiles.corrupt_auth("1.0.2", raw, 0o640, platform=system) == ("auth.json.corrupt", expected)
    bad = Image(raw, 0o640)
    prefs = jsonfiles.preferences("1.0.2", "g", 1, {}, corrupt=bad, stamp="T", platform=system)
    assert prefs.siblings == (("ui-preferences.json.corrupt-T", expected),)
    assert (
        prefs.data
        == _image(
            system, b'{\n  "version": 1,\n  "generation": "g",\n  "revision": 1,\n  "values": {}\n}'
        ).data
    )


@pytest.mark.parametrize("release", ["0.21.2", "0.21.3", "1.0.2"])
def test_json_streams(system, release):
    data = {"x": "a\nb"}
    encoded = b'{\n  "x": "a\\nb"\n}'
    for writer in (jsonfiles.mcp, jsonfiles.nous, jsonfiles.oauth_clean):
        assert writer(release, data, platform=system) == _image(system, encoded)
    assert jsonfiles.pairing(release, {}, data, platform=system) == _image(system, encoded)
    assert jsonfiles.sessions(release, data, filtered=True, platform=system) == _image(system, encoded)
    auth = b'{\n  "version": 1,\n  "updated_at": "T"\n}'
    assert jsonfiles.auth(release, {}, "T", platform=system) == _image(
        system, auth + (b"\n" if release == "0.21.2" else b"")
    )
    assert jsonfiles.anthropic(release, {}, platform=system) == _image(
        system, b'{\n  "accessToken": "",\n  "refreshToken": null,\n  "expiresAt": null\n}'
    )
    assert jsonfiles.jobs(release, [], "T", platform=system) == _image(
        system, b'{\n  "jobs": [],\n  "updated_at": "T"\n}'
    )
    assert jsonfiles.suggestions(release, [], "T", platform=system) == _image(
        system, b'{\n  "suggestions": [],\n  "updated_at": "T"\n}'
    )
    assert jsonfiles.schema_columns(release, "h", {}, platform=system) == _image(
        system, b'{"schema_hash": "h", "tables": {}}'
    )
    mode = 0o600 if release == "0.21.2" else 0o644
    assert jsonfiles.channel_directory(release, "T", {}, platform=system) == _image(
        system, b'{\n  "updated_at": "T",\n  "platforms": {}\n}', mode
    )
    if release == "1.0.2":
        assert jsonfiles.pending(release, data, platform=system) == _image(system, encoded)
        assert jsonfiles.gateway_connections(release, data, platform=system) == _image(system, encoded)
        assert jsonfiles.plugin_metadata(release, data, platform=system) == _image(
            system, encoded + b"\n", mode
        )
    else:
        assert jsonfiles.sync_state(release, {}, platform=system) == _image(
            system, b'{\n  "head": null,\n  "skills": {}\n}', mode
        )


def test_append_and_indexes(system):
    release = "1.0.2"
    prefix = b"keep\nold\r\n"
    suffix = _image(system, b'{"x": 1}\n', 0o644)
    assert jsonfiles.append(release, prefix, {"x": 1}, platform=system) == Image(
        prefix + suffix.data, suffix.mode
    )
    assert jsonfiles.gateway_seed(release, 3, platform=system) == _image(
        system,
        b'{"gateway_state": "running", "desired_state": "running", "timestamp": 3, '
        b'"migrated_from": "legacy-container-cmd"}\n',
        0o644,
    )
    assert jsonfiles.gateway_intent(release, {}, old=0o640, platform=system) == _image(
        system, b'{"desired_state":"running"}', 0o640
    )
    assert jsonfiles.board(release, {"k": 1}, platform=system) == _image(system, b'{\n  "k": 1\n}\n', 0o644)
    assert jsonfiles.skills_prompt(release, {}, [], desc_limit=60, platform=system) == _image(
        system, b'{\n  "version": 5,\n  "desc_limit": 60,\n  "manifest": {},\n  "skills": []\n}', 0o644
    )


def test_env_transports(system):
    raw = b"A=old\r\nX=keep\n"
    assert dotenv.profile("0.22.5", raw, platform=system) == Image(raw, 0o600 if system == POSIX else None)
    assert dotenv.profile("0.22.6", raw, platform=system) == _image(
        system, release_data.literal("0.22.6", "_PLACEHOLDER_ENV").encode()
    )
    assert dotenv.sanitize("0.20.0", b" A=x \r\n", platform=system) == _image(system, b"A=x\n")
    assert dotenv.sanitize("1.0.2", b" A=x\0 \n", startup=True, platform=system) == _image(system, b"A=x\n")
    assert dotenv.edit("0.20.5", raw, "a", "new", platform=system) == _image(
        system, b"A=old\nX=keep\na=new\n"
    )
    expected = b"a=new\nX=keep\n" if system == WINDOWS else b"A=old\nX=keep\na=new\n"
    assert dotenv.edit("0.20.6", raw, "a", "new", platform=system) == _image(system, expected)
    assert dotenv.edit("0.23.5", raw, "A", None, platform=system) == _image(system, b"X=keep\n")
    mixed = b'\xef\xbb\xbf# keep\r\nA="1\n2"\r\nB=2\nC=3\r\n'
    assert dotenv.edit("0.23.5", mixed, "A", None, platform=system) == Image(
        b"\xef\xbb\xbf# keep\r\nB=2\nC=3\r\n", 0o600 if system == POSIX else None
    )


@pytest.mark.parametrize("release", ["0.21.4", "0.21.6"])
def test_relay_transports(system, release):
    toml = relay_toml(release, {"version": 1, "components": [{"active": True}]}, platform=system)
    suffix = (
        b"version = 1\n\n[[components]]\nactive = true\n"
        if release == "0.21.4"
        else b"version = 1\ncomponents = [\n    { active = true },\n]\n"
    )
    assert toml.data.endswith(_image(system, suffix).data)
    assert toml.mode == (0o644 if system == POSIX else None)
    line = b"hermes_nemo_relay_atif_enabled=true\n"
    path = r"C:\My Data\relay-plugins.toml"
    paired = dotenv.relay(release, line, path, toml, old=0o640, platform=system)
    prefix = b"# migrated to relay-plugins.toml: " if system == WINDOWS else b""
    want = _image(
        system,
        prefix + line + b'HERMES_NEMO_RELAY_PLUGINS_TOML="C:\\\\My Data\\\\relay-plugins.toml"\n',
        0o640,
    )
    assert paired == Image(want.data, want.mode, (("relay-plugins.toml", toml),))


def test_text_transports(system):
    release = "1.0.2"
    for target in ("0.20.0", "0.21.0", release):
        assert text.soul(target, platform=system) == _image(
            system, release_data.literal(target, "DEFAULT_SOUL_MD").encode()
        )
    assert text.upgrade_soul(
        release, release_data.literal("0.20.0", "DEFAULT_SOUL_MD").encode(), old=0o644, platform=system
    ) == text.soul(release, platform=system)
    assert text.remove_protocol(
        release, b"# A\r\n## Messaging other agents\ntext\n## End", old=0o640, platform=system
    ) == _image(system, b"# A\n\n## End\n", 0o640)
    assert text.achievement(release, b"a\r\nb\n", platform=system) == _image(system, b"a\nb\n", 0o644)
    assert text.install_id(release, "a" * 32, platform=system) == _image(system, b"a" * 32 + b"\n")
    assert text.manifest("0.20.0", {}, platform=system) == _image(system, b"\n")
    assert text.manifest(release, {"b": "x", "a": "y"}, platform=system) == _image(
        system, b"a:y\nb:x\n", 0o644
    )
    assert text.outcome_marker(release, "ok", platform=system) == _image(system, b"ok", 0o644)
    assert text.multiplex_marker(release, platform=system) == _image(
        system, release_data.literal(release, "RETIRED_OPT_OUT_REASON").encode() + b"\n", 0o644
    )
    assert text.checkpoint_exclude(release, platform=system) == _image(
        system, ("\n".join(release_data.literal(release, "DEFAULT_EXCLUDES")) + "\n").encode(), 0o644
    )
