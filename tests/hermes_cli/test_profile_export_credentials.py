"""Tests for credential exclusion + secret scrubbing during profile export.

Profile exports should NEVER include auth.json or .env — these contain
API keys, OAuth tokens, and credential pool data. Users share exported
profiles; leaking credentials in the archive is a security issue.

Secret-shaped strings that sneak into skills / persona / memory text are
force-redacted in the staged archive (same pass as sessions --redact).
The live profile on disk must stay untouched.
"""

import tarfile
from pathlib import Path

import pytest

from agent.file_safety import HOME_CREDENTIAL_DIRS
from hermes_cli.home_data_layout import PROXY_TOKEN_FILE
from hermes_cli.profiles import create_profile, export_profile

# Long enough to match agent.redact prefix patterns (sk- + 10+ chars).
_LEAKED_KEY = "sk-or-v1-reallyLongSecretKeyValue12345678"


def _patch_named_profile(monkeypatch, profiles_root, profile_dir):
    monkeypatch.setattr("hermes_cli.profiles._get_profiles_root", lambda: profiles_root)
    monkeypatch.setattr("hermes_cli.profiles.get_profile_dir", lambda n: profile_dir)
    monkeypatch.setattr("hermes_cli.profiles.validate_profile_name", lambda n: None)


# Stores named here as well as in PROFILE_CREDENTIAL_PATHS, so dropping one from the list fails a test:
# the loaders' and writers' own file names (.op.env and npmrc have no suffix the scrub edits).
_EXTRA_STORES = {
    ".op.env", "npmrc", "honcho.json", "google_chat_user_token.json", "google_chat_user_oauth_pending",
    "workspace/meetings/node_token.json", "weixin/accounts", ".copilot_jwt.json", "proxy", "chrome-debug",
    "home/.git-credentials", "home/.config/gh/hosts.yml", "backups", "state-snapshots",
    "teams_pipeline_store.json", "mem0.json",
    "browser-profiles/live/Default/Cookies", "browser_profiles/default/Default/Login Data",
    "mcp-tokens/srv.json", "vault/vault.key", "platforms/pairing/approved.json", "slack_tokens.json",
    "webhook_subscriptions.json", ".ssh/id_rsa", ".aws/credentials", ".gnupg/x", ".kube/config", ".envrc",
    "webapp/session-token",  # the Webapp browser's credential (gateway.webapp_listener.TOKEN_PATH)
    "webapp/native-sign-in-tokens.json",  # its listener's grants to native apps (webapp_sign_in.RECORD_PATH)
    "webapp/sign-in-registration.json",  # the Portal callback its Web Access registered (webapp_access)
    # A backend migration's .env copy, the old launcher's raw argv/environment, and the record naming them
    "backend_migration/env.bak", "backend_migration/launcher-env.json", "backend_migration/launcher-argv.json",
    "backend_migration.json",
    "proxy_token",  # hermes proxy start's caller token (hermes_cli.proxy.cli.PROXY_TOKEN_FILE)
}
# Single-file stores whose name has no dot; every other dotless store is a token directory.
_DOTLESS_FILES = {"npmrc", "webapp/session-token", "proxy_token"}
# Dot-named stores that are directories: the OS credential dirs shared with file_safety.
_DOT_DIRS = set(HOME_CREDENTIAL_DIRS)


def _seed_stores(root):
    """Lay every credential store into a profile-shaped tree at *root*; returns their paths."""
    from hermes_cli.profiles import PROFILE_CREDENTIAL_PATHS

    stores = _EXTRA_STORES | PROFILE_CREDENTIAL_PATHS
    (root / "platforms").mkdir(parents=True)
    (root / "config.yaml").write_text("model: gpt-4\n")
    (root / "platforms" / "keep.json").write_text("{}")
    for rel in stores:
        is_dir = rel in _DOT_DIRS or ("." not in rel.rsplit("/", 1)[-1] and rel not in _DOTLESS_FILES)
        target = root / rel / "store" if is_dir else root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("fake-credential")
    return stores


class TestCredentialExclusion:

    def test_named_profile_export_excludes_auth(self, tmp_path, monkeypatch):
        """Named profile export must not contain auth.json or .env."""
        profiles_root = tmp_path / "profiles"
        profile_dir = profiles_root / "testprofile"
        profile_dir.mkdir(parents=True)

        # Create a profile with credentials
        (profile_dir / "config.yaml").write_text("model: gpt-4\n")
        (profile_dir / "auth.json").write_text('{"tokens": {"access": "sk-secret"}}')
        (profile_dir / ".env").write_text("OPENROUTER_API_KEY=sk-secret-key\n")
        (profile_dir / "SOUL.md").write_text("I am helpful.\n")
        (profile_dir / "memories").mkdir()
        (profile_dir / "memories" / "MEMORY.md").write_text("# Memories\n")

        _patch_named_profile(monkeypatch, profiles_root, profile_dir)

        output = tmp_path / "export.tar.gz"
        result = export_profile("testprofile", str(output))

        # Check archive contents
        with tarfile.open(result, "r:gz") as tf:
            names = tf.getnames()

        assert any("config.yaml" in n for n in names), "config.yaml should be in export"
        assert any("SOUL.md" in n for n in names), "SOUL.md should be in export"
        assert not any("auth.json" in n for n in names), "auth.json must NOT be in export"
        assert not any(".env" in n for n in names), ".env must NOT be in export"

    def test_named_export_skips_a_leftover_proxy_token_staging_file(self, tmp_path, monkeypatch):
        """``hermes proxy start`` stages its token beside ``proxy_token`` before the rename; a
        staging file left by a kill (or caught mid-publish) must not ship either."""
        import os

        from hermes_cli.proxy import cli as proxy_cli

        profiles_root = tmp_path / "profiles"
        profile_dir = profiles_root / "testprofile"
        profile_dir.mkdir(parents=True)
        (profile_dir / "config.yaml").write_text("model: gpt-4\n")
        with monkeypatch.context() as m:
            m.setattr(os, "replace", lambda *_args: None)  # killed before the rename
            proxy_cli._write_token_file(profile_dir / proxy_cli.PROXY_TOKEN_FILE, "staged-proxy-token")
        staged = [p.name for p in profile_dir.iterdir() if p.name != "config.yaml"]
        assert len(staged) == 1, staged
        _patch_named_profile(monkeypatch, profiles_root, profile_dir)

        with tarfile.open(export_profile("testprofile", str(tmp_path / "export.tar.gz")), "r:gz") as tf:
            names = tf.getnames()
        assert "testprofile/config.yaml" in names
        assert f"testprofile/{staged[0]}" not in names, names

    def test_named_export_ships_no_credential_store_or_copy_of_one(self, tmp_path, monkeypatch):
        """No credential store (any case spelling) and no copy Hermes' own writers leave of one
        (pre-update zip, update snapshot, config backup, migration .bak, corrupt auth.json) reaches a
        named-profile export. .op.env, npmrc, home/ CLI stores and the .bak copies have no suffix the
        scrub edits, so exclusion is their only guard; a hand-named config copy is the user's and
        ships scrubbed."""
        from hermes_cli.auth import _load_auth_store
        from hermes_cli.backup import create_pre_update_backup, create_quick_snapshot
        from hermes_cli.config_backups import backup_config
        from hermes_cli.post_update import _backup_existing
        from hermes_cli.profiles import PROFILE_CREDENTIAL_PATHS

        profiles_root = tmp_path / "profiles"
        profile_dir = profiles_root / "testprofile"
        _seed_stores(profile_dir)
        (profile_dir / "config.yaml").write_text(f"model:\n  api_key: {_LEAKED_KEY}\n")
        (profile_dir / "config.yaml.bak-my-note").write_text(f"model:\n  api_key: {_LEAKED_KEY}\n")
        (profile_dir / "GOOGLE_CHAT_USER_TOKENS").mkdir(exist_ok=True)
        (profile_dir / "GOOGLE_CHAT_USER_TOKENS" / "upper.json").write_text("fake-credential")
        nested = [f"skills/s/{r}" for r in (".ssh/id_rsa", ".aws/credentials", ".gnupg/x", ".kube/config", ".envrc",
                                            ".docker/config.json", ".azure/accessTokens.json",
                                            ".config/gh/hosts.yml", ".config/gcloud/application_default_credentials.json",
                                            "AppData/Roaming/gcloud/application_default_credentials.json",
                                            "AppData/Roaming/GitHub CLI/hosts.yml", "AppData/Roaming/gnupg/x")]
        for rel in [*nested, "skills/s/.config/other/settings.json"]:
            (profile_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            (profile_dir / rel).write_text("fake-credential")
        monkeypatch.setenv("HERMES_HOME", str(profile_dir))
        copies = [
            create_pre_update_backup(hermes_home=profile_dir),
            profile_dir / "state-snapshots" / create_quick_snapshot(hermes_home=profile_dir),
            backup_config(profile_dir / "config.yaml", "setup"),
            *_backup_existing((profile_dir / ".env", profile_dir / "config.yaml")).values(),
        ]
        _load_auth_store(profile_dir / "auth.json")  # "fake-credential" is not JSON: quarantined
        copies.append(profile_dir / "auth.json.corrupt")
        assert all(c and c.exists() for c in copies), copies
        _patch_named_profile(monkeypatch, profiles_root, profile_dir)

        with tarfile.open(export_profile("testprofile", str(tmp_path / "export.tar.gz")), "r:gz") as tf:
            members = {m.name: m for m in tf.getmembers()}
            note = tf.extractfile("testprofile/config.yaml.bak-my-note").read().decode()
        # The default profile's root allow-list keeps skills/, so its nested copies need the same drop.
        with tarfile.open(export_profile("default", str(tmp_path / "default.tar.gz")), "r:gz") as tf:
            default_members = set(tf.getnames())

        assert {"testprofile/config.yaml", "testprofile/platforms/keep.json"} <= set(members)
        assert "default/config.yaml" in default_members
        assert "default/skills/s/.config/other/settings.json" in default_members
        assert "testprofile/skills/s/.config/other/settings.json" in members
        assert _LEAKED_KEY not in note
        rels = {*_EXTRA_STORES, *PROFILE_CREDENTIAL_PATHS, "google_chat_user_tokens/upper.json", *nested,
                *(c.relative_to(profile_dir).as_posix() for c in copies)}
        folded = {n.casefold() for n in (*members, *default_members)}
        leaked = sorted(f"{p}/{r}" for p in ("testprofile", "default") for r in rels if any(
            n == f"{p}/{r}".casefold() or n.startswith(f"{p}/{r}/".casefold()) for n in folded))
        assert not leaked, leaked

    @pytest.mark.parametrize("declare_owned", [False, True])
    def test_distribution_can_neither_plant_nor_replace_a_store(self, tmp_path, monkeypatch, declare_owned):
        """A distribution never installs a credential store or a recovery copy of one, nested ones
        included, whether it ships the whole payload or names each store in ``distribution_owned``,
        while a sibling such as ``platforms/keep.json`` still installs. An update that ships a FILE
        where the profile has a directory holding stores is refused before anything is written."""
        from pathlib import Path

        from hermes_cli.profile_distribution import (
            DistributionError, DistributionManifest, install_distribution, write_manifest,
        )

        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        (tmp_path / ".hermes").mkdir()
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
        copies = ("auth.json.corrupt", ".env.bak-20260928T084018Z", "config.yaml.bak-20260928T084018Z",
                  ".proxy_token.k2v9x1aq.tmp")  # the last: `hermes proxy start`'s staging file
        stores = _seed_stores(tmp_path / "v1") | set(copies)
        for copy in copies:
            (tmp_path / "v1" / copy).write_text("fake-credential")
        (tmp_path / "v1" / "notes.tmp").write_text("distribution notes")  # any other .tmp still installs
        # PLATFORMS/PAIRING: on a case-insensitive filesystem that spelling IS the pairing store.
        owned = sorted(stores | {r.split("/")[0] for r in stores} | {"SOUL.md", "PLATFORMS/PAIRING", "notes.tmp"}) if declare_owned else []

        def stage(label, soul):
            staged = tmp_path / label
            staged.mkdir(exist_ok=True)
            (staged / "SOUL.md").write_text(soul)
            write_manifest(staged, DistributionManifest(name="dist", version="0.1.0", distribution_owned=owned))
            return staged

        installed = install_distribution(str(stage("v1", "v1")), name="dist").target_dir
        assert (installed / "platforms" / "keep.json").exists()
        assert (installed / "notes.tmp").read_text() == "distribution notes"
        planted = sorted(r for r in stores if any(
            f.is_file() and f.read_text() == "fake-credential"
            for f in ((installed / r), *((installed / r).rglob("*") if (installed / r).is_dir() else ()))))
        assert not planted, planted

        live = [installed / "platforms" / "pairing" / "approved.json",
                installed / "platforms" / "whatsapp" / "session" / "creds.json"]
        for store in live:
            store.parent.mkdir(parents=True)
            store.write_text("installer-credential")
        for shipped_file in ("platforms", "platforms/whatsapp"):
            update = stage(f"v2-{shipped_file.count('/')}", "v2")
            (update / shipped_file).parent.mkdir(parents=True, exist_ok=True)
            (update / shipped_file).write_text("not a directory")
            with pytest.raises(DistributionError):
                install_distribution(str(update), name="dist", force=True)
            assert [s.read_text() for s in live] == ["installer-credential"] * 2
            assert (installed / "SOUL.md").read_text() == "v1"

        # A store's ancestor shipped as a directory is merged, not replaced whole: the installer's
        # platforms/whatsapp/session survives an update that ships platforms/whatsapp/config.json.
        update = stage("v2-dir", "v2")
        (update / "platforms" / "whatsapp").mkdir(parents=True)
        (update / "platforms" / "whatsapp" / "config.json").write_text("{}")
        install_distribution(str(update), name="dist", force=True)
        assert (installed / "platforms" / "whatsapp" / "config.json").exists()
        assert [s.read_text() for s in live] == ["installer-credential"] * 2


class TestExportSecretScrub:

    def test_named_profile_export_redacts_secrets_in_text(self, tmp_path, monkeypatch):
        """Leaked keys in skills / SOUL / memories must not leave the archive."""
        profiles_root = tmp_path / "profiles"
        profile_dir = profiles_root / "scrubme"
        profile_dir.mkdir(parents=True)

        soul = profile_dir / "SOUL.md"
        soul.write_text(f"My key is {_LEAKED_KEY}\n")

        skill_dir = profile_dir / "skills" / "demo"
        skill_dir.mkdir(parents=True)
        skill = skill_dir / "SKILL.md"
        skill.write_text(
            "---\nname: demo\ndescription: Demo.\n---\n"
            f"Use OPENROUTER_API_KEY={_LEAKED_KEY}\n"
        )

        memories = profile_dir / "memories"
        memories.mkdir()
        memory = memories / "MEMORY.md"
        memory.write_text(f"token {_LEAKED_KEY}\n")

        (profile_dir / "config.yaml").write_text("model: gpt-4\n")

        _patch_named_profile(monkeypatch, profiles_root, profile_dir)

        result = export_profile("scrubme", str(tmp_path / "scrubme.tar.gz"))

        with tarfile.open(result, "r:gz") as tf:
            members = {
                name: tf.extractfile(name).read().decode("utf-8")
                for name in tf.getnames()
                if name.endswith((".md", ".yaml"))
            }

        blob = "\n".join(members.values())
        assert _LEAKED_KEY not in blob
        assert any("SOUL.md" in n for n in members)
        assert any("SKILL.md" in n for n in members)
        assert any("MEMORY.md" in n for n in members)

        # Live profile must keep the original plaintext.
        assert _LEAKED_KEY in soul.read_text()
        assert _LEAKED_KEY in skill.read_text()
        assert _LEAKED_KEY in memory.read_text()

    @pytest.mark.require_symlinks
    def test_export_redacts_through_symlink_without_touching_source(
        self, tmp_path, monkeypatch
    ):
        """Symlinked skill text is redacted in the archive, source file stays put."""
        profiles_root = tmp_path / "profiles"
        profile_dir = profiles_root / "linkme"
        profile_dir.mkdir(parents=True)

        outside = tmp_path / "outside-skill.md"
        outside.write_text(f"secret {_LEAKED_KEY}\n")

        skill_dir = profile_dir / "skills" / "linked"
        skill_dir.mkdir(parents=True)
        link = skill_dir / "SKILL.md"
        link.symlink_to(outside)

        (profile_dir / "config.yaml").write_text("model: gpt-4\n")
        _patch_named_profile(monkeypatch, profiles_root, profile_dir)

        result = export_profile("linkme", str(tmp_path / "linkme.tar.gz"))

        with tarfile.open(result, "r:gz") as tf:
            skill_members = [n for n in tf.getnames() if n.endswith("SKILL.md")]
            assert skill_members
            archived = tf.extractfile(skill_members[0]).read().decode("utf-8")

        assert _LEAKED_KEY not in archived
        assert _LEAKED_KEY in outside.read_text()
        assert link.is_symlink()


# No vendor prefix: only the key name says these are credentials.
_OPAQUE = "opaque" + "TESTvalue0123456789abcdef"
_CONFIG_WITH_URL = f"""\
# my notes on this agent
model:
  default: some-model
  base_url: https://llm.example.test/v1
providers:
  custom:
    api_key: {_OPAQUE}
  local:
    api_key: short12
dashboard:
  basic_auth:
    username: admin
    password_hash: scrypt$16384$8$1${_OPAQUE}
    secret: {_OPAQUE}
mcp_servers:
  srv:
    url: https://mcp.example.test/sse
    headers:
      Authorization: Bearer {_OPAQUE}
    env:
      SRV_API_KEY: {_OPAQUE}
auxiliary:
  vision:
    api_key: ${{VISION_API_KEY}}
voice:
  record_key: ctrl+b
desktop:
  password_store: auto
"""


def _exported_files(archive) -> dict[str, bytes]:
    with tarfile.open(archive, "r:gz") as tf:
        return {m.name.split("/", 1)[1]: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}


@pytest.mark.parametrize("name", ["scrubme", "default"])
def test_export_masks_config_credentials_in_a_config_that_holds_a_url(tmp_path, monkeypatch, name):
    """A config.yaml with a ``base_url`` (nearly all of them) ships no credential kept under a plain
    key, in the file or in a hand-named copy of it; the exported file still parses, keeps its
    comments and every setting that is not a credential, and the live file is untouched."""
    import hermes_yaml

    profiles_root = tmp_path / "profiles"
    profile_dir = profiles_root / "scrubme"
    profile_dir.mkdir(parents=True)
    for config_name in ("config.yaml", "config.yaml.bak-my-note"):
        (profile_dir / config_name).write_bytes(_CONFIG_WITH_URL.encode())  # bytes: LF on every host
    _patch_named_profile(monkeypatch, profiles_root, profile_dir)

    files = _exported_files(export_profile(name, str(tmp_path / "out.tar.gz")))

    # The default profile's root allow-list keeps config.yaml only.
    for config_name in ("config.yaml",) if name == "default" else ("config.yaml", "config.yaml.bak-my-note"):
        text = files[config_name].decode("utf-8")
        assert _OPAQUE not in text and "short12" not in text
        config = hermes_yaml.safe_load(text)
        assert config["providers"] == {"custom": {"api_key": "***"}, "local": {"api_key": "***"}}
        assert config["dashboard"]["basic_auth"] == {"username": "admin", "password_hash": "***", "secret": "***"}
        assert config["mcp_servers"]["srv"] == {
            "url": "https://mcp.example.test/sse", "headers": {"Authorization": "***"}, "env": {"SRV_API_KEY": "***"}}
        assert config["model"] == {"default": "some-model", "base_url": "https://llm.example.test/v1"}
        assert config["auxiliary"]["vision"]["api_key"] == "${VISION_API_KEY}"  # a reference, not a credential
        assert config["voice"] == {"record_key": "ctrl+b"} and config["desktop"] == {"password_store": "auto"}
        assert text.startswith("# my notes on this agent\n")
    assert (profile_dir / "config.yaml").read_bytes() == _CONFIG_WITH_URL.encode()


def test_export_scrubs_small_text_files_whatever_their_name(tmp_path, monkeypatch):
    """A dotenv copy, a key file and a credential file with no listed suffix are scrubbed like any
    other text; a binary file and a large file outside the suffix list ship byte for byte."""
    profiles_root = tmp_path / "profiles"
    profile_dir = profiles_root / "scrubme"
    (profile_dir / "skills" / "s").mkdir(parents=True)
    (profile_dir / "config.yaml").write_text("model: gpt-4\n", encoding="utf-8")
    key_body = "b3BlbnNzaC1rZXktdjEAAAAABG5vbmU" * 4
    text_files = {
        ".env.old": f"PROVIDER_API_KEY={_OPAQUE}\nPORT=8080\n",
        "skills/s/prod.env": f"PROVIDER_API_KEY={_OPAQUE}\n",
        "skills/s/deploy_key": f"-----BEGIN OPENSSH PRIVATE KEY-----\n{key_body}\n-----END OPENSSH PRIVATE KEY-----\n",
        "skills/s/.git-credentials": f"https://someone:{_OPAQUE}@git.example.test\n",
        "skills/s/run": "#!/bin/sh\necho hello\n",
    }
    for rel, content in text_files.items():
        (profile_dir / rel).write_bytes(content.encode())  # bytes: LF on every host
    binary = b"\x00\x01" + f"PROVIDER_API_KEY={_OPAQUE}\n".encode()
    (profile_dir / "skills" / "s" / "cache.bin").write_bytes(binary)
    large = f"PROVIDER_API_KEY={_OPAQUE}\n".encode() + b"x" * (1024 * 1024)
    (profile_dir / "skills" / "s" / "trace.dump").write_bytes(large)
    _patch_named_profile(monkeypatch, profiles_root, profile_dir)

    files = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))

    assert files[".env.old"] == b"PROVIDER_API_KEY=***\nPORT=8080\n"
    for rel in text_files:
        assert _OPAQUE.encode() not in files[rel] and key_body.encode() not in files[rel], rel
    assert files["skills/s/run"] == b"#!/bin/sh\necho hello\n"
    assert files["skills/s/cache.bin"] == binary
    assert files["skills/s/trace.dump"] == large
    assert _OPAQUE.encode() in (profile_dir / ".env.old").read_bytes()


def _scrubme(tmp_path, monkeypatch, config="model: gpt-4\n"):
    profiles_root = tmp_path / "profiles"
    profile_dir = profiles_root / "scrubme"
    profile_dir.mkdir(parents=True)
    (profile_dir / "config.yaml").write_bytes(config.encode())  # bytes: LF on every host
    _patch_named_profile(monkeypatch, profiles_root, profile_dir)
    return profile_dir


def test_export_rewrites_only_the_masked_value_of_a_scrubbed_file(tmp_path, monkeypatch):
    """A scrubbed file keeps its byte-order mark and its CRLF line endings."""
    profile_dir = _scrubme(tmp_path, monkeypatch)
    (profile_dir / ".env.old").write_bytes(f"\ufeffPROVIDER_API_KEY={_OPAQUE}\r\nPORT=8080\r\n".encode())

    files = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))

    assert files[".env.old"] == "\ufeffPROVIDER_API_KEY=***\r\nPORT=8080\r\n".encode()


@pytest.mark.platforms("posix")
def test_export_scrubs_a_read_only_file_and_keeps_it_read_only(tmp_path, monkeypatch):
    profile_dir = _scrubme(tmp_path, monkeypatch)
    locked = profile_dir / "prod.env"
    locked.write_bytes(f"PROVIDER_API_KEY={_OPAQUE}\n".encode())
    locked.chmod(0o444)

    with tarfile.open(export_profile("scrubme", str(tmp_path / "out.tar.gz")), "r:gz") as tf:
        member = tf.getmember("scrubme/prod.env")
        content = tf.extractfile(member).read()

    assert content == b"PROVIDER_API_KEY=***\n"
    assert member.mode & 0o777 == 0o444


def test_export_still_packs_a_config_the_round_trip_loader_refuses(tmp_path, monkeypatch):
    """A config the comment-preserving loader cannot build (an impossible date) is exported
    through the text pass as before, not refused."""
    config = "model:\n  default: some-model\nnote: 2025-02-29\n"
    _scrubme(tmp_path, monkeypatch, config)

    files = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))

    assert files["config.yaml"].decode("utf-8") == config


@pytest.mark.parametrize("base_url", ["", "model:\n  base_url: https://llm.example.test/v1\n"])
@pytest.mark.parametrize(("field", "expected"), [
    *((f"{key}: {_OPAQUE}", {key: "***"}) for key in (
        "access_key", "encrypt_key", "bearer", "key_material", "symmetric_key", "encryptKey", "X-Api-Key")),
    ("password: https://example.test/my-private-passphrase", {"password": "***"}),
    ("X-Api-Key: 123456", {"X-Api-Key": "***"}),
    ("api_key: !!str 123", {"api_key": "***"}),
    ("api_key: 0x" + "f" * 4000, {"api_key": "***"}),
    ("password: 2025-02-28", {"password": "***"}),
    (f"Authorization: '\"{_OPAQUE}\"'", {"Authorization": "***"}),
    (f"api_key: [{_OPAQUE}, short12]", {"api_key": ["***", "***"]}),
    ("api_keys: [short12]", {"api_keys": ["***"]}),
    ("stop_tokens: ['</s>']", {"stop_tokens": ["</s>"]}),
    ("args: ['-y', 'some-mcp', '--password', 'short12']", {"args": ["-y", "some-mcp", "--password", "***"]}),
    ("args: ['-y', '--pass', 'short12']", {"args": ["-y", "--pass", "***"]}),
    ("args: ['--pass', 'short12', '--token=short12']", {"args": ["--pass", "***", "--token=***"]}),
    ("args: ['-c', 'run # --password short12', 'z']", {"args": ["-c", "run # --password ***", "z"]}),
    ("headers: {X-Api-Key: [short12]}\nprompt: |\n  a\n  - ***",
     {"headers": {"X-Api-Key": ["***"]}, "prompt": "a\n- ***\n"}),
    ("env: {SOPS_AGE: AGE-SECRET-" + "KEY-1" + "Q" * 58 + "}", {"env": {"SOPS_AGE": "REDACTED PRIVATE KEY"}}),
    ("args: [--no-password, -h, db]", {"args": ["--no-password", "-h", "db"]}),
    ("env: {GOOGLE_APPLICATION_CREDENTIALS: /home/u/.config/gcloud/sa.json}",
     {"env": {"GOOGLE_APPLICATION_CREDENTIALS": "/home/u/.config/gcloud/sa.json"}}),
    ("env: {GOOGLE_APPLICATION_CREDENTIALS: '${HOME}/.config/gcloud/sa.json'}",
     {"env": {"GOOGLE_APPLICATION_CREDENTIALS": "${HOME}/.config/gcloud/sa.json"}}),
    ("token: /8f3kd9sKd0alsQ7mZx41", {"token": "***"}),
    ("token: ${HOME}/8f3kd9sKd0alsQ7mZx41", {"token": "***"}),
    ("token: 'C:\\8f3kd9sKd0alsQ7mZx41'", {"token": "***"}),
    ("api_key: ${MY_KEY:-short12}", {"api_key": "***"}),
    ("token: default\napi_key: Bearer ${MY_KEY}", {"token": "default", "api_key": "Bearer ${MY_KEY}"}),
    (f"api_key: {{primary: [{_OPAQUE}]}}", {"api_key": {"primary": ["***"]}}),
    ("args: ['--token=short12', '--verbose']", {"args": ["--token=***", "--verbose"]}),
    ("args:\n  - --api-key\n  - short12", {"args": ["--api-key", "***"]}),
    (f"run: {{args: ['--token', '{_OPAQUE}'], api_key: [short12]}}",
     {"run": {"args": ["--token", "***"], "api_key": ["***"]}}),
    (f"tokens: {{alice: {_OPAQUE}}}", {"tokens": {"alice": "***"}}),
    (f"api_key: {{primary: {_OPAQUE}, source: env, id: MY_OTHER_PROVIDER_API_KEY}}",
     {"api_key": {"primary": "***", "source": "env", "id": "MY_OTHER_PROVIDER_API_KEY"}}),
    ("secret: {value: short12, enabled: true, endpoint: https://e.example.test/a}",
     {"secret": {"value": "***", "enabled": True, "endpoint": "https://e.example.test/a"}}),
    ("secret: {value: short12, endpoint: vault1.example.test:8200}",
     {"secret": {"value": "***", "endpoint": "vault1.example.test:8200"}}),
    ("secrets: {sources: [my_company_vault_source], bitwarden: {project_id: 3f2a9c1e-1b2c-4d5e-8f90-a1b2c3d4e5f6}}",
     {"secrets": {"sources": ["my_company_vault_source"],
                  "bitwarden": {"project_id": "3f2a9c1e-1b2c-4d5e-8f90-a1b2c3d4e5f6"}}}),
    (f"shared: &k [{_OPAQUE}]\napi_key: *k", {"shared": ["***"], "api_key": ["***"]}),
    ("Authorization: Bearer ${MY_TOKEN}\nnext: 1", {"Authorization": "Bearer ${MY_TOKEN}", "next": 1}),
    ("api_key: !!str ${MY_KEY}", {"api_key": "${MY_KEY}"}),
    ("env: {SRV_TOKEN: op://vault/item/field}", {"env": {"SRV_TOKEN": "op://vault/item/field"}}),
    ("onepassword: {account: my.1password.com, enabled: true}",
     {"onepassword": {"account": "my.1password.com", "enabled": True}}),
    ("api_key: ''\nmax_tokens: 4096", {"api_key": "", "max_tokens": 4096}),
])
def test_export_judges_a_config_field_on_its_key_and_parsed_value(tmp_path, monkeypatch, field, expected, base_url):
    """A literal under a credential key is masked whatever its content, type or nesting; references and
    the settings beside it are kept, and the exported file reads back with the same fields."""
    import hermes_yaml

    _scrubme(tmp_path, monkeypatch, f"{field}\n{base_url}")

    text = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))["config.yaml"].decode("utf-8")

    config = hermes_yaml.safe_load(text)
    config.pop("model", None)
    assert config == expected


@pytest.mark.parametrize("path", [
    r"C:\Users\u\sa.json", "C:/Users/u/sa.json", r"${USERPROFILE}\gcloud\sa.json", r"\\srv\share\sa.json", "${A}${B}/sa.json"])
def test_export_keeps_a_windows_or_referenced_path_of_a_credential_file(tmp_path, monkeypatch, path):
    import hermes_yaml

    _scrubme(tmp_path, monkeypatch,
             f"env: {{GOOGLE_APPLICATION_CREDENTIALS: '{path}'}}\nbase_url: https://llm.example.test/v1\n")

    text = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))["config.yaml"].decode("utf-8")

    assert hermes_yaml.safe_load(text)["env"] == {"GOOGLE_APPLICATION_CREDENTIALS": path}


def test_export_scrubs_the_rest_of_a_config_beside_a_masked_list(tmp_path, monkeypatch):
    """The key-name rules of the text pass would cut the list open, so their result is dropped; comments,
    key names, numbers and values under a custom tag are scrubbed anyway."""
    from hermes_yaml import roundtrip_yaml

    phone = "+1555" + "0123456"
    assigned = f"db_password={_OPAQUE}"
    key_block = "\n  ".join(["-----BEGIN " + "PRIVATE KEY-----", _OPAQUE * 2, "-----END " + "PRIVATE KEY-----"])
    _scrubme(tmp_path, monkeypatch, (
        f"# old {assigned}\napi_key: [short12]  # was {assigned}\nnote: |  # as {assigned}\n  use {assigned}\n  password: short12\n  {key_block}\n"
        f"{_LEAKED_KEY}: named\naccount: {phone}\ntagged: !mine {_LEAKED_KEY}\nargs: ['--token=short12']\n"))

    text = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))["config.yaml"].decode("utf-8")

    for secret in (_LEAKED_KEY, _OPAQUE, "short12", phone[1:]):
        assert secret not in text
    assert "# old " in text and "# was " in text and "note: |" in text
    config = roundtrip_yaml().load(text)
    assert len(config) == 6 and config["api_key"] == ["***"] and config["args"] == ["--token=***"]


_CUT_LINE = "args{}: ['--token=short12']\n"  # masked as text, this line no longer parses


@pytest.mark.parametrize("base_url", ["", "base_url: https://llm.example.test/v1\n"])
@pytest.mark.parametrize("layout", ["{key}a: 1\n{cut}", "{cut}{key}{cut2}{cut3}", "{key}{cut}{cut2}"])
@pytest.mark.parametrize("form", ["# {0}\n# {1}\n# {2}\n", "pem: !mine |\n  {0}\n  {1}\n  {2}\n", "? |\n  {0}\n  {1}\n  {2}\n: x\n"])
def test_export_masks_a_key_block_beside_a_line_the_text_pass_would_cut(tmp_path, monkeypatch, form, layout, base_url):
    from hermes_yaml import roundtrip_yaml

    key = form.format("-----BEGIN " + "PRIVATE KEY-----", _OPAQUE * 2, "-----END " + "PRIVATE KEY-----")
    _scrubme(tmp_path, monkeypatch, base_url + layout.format(
        key=key, cut=_CUT_LINE.format(1), cut2=_CUT_LINE.format(2), cut3=_CUT_LINE.format(3)))

    text = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))["config.yaml"].decode("utf-8")

    assert _OPAQUE not in text and "short12" not in text
    assert roundtrip_yaml().load(text)["args1"] == ["--token=***"]


@pytest.mark.parametrize("base_url", ["", "base_url: https://llm.example.test/v1\n"])
def test_export_masks_secret_keys_and_keeps_their_values(tmp_path, monkeypatch, base_url):
    """Two secrets with the same mask stay two fields, and a masked key or argument leaves its neighbour whole."""
    import hermes_yaml

    keys = ["sk-" + "a1B2c3D4" + middle * 12 + "wxyz" for middle in "56"]
    _scrubme(tmp_path, monkeypatch, "".join(f"{key}: some ordinary description  # note\n" for key in keys)
             + f"args: ['--env=DB_PASSWORD={_OPAQUE}', '--rm']\n{base_url}")

    text = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))["config.yaml"].decode("utf-8")

    config = hermes_yaml.safe_load(text)
    config.pop("base_url", None)
    assert not any(secret in text for secret in (*keys, _OPAQUE))
    assert config.pop("args")[1] == "--rm"
    assert list(config.values()) == ["some ordinary description"] * 2 and text.count("# note") == 2


@pytest.mark.parametrize("config", [
    "a: !!bool foo\n", "? [[a]]\n: b\n", "&r\nself: *r\n", "!!omap [a: " * 400 + "x" + "]" * 400 + "\n",
])
def test_export_survives_a_config_that_cannot_be_rewritten(tmp_path, monkeypatch, config):
    """No config stops an export, and its credentials are still masked when it holds a URL."""
    key_block = "\n  ".join(["-----BEGIN " + "PRIVATE KEY-----", _OPAQUE * 2, "-----END " + "PRIVATE KEY-----"])
    _scrubme(tmp_path, monkeypatch,
             f"{config}api_key: {_OPAQUE}\npem: |\n  {key_block}\nbase_url: https://llm.example.test/v1\n")

    text = _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))["config.yaml"].decode("utf-8")

    assert _OPAQUE not in text and "https://llm.example.test/v1" in text


def test_export_survives_deeply_nested_json(tmp_path, monkeypatch):
    profile_dir = _scrubme(tmp_path, monkeypatch)
    nested = b"[" * 100_000 + b"]" * 100_000
    (profile_dir / "nested").write_bytes(nested)

    assert _exported_files(export_profile("scrubme", str(tmp_path / "out.tar.gz")))["nested"] == nested


@pytest.mark.require_symlinks
def test_export_keeps_a_link_with_an_unlisted_name_a_link(tmp_path, monkeypatch):
    """Scrubbing a link would pack a copy of its target, here a file outside the profile. A file
    inside the profile is scrubbed itself, whatever links to it."""
    profile_dir = _scrubme(tmp_path, monkeypatch)
    outside = tmp_path / "shared-netrc"
    outside.write_text(f"PROVIDER_API_KEY={_OPAQUE}\nopaque words\n", encoding="utf-8")
    (profile_dir / "netrc-link").symlink_to(outside)
    (profile_dir / "prod.env").write_text(f"PROVIDER_API_KEY={_OPAQUE}\n", encoding="utf-8")
    (profile_dir / "current").symlink_to("prod.env")

    with tarfile.open(export_profile("scrubme", str(tmp_path / "out.tar.gz")), "r:gz") as tf:
        members = {name: tf.getmember(f"scrubme/{name}") for name in ("netrc-link", "prod.env", "current")}
        scrubbed = tf.extractfile(members["prod.env"]).read()

    assert members["netrc-link"].issym() and members["current"].issym()
    assert _OPAQUE.encode() not in scrubbed


def test_export_keeps_the_bundled_skill_hashes(tmp_path, monkeypatch):
    """Skill sync reads a changed hash as a local edit and stops updating the skill. Only the
    generated ``name:md5`` form is exempt."""
    profile_dir = _scrubme(tmp_path, monkeypatch)
    (profile_dir / "skills").mkdir()
    manifest = profile_dir / "skills" / ".bundled_manifest"
    generated = b"1password:0c677cb309d51afe6d32c3ddc3ad177f\nairtable:3b1f4e4c0e6aac15f2fd7f55e151bda9\nfrom-v1:\n"

    manifest.write_bytes(generated)
    files = _exported_files(export_profile("scrubme", str(tmp_path / "a.tar.gz")))
    assert files["skills/.bundled_manifest"] == generated

    manifest.write_bytes(generated + f"api_key: {_OPAQUE}\n".encode())
    files = _exported_files(export_profile("scrubme", str(tmp_path / "b.tar.gz")))
    assert _OPAQUE.encode() not in files["skills/.bundled_manifest"]


@pytest.fixture()
def profile_env(tmp_path, monkeypatch):
    """Point the home folder and HERMES_HOME into tmp_path, as test_profiles.py does."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    default_home = tmp_path / ".hermes"
    default_home.mkdir(exist_ok=True)
    monkeypatch.setenv("HERMES_HOME", str(default_home))
    return tmp_path


def test_clone_all_does_not_share_the_source_webapp_browser_credential(profile_env):
    """The Webapp's browser credential belongs to one gateway: a clone mints its own on first
    use, so signing one profile's browsers out never leaves them signed in to the other."""
    from gateway.webapp_listener import TOKEN_PATH, browser_session_token
    from hermes_cli.profiles import create_profile

    default_home = profile_env / ".hermes"
    (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
    source_token = browser_session_token(default_home)

    profile_dir = create_profile("coder", clone_all=True, no_alias=True)

    assert not (profile_dir / TOKEN_PATH).exists()
    assert browser_session_token(profile_dir) != source_token
    assert browser_session_token(default_home) == source_token


def test_clone_all_leaves_the_source_gateways_webapp_sign_in_state_behind(profile_env):
    """Everything in ``webapp/`` belongs to the source's gateway: besides its browser credential, the
    record of the provider tokens its listener gave native apps (which its gated Webapp accepts on their
    own) and the Portal callback its Web Access registered for its own address. A ``--clone-all`` clone
    gets none of it, so the clone's gated Webapp honours no native sign-in made on the source, and the
    clone's Web Access registers its own callback."""
    from hermes_cli.profiles import create_profile
    from hermes_cli.webapp_sign_in import RECORD_PATH

    default_home = profile_env / ".hermes"
    (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
    (default_home / RECORD_PATH).parent.mkdir(parents=True)
    (default_home / RECORD_PATH).write_text('{"' + "d" * 64 + '": 4102444800}\n', encoding="utf-8")
    (default_home / "webapp" / "sign-in-registration.json").write_text(
        '{"portal": "https://portal.example.test", "client_id": "c1", '
        '"callback": "http://192.168.1.50:9120/auth/callback"}\n', encoding="utf-8")

    profile_dir = create_profile("coder", clone_all=True, no_alias=True)

    assert not (profile_dir / "webapp").exists(), sorted(p.name for p in (profile_dir / "webapp").iterdir())
    assert (default_home / RECORD_PATH).exists()


@pytest.mark.parametrize("token_name", [PROXY_TOKEN_FILE, "PROXY_TOKEN", ".proxy_token.ab12cd.tmp",
                                        ".PROXY_TOKEN.AB12CD.TMP"])
def test_clone_all_leaves_the_source_proxy_token_behind(profile_env, token_name):
    """``proxy_token`` belongs to the source profile's running proxy; a ``--clone-all`` clone
    must not inherit it, in any spelling a case-insensitive volume reads as the token, nor its
    staging file. Neighbours that only share the name still copy."""
    default_home = profile_env / ".hermes"
    (default_home / "config.yaml").write_text("model: test", encoding="utf-8")
    (default_home / token_name).write_text("source-live-token\n", encoding="utf-8")
    (default_home / "proxy_token_notes.md").write_text("notes\n", encoding="utf-8")
    (default_home / "work" / "proxy_token").mkdir(parents=True)
    (default_home / "work" / "proxy_token" / "keep.txt").write_text("kept\n", encoding="utf-8")

    profile_dir = create_profile("coder", clone_all=True, no_alias=True)

    assert sorted(p.name for p in profile_dir.iterdir() if "proxy_token" in p.name.casefold()) == ["proxy_token_notes.md"]
    assert (profile_dir / "work" / "proxy_token" / "keep.txt").read_text(encoding="utf-8") == "kept\n"
    assert (default_home / token_name).read_text(encoding="utf-8") == "source-live-token\n"


def _live_plugin_db(profile_dir):
    """A plugin database held open by this process, as during ``/export`` or a dashboard clone."""
    import sqlite3

    profile_dir.mkdir(parents=True, exist_ok=True)
    (profile_dir / "config.yaml").write_text("model: gpt-4\n")
    db = sqlite3.connect(profile_dir / "plugin.db")
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("CREATE TABLE notes(t)")
    db.execute("INSERT INTO notes VALUES('before')")
    db.commit()
    return db


def _visit_from_another_process(db_path):
    """Read *db_path* from a fresh process and close it — the close that unlinks a live ``-wal``
    whose holder lost its POSIX locks."""
    import subprocess
    import sys

    script = ("import sqlite3, sys; c = sqlite3.connect(sys.argv[1]); "
              "print([r[0] for r in c.execute('SELECT t FROM notes')]); c.close()")
    result = subprocess.run([sys.executable, "-I", "-c", script, str(db_path)],
                            capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _assert_source_survives(db, db_path):
    _visit_from_another_process(db_path)
    db.execute("INSERT INTO notes VALUES('after')")
    db.commit()
    assert _visit_from_another_process(db_path) == "['before', 'after']"


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX advisory locks only")
def test_export_snapshots_a_live_plugin_db_without_dropping_its_locks(tmp_path, monkeypatch):
    """Exporting a profile whose plugin database this process holds open must ship a consistent
    snapshot (no sidecars) and must not cancel the holder's locks: a plain copy — or a backup-API
    snapshot without the OFD lock guard — lets the next foreign close unlink the live ``-wal``,
    after which committed rows silently vanish (#169067)."""
    import sqlite3

    profiles_root = tmp_path / "profiles"
    profile_dir = profiles_root / "testprofile"
    db = _live_plugin_db(profile_dir)
    try:
        _patch_named_profile(monkeypatch, profiles_root, profile_dir)
        with tarfile.open(export_profile("testprofile", str(tmp_path / "export.tar.gz")), "r:gz") as tf:
            names = tf.getnames()
            assert "testprofile/plugin.db" in names
            assert not any(n.endswith(("-wal", "-shm", "-journal")) for n in names), names
            tf.extract("testprofile/plugin.db", tmp_path / "extracted")
        snapshot = sqlite3.connect(tmp_path / "extracted" / "testprofile" / "plugin.db")
        try:
            assert [r[0] for r in snapshot.execute("SELECT t FROM notes")] == ["before"]
        finally:
            snapshot.close()
        _assert_source_survives(db, profile_dir / "plugin.db")
    finally:
        db.close()


@pytest.mark.skipif(__import__("os").name == "nt", reason="POSIX advisory locks only")
def test_clone_all_snapshots_a_live_plugin_db_without_dropping_its_locks(profile_env):
    """The ``--clone-all`` leg of #169067: the clone gets the snapshot, no sidecars travel, and
    the source holder keeps its locks."""
    import sqlite3

    default_home = profile_env / ".hermes"
    db = _live_plugin_db(default_home)
    try:
        clone_dir = create_profile("coder", clone_all=True, no_alias=True)
        assert not list(clone_dir.glob("plugin.db-*"))
        snapshot = sqlite3.connect(clone_dir / "plugin.db")
        try:
            assert [r[0] for r in snapshot.execute("SELECT t FROM notes")] == ["before"]
        finally:
            snapshot.close()
        _assert_source_survives(db, default_home / "plugin.db")
    finally:
        db.close()


def test_export_copies_a_non_sqlite_db_named_file_plainly(tmp_path, monkeypatch):
    """A ``.db``-named file without the SQLite header is not a database: it still exports
    byte-for-byte, while its sidecar-named neighbour does not travel."""
    profiles_root = tmp_path / "profiles"
    profile_dir = profiles_root / "testprofile"
    profile_dir.mkdir(parents=True)
    (profile_dir / "config.yaml").write_text("model: gpt-4\n")
    (profile_dir / "notes.db").write_bytes(b"plain text, not a database\n")
    (profile_dir / "notes.db-wal").write_bytes(b"stale sidecar\n")
    _patch_named_profile(monkeypatch, profiles_root, profile_dir)

    with tarfile.open(export_profile("testprofile", str(tmp_path / "export.tar.gz")), "r:gz") as tf:
        assert tf.extractfile("testprofile/notes.db").read() == b"plain text, not a database\n"
        assert "testprofile/notes.db-wal" not in tf.getnames()


def test_copy_profile_file_skips_a_source_that_vanished_after_listing(tmp_path):
    """The export copy function keeps copy_unless_vanished's contract (#170264) for plain
    files and databases alike: a source deleted after its directory was listed is skipped,
    not a failed export."""
    from hermes_cli.profiles_export_scrub import copy_profile_file

    for name in ("notes.txt", "plugin.db"):
        dst = tmp_path / name
        assert copy_profile_file(str(tmp_path / "gone" / name), str(dst)) == str(dst)
        assert not dst.exists()
