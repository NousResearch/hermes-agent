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
                                            ".config/gh/hosts.yml", ".config/gcloud/application_default_credentials.json")]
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
