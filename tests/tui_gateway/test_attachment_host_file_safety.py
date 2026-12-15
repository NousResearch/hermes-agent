"""``file.attach`` must not move host credentials into ``attachments/`` (a container-mounted cache dir
that sits outside the ``@file:`` read denylist) nor stream special files into it."""

import os
import sys
import types

import pytest

from tui_gateway import server


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".ssh").mkdir(parents=True)
    (home / ".aws").mkdir()
    hermes = tmp_path / "hermes"
    hermes.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    monkeypatch.setattr(server, "_hermes_home", hermes)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = {"cwd": str(workspace), "profile_home": str(tmp_path / "profile")}

    def stage(path, **kw):
        fake_cli = types.ModuleType("cli")
        fake_cli._detect_file_drop = lambda raw: None
        fake_cli._split_path_input = lambda raw: (raw, "")
        fake_cli._resolve_attachment_path = lambda raw: path
        monkeypatch.setitem(sys.modules, "cli", fake_cli)
        return server._stage_session_file_attachment(
            session, raw_path=str(path), data_url="", name="", **kw)

    return types.SimpleNamespace(home=home, hermes=hermes, stage=stage, session=session, tmp=tmp_path, attachments=tmp_path / "profile" / "attachments")


def _stage_with_raw(env, monkeypatch, raw, **kw):
    """Stage *raw* through a real-looking ``cli`` resolver that must never be reached for NT paths."""
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda r: pytest.fail("resolved before the NT-namespace check")
    fake_cli._split_path_input = lambda r: (r, "")
    fake_cli._resolve_attachment_path = lambda r: pytest.fail("resolved before the NT-namespace check")
    monkeypatch.setitem(sys.modules, "cli", fake_cli)
    return server._stage_session_file_attachment(env.session, raw_path=raw, data_url="", name="", **kw)


def _no_copy(env):
    return not env.attachments.exists() or not any(env.attachments.iterdir())


@pytest.mark.parametrize("rel", [".ssh/id_rsa", ".ssh/id_ed25519", ".aws/credentials", ".ssh/anything"])
@pytest.mark.parametrize("cap", [None, 1024])
def test_home_credential_files_are_not_copied_into_attachments(env, rel, cap):
    secret = env.home / rel
    secret.write_text("PRIVATE KEY MATERIAL", encoding="utf-8")
    with pytest.raises(ValueError, match="credential"):
        env.stage(secret, max_bytes=cap)
    assert _no_copy(env)


@pytest.mark.parametrize("name", [".env", "auth.json"])
def test_hermes_credential_files_are_not_copied_into_attachments(env, name):
    secret = env.hermes / name
    secret.write_text("TOKEN=abc", encoding="utf-8")
    with pytest.raises(ValueError, match="credential"):
        env.stage(secret)
    assert _no_copy(env)


def test_project_env_file_anywhere_is_not_copied(env, tmp_path):
    secret = tmp_path / "elsewhere" / ".env"
    secret.parent.mkdir()
    secret.write_text("K=v", encoding="utf-8")
    with pytest.raises(ValueError, match="credential"):
        env.stage(secret)
    assert _no_copy(env)


def test_symlink_to_credential_is_refused(env, tmp_path):
    secret = env.home / ".ssh" / "id_rsa"
    secret.write_text("PRIVATE", encoding="utf-8")
    link = tmp_path / "elsewhere" / "innocent.txt"
    link.parent.mkdir()
    link.symlink_to(secret)
    with pytest.raises(ValueError, match="credential"):
        env.stage(link)
    assert _no_copy(env)


def test_ordinary_outside_file_is_still_copied(env, tmp_path):
    source = tmp_path / "downloads" / "report.txt"
    source.parent.mkdir()
    source.write_bytes(b"hello")
    stored, uploaded = env.stage(source)
    assert uploaded and stored.read_bytes() == b"hello"


def test_staged_browser_upload_in_profile_is_not_credential_checked(env):
    # A receipt-resolved upload lives under the profile home's uploads/, which is not a denied dir.
    src = env.hermes / "uploads" / "a" / "notes.txt"
    src.parent.mkdir(parents=True)
    src.write_bytes(b"x")
    stored, uploaded = env.stage(src, staged=True, max_bytes=100)
    assert uploaded and stored.read_bytes() == b"x"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFOs")
@pytest.mark.parametrize("cap", [None, 1024])
def test_fifo_raced_into_the_resolved_path_is_refused_without_blocking(env, tmp_path, cap):
    """``_resolve_attachment_path`` uses ``is_file()``, but the path can be swapped for a FIFO afterwards:
    the open must not block and the descriptor's ``fstat`` must veto it."""
    fifo = tmp_path / "downloads" / "pipe.txt"
    fifo.parent.mkdir()
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        env.stage(fifo, max_bytes=cap)
    assert _no_copy(env)


@pytest.mark.parametrize("path", ["/dev/zero", "/dev/stdin", "/proc/self/environ"])
def test_blocked_device_paths_are_refused_before_open(path):
    if not os.path.exists(path):
        pytest.skip("not on this platform")
    with pytest.raises(ValueError, match="device or process"):
        server._open_attachment_source(__import__("pathlib").Path(path))


def test_session_profile_home_credentials_are_refused_even_when_hermes_home_differs(env):
    """``session['profile_home']`` is the profile the attachment lands in; its credentials are refused even
    though the ambient ``HERMES_HOME`` names another profile."""
    profile = env.tmp / "profile"
    (profile / "vault").mkdir(parents=True)
    assert os.environ["HERMES_HOME"] != str(profile)
    for rel in ("auth.json", ".env", "vault/secret.txt"):
        secret = profile / rel
        secret.write_text("TOKEN=abc", encoding="utf-8")
        with pytest.raises(ValueError):
            env.stage(secret)
    assert _no_copy(env)


def test_a_confined_session_cannot_copy_another_profiles_home(env, monkeypatch):
    root = env.tmp / "root"
    own, sibling = root / "profiles" / "own", root / "profiles" / "sibling"
    own.mkdir(parents=True)
    sibling.mkdir(parents=True)
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    env.session["attachment_own_home"] = str(own)
    secret = sibling / "notes.txt"
    secret.write_text("sibling memory", encoding="utf-8")
    with pytest.raises(ValueError, match="another Hermes profile"):
        env.stage(secret)
    assert _no_copy(env)


@pytest.mark.parametrize("raw", [
    r"\??\UNC\attacker\share\x.txt", r"\\?\UNC\attacker\share\x.txt",
    r"\\.\pipe\x", "//?/UNC/attacker/share/x.txt"])
def test_nt_namespace_paths_are_refused_before_any_resolution(env, monkeypatch, raw):
    with pytest.raises(ValueError, match="NT/device namespace"):
        _stage_with_raw(env, monkeypatch, raw)


def test_nt_namespace_path_with_a_trailing_remainder_is_refused(env, monkeypatch):
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda r: pytest.fail("resolved before the NT-namespace check")
    fake_cli._split_path_input = lambda r: (r"\\?\UNC\attacker\share\x.txt", "rest")
    fake_cli._resolve_attachment_path = lambda r: pytest.fail("resolved")
    monkeypatch.setitem(sys.modules, "cli", fake_cli)
    with pytest.raises(ValueError, match="NT/device namespace"):
        server._stage_session_file_attachment(env.session, raw_path="innocent", data_url="", name="")


def test_explicit_data_url_never_resolves_the_host_path(env, monkeypatch, tmp_path):
    host_file = tmp_path / "downloads" / "report.txt"
    host_file.parent.mkdir()
    host_file.write_bytes(b"HOST FILE")
    import base64
    url = "data:text/plain;base64," + base64.b64encode(b"client bytes").decode()
    fake_cli = types.ModuleType("cli")
    fake_cli._detect_file_drop = lambda r: pytest.fail("host path resolved despite data_url")
    fake_cli._split_path_input = lambda r: (r, "")
    fake_cli._resolve_attachment_path = lambda r: pytest.fail("host path resolved despite data_url")
    monkeypatch.setitem(sys.modules, "cli", fake_cli)
    stored, uploaded = server._stage_session_file_attachment(
        env.session, raw_path=str(host_file), data_url=url, name="")
    assert uploaded and stored.read_bytes() == b"client bytes" and stored.name == "report.txt"


def test_local_drive_spelling_is_applied_to_the_resolved_path(env, monkeypatch):
    """Extended-length drive and loopback admin-share spellings are normalised before the credential check."""
    from agent import file_safety
    secret = env.home / ".ssh" / "id_rsa"
    secret.write_text("PRIVATE", encoding="utf-8")
    alias = env.tmp / "alias-spelling" / "innocent.txt"
    alias.parent.mkdir()
    alias.write_text("x", encoding="utf-8")
    seen = []

    def spelling(path):
        seen.append(path)
        return str(secret)  # the Windows alias of the credential, normalised to its real name

    monkeypatch.setattr(file_safety, "local_drive_spelling", spelling)
    with pytest.raises(ValueError, match="credential"):
        env.stage(alias)
    assert seen and _no_copy(env)


def test_local_drive_spelling_rewrites_extended_and_admin_share_forms(monkeypatch):
    from agent import file_safety
    monkeypatch.setattr(file_safety.os, "name", "nt")
    assert file_safety.local_drive_spelling(r"\\?\C:\Users\x\.ssh\id_rsa") == r"C:\Users\x\.ssh\id_rsa"
    assert file_safety.local_drive_spelling(r"\\localhost\C$\Users\x") == r"C:\Users\x"


def test_a_database_with_a_live_connection_is_not_copied_directly(env, tmp_path, monkeypatch):
    """A raw open/close of a database this process holds open would drop its POSIX locks."""
    db = tmp_path / "downloads" / "state.db"
    db.parent.mkdir()
    db.write_bytes(b"SQLite format 3\x00")
    import hermes_cli.sqlite_safe_read as safe_read
    monkeypatch.setattr(safe_read, "has_live_connection", lambda path: True)
    real_open = os.open

    def no_open(path, *a, **k):
        if str(path) == str(db.resolve()):
            pytest.fail("opened a database with a live connection")
        return real_open(path, *a, **k)

    monkeypatch.setattr(os, "open", no_open)
    for cap in (None, 1024):
        with pytest.raises(ValueError, match="live SQLite connection"):
            env.stage(db, max_bytes=cap)
    assert _no_copy(env)
