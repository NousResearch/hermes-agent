"""`hermes skin install` — fetch, screen, and install skins.

Two properties matter here and both are cheap to get wrong:

- a skin is data that reaches a terminal and, on the desktop, a ``<style>`` tag,
  so a branding string carrying ESC (OSC 52 clipboard writes, title spoofing) or
  ``customCSS`` reaching the network must be refused, not installed;
- a remote archive is never unpacked, so a member named ``../../evil.yaml`` has
  nothing to escape into.
"""

import io
import tarfile

import pytest

from hermes_cli import skin_install as si
from hermes_cli.skin_engine import _BUILTIN_SKINS, load_skin
from hermes_constants import get_hermes_home

VALID = """name: {name}
description: {name} test skin
colors:
  background: "#101418"
  ui_accent: "#45C8E0"
branding:
  response_label: " {name} "
tool_prefix: "┊"
"""


def _write(directory, name, text):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.yaml").write_text(text, encoding="utf-8")


def _skins():
    path = get_hermes_home() / "skins"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _tarball(members):
    """Build a .tar.gz in memory from {member_name: bytes}."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, payload in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return buffer.getvalue()


# ---------------------------------------------------------------- source parsing

def test_parse_source_accepts_shorthand_url_and_local(tmp_path):
    assert si.parse_source("KevinOBytes/hermes-skins").owner == "KevinOBytes"
    assert si.parse_source("https://github.com/owner/repo").repo == "repo"
    assert si.parse_source("https://github.com/owner/repo/tree/dev").ref == "dev"
    assert si.parse_source("owner/repo@v1.2.0").ref == "v1.2.0"
    local = si.parse_source(str(tmp_path))
    assert local.kind == "local" and local.path == tmp_path.resolve()


def test_parse_source_rejects_a_path_that_is_not_a_directory(tmp_path):
    # A bare word is neither owner/repo nor a directory, and a missing path is not fetched.
    with pytest.raises(si.SkinInstallError):
        si.parse_source("notarepo")
    with pytest.raises(si.SkinInstallError):
        si.parse_source(str(tmp_path / "missing" / "also-missing"))


def test_parse_source_ref_conflict_is_an_error():
    with pytest.raises(si.SkinInstallError):
        si.parse_source("https://github.com/owner/repo/tree/dev", ref="main")


# ---------------------------------------------------------------- happy path

def test_install_from_local_skins_dir_preserves_the_authored_file(tmp_path):
    source = tmp_path / "repo"
    authored = "# a comment the installer must not reformat\n" + VALID.format(name="deja")
    _write(source / "skins", "deja", authored)

    count = si.install_source(str(source))

    installed = _skins() / "deja.yaml"
    assert count == 1 and installed.read_text(encoding="utf-8") == authored


def test_install_reads_the_repo_root_when_there_is_no_skins_dir(tmp_path):
    source = tmp_path / "flat"
    _write(source, "oasis", VALID.format(name="oasis"))

    assert si.install_source(str(source)) == 1
    assert (_skins() / "oasis.yaml").exists()


def test_path_selects_a_subdirectory(tmp_path):
    source = tmp_path / "repo"
    _write(source / "skins", "deja", VALID.format(name="deja"))
    _write(source / "themes", "only", VALID.format(name="only"))

    assert si.install_source(str(source), subdir="themes") == 1
    assert (_skins() / "only.yaml").exists()


# ---------------------------------------------------------------- validation

@pytest.mark.parametrize("text, reason", [
    ('name: bad\ncolors:\n  background: "teal"\n', "hex"),
    ('name: bad\nbranding:\n  response_label: "\\u001b]52;c;ZXZpbA==\\u0007"\n', "escape"),
    ('name: bad\ncustomCSS: "body { background: url(https://x/y.png) }"\n', "css"),
    ('name: bad\ncustomCSS: "@import \'https://x/y.css\';"\n', "css"),
    ("name: other\ncolors:\n  background: \"#101418\"\n", "match"),
    ("- just\n- a list\n", "mapping"),
])
def test_invalid_skins_are_refused(tmp_path, text, reason):
    source = tmp_path / "repo"
    _write(source / "skins", "bad", text)

    with pytest.raises(si.SkinInstallError):
        si.install_source(str(source))
    assert not (_skins() / "bad.yaml").exists()


def test_custom_css_is_checked_under_the_key_the_loader_reads(tmp_path):
    css = ('body { scroll-behavior: smooth; } .md\\:flex::before { content: "\\2014"; }')
    source = tmp_path / "repo"
    _write(source / "skins", "good", f"name: good\ncustomCSS: '{css}'\n")

    assert si.install_source(str(source)) == 1
    assert load_skin("good").custom_css == css


@pytest.mark.parametrize("css", [
    "body { background: url(https://x/y.png) }",
    "body { background: \\75rl(https://x/y.png) }",
    "body { background: \\000075 rl(https://x/y.png) }",
    "body { background: u\\rl(https://x/y.png) }",
    'body { background: image("https://x/y.png") }',
    'body { background: -webkit-image-set("https://x/y.png" 1x) }',
    '@\\69mport "https://x/y.css";',
    "a { behavior : none }",
])
def test_css_that_loads_or_executes_is_refused_however_it_is_spelled(tmp_path, css):
    source = tmp_path / "repo"
    _write(source / "skins", "evil", f"name: evil\ncustomCSS: '{css}'\n")

    with pytest.raises(si.SkinInstallError, match="customCSS contains"):
        si.install_source(str(source))
    assert not (_skins() / "evil.yaml").exists()


@pytest.mark.parametrize("body, reason", [
    ("light_colors: oops", "light_colors must be a mapping"),
    ("dark_colors: [1]", "dark_colors must be a mapping"),
    ("customCSS: ['} a { background: url(//x) }']", "customCSS must be a string"),
    ("branding:\n  prompt_symbol: [1]", "branding.prompt_symbol"),
    ("branding: &a {x: *a}", "refers to itself"),
    ('branding:\n  goodbye: "\\x9b2J"', r"control character \(U\+009B\)"),
    ('colors:\n  "\\e[2J": teal', r"control character \(U\+001B\)"),
])
def test_malformed_values_are_install_errors(tmp_path, body, reason):
    source = tmp_path / "repo"
    _write(source / "skins", "bad", f"name: bad\n{body}\n")

    with pytest.raises(si.SkinInstallError, match=reason):
        si.install_source(str(source))


def test_shared_aliases_are_allowed(tmp_path):
    source = tmp_path / "repo"
    # 30 levels of doubling: a walk that expands aliases would visit 2**30 nodes.
    levels = "".join(f"  l{i}: &l{i} [*l{i - 1}, *l{i - 1}]\n" for i in range(1, 31))
    _write(source / "skins", "dag",
           'name: dag\ncolors: &c {ui_accent: "#45C8E0"}\ndark_colors: *c\n'
           f"spinner:\n  l0: &l0 [a]\n{levels}")

    assert si.install_source(str(source)) == 1


def test_control_characters_are_refused_in_any_string(tmp_path):
    source = tmp_path / "repo"
    _write(source / "skins", "sneaky",
           'name: sneaky\nspinner:\n  thinking_verbs: ["\\u001b[2Jclear"]\n')

    with pytest.raises(si.SkinInstallError, match="control character"):
        si.install_source(str(source))


# ---------------------------------------------------------------- overwrite rules

def test_existing_skin_is_skipped_without_force(tmp_path):
    _skins().mkdir(parents=True, exist_ok=True)
    (_skins() / "deja.yaml").write_text("name: deja\ncolors: {}\n", encoding="utf-8")
    source = tmp_path / "repo"
    _write(source / "skins", "deja", VALID.format(name="deja"))

    assert si.install_source(str(source)) == 0
    assert (_skins() / "deja.yaml").read_text(encoding="utf-8") == "name: deja\ncolors: {}\n"


def test_force_replaces_and_backs_up(tmp_path):
    _skins().mkdir(parents=True, exist_ok=True)
    (_skins() / "deja.yaml").write_text("name: deja\ncolors: {}\n", encoding="utf-8")
    source = tmp_path / "repo"
    _write(source / "skins", "deja", VALID.format(name="deja"))

    assert si.install_source(str(source), force=True) == 1
    assert "ui_accent" in (_skins() / "deja.yaml").read_text(encoding="utf-8")
    backups = list(_skins().glob("deja.yaml.bak-*"))
    assert backups and backups[0].read_text(encoding="utf-8") == "name: deja\ncolors: {}\n"


def test_every_builtin_name_is_protected_without_force(tmp_path):
    source = tmp_path / "repo"
    for name in _BUILTIN_SKINS:
        _write(source / "skins", name, VALID.format(name=name))

    assert si.install_source(str(source)) == 0
    assert not list(_skins().glob("*.yaml"))
    assert si.install_source(str(source), force=True) == len(_BUILTIN_SKINS)


def test_dry_run_writes_nothing(tmp_path):
    source = tmp_path / "repo"
    _write(source / "skins", "deja", VALID.format(name="deja"))

    assert si.install_source(str(source), dry_run=True) == 1
    assert not (_skins() / "deja.yaml").exists()


def test_name_filter_installs_only_what_was_asked_for(tmp_path):
    source = tmp_path / "repo"
    _write(source / "skins", "deja", VALID.format(name="deja"))
    _write(source / "skins", "oasis", VALID.format(name="oasis"))

    assert si.install_source(str(source), only=["oasis"]) == 1
    assert (_skins() / "oasis.yaml").exists() and not (_skins() / "deja.yaml").exists()


def test_unknown_name_filter_lists_what_is_available(tmp_path):
    source = tmp_path / "repo"
    _write(source / "skins", "deja", VALID.format(name="deja"))

    with pytest.raises(si.SkinInstallError, match="deja"):
        si.install_source(str(source), only=["nope"])


# ---------------------------------------------------------------- remote archive

def test_archive_members_never_escape_the_skins_dir(tmp_path, monkeypatch):
    payload = _tarball({
        "repo-main/skins/deja.yaml": VALID.format(name="deja").encode(),
        "repo-main/README.md": b"# not a skin\n",
        "repo-main/../../evil.yaml": VALID.format(name="evil").encode(),
    })
    monkeypatch.setattr(si, "_github_tarball", lambda source: payload)

    assert si.install_source("owner/repo") == 1
    assert (_skins() / "deja.yaml").exists()
    assert not (tmp_path / "evil.yaml").exists()
    assert not (_skins() / "evil.yaml").exists()


def test_archive_member_name_cannot_carry_an_escape_into_the_error(monkeypatch):
    payload = _tarball({"repo-main/skins/\x1b[2J.yaml": VALID.format(name="deja").encode()})
    monkeypatch.setattr(si, "_github_tarball", lambda source: payload)

    with pytest.raises(si.SkinInstallError) as caught:
        si.install_source("owner/repo")
    assert "\x1b" not in str(caught.value)


def test_archive_without_skins_fails_cleanly(monkeypatch):
    monkeypatch.setattr(si, "_github_tarball",
                        lambda source: _tarball({"repo-main/README.md": b"hi"}))
    with pytest.raises(si.SkinInstallError, match="no YAML files"):
        si.install_source("owner/repo")


def test_archive_over_the_size_cap_is_refused(monkeypatch):
    oversized = b"x" * (si.MAX_ARCHIVE_BYTES + 1)

    class Response:
        headers = {}

        def read(self, amount):
            return oversized[:amount]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(si.urllib.request, "urlopen", lambda *a, **k: Response())
    with pytest.raises(si.SkinInstallError, match="cap"):
        si.install_source("owner/repo")


def test_symlinks_in_a_local_source_are_ignored(tmp_path):
    source = tmp_path / "repo"
    _write(source / "skins", "deja", VALID.format(name="deja"))
    (source / "skins" / "leak.yaml").symlink_to("/etc/passwd")

    assert si.install_source(str(source)) == 1
    assert not (_skins() / "leak.yaml").exists()
