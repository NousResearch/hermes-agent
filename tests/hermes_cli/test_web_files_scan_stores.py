"""A directory listing compares each entry only with the credential stores near that directory; what it
hides must stay exactly what a check of the entry against every store hides."""
from __future__ import annotations

import os
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from agent import file_safety
from agent.file_safety import deny_key, deny_path_under
from hermes_cli.web_routers import files as file_routes


def _reference(path: Path, stores, real: str | None) -> bool:
    """The rule itself: every store, no narrowing."""
    if file_routes._is_sensitive_path(path):
        return True
    files, dirs, anchored = stores
    real = os.path.realpath(path) if real is None else real
    folded = real.casefold()
    return (deny_key(real) in {deny_key(f) for f in files} or any(deny_path_under(real, d) for d in dirs)
            or any(folded == s or folded.startswith(s + os.sep) for s in anchored))


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    hermes = home / ".hermes"
    for d in (".ssh/sub", ".aws", ".config/gh", "keys", "project/backend_migration", "plain/deep"):
        (home / d).mkdir(parents=True)
    for base in (hermes, hermes / "profiles" / "p1", hermes / "profiles" / "p2"):
        for d in ("mcp-tokens", "backend_migration", "logs", "skills"):
            (base / d).mkdir(parents=True)
        for f in ("auth.json", ".env", "config.yaml", "backend_migration.json", "notes.txt", "mcp-tokens/s.json"):
            (base / f).write_text("x")
    for f in (".ssh/id_rsa", ".ssh/sub/k", ".netrc", "keys/id", "plain/a.txt", "plain/deep/b.txt", "project/x.py"):
        (home / f).write_text("x")
    # Innocuous names for stores, and store names that are links to innocuous folders.
    (home / ".gnupg").symlink_to(home / "keys")
    (home / "plain" / "to-ssh").symlink_to(home / ".ssh")
    (home / "plain" / "to-key").symlink_to(home / ".ssh" / "id_rsa")
    (home / "plain" / "to-auth").symlink_to(hermes / "profiles" / "p1" / "auth.json")
    (home / "plain" / "to-migration").symlink_to(hermes / "backend_migration")
    (home / "plain" / "dangling").symlink_to(home / "gone")
    (home / "plain" / "loop").symlink_to(home / "plain" / "loop")
    (home / "plain" / "ok-link").symlink_to(home / "project")
    (home / "linked-plain").symlink_to(home / "plain")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(hermes))
    monkeypatch.setattr(Path, "home", lambda: home)
    return home


@pytest.mark.platforms("posix")  # the host's own case rule and filesystem, on Linux and on macOS
def test_listing_hides_exactly_what_the_full_check_hides(home):
    stores = file_routes._local_stores()
    hidden = 0
    folders = [Path(root) for root, _d, _f in os.walk(home)] + [home / "linked-plain", home.parent, Path("/")]
    for folder in folders:
        with os.scandir(folder) as scan:
            expected = {e.name for e in scan if e.name not in file_routes._FS_READDIR_HIDDEN
                        and not _reference(Path(e.path), stores, None)}
        assert {e["name"] for e in file_routes._fs_list_entries(folder)} == expected, folder
        hidden += len(os.listdir(folder)) - len(expected)
    assert hidden > 20
    # A store reached under another name: ~/.gnupg -> ~/keys makes ~/keys a store.
    assert file_routes._fs_list_entries(home / "keys") == []
    names = {e["name"] for e in file_routes._fs_list_entries(home / "plain")}
    assert names == {"a.txt", "deep", "dangling", "ok-link"} | ({"loop"} & names)


_NAMES = st.sampled_from(["a", "A", "ab", "a.b", "ß", "SS", "İ", "home", "HOME", "x"])
_PATHS = st.lists(_NAMES, max_size=4).map(lambda parts: "/" + "/".join(parts))


@pytest.mark.platforms("posix")
@given(files=st.sets(_PATHS, max_size=3), dirs=st.lists(_PATHS, max_size=4), anchored=st.lists(_PATHS, max_size=3),
       base=_PATHS, name=_NAMES)
@example(files={"/a/x"}, dirs=[], anchored=[], base="/a", name="x")  # the child is a store
@example(files=set(), dirs=["/a"], anchored=[], base="/a/ab", name="x")  # the folder is inside one
@example(files=set(), dirs=["/a/x"], anchored=[], base="/a", name="x")  # a store lies below the folder
@example(files=set(), dirs=["/a"], anchored=[], base="/ab", name="x")  # a shared prefix is no relation
@example(files=set(), dirs=["/A"], anchored=[], base="/a", name="x")  # the host's case rule decides
@example(files=set(), dirs=["/"], anchored=[], base="/", name="x")
@example(files=set(), dirs=[], anchored=["/SS/x"], base="/ß", name="x")  # case folding changes the length
def test_narrowed_stores_agree_with_all_stores_on_any_tree(files, dirs, anchored, base, name):
    stores = ({deny_key(f) for f in files}, [deny_key(d) for d in dirs], [store.casefold() for store in anchored])
    child = os.path.join(base, name)
    plain = Path("/plain/name")  # so only the stores decide
    assert file_routes._is_local_sensitive_path(
        plain, file_safety.stores_near(stores, base), child) is _reference(plain, stores, child)


def test_a_scan_compares_ordinary_entries_with_nearby_stores_only(home, monkeypatch):
    compared = []
    monkeypatch.setattr(file_routes, "deny_path_under", lambda real, d: compared.append(d) or deny_path_under(real, d))
    file_routes._fs_list_entries(home / "plain" / "deep")
    assert compared == []
