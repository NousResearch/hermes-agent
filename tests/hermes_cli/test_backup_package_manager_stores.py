"""Backups skip npm/pnpm package-manager stores that live outside ``.cache``."""

from pathlib import Path


def test_excludes_package_manager_stores_outside_cache():
    """npm and pnpm keep their content-addressable stores outside .cache/
    (profile homes put them at home/.npm and home/.local/share/pnpm). They are
    restored by re-running install, and archiving them made a full backup ~17x larger."""
    from hermes_cli.backup import _should_exclude

    assert _should_exclude(Path("profiles/example/home/.npm/_cacache/index-v5/aa/bb"))
    assert _should_exclude(Path("profiles/example/home/.local/share/pnpm/store/v10/files/00/x"))
    assert _should_exclude(Path("home/.npm/_logs/debug.log"))
    # A sibling that merely starts with the name is user data.
    assert not _should_exclude(Path("profiles/example/home/.npmrc"))
    assert not _should_exclude(Path("skills/web/pnpm-notes.md"))
