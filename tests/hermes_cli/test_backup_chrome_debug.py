"""Root-scoped exclusion of live browser profiles from full backups."""

from pathlib import Path


def test_prunes_chrome_debug_profiles_at_home_roots_only(tmp_path):
    """The /browser connect Chromium profile is a live user-data dir. Chrome holds its SQLite
    cache DBs open, so including them aborts a full backup (unable to open database file).
    It must be skipped at the root and under profiles/<name>/, but not a skill's same-named dir."""
    from hermes_cli.backup import _iter_backup_files

    root = tmp_path / ".hermes"
    root.mkdir()
    files = {
        "chrome-debug/GPUPersistentCache/DawnGraphiteCache/abc/cache.db": False,
        "chrome-debug/Default/Cookies": False,
        "profiles/coder/chrome-debug/GPUPersistentCache/DawnGraphiteCache/abc/cache.db": False,
        "profiles/coder/chrome-debug/Default/Cookies": False,
        "skills/example/chrome-debug/notes.md": True,
        "skills/example/chrome-debug/cache.db": True,
    }
    for rel in files:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    selected = {str(rel) for _, rel in _iter_backup_files(root, tmp_path / "out.zip")}
    assert {rel for rel in files if str(Path(rel)) in selected} == {rel for rel, keep in files.items() if keep}
