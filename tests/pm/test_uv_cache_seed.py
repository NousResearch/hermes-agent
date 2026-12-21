"""A failed uv-cache seed must not record completion, and links must stay links.

Regression for #141891: the seed copied with ``shutil.copytree`` (``symlinks=False``), so uv's
relative wheel links became directories that uv could not rename over ("Is a directory").

Regression: the seed copy ran inside ``except OSError: pass`` and wrote the ``.seeded`` marker
unconditionally, so a copy that died half-way was permanent — no later install retried it, and
every offline sync that needed a missing entry failed closed with "requested data wasn't found
in the cache".
"""

import os
import stat
from pathlib import Path

import pytest

from hermes_constants import get_default_hermes_root
from pm import packages
from pm import paths


def _symlink_or_skip(target: str, link: Path) -> None:
    """Create a payload link, or skip where the host cannot (Windows without Developer Mode)."""
    try:
        os.symlink(target, link)
    except OSError as exc:
        pytest.skip(f"host cannot create symlinks: {exc}")


@pytest.fixture
def payload_cache(tmp_path, monkeypatch):
    """A sealed payload shipping ``uv-cache/`` beside its store, and a machine cache that is empty."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    payload = tmp_path / "payload"
    entry = payload / "uv-cache" / "archive-v0" / "bucket"
    entry.mkdir(parents=True)
    (entry / "module.py").write_text("seeded = True\n", encoding="utf-8")
    store = payload / "tools"
    store.mkdir()
    monkeypatch.setattr(paths, "store_root", lambda: store)
    return get_default_hermes_root() / "cache" / "uv"


@pytest.fixture
def payload_cache_with_wheel_link(payload_cache):
    """The same payload with uv's wheel shape: a relative link into ``archive-v0/``.

    Creating a symlink needs Developer Mode or elevation on Windows; the link
    tests skip there instead of failing the unrelated seed regressions above.
    """
    wheel = paths.store_root().parent / "uv-cache" / "wheels-v6" / "pypi" / "pkg"
    wheel.mkdir(parents=True)
    _symlink_or_skip("../../../archive-v0/bucket", wheel / "1.0-abc123")
    (wheel / "1.0-abc123.http").write_text("x", encoding="utf-8")
    return payload_cache


def _seeded_link(machine: Path) -> Path:
    return machine / "wheels-v6" / "pypi" / "pkg" / "1.0-abc123"


def test_seed_bytes_counts_files_linked_to_the_payload_venv(payload_cache):
    """A seed materializes a link out of the cache, so count the copied target bytes."""
    payload = paths.store_root().parent
    target = payload / ".venv" / "core.py"
    target.parent.mkdir()
    target.write_bytes(b"x" * 5000)
    member = Path("archive-v0/bucket/core.py")
    shipped = payload / "uv-cache" / member
    _symlink_or_skip(os.path.relpath(target, shipped.parent), shipped)

    pending = packages.uv_cache_seed_bytes()
    assert not payload_cache.exists()
    packages.uv_cache_dir()
    copied = payload_cache / member
    assert copied.read_bytes() == target.read_bytes()
    assert not copied.is_symlink()
    assert pending == 3 * 4096  # the fixture's module.py plus the copied 5,000-byte file


def test_update_merges_the_new_payload_into_an_existing_seed(payload_cache, tmp_path, monkeypatch):
    """An update ships a payload cache for a new lock; its wheels must reach the machine cache.

    Regression: ``.seeded`` meant "done forever", so an updated install never received the new
    pins' wheels and plugin rebuilds fetched them from the index.
    """
    code = tmp_path / "code"
    code.mkdir()
    (code / "uv.lock").write_text("version = 1  # old\n", encoding="utf-8")
    monkeypatch.setattr(paths, "repo_root", lambda: code)
    packages.uv_cache_dir()

    added = paths.store_root().parent / "uv-cache" / "archive-v0" / "bucket" / "new.py"
    added.write_text("new pin\n", encoding="utf-8")
    (code / "uv.lock").write_text("version = 1  # updated\n", encoding="utf-8")
    packages.uv_cache_dir()
    assert (payload_cache / "archive-v0" / "bucket" / "new.py").read_text(encoding="utf-8-sig") == "new pin\n"


def test_partial_seed_is_retried_on_the_next_install(payload_cache, monkeypatch):
    real_seed_tree = packages._seed_tree
    attempts: list[int] = []

    def flaky(*args, **kwargs):
        """Fails the first bucket only; the seed recurses through this same module attribute."""
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("no space left on device")
        return real_seed_tree(*args, **kwargs)

    monkeypatch.setattr(packages, "_seed_tree", flaky)
    packages.uv_cache_dir()
    assert not (payload_cache / ".seeded").is_file(), "a failed seed recorded completion"

    packages.uv_cache_dir()
    assert (payload_cache / ".seeded").is_file()
    assert (payload_cache / "archive-v0" / "bucket" / "module.py").read_text(encoding="utf-8") == "seeded = True\n"


def test_retry_finishes_a_seed_that_died_inside_a_directory(payload_cache, monkeypatch):
    """A copy that already created ``archive-v0/`` left the retry nothing to do: it skipped the
    existing top-level directory and recorded completion over the hole, so uv later failed with
    "Missing .dist-info directory" for the bucket the copy never finished."""
    dist_info = paths.store_root().parent / "uv-cache" / "archive-v0" / "bucket" / "pkg-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: pkg\n", encoding="utf-8")
    real_seed_tree = packages._seed_tree
    interrupted: list[str] = []

    def dies_at_dist_info(src, dst, *args, **kwargs):
        if os.fspath(src).endswith(".dist-info") and not interrupted:
            interrupted.append(os.fspath(src))
            raise OSError("copy interrupted")
        return real_seed_tree(src, dst, *args, **kwargs)

    monkeypatch.setattr(packages, "_seed_tree", dies_at_dist_info)
    packages.uv_cache_dir()
    bucket = payload_cache / "archive-v0" / "bucket"
    # Directory order is arbitrary: the interrupted bucket may or may not have
    # copied module.py; what matters is that the hole is not recorded as done.
    assert not (bucket / "pkg-1.0.dist-info").exists()
    assert not (payload_cache / ".seeded").is_file()

    packages.uv_cache_dir()
    assert (bucket / "module.py").read_text(encoding="utf-8") == "seeded = True\n"
    assert (bucket / "pkg-1.0.dist-info" / "METADATA").read_text(encoding="utf-8") == "Name: pkg\n"
    assert (payload_cache / ".seeded").is_file()


def test_retry_recopies_a_file_the_interrupted_seed_left_short(payload_cache):
    short = payload_cache / "archive-v0" / "bucket" / "module.py"
    short.parent.mkdir(parents=True)
    short.write_text("seed", encoding="utf-8")

    packages.uv_cache_dir()
    assert short.read_text(encoding="utf-8") == "seeded = True\n"
    assert (payload_cache / ".seeded").is_file()


def test_marker_from_a_seedless_image_does_not_block_a_later_seed(payload_cache, tmp_path, monkeypatch):
    """An image without ``uv-cache/`` still writes ``.seeded`` for the current lock. The next image
    ships the seed with the same lock, and its wheels must still reach the volume."""
    code = tmp_path / "code"
    code.mkdir()
    (code / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    monkeypatch.setattr(paths, "repo_root", lambda: code)
    seed = paths.store_root().parent / "uv-cache"
    seedless = tmp_path / "uv-cache-hidden"
    seed.rename(seedless)
    packages.uv_cache_dir()
    assert (payload_cache / ".seeded").is_file()

    seedless.rename(seed)
    packages.uv_cache_dir()
    assert (payload_cache / "archive-v0" / "bucket" / "module.py").is_file()


def test_seed_preserves_a_payload_wheel_link(payload_cache_with_wheel_link):
    """The payload's wheel entries are links into ``archive-v0/``; the merge must recreate them.

    Regression: ``shutil.copytree`` without ``symlinks=True`` follows the link, so the machine
    cache got a directory holding a second copy of the archive. uv publishes a cache wheel with
    ``rename()``, which then failed with ``Is a directory (os error 21)``.
    """
    machine = payload_cache_with_wheel_link
    packages.uv_cache_dir()

    link = _seeded_link(machine)
    assert link.is_symlink(), "the seed followed the payload link instead of recreating it"
    assert os.readlink(link) == "../../../archive-v0/bucket"
    assert stat.S_ISLNK(os.lstat(link).st_mode)
    # A relative target must stay relative: the destination mirrors the payload's depth.
    assert Path(link).resolve() == Path(machine / "archive-v0" / "bucket").resolve()
    assert (machine / "wheels-v6" / "pypi" / "pkg" / "1.0-abc123.http").is_file()


def test_seed_preserves_a_link_at_the_payload_root(payload_cache):
    """The walker checks ``is_symlink()`` first at every depth, including the payload root."""
    payload = paths.store_root().parent / "uv-cache"
    _symlink_or_skip("archive-v0/bucket", payload / "linked-bucket")

    packages.uv_cache_dir()

    link = payload_cache / "linked-bucket"
    assert link.is_symlink()
    assert os.readlink(link) == "archive-v0/bucket"
    assert (link / "module.py").read_text(encoding="utf-8") == "seeded = True\n"


def test_seed_copies_the_bytes_of_a_link_into_the_payload_venv(payload_cache):
    """A bundle ships each unpacked-wheel file its venv holds as a link into the venv. Recreated
    verbatim in the machine cache, that relative link points nowhere and uv cannot install it."""
    payload = paths.store_root().parent
    installed = payload / "venv" / "lib" / "site-packages" / "pkg" / "core.py"
    installed.parent.mkdir(parents=True)
    installed.write_text("shipped once\n", encoding="utf-8")
    shipped = payload / "uv-cache" / "archive-v0" / "bucket" / "pkg" / "core.py"
    shipped.parent.mkdir(parents=True)
    _symlink_or_skip(os.path.relpath(installed, shipped.parent), shipped)

    packages.uv_cache_dir()

    seeded = payload_cache / "archive-v0" / "bucket" / "pkg" / "core.py"
    assert not seeded.is_symlink()
    assert seeded.read_text(encoding="utf-8") == "shipped once\n"
    assert (payload_cache / ".seeded").is_file()


def test_seed_heals_a_directory_left_by_the_old_copy(payload_cache_with_wheel_link):
    """A volume poisoned by the pre-fix seed holds a directory where the link belongs."""
    machine = payload_cache_with_wheel_link
    poisoned = _seeded_link(machine)
    poisoned.mkdir(parents=True)
    (poisoned / "module.py").write_text("stale copy\n", encoding="utf-8")

    packages.uv_cache_dir()

    assert poisoned.is_symlink()
    assert os.readlink(poisoned) == "../../../archive-v0/bucket"
    # The stale directory is gone: the path now resolves to the seeded archive.
    assert (poisoned / "module.py").read_text(encoding="utf-8") == "seeded = True\n"


def test_reseeding_over_an_existing_good_link_is_idempotent(payload_cache_with_wheel_link):
    """``symlinks=True`` alone fails here: ``os.symlink`` refuses to overwrite, so a re-seed over
    an existing link raised EEXIST — and any new lock overlaps the previous payload heavily."""
    machine = payload_cache_with_wheel_link
    packages.uv_cache_dir()
    link = _seeded_link(machine)
    (machine / ".seeded").write_text("stale", encoding="utf-8")

    packages.uv_cache_dir()

    assert link.is_symlink()
    assert os.readlink(link) == "../../../archive-v0/bucket"


def test_payload2_marker_reseeds_a_volume_marked_by_the_old_seed(payload_cache_with_wheel_link):
    """The suffix bump is what heals volumes seeded by the buggy copy: their marker reads
    ``+payload``, so the fixed seed must run again instead of trusting it."""
    machine = payload_cache_with_wheel_link
    packages.uv_cache_dir()
    marker = machine / ".seeded"
    current = marker.read_text(encoding="utf-8")
    # The same lock seeded by the buggy copy: the old suffix, and a directory where the link goes.
    marker.write_text(current.partition("+")[0] + "+payload", encoding="utf-8")
    poisoned = _seeded_link(machine)
    poisoned.unlink()
    poisoned.mkdir()
    (poisoned / "module.py").write_text("stale copy\n", encoding="utf-8")

    packages.uv_cache_dir()

    assert poisoned.is_symlink()
    assert marker.read_text(encoding="utf-8") == current


def test_seed_publishes_archives_before_the_links_into_them(payload_cache_with_wheel_link, monkeypatch):
    """A wheel link published before its ``archive-v0/`` bucket points at nothing: another
    profile's uv meets a dead entry, and a seed that dies in between leaves it until the retry.
    The payload root lists in no particular order, so the seed must put ``archive-v0`` first."""
    machine = payload_cache_with_wheel_link
    listing = Path.iterdir

    def wheels_first(self):
        entries = list(listing(self))
        return iter(sorted(entries, key=lambda e: e.name, reverse=True) if self.name == "uv-cache" else entries)

    copy_file = packages._copy_seed_file

    def archive_copy_fails(src, dst):
        if "archive-v0" in Path(src).parts:
            raise OSError("disk full")
        return copy_file(src, dst)

    monkeypatch.setattr(Path, "iterdir", wheels_first)
    monkeypatch.setattr(packages, "_copy_seed_file", archive_copy_fails)

    packages.uv_cache_dir()

    assert not _seeded_link(machine).is_symlink(), "a wheel link was published before its archive"
    assert not (machine / ".seeded").exists()


def test_seed_bytes_measure_the_pending_merge_without_writing_it(payload_cache_with_wheel_link):
    """A refresh sizes the merge before it starts it: what a seed would copy, and nothing once merged."""
    machine = payload_cache_with_wheel_link

    pending = packages.uv_cache_seed_bytes()
    assert pending == 2 * 4096  # module.py and the .http entry, one block each; the link is no file
    assert not machine.exists()  # measuring wrote nothing

    packages.uv_cache_dir()
    assert packages.uv_cache_seed_bytes() == 0
    # uv can prune a merged cache; a matching marker still means the merge will not run.
    (machine / "archive-v0" / "bucket" / "module.py").unlink()
    assert packages.uv_cache_seed_bytes() == 0


def test_hpkg_archive_seeds_deterministically_and_counts_expanded_bytes(tmp_path, monkeypatch):
    """Windows payloads ship ``uv-cache.hpkg`` (ZIP_STORED) instead of loose files; seeding
    must extract archives before wheel pointers, measure expanded bytes without writing,
    recover cleanly from interrupted extraction, and refuse path traversal."""
    import zipfile
    from scripts.bundles import native

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    source = tmp_path / "staged-uv-cache"
    (source / "archive-v0" / "bucket").mkdir(parents=True)
    (source / "archive-v0" / "bucket" / "module.py").write_bytes(b"a" * 5000)
    (source / "wheels-v6" / "pypi" / "pkg").mkdir(parents=True)
    (source / "wheels-v6" / "pypi" / "pkg" / "1.0.rev").write_text("bucket", encoding="utf-8")

    payload = tmp_path / "payload"
    store = payload / "tools"
    store.mkdir(parents=True)
    archive = payload / "uv-cache.hpkg"
    count = native.pack_uv_cache_archive(source, archive)
    assert count == 2
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        assert all(info.compress_type == zipfile.ZIP_STORED for info in infos)
        assert [info.filename for info in infos] == [
            "archive-v0/bucket/module.py",
            "wheels-v6/pypi/pkg/1.0.rev",
        ]

    # Deterministic byte-for-byte output across repeated packs.
    archive_repeat = tmp_path / "uv-cache-repeat.hpkg"
    assert native.pack_uv_cache_archive(source, archive_repeat) == 2
    assert archive.read_bytes() == archive_repeat.read_bytes()

    monkeypatch.setattr(paths, "store_root", lambda: store)
    machine = get_default_hermes_root() / "cache" / "uv"

    # Expanded bytes: 5000 -> 2*4096 + 6 -> 1*4096 = 3*4096, without writing anything.
    assert packages.uv_cache_seed_bytes() == 3 * 4096
    assert not machine.exists()

    # Interrupted extraction leaves no .seeded marker; retry finishes and skips completed files.
    real_extract = packages._extract_seed_member
    failed_once: list[str] = []

    def fail_on_wheels(zf, info, dst):
        if info.filename.startswith("wheels-v6/") and not failed_once:
            failed_once.append(info.filename)
            raise OSError("simulated interruption")
        return real_extract(zf, info, dst)

    monkeypatch.setattr(packages, "_extract_seed_member", fail_on_wheels)
    packages.uv_cache_dir()
    assert failed_once == ["wheels-v6/pypi/pkg/1.0.rev"]
    assert (machine / "archive-v0" / "bucket" / "module.py").read_bytes() == b"a" * 5000
    assert not (machine / "wheels-v6" / "pypi" / "pkg" / "1.0.rev").exists()
    assert not (machine / ".seeded").exists()
    # Only the remaining unextracted file counts toward pending bytes.
    assert packages.uv_cache_seed_bytes() == 4096

    packages.uv_cache_dir()
    assert (machine / "wheels-v6" / "pypi" / "pkg" / "1.0.rev").read_text(encoding="utf-8") == "bucket"
    assert (machine / ".seeded").is_file()
    assert packages.uv_cache_seed_bytes() == 0


def test_hpkg_archive_rejects_traversal_members(tmp_path, monkeypatch):
    """A malformed archive member escaping the machine cache must fail without recording .seeded."""
    import zipfile

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    payload = tmp_path / "payload"
    store = payload / "tools"
    store.mkdir(parents=True)
    archive = payload / "uv-cache.hpkg"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("../escaped.txt", "boom")

    monkeypatch.setattr(paths, "store_root", lambda: store)
    machine = get_default_hermes_root() / "cache" / "uv"
    packages.uv_cache_dir()
    assert not (machine.parent / "escaped.txt").exists()
    assert not (machine / ".seeded").exists()


def test_hpkg_archive_selective_sdist_seed_and_upgrade_to_full(tmp_path, monkeypatch):
    """``scope='sdists'`` extracts only sdist entries and their referenced archive buckets
    from ``uv-cache.hpkg``, leaving unrelated wheels unextracted until a full seed runs."""
    from scripts.bundles import native

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    source = tmp_path / "staged-uv-cache"
    (source / "archive-v0" / "sdist-bucket").mkdir(parents=True)
    (source / "archive-v0" / "sdist-bucket" / "built.py").write_text("native = True\n", encoding="utf-8")
    (source / "archive-v0" / "wheel-bucket").mkdir(parents=True)
    (source / "archive-v0" / "wheel-bucket" / "other.py").write_text("wheel = True\n", encoding="utf-8")
    rev = source / "sdists-v9" / "pypi" / "pkg" / "rev1"
    rev.mkdir(parents=True)
    (rev / "pkg-1.0.whl").write_bytes(b"whl")
    (rev / "pkg-1.0").write_text("archive-v0/sdist-bucket", encoding="utf-8")
    (source / "wheels-v6" / "pypi" / "other").mkdir(parents=True)
    (source / "wheels-v6" / "pypi" / "other" / "1.0.rev").write_text("archive-v0/wheel-bucket", encoding="utf-8")

    payload = tmp_path / "payload"
    store = payload / "tools"
    store.mkdir(parents=True)
    native.pack_uv_cache_archive(source, payload / "uv-cache.hpkg")
    monkeypatch.setattr(paths, "store_root", lambda: store)
    machine = get_default_hermes_root() / "cache" / "uv"

    packages.uv_cache_dir(scope="sdists")
    assert (machine / ".seeded-sdists").is_file()
    assert not (machine / ".seeded").exists()
    assert packages.uv_cache_full_seed_pending() is True
    assert (machine / "archive-v0" / "sdist-bucket" / "built.py").is_file()
    assert (machine / "sdists-v9" / "pypi" / "pkg" / "rev1" / "pkg-1.0.whl").is_file()
    assert not (machine / "archive-v0" / "wheel-bucket").exists()
    assert not (machine / "wheels-v6").exists()
    # Remaining unextracted files are wheel-bucket/other.py + wheels-v6/.../1.0.rev (2 * 4096).
    assert packages.uv_cache_seed_bytes() == 2 * 4096

    # Upgrading from selective sdist seed to full seed finishes the remaining entries.
    packages.uv_cache_dir(scope="full")
    assert (machine / ".seeded").is_file()
    assert packages.uv_cache_full_seed_pending() is False
    assert (machine / "archive-v0" / "wheel-bucket" / "other.py").is_file()
    assert (machine / "wheels-v6" / "pypi" / "other" / "1.0.rev").is_file()
    assert packages.uv_cache_seed_bytes() == 0
