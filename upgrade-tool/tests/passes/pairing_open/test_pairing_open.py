import codecs
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import recover, run
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.passes import launch, plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.pairing_open import BINDING, VARIANTS

PASS = "pairing-open"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
PAIRS = [pair for target in TARGETS for pair in harness.pass_pairs(PASS, target)]
# A proved root gateway start (tests/passes/test_launch.py ROUTE; gateway/session.py mirror).
ROUTE = {
    "session_key": "agent:main:google_chat:spaces/room", "session_id": "session-1",
    "created_at": "2026-08-13T12:00:00+00:00", "updated_at": "2026-08-13T12:00:00+00:00",
}
OWNED = [harness.Owned("pairing"), harness.Owned("pairing/**"), harness.Owned("platforms"),
         harness.Owned("platforms/pairing"), harness.Owned("platforms/pairing/**")]
ENGINE = [harness.Owned(".upgrade"), harness.Owned(".upgrade/**")]


def _image(root: Path) -> dict:
    return {k: v for k, v in harness.snapshot(root).items() if k.partition("/")[0] != ".upgrade"}


def run_pass(root: Path, target: str, *, machine: Machine | None = None) -> tuple[list[bool], tuple]:
    """The registered variants through the engine; the launch resolver is NOT mocked."""
    binding = BINDING if machine is None else replace(BINDING, machine=machine)
    planned = {t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS}
    only = Registry(planned, plan.PASSES, {PASS: binding}, VARIANTS)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, only.steps(target))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], tuple(result.owed)


def execute(root: Path, target: str, *, machine: Machine | None = None, owed=()) -> list[bool]:
    skipped, found = run_pass(root, target, machine=machine)
    assert tuple((o.home, o.kind) for o in found) == tuple(owed)
    return skipped


def _private(data: bytes) -> bytes:
    """The tagged private writer's bytes, written out independently of the tool's writer:
    json.dumps(indent=2, ensure_ascii=False) through a text stream, no final newline
    (v2026.8.3:gateway/pairing.py:363,379-396; v1.0.2:gateway/pairing.py:289-290 and
    utils/files.py:510-524). The text stream writes os.linesep."""
    return data.replace(b"\n", os.linesep.encode())


def _write(path: Path, data: bytes | dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode())


def _home(tmp_path: Path, *, served: bool = True) -> Path:
    root = tmp_path / "home"
    root.mkdir(parents=True)
    if served:
        _write(root / "sessions" / "sessions.json", {"route": ROUTE})
    return root


@pytest.mark.parametrize("target", TARGETS)
def test_alternate_merges_into_legacy_active_and_active_wins(tmp_path: Path, target: str) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "telegram-approved.json", {"1": {"name": "old"}})
    newer = {"1": {"name": "new"}, "2": {"name": "b"}}
    _write(root / "platforms" / "pairing" / "telegram-approved.json", newer)
    _write(root / "platforms" / "pairing" / "slack-pending.json", {"x": 1})
    _write(root / "platforms" / "pairing" / "empty.json", {})
    _write(root / "platforms" / "pairing" / "list.json", b"[1]")
    _write(root / "platforms" / "pairing" / "broken.json", b"{")
    (root / "platforms" / "pairing" / "dir.json").mkdir()
    alternate = _image(root / "platforms")
    assert execute(root, target) == [False]
    merged = json.loads((root / "pairing" / "telegram-approved.json").read_bytes())
    assert merged == {"1": {"name": "old"}, "2": {"name": "b"}}
    assert json.loads((root / "pairing" / "slack-pending.json").read_bytes()) == {"x": 1}
    names = sorted(p.name for p in (root / "pairing").iterdir())
    assert names == ["slack-pending.json", "telegram-approved.json"]
    # GW-09: literal tagged bytes and mode, not the tool's writer checked against itself.
    assert (root / "pairing" / "slack-pending.json").read_bytes() == _private(b'{\n  "x": 1\n}')
    assert (root / "pairing" / "telegram-approved.json").read_bytes() == _private(
        b'{\n  "1": {\n    "name": "old"\n  },\n  "2": {\n    "name": "b"\n  }\n}'
    )
    if os.name != "nt":
        for name in names:
            assert ((root / "pairing" / name).stat().st_mode & 0o777) == 0o600
    assert _image(root / "platforms") == alternate  # the alternate is read only
    assert execute(root, target) == [True]


@pytest.mark.parametrize("target", TARGETS)
def test_empty_legacy_directory_leaves_new_layout_active(tmp_path: Path, target: str) -> None:
    root = _home(tmp_path)
    (root / "pairing").mkdir()  # no content: the new layout is active and the legacy one is empty
    _write(root / "platforms" / "pairing" / "a.json", {"k": 1})
    before = _image(root)
    assert execute(root, target) == [True]
    assert _image(root) == before


@pytest.mark.parametrize("target", ["0.20.1", "0.21.6", "1.0.2"])
def test_any_legacy_entry_makes_legacy_active(tmp_path: Path, target: str) -> None:
    # _legacy_path_has_content: any entry, not only JSON (v2026.8.3:hermes_constants.py:730-776).
    root = _home(tmp_path)
    _write(root / "pairing" / "notes.txt", b"x")
    _write(root / "platforms" / "pairing" / "a.json", {"k": 1})
    assert execute(root, target) == [False]
    assert json.loads((root / "pairing" / "a.json").read_bytes()) == {"k": 1}


@pytest.mark.parametrize("target", TARGETS)
def test_active_directory_is_created_without_candidates(tmp_path: Path, target: str) -> None:
    root = _home(tmp_path)
    machine = replace(Machine.current(), umask=0o027)
    assert execute(root, target, machine=machine) == [False]
    assert (root / "platforms" / "pairing").is_dir()
    # Path.mkdir(parents=True) gives both levels 0o777 & ~umask (v2026.8.3:gateway/pairing.py:428).
    for rel in ("platforms", "platforms/pairing"):
        assert os.name == "nt" or (root / rel).stat().st_mode & 0o777 == 0o750
    assert list((root / "platforms" / "pairing").iterdir()) == []
    assert not (root / "pairing").exists()
    assert execute(root, target, machine=machine) == [True]


@pytest.mark.parametrize("target", ["0.20.1", "0.22.1", "1.0.2"])
def test_no_proved_gateway_start_writes_nothing(tmp_path: Path, target: str) -> None:
    root = _home(tmp_path, served=False)
    _write(root / "pairing" / "a.json", {"k": 1})
    _write(root / "platforms" / "pairing" / "a.json", {"j": 1})
    named = root / "profiles" / "work"
    _write(named / "platforms" / "pairing" / "b.json", {"j": 1})
    _write(named / "pairing" / "b.json", {"k": 1})
    before = _image(root)
    assert set(execute(root, target)) == {True}
    assert _image(root) == before


def test_bom_alternate_is_read_from_0216(tmp_path: Path) -> None:
    for target, merged in (("0.21.5", False), ("0.21.6", True)):
        root = _home(tmp_path / target)
        _write(root / "pairing" / "a.json", {"k": 1})
        _write(root / "platforms" / "pairing" / "a.json", codecs.BOM_UTF8 + b'{"j": 2}')
        assert execute(root, target) == [not merged]
        expected = {"j": 2, "k": 1} if merged else {"k": 1}
        assert json.loads((root / "pairing" / "a.json").read_bytes()) == expected


def _denies_reads() -> bool:
    return os.name != "nt" and os.geteuid() != 0


UNREADABLE_TEXT = ("Active pairing file left unchanged: the release would rewrite it without its current "
                   "content (read denied) or replace the link.")


@pytest.mark.parametrize("target", ["0.20.1", "0.21.6", "1.0.2"])
def test_denied_destination_is_isolated_and_siblings_publish(tmp_path: Path, target: str) -> None:
    """GW-04 (coordinator ruling): the release merges each file on its own. The independent a.json
    is published as the release publishes it; the read-denied b.json, which the release would
    rewrite from {} and so lose (credentials.md:381-386), is left byte-identical with ONE report."""
    if not _denies_reads():
        pytest.skip("mode 0 does not deny this account's reads")
    root = _home(tmp_path)
    _write(root / "pairing" / "keep", b"x")
    denied = root / "pairing" / "b.json"
    _write(denied, b'{"active":1}')
    _write(root / "platforms" / "pairing" / "a.json", {"separate": 2})
    _write(root / "platforms" / "pairing" / "b.json", {"other": 3})
    denied.chmod(0)
    try:
        before = denied.stat()
        skipped, owed = run_pass(root, target)
        assert skipped == [False]
        assert [(o.home, o.kind, o.message) for o in owed] == [
            ("root", "damaged", f"pairing-unreadable-active:pairing/b.json: {UNREADABLE_TEXT}"),
        ]
        after = denied.stat()
        assert (after.st_ino, after.st_mtime_ns, after.st_mode) == (before.st_ino, before.st_mtime_ns,
                                                                     before.st_mode)
        assert (root / "pairing" / "a.json").read_bytes() == _private(b'{\n  "separate": 2\n}')
        assert (root / "pairing" / "a.json").stat().st_mode & 0o777 == 0o600
        # A second migration: a.json is settled, b.json is still left and reported once.
        skipped, owed = run_pass(root, target)
        assert skipped == [False] and [o.kind for o in owed] == ["damaged"]
    finally:
        denied.chmod(0o600)
    assert denied.read_bytes() == b'{"active":1}'


def test_linked_active_file_is_held_not_replaced(tmp_path: Path) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "real.json", {"k": 1})
    try:
        (root / "pairing" / "a.json").symlink_to("real.json")
    except OSError as error:  # a standard Windows account lacks the symlink privilege
        pytest.skip(f"no symlinks here: {error}")
    _write(root / "platforms" / "pairing" / "a.json", {"j": 2})
    execute(root, "1.0.2", owed=(("root", "damaged"),))
    assert (root / "pairing" / "a.json").is_symlink()
    assert json.loads((root / "pairing" / "real.json").read_bytes()) == {"k": 1}


@pytest.mark.parametrize("data", [b'{"k": "\xff"}', b"\xff\xfe"])
def test_constructor_crash_stages_nothing(tmp_path: Path, data: bytes) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "a.json", {"k": 1})
    _write(root / "platforms" / "pairing" / "a.json", {"j": 2})
    _write(root / "platforms" / "pairing" / "b.json", data)
    before = _image(root)
    execute(root, "1.0.2", owed=(("root", "damaged"),))
    assert _image(root) == before


def test_active_path_that_is_a_file_crashes(tmp_path: Path) -> None:
    root = _home(tmp_path)
    _write(root / "platforms" / "pairing", b"not a directory")
    before = _image(root)
    execute(root, "1.0.2", owed=(("root", "damaged"),))
    assert _image(root) == before


@pytest.mark.parametrize("pair", PAIRS)
def test_golden(pair: harness.Pair, tmp_path: Path) -> None:
    root = harness.stage(pair.lineage, pair.from_release, tmp_path / "source")
    assert all(execute(root, pair.to_release))  # reference homes keep an empty legacy directory
    harness.assert_owned_matches(root, pair.lineage, pair.to_release, owned=OWNED)
    harness.assert_rest_untouched(root, pair.lineage, pair.from_release, owned=[*OWNED, *ENGINE])


def test_later_stages_through_final_release(tmp_path: Path) -> None:
    def seed(name: str) -> int:
        return RELEASES.index(name.removeprefix("fresh-"))

    lineages = sorted({p.lineage for p in PAIRS}, key=seed)
    chosen = [lineages[0], lineages[len(lineages) // 2], lineages[-1]]
    assert len(set(chosen)) == 3
    for lineage in chosen:
        stages = [p for p in PAIRS if p.lineage == lineage]
        root = harness.stage(lineage, stages[0].from_release, tmp_path / lineage)
        _write(root / "sessions" / "sessions.json", {"route": ROUTE})
        _write(root / "pairing" / "seed.json", {"k": 1})
        _write(root / "platforms" / "pairing" / "seed.json", {"j": 1})
        assert execute(root, stages[0].to_release)[0] is False
        for p in stages[1:]:
            assert execute(root, p.to_release)[0] is True
        assert stages[-1].to_release == RELEASES[-1]
        assert json.loads((root / "pairing" / "seed.json").read_bytes()) == {"j": 1, "k": 1}


def test_recovers_after_commit_intent(tmp_path: Path) -> None:
    target = "0.21.6"  # the stock environment is not needed for the launch proof at this target
    root = _home(tmp_path)
    _write(root / "pairing" / "a.json", {"k": 1})
    _write(root / "platforms" / "pairing" / "a.json", {"j": 2})
    child = subprocess.run(
        [sys.executable, "-c", "from test_pairing_open import execute, Path, sys; "
         "execute(Path(sys.argv[1]), sys.argv[2])", str(root), target],
        cwd=Path(__file__).parent,
        capture_output=True,
        timeout=60,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "golden"),
             "HERMES_UPGRADE_CRASH_IN_OP": "0"},
    )
    assert child.returncode == 70, child.stderr
    recovered = recover(discover(root), reporter=Mock(spec=api.Reporter))
    assert recovered and recovered.outcome == "completed"
    assert json.loads((root / "pairing" / "a.json").read_bytes()) == {"j": 2, "k": 1}
    assert execute(root, target) == [True]


# --- Acceptance through the unmocked launch resolver: root and a mux-served named home ---------------

def _team(root: Path) -> Path:
    named = root / "profiles" / "team"
    _write(named / "config.yaml", b"{}\n")
    _write(named / "pairing" / "keep", b"x")
    _write(named / "platforms" / "pairing" / "example.json", {"inert": 1})
    return named


@pytest.mark.parametrize("target", ["0.20.1", "0.21.6", "1.0.0", "1.0.2"])
def test_mux_served_named_home_merges_through_the_root_gateway(tmp_path: Path, target: str) -> None:
    root = _home(tmp_path)
    _write(root / "config.yaml", b"multiplex_profiles: true\n")
    named = _team(root)
    with readonly_views(discover(root)) as homes:
        owners = {h.id: (o.id if (o := launch.gateway_launch_home(h, target, homes=homes)) else None)
                  for h in homes}
    assert owners == {"root": "root", "profile:team": "root"}
    alternate = _image(named / "platforms")
    assert execute(root, target) == [False, False]  # root, then the named home
    assert (named / "pairing" / "example.json").read_bytes() == _private(b'{\n  "inert": 1\n}')
    assert _image(named / "platforms") == alternate
    assert (root / "platforms" / "pairing").is_dir()  # the root's own construction
    assert execute(root, target) == [True, True]


@pytest.mark.parametrize("target", ["0.20.1", "0.21.6", "1.0.2"])
def test_named_home_without_a_serving_gateway_is_left(tmp_path: Path, target: str) -> None:
    root = _home(tmp_path)
    named = _team(root)
    before = _image(named)
    with readonly_views(discover(root)) as homes:
        assert launch.gateway_launch_home(homes[1], target, homes=homes) is None
    execute(root, target)
    assert _image(named) == before


# --- GW-05: native, case-insensitive glob on Windows only ---------------------------------------------

@pytest.mark.parametrize(("family", "selected"), [("win32", True), ("linux", False), ("darwin", False)])
def test_uppercase_extension_follows_the_platform_glob(tmp_path: Path, family: str, selected: bool) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "keep", b"x")
    _write(root / "platforms" / "pairing" / "sample.JSON", {"imported": 1})
    _write(root / "platforms" / "pairing" / "other.Json", {"also": 2})
    machine = replace(Machine.current(), family=family)
    assert execute(root, "0.21.6", machine=machine) == [not selected]
    assert (root / "pairing" / "sample.JSON").exists() is selected
    if selected:
        assert (root / "pairing" / "sample.JSON").read_bytes() == _private(b'{\n  "imported": 1\n}')
        assert (root / "pairing" / "other.Json").read_bytes() == _private(b'{\n  "also": 2\n}')


def test_uppercase_extension_matches_the_host_glob(tmp_path: Path) -> None:
    # The reviewer's native witness: what this host's Path.glob selects is what is merged.
    root = _home(tmp_path)
    _write(root / "pairing" / "keep", b"x")
    alt = root / "platforms" / "pairing" / "sample.JSON"
    _write(alt, b'{"fixture":1}')
    selected = alt in alt.parent.glob("*.json")
    execute(root, "0.21.6")
    assert (root / "pairing" / "sample.JSON").exists() == selected


# --- GW-02: an alternate the release cannot list ------------------------------------------------------

UNLISTED_TEXT = ("Alternate pairing directory cannot be listed; nothing was merged from it, as the "
                 "release's directory scan finds nothing there.")


@pytest.mark.parametrize("target", ["0.21.6", "1.0.2"])
def test_unlistable_alternate_merges_nothing_and_the_pair_continues(tmp_path: Path, target: str) -> None:
    if not _denies_reads():
        pytest.skip("mode 0 does not deny this account's listing")
    root = _home(tmp_path)
    _write(root / "pairing" / "keep", b"x")
    hidden = root / "platforms" / "pairing"
    _write(hidden / "hidden.json", {"a": 1})
    (root / ".multiplex_opt_out_rewritten").write_bytes(b"x")  # a second, unaffected pass
    hidden.chmod(0)
    try:
        assert list(hidden.glob("*.json")) == []  # the native call the release makes
        before = _image(root / "pairing")
        steps = tuple(s for s in registry.steps(target) if s.id in (PASS, "multiplex-summary"))
        installation = discover(root)
        result = run(installation, [api.Migration(RELEASES[RELEASES.index(target) - 1], target, steps)],
                     reporter=Mock(spec=api.Reporter), evidence=detect(installation))
        assert result.completed == result.total == 1
        assert [(o.home, o.kind, o.message) for o in result.owed if o.kind == "damaged"] == [
            ("root", "damaged", f"pairing-unlisted-alternate:platforms/pairing: {UNLISTED_TEXT}"),
        ]
        assert _image(root / "pairing") == before
        assert not (root / ".multiplex_opt_out_rewritten").exists()  # the other pass published
    finally:
        hidden.chmod(0o700)
    assert json.loads((hidden / "hidden.json").read_bytes()) == {"a": 1}


# --- GW-08: prove a write is needed before the no-replace link policy ---------------------------------

def _link(link: Path, target: str) -> None:
    try:
        link.symlink_to(target)
    except OSError as error:  # a standard Windows account lacks the symlink privilege
        pytest.skip(f"no symlinks here: {error}")


@pytest.mark.parametrize("target", ["0.21.6", "1.0.2"])
def test_settled_readable_link_is_no_write_and_no_damage(tmp_path: Path, target: str) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "actual.json", {"same": 1})
    _link(root / "pairing" / "alias.json", "actual.json")
    _write(root / "platforms" / "pairing" / "alias.json", {"same": 1})
    before = _image(root)
    assert execute(root, target) == [True]
    assert _image(root) == before


def test_linked_destination_needing_a_write_is_still_kept(tmp_path: Path) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "actual.json", {"same": 1})
    _link(root / "pairing" / "alias.json", "actual.json")
    _write(root / "platforms" / "pairing" / "alias.json", {"same": 1, "new": 2})
    _write(root / "platforms" / "pairing" / "plain.json", {"p": 1})
    skipped, owed = run_pass(root, "1.0.2")
    assert skipped == [False]
    assert [(o.kind, o.message) for o in owed] == [
        ("damaged", f"pairing-unreadable-active:pairing/alias.json: {UNREADABLE_TEXT}"),
    ]
    assert (root / "pairing" / "alias.json").is_symlink()
    assert json.loads((root / "pairing" / "actual.json").read_bytes()) == {"same": 1}
    assert (root / "pairing" / "plain.json").read_bytes() == _private(b'{\n  "p": 1\n}')


# --- Link loops are what the native exists()/is_file() say of them: absent -----------------------------

def test_looping_alternate_is_absent(tmp_path: Path) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "a.json", {"k": 1})
    (root / "platforms").mkdir()
    _link(root / "platforms" / "pairing", "pairing")
    before = _image(root)
    assert execute(root, "1.0.2") == [True]
    assert _image(root) == before


def test_looping_alternate_file_is_skipped(tmp_path: Path) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "keep", b"x")
    _write(root / "platforms" / "pairing" / "a.json", {"k": 1})
    _link(root / "platforms" / "pairing" / "loop.json", "loop.json")
    assert execute(root, "1.0.2") == [False]
    assert (root / "pairing" / "a.json").read_bytes() == _private(b'{\n  "k": 1\n}')
    assert not (root / "pairing" / "loop.json").exists()


def test_looping_active_directory_is_the_constructor_crash(tmp_path: Path) -> None:
    root = _home(tmp_path)
    (root / "platforms").mkdir()
    _link(root / "platforms" / "pairing", "pairing")  # legacy is absent, so the new layout is active
    before = _image(root)
    execute(root, "1.0.2", owed=(("root", "damaged"),))
    assert _image(root) == before


# --- GW-09: the writer's literal bytes on both platforms, through the Machine's platform --------------

@pytest.mark.parametrize(("platform", "data"), [
    (POSIX, b'{\n  "k": "caf\xc3\xa9",\n  "n": {\n    "x": 1\n  }\n}'),
    (WINDOWS, b'{\r\n  "k": "caf\xc3\xa9",\r\n  "n": {\r\n    "x": 1\r\n  }\r\n}'),
])
def test_written_bytes_are_the_tagged_private_writer(tmp_path: Path, platform, data: bytes) -> None:
    root = _home(tmp_path)
    _write(root / "pairing" / "keep", b"x")
    _write(root / "platforms" / "pairing" / "a.json", {"k": "café", "n": {"x": 1}})
    machine = replace(Machine.current(), platform=platform)
    assert execute(root, "1.0.2", machine=machine) == [False]
    assert (root / "pairing" / "a.json").read_bytes() == data
    if platform is POSIX and os.name != "nt":
        assert (root / "pairing" / "a.json").stat().st_mode & 0o7777 == 0o600
