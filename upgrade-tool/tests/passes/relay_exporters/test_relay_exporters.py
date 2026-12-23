import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import run
from hermes_upgrade.lib.writers import POSIX, WINDOWS
from hermes_upgrade.lib.writers.dotenv import _lines
from hermes_upgrade.passes import plan, registry
from hermes_upgrade.passes.api import Registry
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.relay_exporters import BINDING, NOTICES, VARIANTS
from hermes_upgrade.passes.relay_exporters_memory import (
    blank_selector,
    deferred_conversion,
    defines_selector,
    selector_suppressed,
)

PASS = "relay-exporters"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)
PAIRS = [pair for target in TARGETS for pair in harness.pass_pairs(PASS, target)]

def _image(root: Path) -> dict:
    return {k: v for k, v in harness.snapshot(root).items() if k.partition("/")[0] != ".upgrade"}


def execute(root: Path, target: str, *, machine: Machine | None = None, owed=()) -> list[bool]:
    binding = BINDING if machine is None else replace(BINDING, machine=machine)
    planned = {t: {PASS: plan.PLANS[t][PASS]} for t in TARGETS}
    only = Registry(planned, plan.PASSES, {PASS: binding}, VARIANTS)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, only.steps(target))
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    assert result.completed == result.total == 1
    assert tuple((o.kind, o.message) for o in result.owed) == tuple(owed)
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list]


def _inputs(root: Path) -> None:
    # Active legacy bindings: the release converts them only with the installed Relay SDK (H08).
    (root / ".env").write_text(
        "HERMES_NEMO_RELAY_ATIF_ENABLED=true\nHERMES_NEMO_RELAY_ATIF_FILENAME_TEMPLATE=x\n"
    )
    named = root / "profiles" / "work"
    named.mkdir(parents=True)
    (named / ".env").write_text("HERMES_NEMO_RELAY_ATOF_ENABLED=1\n")


@pytest.mark.parametrize("target", TARGETS)
def test_release_inputs_are_left_for_hermes(tmp_path: Path, target: str) -> None:
    """Converts legacy Relay exporter bindings (H08).

    The decision needs facts the installation does not hold.
    """
    root = tmp_path / "home"
    root.mkdir()
    _inputs(root)
    before = _image(root)
    assert set(execute(root, target)) == {True}
    assert _image(root) == before
    assert not (root / 'relay-plugins.toml').exists()


@pytest.mark.parametrize("pair", PAIRS)
def test_golden(pair: harness.Pair, tmp_path: Path) -> None:
    root = harness.stage(pair.lineage, pair.from_release, tmp_path / "source")
    before = _image(root)
    assert set(execute(root, pair.to_release)) == {True}
    assert _image(root) == before


def test_later_stages_through_final_release(tmp_path: Path) -> None:
    def seed(name: str) -> int:
        return RELEASES.index(name.removeprefix("fresh-"))

    lineages = sorted({p.lineage for p in PAIRS}, key=seed)
    chosen = [lineages[0], lineages[len(lineages) // 2], lineages[-1]]
    assert len(set(chosen)) == 3
    for lineage in chosen:
        stages = [p for p in PAIRS if p.lineage == lineage]
        root = harness.stage(lineage, stages[0].from_release, tmp_path / lineage)
        before = _image(root)
        for p in stages:
            assert set(execute(root, p.to_release)) == {True}
        assert stages[-1].to_release == RELEASES[-1]
        assert _image(root) == before


MIGRATED_BLANK = (
    "# migrated to relay-plugins.toml: HERMES_NEMO_RELAY_ATIF_ENABLED=true\nHERMES_NEMO_RELAY_PLUGINS_TOML=\n"
)


def _blank(root: Path) -> bool:
    with readonly_views(discover(root)) as homes:
        return NOTICES["home-layout-relay-selector"].applies(homes[0])


@pytest.mark.parametrize(("env", "toml", "expected"), [
    # Eligible active lines with a blank selector: the next migration omits the selector line
    # (v1.0.2:hermes_cli/relay_plugin_migrate.py:164-170,192-196).
    ("HERMES_NEMO_RELAY_ATIF_ENABLED=true\nHERMES_NEMO_RELAY_PLUGINS_TOML=\n", False, True),
    ("export HERMES_NEMO_RELAY_ATOF_ENABLED='yes'\nHERMES_NEMO_RELAY_PLUGINS_TOML=\"  \"\n", False, True),
    # Already migrated beside a blank selector: the generated file is not selected.
    (MIGRATED_BLANK, True, True),
    (MIGRATED_BLANK, False, False),
    # A set selector, no selector, or bindings that are not active: nothing is suppressed.
    ("HERMES_NEMO_RELAY_ATIF_ENABLED=true\nHERMES_NEMO_RELAY_PLUGINS_TOML=/x.toml\n", False, False),
    ("HERMES_NEMO_RELAY_ATIF_ENABLED=true\n", False, False),
    ("HERMES_NEMO_RELAY_ATIF_ENABLED=false\nHERMES_NEMO_RELAY_PLUGINS_TOML=\n", False, False),
    ("HERMES_NEMO_RELAY_PLUGINS_TOML=\n", False, False),
])
def test_blank_selector_notice(tmp_path: Path, env: str, toml: bool, expected: bool) -> None:
    (tmp_path / ".env").write_text(env)
    if toml:
        (tmp_path / "relay-plugins.toml").write_text("version = 1\n")
    assert _blank(tmp_path) is expected


def test_blank_selector_notice_without_env(tmp_path: Path) -> None:
    assert _blank(tmp_path) is False


ENABLE = "HERMES_NEMO_RELAY_ATIF_ENABLED"
SELECTOR = "HERMES_NEMO_RELAY_PLUGINS_TOML"
# PASSES.md section 4, literal final texts.
H08 = ("(a)", "Relay exporter settings were not converted. "
              "Run hermes migrate relay with the Relay plugin installed.")
H09 = ("(a)", "The Relay exporter file may not be selected. "
              "Set HERMES_NEMO_RELAY_PLUGINS_TOML to the intended file.")
RELAY_NOTICES = ("home-layout-relay-convert", "home-layout-relay-selector")


def notices(root: Path, target: str) -> tuple[list[bool], list[tuple[str, str, str]]]:
    """The registered pass and its registered notices through the engine (no mocked predicate)."""
    steps = tuple(s for s in registry.steps(target) if s.id == PASS)
    rows = tuple(n for n in registry.notices(target) if n.id in RELAY_NOTICES)
    assert {n.id for n in rows} == set(RELAY_NOTICES)
    reporter = Mock(spec=api.Reporter)
    installation = discover(root)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, steps, notices=rows)
    result = run(installation, [migration], reporter=reporter, evidence=detect(installation))
    owed = sorted((o.home, o.kind, o.message) for o in result.owed)
    return [c.kwargs["skipped"] for c in reporter.step_finished.call_args_list], owed


def _expect(*items: tuple[str, str]) -> list[tuple[str, str, str]]:
    return sorted(("root", kind, text) for kind, text in items)


@pytest.mark.parametrize("target", ["0.21.4", "0.21.7", "1.0.2"])
@pytest.mark.parametrize(("name", "env", "expected"), [
    # GW-06: an eligible home whose conversion is deferred owes H08, with or without H09.
    ("eligible-no-selector", f"{ENABLE}=yes\n", (H08,)),
    ("ordinary-blank", f"{ENABLE}=yes\n{SELECTOR}=\n", (H08, H09)),
    ("export-quoted-blank", f"export {ENABLE}='on'\n{SELECTOR}=\"  \"\n", (H08, H09)),
    ("set-selector", f"{ENABLE}=yes\n{SELECTOR}=/x.toml\n", ()),
    ("disabled", f"{ENABLE}=false\n{SELECTOR}=\n", ()),
    # GW-07: physical lines are universal-newline lines: a vertical tab or form feed does not end
    # the comment, so the enable inside it is inert (str.splitlines would split there).
    ("vertical-tab-comment", f"# inert\v{ENABLE}=yes\n{SELECTOR}=\n", ()),
    ("form-feed-comment", f"# inert\f{ENABLE}=yes\n{SELECTOR}=\n", ()),
    ("file-separator-comment", f"# inert\x1c{ENABLE}=yes\n{SELECTOR}=\n", ()),
    # A lone CR is a line end for the release's reader.
    ("cr-lines", f"{ENABLE}=yes\r{SELECTOR}=\r", (H08, H09)),
    ("bom-crlf", f"\ufeff{ENABLE}=yes\r\n{SELECTOR}=\r\n", (H08, H09)),
])
def test_registered_notices_through_the_engine(
    tmp_path: Path, target: str, name: str, env: str, expected: tuple,
) -> None:
    root = tmp_path / "home"
    root.mkdir()
    (root / ".env").write_bytes(env.encode())
    before = _image(root)
    skipped, owed = notices(root, target)
    assert skipped == [True]
    assert owed == _expect(*expected)
    assert _image(root) == before


def test_notices_are_per_home(tmp_path: Path) -> None:
    root = tmp_path / "home"
    (root / "profiles" / "work").mkdir(parents=True)
    (root / "profiles" / "work" / ".env").write_bytes(f"{ENABLE}=1\n".encode())
    _, owed = notices(root, "1.0.2")
    assert owed == [("profile:work", *H08)]


# GW-07, Windows name folding: the writer's _env_line_defines_key compares
# _env_var_policy_name(...), which upper-cases on Windows only (v1.0.2:hermes_cli/config.py:142-146,
# 2345-2364); the eligibility parse is exact-key everywhere (relay_plugin_migrate.py:152-176).
CASE_ALIAS = f"{ENABLE}=yes\n{SELECTOR.lower()}=\n"


@pytest.mark.parametrize(("platform", "expected"), [(POSIX, False), (WINDOWS, True)])
def test_selector_assignment_folds_where_the_writer_folds(
    tmp_path: Path, platform, expected: bool,
) -> None:
    (tmp_path / ".env").write_bytes(CASE_ALIAS.encode())
    machine = replace(Machine.current(), platform=platform)
    with readonly_views(discover(tmp_path)) as homes:
        assert blank_selector(homes[0], machine) is expected
        assert deferred_conversion(homes[0]) is True  # exact-key eligibility on both platforms
    lines = env_lines_of(CASE_ALIAS)
    assert selector_suppressed(lines, toml=lambda: False, fold_env_keys=platform.fold_env_keys) is expected


@pytest.mark.parametrize("line", [
    f"{SELECTOR}=", f"export {SELECTOR}=", f"export   {SELECTOR} = ", f"  {SELECTOR}\t=x",
])
def test_selector_line_shapes_match_the_writer(line: str) -> None:
    for fold in (False, True):
        assert defines_selector(line, fold_env_keys=fold)
    assert not defines_selector(f"# {line}", fold_env_keys=True)
    assert not defines_selector(line.replace(SELECTOR, SELECTOR.lower()), fold_env_keys=False)
    assert defines_selector(line.replace(SELECTOR, SELECTOR.lower()), fold_env_keys=True)


def test_migrated_lowercase_blank_selector_on_windows(tmp_path: Path) -> None:
    env = f"# migrated to relay-plugins.toml: {ENABLE}=true\n{SELECTOR.lower()}=\n"
    (tmp_path / ".env").write_bytes(env.encode())
    (tmp_path / "relay-plugins.toml").write_text("version = 1\n")
    with readonly_views(discover(tmp_path)) as homes:
        assert blank_selector(homes[0], replace(Machine.current(), platform=WINDOWS)) is True
        assert blank_selector(homes[0], replace(Machine.current(), platform=POSIX)) is False
        assert deferred_conversion(homes[0]) is False


def test_native_writer_key_case(tmp_path: Path) -> None:
    # The reviewer's native witness: the host's own rule (Windows folds, POSIX does not).
    (tmp_path / ".env").write_bytes(CASE_ALIAS.encode())
    with readonly_views(discover(tmp_path)) as homes:
        assert blank_selector(homes[0]) is (os.name == "nt")


def env_lines_of(text: str) -> list[str]:
    return list(_lines(text.encode())[0])


# GW-07-TOML: the release tests every .env condition before it touches relay-plugins.toml
# (v1.0.2:hermes_cli/relay_plugin_migrate.py:156-191), so a home without a selector assignment never
# asks for the file, and a path that cannot be resolved is unknown, never a failure of the pair.
@pytest.mark.parametrize("env", [
    "# no exporter settings\n",
    f"# migrated to relay-plugins.toml: {ENABLE}=true\n",
    f"{ENABLE}=yes\n{SELECTOR}=\n",
    f"{SELECTOR}=/x.toml\n",
    f"{SELECTOR}=\n",
])
def test_generated_file_is_asked_for_last(env: str) -> None:
    def never() -> bool:
        raise AssertionError("asked for relay-plugins.toml")

    assert selector_suppressed(env_lines_of(env), toml=never, fold_env_keys=False) is env.startswith(ENABLE)


@pytest.mark.parametrize("shape", ["loop", "denied"])
@pytest.mark.parametrize(("env", "expected"), [
    (None, ()),
    ("# no exporter settings\n", ()),
    (MIGRATED_BLANK, ()),  # the only case that asks for the file: no proof of a generated one
    (f"{ENABLE}=yes\n{SELECTOR}=\n", (H08, H09)),
])
def test_unresolvable_generated_file_never_fails_the_pair(
    tmp_path: Path, shape: str, env: str | None, expected: tuple,
) -> None:
    root, closed = tmp_path / "home", tmp_path / "closed"
    root.mkdir()
    closed.mkdir()
    if env is not None:
        (root / ".env").write_text(env)
    toml, marker = root / "relay-plugins.toml", root / ".multiplex_opt_out_rewritten"
    try:
        toml.symlink_to("relay-plugins.toml" if shape == "loop" else closed / "deep" / "file")
    except OSError as error:  # a standard Windows account lacks the symlink privilege
        pytest.skip(f"no symlinks here: {error}")
    marker.write_text("unrelated staged work")
    installation = discover(root)
    steps = tuple(s for s in registry.steps("1.0.2") if s.id in (PASS, "multiplex-summary"))
    rows = tuple(n for n in registry.notices("1.0.2") if n.id in RELAY_NOTICES)
    assert len(steps) == len(rows) == 2
    closed.chmod(0)
    try:
        result = run(installation, [api.Migration("1.0.1", "1.0.2", steps, notices=rows)],
                     reporter=Mock(spec=api.Reporter), evidence=detect(installation))
    finally:
        closed.chmod(0o700)
    assert result.completed == 1
    assert not marker.exists()
    relay = [(o.kind, o.message) for o in result.owed if "Relay" in o.message]
    assert sorted(relay) == sorted(expected)
    assert toml.is_symlink()
