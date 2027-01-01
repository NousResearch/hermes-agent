"""A core uv.lock bump reaches installs with plugin members (#91424, #91931).

The generation build seeds a plugin-enabled resolve from the previous generation's lock; uv keeps
every seeded pin that still resolves. These run the real ``pm.install.sync_venv`` (real uv,
offline fixture wheels, temp homes) through an update: core's lock moves a transitive and the new
generation must carry core's version, while pins only a plugin brings stay where they were.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import hermes_yaml as yaml

import pm.workspace as ws
from tests.pm import _fixtures

pytestmark = pytest.mark.skipif(shutil.which("uv") is None, reason="uv not on PATH")


def _versions(lock: Path, name: str) -> list[str]:
    return [p["version"] for p in tomllib.loads(lock.read_text(encoding="utf-8"))["package"] if p["name"] == name]


@pytest.fixture
def update(tmp_path, monkeypatch):
    """Core needs pkga, which needs pkgb>=1.2,<2; core's lock starts at pkgb 1.2."""
    import pm.install
    import pm.paths

    wheels = tmp_path / "wheels"
    wheels.mkdir()
    _fixtures._wheel(wheels, "pkga", "1.0", ["pkgb>=1.2,<2"])
    _fixtures._wheel(wheels, "pkgb", "1.2")
    _fixtures._wheel(wheels, "pkgc", "1.0")
    core = tmp_path / "core"
    core.mkdir()
    (core / "pyproject.toml").write_text(
        '[project]\nname="core-proof"\nversion="1"\nrequires-python=">=3.11"\ndependencies=["pkga==1.0"]\n'
        f'[tool.uv]\npackage=false\nno-index=true\nfind-links=[{json.dumps(wheels.as_posix())}]\n',
        encoding="utf-8")
    uv = shutil.which("uv")
    subprocess.run([uv, "lock", "--offline"], cwd=core, check=True, capture_output=True, text=True, timeout=120)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(tmp_path / "tools"))
    monkeypatch.setattr(pm.paths, "repo_root", lambda: core)
    monkeypatch.setattr(ws.paths, "repo_root", lambda: core)
    monkeypatch.setattr(pm.install, "lazy_installs_allowed", lambda: True)
    monkeypatch.setattr("pm._uv._toolchain", lambda **kwargs: (Path(uv), Path(sys.executable)))

    def plugin(name: str, *requirements: str) -> None:
        directory = home / "plugins" / name
        directory.mkdir(parents=True)
        (directory / "plugin.yaml").write_text(f"name: {name}\n", encoding="utf-8")
        (directory / "pyproject.toml").write_text(
            f'[project]\nname="{name}"\nversion="1"\nrequires-python=">=3.11"\n'
            f'dependencies={json.dumps(list(requirements))}\n', encoding="utf-8")

    def enable(*names: str) -> None:
        (home / "config.yaml").write_text(yaml.safe_dump({"plugins": {"enabled": list(names)}}), encoding="utf-8")

    def sync() -> Path:
        from pm.environments import runtime_facts_path
        from pm.lock import Facts

        pm.install.sync_venv(explicit=True, evict_incompatible_plugins=True)
        return Path(Facts(runtime_facts_path(core), strict=True).get("venv")["resolved_lock"])

    def ship(name: str, version: str) -> None:
        """Upstream releases *name* *version* and core's lock picks it up."""
        _fixtures._wheel(wheels, name, version)
        subprocess.run([uv, "lock", "--offline", "-P", name], cwd=core, check=True, capture_output=True,
                       text=True, timeout=120)

    enable()
    return core, home, plugin, enable, sync, ship


def test_core_lock_bump_reaches_a_plugin_generation_and_leaves_plugin_pins(update):
    core, _home, plugin, enable, sync, ship = update
    plugin("unrelated", "pkgc>=1,<2")
    enable("unrelated")
    first = sync()
    assert _versions(first, "pkgb") == ["1.2"] and _versions(first, "pkgc") == ["1.0"]

    ship("pkgb", "1.3")
    # A newer pkgc is on the index too, but no core pin moved it: the plugin's seeded pin stays.
    _fixtures._wheel(core.parent / "wheels", "pkgc", "1.1")
    assert _versions(core / "uv.lock", "pkgb") == ["1.3"]
    second = sync()

    assert second != first
    assert _versions(second, "pkgb") == ["1.3"]
    assert _versions(second, "pkgc") == ["1.0"]


def test_plugin_pinning_the_old_version_is_disabled_and_the_update_completes(update):
    from pm.install import venv_is_current

    core, home, plugin, enable, sync, ship = update
    plugin("unrelated", "pkgc>=1,<2")
    plugin("pinned", "pkgb==1.2")
    enable("unrelated", "pinned")
    assert _versions(sync(), "pkgb") == ["1.2"]

    ship("pkgb", "1.3")
    lock = sync()

    assert _versions(lock, "pkgb") == ["1.3"]
    assert "pinned" not in (lock.parent / "pyproject.toml").read_text(encoding="utf-8")
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["plugins"]
    assert plugins["enabled"] == ["unrelated"] and plugins["disabled"] == ["pinned"]
    from pm.receipt import latest

    warnings = json.dumps(latest().get("warnings"))
    # The resolver's verdict, from the bisect that rebuilds the plugins one by one on core's pins.
    assert "Disabled plugin 'pinned'" in warnings and "no longer builds with it" in warnings
    assert "pkgb" in warnings
    assert venv_is_current(project_root=core) is True


def test_member_less_generation_still_installs_core_lock_frozen(update):
    core, _home, _plugin, _enable, sync, ship = update
    assert _versions(sync(), "pkgb") == ["1.2"]
    ship("pkgb", "1.3")
    lock = sync()
    assert lock.read_bytes() == (core / "uv.lock").read_bytes()


def test_a_bump_to_one_platform_fork_moves_that_fork(tmp_path):
    """core forks a package by platform; bumping only the lower fork must still move it."""
    def lock(path, packages):
        body = "".join(
            f'[[package]]\nname = "{n}"\nversion = "{v}"\nsource = {{ registry = "https://pypi.org/simple" }}\n'
            f'resolution-markers = ["{marker}"]\n\n'
            for n, v, marker in packages)
        path.write_text("version = 1\n\n" + body, encoding="utf-8")
        return path

    win, other = "sys_platform == 'win32'", "sys_platform != 'win32'"
    seed = lock(tmp_path / "seed.lock", [("numpy", "1.26.4", win), ("numpy", "2.1.0", other)])
    core = lock(tmp_path / "core.lock", [("numpy", "1.26.5", win), ("numpy", "2.1.0", other)])

    assert ws.core_lock_upgrades(core, seed) == ["numpy==1.26.5; (sys_platform == 'win32')"]


def test_parenthesized_or_fork_keeps_the_right_seed_pin_on_host_narrowing(tmp_path):
    """An OR fork is opaque but grouping parentheses must not defeat host-narrowed matching."""
    def lock(path, rows):
        packages = "".join(
            f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
            f'source = {{ registry = "https://pypi.org/simple" }}\n'
            f'resolution-markers = [{json.dumps(condition)}]\n\n'
            for name, version, condition in rows
        )
        path.write_text("version = 1\n\n" + packages, encoding="utf-8")
        return path

    earlier_or_later = "python_full_version < '3.12' or python_full_version >= '3.14'"
    middle = "python_full_version >= '3.12' and python_full_version < '3.14'"
    host = "sys_platform == 'linux' and platform_machine == 'x86_64'"
    seed = lock(tmp_path / "seed.lock", [
        ("pkgb", "1.2", f"({earlier_or_later}) and {host}"),
        ("pkgb", "2.0", f"({middle}) and {host}"),
    ])
    core = lock(tmp_path / "core.lock", [
        ("pkgb", "1.3", earlier_or_later),
        ("pkgb", "2.0", middle),
    ])

    # Before the fix, the grouped OR marker falls back to both seeded versions;
    # the unrelated 2.0 fork prevents the required 1.2 -> 1.3 convergence.
    assert ws.core_lock_upgrades(core, seed) == [f"pkgb==1.3; ({earlier_or_later})"]


def test_a_bump_to_one_python_fork_moves_it_on_a_host_narrowed_generation(update):
    """The generation's forks carry the host restriction core's lock does not; the bump still moves."""
    from pm.environments import runtime_facts_path, venv_python
    from pm.lock import Facts

    core, _home, plugin, enable, sync, ship = update
    _fixtures._wheel(core.parent / "wheels", "pkgb", "2.0")
    manifest = core / "pyproject.toml"
    forked = json.dumps(["pkgb>=1.2,<2; python_version >= '3.14'", "pkgb>=2,<3; python_version < '3.14'"])
    manifest.write_text(manifest.read_text(encoding="utf-8").replace('dependencies=["pkga==1.0"]', f"dependencies={forked}"),
                        encoding="utf-8")
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    plugin("unrelated", "pkgc>=1,<2")
    enable("unrelated")
    assert sorted(_versions(sync(), "pkgb")) == ["1.2", "2.0"]

    ship("pkgb", "1.3")
    second = sync()

    assert sorted(_versions(second, "pkgb")) == ["1.3", "2.0"]
    environment = Path(Facts(runtime_facts_path(core), strict=True).get("venv")["environment"])
    installed = subprocess.run([str(venv_python(environment)), "-I", "-c", "import pkgb; print(pkgb.__version__)"],
                               check=True, capture_output=True, text=True, timeout=60).stdout.strip()
    assert installed == ("1.3" if sys.version_info >= (3, 14) else "2.0")


def test_a_plugin_holding_a_core_pin_lower_keeps_it_while_core_does_not_move(update):
    """A plugin may hold a core transitive below core's pin, within core's ranges (pm/AGENTS.md)."""
    _core, home, plugin, enable, sync, ship = update
    ship("pkgb", "1.3")
    sync()
    plugin("holdback", "pkgb>=1.2,<1.3")
    enable("holdback")
    assert _versions(sync(), "pkgb") == ["1.2"]

    # Each rebuild seeds from 1.2 while core's lock, which did not move, holds 1.3.
    for enabled in (("holdback", "unrelated"), ("holdback", "unrelated", "another")):
        plugin(enabled[-1], "pkgc>=1,<2")
        enable(*enabled)
        assert _versions(sync(), "pkgb") == ["1.2"]
        assert yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8"))["plugins"]["enabled"] == list(enabled)


def test_a_seed_without_a_core_lock_record_moves_pins_only_as_far_as_plugins_allow(update):
    """A generation built before core-uv.lock existed cannot tell whether core moved a pin (#157146)."""
    core, home, plugin, enable, sync, ship = update
    wheels = core.parent / "wheels"
    _fixtures._wheel(wheels, "pkgd", "1.0")
    manifest = core / "pyproject.toml"
    manifest.write_text(manifest.read_text(encoding="utf-8-sig").replace('"pkga==1.0"', '"pkga==1.0", "pkgd>=1,<2"'),
                        encoding="utf-8")
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    ship("pkgb", "1.3")
    plugin("holdback", "pkgb>=1.2,<1.3")
    enable("holdback")
    seed = sync()
    assert _versions(seed, "pkgb") == ["1.2"]
    seed.with_name(ws.CORE_LOCK_RECORD).unlink()
    ship("pkgd", "1.1")
    _fixtures._wheel(wheels, "pkgd", "1.2")  # a release core's lock never took

    plugin("unrelated", "pkgc>=1,<2")
    enable("holdback", "unrelated")
    lock = sync()

    assert _versions(lock, "pkgb") == ["1.2"] and _versions(lock, "pkgd") == ["1.1"]
    assert yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))["plugins"]["enabled"] == [
        "holdback", "unrelated"]


def test_a_recorded_seed_with_a_held_back_pin_keeps_the_plugin_when_core_bumps_again(update):
    """A core bump on a pin the seed already held below core-uv.lock becomes a ceiling (#173951)."""
    core, home, plugin, enable, sync, ship = update
    wheels = core.parent / "wheels"
    _fixtures._wheel(wheels, "pkgd", "1.0")
    manifest = core / "pyproject.toml"
    manifest.write_text(manifest.read_text(encoding="utf-8-sig").replace('"pkga==1.0"', '"pkga==1.0", "pkgd>=1,<2"'),
                        encoding="utf-8")
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    ship("pkgb", "1.3")
    plugin("holdback", "pkgb>=1.2,<1.3")
    enable("holdback")
    seed = sync()
    assert _versions(seed, "pkgb") == ["1.2"]
    assert seed.with_name(ws.CORE_LOCK_RECORD).is_file()

    ship("pkgb", "1.4")
    ship("pkgd", "1.1")
    _fixtures._wheel(wheels, "pkgd", "1.2")  # a release core's lock never took

    plugin("unrelated", "pkgc>=1,<2")
    enable("holdback", "unrelated")
    lock = sync()

    assert _versions(lock, "pkgb") == ["1.2"] and _versions(lock, "pkgd") == ["1.1"]
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))["plugins"]
    assert plugins["enabled"] == ["holdback", "unrelated"]
    assert not plugins.get("disabled")


def test_a_recorded_seed_with_a_held_back_pin_converges_to_cores_pin_when_cap_lifts(update):
    """Once the plugin cap lifts, the ceiling moves a held-back pin onto core's exact version."""
    core, _home, plugin, enable, sync, ship = update
    wheels = core.parent / "wheels"
    ship("pkgb", "1.3")
    plugin("holdback", "pkgb>=1.2,<1.3")
    plugin("unrelated", "pkgc>=1,<2")
    enable("holdback", "unrelated")
    seed = sync()
    assert _versions(seed, "pkgb") == ["1.2"]
    assert seed.with_name(ws.CORE_LOCK_RECORD).is_file()

    ship("pkgb", "1.4")
    _fixtures._wheel(wheels, "pkgb", "1.5")  # a release core's lock never took
    enable("unrelated")
    lock = sync()

    assert _versions(lock, "pkgb") == ["1.4"]


@pytest.mark.parametrize(("requirement", "expected"), [("pkgb>=1.3,<1.4", "1.3"), ("pkgb>=1.3,<2", "1.4")])
def test_a_recorded_seed_pinned_above_cores_lock_gets_a_ceiling_when_core_bumps(update, requirement, expected):
    """A seed a plugin held above core-uv.lock gets a ceiling: a capped plugin stays, an uncapped pin converges."""
    core, home, plugin, enable, sync, ship = update
    wheels = core.parent / "wheels"
    _fixtures._wheel(wheels, "pkgb", "1.3")  # on the index, but core's lock stays at 1.2
    plugin("above", requirement)
    plugin("unrelated", "pkgc>=1,<2")
    enable("above", "unrelated")
    seed = sync()
    assert _versions(seed, "pkgb") == ["1.3"]
    assert _versions(seed.with_name(ws.CORE_LOCK_RECORD), "pkgb") == ["1.2"]

    ship("pkgb", "1.4")
    _fixtures._wheel(wheels, "pkgb", "1.5")  # a release core's lock never took
    assert ws.core_lock_upgrades(core / "uv.lock", seed) == ["pkgb<=1.4"]
    lock = sync()

    assert _versions(lock, "pkgb") == [expected]
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))["plugins"]
    assert plugins["enabled"] == ["above", "unrelated"] and not plugins.get("disabled")


def test_a_recorded_seed_ceiling_still_evicts_when_core_manifest_raises_the_floor(update):
    """A genuine conflict between core's manifest floor and a plugin's cap still disables the plugin."""
    core, home, plugin, enable, sync, ship = update
    wheels = core.parent / "wheels"
    ship("pkgb", "1.3")
    plugin("holdback", "pkgb>=1.2,<1.3")
    plugin("unrelated", "pkgc>=1,<2")
    enable("holdback", "unrelated")
    seed = sync()
    assert _versions(seed, "pkgb") == ["1.2"]
    assert seed.with_name(ws.CORE_LOCK_RECORD).is_file()

    # Core's own manifest now requires pkga==2.0 -> pkgb>=1.4,<2, genuinely excluding holdback.
    _fixtures._wheel(wheels, "pkgb", "1.4")
    _fixtures._wheel(wheels, "pkga", "2.0", ["pkgb>=1.4,<2"])
    manifest = core / "pyproject.toml"
    manifest.write_text(manifest.read_text(encoding="utf-8-sig").replace('"pkga==1.0"', '"pkga==2.0"'),
                        encoding="utf-8")
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    lock = sync()

    assert _versions(lock, "pkgb") == ["1.4"]
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))["plugins"]
    assert plugins["enabled"] == ["unrelated"] and plugins["disabled"] == ["holdback"]


def test_core_lock_upgrades_emits_ceiling_with_markers_for_a_fork_held_below_recorded_core_lock(tmp_path):
    """A recorded seed holding one platform fork below core-uv.lock gets a ceiling with its marker."""
    def lock(path, packages):
        body = "".join(
            f'[[package]]\nname = "{n}"\nversion = "{v}"\nsource = {{ registry = "https://pypi.org/simple" }}\n'
            f'resolution-markers = ["{marker}"]\n\n'
            for n, v, marker in packages)
        path.write_text("version = 1\n\n" + body, encoding="utf-8")
        return path

    win, other = "sys_platform == 'win32'", "sys_platform != 'win32'"
    seed = lock(tmp_path / "seed.lock", [("numpy", "1.26.3", win), ("numpy", "2.1.0", other)])
    lock(tmp_path / ws.CORE_LOCK_RECORD, [("numpy", "1.26.4", win), ("numpy", "2.1.0", other)])
    core = lock(tmp_path / "core.lock", [("numpy", "1.26.5", win), ("numpy", "2.2.0", other)])

    assert ws.core_lock_upgrades(core, seed) == [
        "numpy<=1.26.5; (sys_platform == 'win32')",
        "numpy==2.2.0; (sys_platform != 'win32')",
    ]


def test_newly_added_core_pin_emits_ceiling_and_keeps_capped_plugin(update):
    """When core newly pins a package absent from core-uv.lock, a plugin's seed pin gets a ceiling."""
    core, home, plugin, enable, sync, _ship = update
    wheels = core.parent / "wheels"
    _fixtures._wheel(wheels, "pkge", "1.0")
    plugin("capped", "pkge>=1,<1.1")
    enable("capped")
    seed = sync()
    assert _versions(seed, "pkge") == ["1.0"]
    assert _versions(seed.with_name(ws.CORE_LOCK_RECORD), "pkge") == []

    # Core adds an optional extra pinning pkge 1.1 while capped already held pkge 1.0 in seed.
    _fixtures._wheel(wheels, "pkge", "1.1")
    manifest = core / "pyproject.toml"
    manifest.write_text(
        manifest.read_text(encoding="utf-8-sig") + '\n[project.optional-dependencies]\nvoice = ["pkge>=1,<2"]\n',
        encoding="utf-8",
    )
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    assert _versions(core / "uv.lock", "pkge") == ["1.1"]
    assert ws.core_lock_upgrades(core / "uv.lock", seed) == ["pkge<=1.1"]

    lock = sync()
    assert _versions(lock, "pkge") == ["1.0"]
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))["plugins"]
    assert plugins["enabled"] == ["capped"]
    assert not plugins.get("disabled")


def test_merged_historical_forks_held_below_recorded_core_lock_emit_ceiling_and_keep_plugin(update):
    """Merging historical forks that were each held below core-uv.lock emits a ceiling and keeps the plugin."""
    core, home, plugin, enable, sync, _ship = update
    wheels = core.parent / "wheels"
    for ver in ("1.1", "1.2", "2.1", "2.2"):
        _fixtures._wheel(wheels, "multifork", ver)
    manifest = core / "pyproject.toml"
    forked = json.dumps([
        "multifork>=1,<2; python_version < '3.13'",
        "multifork>=2,<3; python_version >= '3.13'",
    ])
    manifest.write_text(
        manifest.read_text(encoding="utf-8-sig").replace('dependencies=["pkga==1.0"]', f"dependencies={forked}"),
        encoding="utf-8",
    )
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    assert sorted(_versions(core / "uv.lock", "multifork")) == ["1.2", "2.2"]

    plugin(
        "holdback",
        "multifork>=1,<1.2; python_version < '3.13'",
        "multifork>=2,<2.2; python_version >= '3.13'",
    )
    enable("holdback")
    seed = sync()
    assert sorted(_versions(seed, "multifork")) == ["1.1", "2.1"]
    assert sorted(_versions(seed.with_name(ws.CORE_LOCK_RECORD), "multifork")) == ["1.2", "2.2"]

    # Core broadens its manifest and merges the forks into a single unforked 3.0 pin.
    _fixtures._wheel(wheels, "multifork", "3.0")
    manifest.write_text(
        manifest.read_text(encoding="utf-8-sig").replace(f"dependencies={forked}", 'dependencies=["multifork>=1,<4"]'),
        encoding="utf-8",
    )
    subprocess.run(
        [shutil.which("uv"), "lock", "--offline", "-P", "multifork"],
        cwd=core, check=True, capture_output=True, timeout=120,
    )
    assert _versions(core / "uv.lock", "multifork") == ["3.0"]
    assert ws.core_lock_upgrades(core / "uv.lock", seed) == ["multifork<=3.0"]
    assert ws.core_lock_upgrades(core / "uv.lock", seed, python=Path(sys.executable)) == ["multifork<=3.0"]

    plugin("unrelated", "pkgc>=1,<2")
    enable("holdback", "unrelated")
    lock = sync()
    assert sorted(_versions(lock, "multifork")) == ["1.1", "2.1"]
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))["plugins"]
    assert plugins["enabled"] == ["holdback", "unrelated"]
    assert not plugins.get("disabled")


def test_partially_merged_historical_forks_held_below_recorded_core_lock_emit_ceiling_and_keep_plugin(update):
    """Merging Python forks on the host platform while another platform stays forked keeps the ceiling."""
    core, home, plugin, enable, sync, _ship = update
    wheels = core.parent / "wheels"
    for ver in ("1.1", "1.2", "2.1", "2.2", "4.0"):
        _fixtures._wheel(wheels, "multifork", ver)
    host_plat = sys.platform
    manifest = core / "pyproject.toml"
    forked = json.dumps([
        f"multifork>=1,<2; sys_platform == '{host_plat}' and python_version < '3.13'",
        f"multifork>=2,<3; sys_platform == '{host_plat}' and python_version >= '3.13'",
        f"multifork>=4,<5; sys_platform != '{host_plat}'",
    ])
    manifest.write_text(
        manifest.read_text(encoding="utf-8-sig").replace('dependencies=["pkga==1.0"]', f"dependencies={forked}"),
        encoding="utf-8",
    )
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    assert sorted(_versions(core / "uv.lock", "multifork")) == ["1.2", "2.2", "4.0"]

    plugin(
        "holdback",
        "multifork>=1,<1.2; python_version < '3.13'",
        "multifork>=2,<2.2; python_version >= '3.13'",
    )
    enable("holdback")
    seed = sync()
    assert sorted(_versions(seed, "multifork")) == ["1.1", "2.1"]
    assert sorted(_versions(seed.with_name(ws.CORE_LOCK_RECORD), "multifork")) == ["1.2", "2.2", "4.0"]

    # Core merges the host's two Python forks into one platform-marked 3.0 pin while keeping the other platform at 4.0.
    _fixtures._wheel(wheels, "multifork", "3.0")
    partially_merged = json.dumps([
        f"multifork>=1,<4; sys_platform == '{host_plat}'",
        f"multifork>=4,<5; sys_platform != '{host_plat}'",
    ])
    manifest.write_text(
        manifest.read_text(encoding="utf-8-sig").replace(f"dependencies={forked}", f"dependencies={partially_merged}"),
        encoding="utf-8",
    )
    subprocess.run(
        [shutil.which("uv"), "lock", "--offline", "-P", "multifork"],
        cwd=core, check=True, capture_output=True, timeout=120,
    )
    assert sorted(_versions(core / "uv.lock", "multifork")) == ["3.0", "4.0"]
    # In-place uv lock retains both merged resolution-markers on 3.0; both forms must emit <=3.0.
    in_place = ws.core_lock_upgrades(core / "uv.lock", seed)
    assert len(in_place) == 1 and in_place[0].startswith("multifork<=3.0; ")
    assert ws.core_lock_upgrades(core / "uv.lock", seed, python=Path(sys.executable)) == in_place

    # A fresh lock simplifies 3.0's resolution-markers to the single host platform marker.
    (core / "uv.lock").unlink()
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    assert sorted(_versions(core / "uv.lock", "multifork")) == ["3.0", "4.0"]
    expected = [f"multifork<=3.0; (sys_platform == '{host_plat}')"]
    assert ws.core_lock_upgrades(core / "uv.lock", seed) == expected
    assert ws.core_lock_upgrades(core / "uv.lock", seed, python=Path(sys.executable)) == expected

    plugin("unrelated", "pkgc>=1,<2")
    enable("holdback", "unrelated")
    lock = sync()
    assert sorted(_versions(lock, "multifork")) == ["1.1", "2.1"]
    plugins = yaml.safe_load((home / "config.yaml").read_text(encoding="utf-8-sig"))["plugins"]
    assert plugins["enabled"] == ["holdback", "unrelated"]
    assert not plugins.get("disabled")


def test_core_lock_upgrades_fork_partition_changes(tmp_path):
    """Merged, partially merged, equal, split, and host-collapsed forks choose <= vs == accurately."""
    def lock(path, packages):
        body = ""
        for name, version, marker in packages:
            marker_line = f'resolution-markers = [{json.dumps(marker)}]\n' if marker else ""
            body += (
                f'[[package]]\nname = "{name}"\nversion = "{version}"\n'
                f'source = {{ registry = "https://pypi.org/simple" }}\n{marker_line}\n'
            )
        path.write_text("version = 1\n\n" + body, encoding="utf-8")
        return path

    lt313, ge313 = "python_full_version < '3.13'", "python_full_version >= '3.13'"
    py = Path(sys.executable)

    # 1. Merged forks held below recorded core lock -> ceiling (with and without target python).
    merged_dir = tmp_path / "merged_held"
    merged_dir.mkdir()
    seed = lock(merged_dir / "seed.lock", [("multifork", "1.1", lt313), ("multifork", "2.1", ge313)])
    lock(merged_dir / ws.CORE_LOCK_RECORD, [("multifork", "1.2", lt313), ("multifork", "2.2", ge313)])
    core = lock(merged_dir / "core.lock", [("multifork", "3.0", None)])
    assert ws.core_lock_upgrades(core, seed) == ["multifork<=3.0"]
    assert ws.core_lock_upgrades(core, seed, python=py) == ["multifork<=3.0"]

    # 2. Equal multi-fork control -> exact pin (with and without target python).
    equal_dir = tmp_path / "merged_equal"
    equal_dir.mkdir()
    seed = lock(equal_dir / "seed.lock", [("multifork", "1.2", lt313), ("multifork", "2.2", ge313)])
    lock(equal_dir / ws.CORE_LOCK_RECORD, [("multifork", "1.2", lt313), ("multifork", "2.2", ge313)])
    core = lock(equal_dir / "core.lock", [("multifork", "3.0", None)])
    assert ws.core_lock_upgrades(core, seed) == ["multifork==3.0"]
    assert ws.core_lock_upgrades(core, seed, python=py) == ["multifork==3.0"]

    # 2b. Partially merged forks (host Python forks merge while another platform remains forked).
    host_m = f"sys_platform == '{sys.platform}'"
    other_m = f"sys_platform != '{sys.platform}'"
    host_lt313, host_ge313 = f"{lt313} and {host_m}", f"{ge313} and {host_m}"
    partial_held = tmp_path / "partial_merged_held"
    partial_held.mkdir()
    seed = lock(
        partial_held / "seed.lock",
        [("multifork", "1.1", host_lt313), ("multifork", "2.1", host_ge313), ("multifork", "4.0", other_m)],
    )
    lock(
        partial_held / ws.CORE_LOCK_RECORD,
        [("multifork", "1.2", host_lt313), ("multifork", "2.2", host_ge313), ("multifork", "4.0", other_m)],
    )
    core = lock(partial_held / "core.lock", [("multifork", "3.0", host_m), ("multifork", "4.5", other_m)])
    assert ws.core_lock_upgrades(core, seed) == [
        f"multifork<=3.0; ({host_m})",
        f"multifork==4.5; ({other_m})",
    ]
    assert ws.core_lock_upgrades(core, seed, python=py) == [f"multifork<=3.0; ({host_m})"]

    partial_equal = tmp_path / "partial_merged_equal"
    partial_equal.mkdir()
    seed = lock(
        partial_equal / "seed.lock",
        [("multifork", "1.2", host_lt313), ("multifork", "2.2", host_ge313), ("multifork", "4.0", other_m)],
    )
    lock(
        partial_equal / ws.CORE_LOCK_RECORD,
        [("multifork", "1.2", host_lt313), ("multifork", "2.2", host_ge313), ("multifork", "4.0", other_m)],
    )
    core = lock(partial_equal / "core.lock", [("multifork", "3.0", host_m), ("multifork", "4.5", other_m)])
    assert ws.core_lock_upgrades(core, seed) == [
        f"multifork==3.0; ({host_m})",
        f"multifork==4.5; ({other_m})",
    ]
    assert ws.core_lock_upgrades(core, seed, python=py) == [f"multifork==3.0; ({host_m})"]

    # 3. Split forks from unforked recorded core lock -> ceiling when held back, exact when equal.
    split_held = tmp_path / "split_held"
    split_held.mkdir()
    seed = lock(split_held / "seed.lock", [("multifork", "1.1", None)])
    lock(split_held / ws.CORE_LOCK_RECORD, [("multifork", "1.2", None)])
    core = lock(split_held / "core.lock", [("multifork", "1.3", lt313), ("multifork", "2.0", ge313)])
    assert ws.core_lock_upgrades(core, seed) == [
        f"multifork<=1.3; ({lt313})",
        f"multifork<=2.0; ({ge313})",
    ]

    split_equal = tmp_path / "split_equal"
    split_equal.mkdir()
    seed = lock(split_equal / "seed.lock", [("multifork", "1.2", None)])
    lock(split_equal / ws.CORE_LOCK_RECORD, [("multifork", "1.2", None)])
    core = lock(split_equal / "core.lock", [("multifork", "1.3", lt313), ("multifork", "2.0", ge313)])
    assert ws.core_lock_upgrades(core, seed) == [
        f"multifork==1.3; ({lt313})",
        f"multifork==2.0; ({ge313})",
    ]

    # 4. Host-collapsed unforked seed vs forked recorded core lock -> target-aware and safe without target.
    win, other = "sys_platform == 'win32'", "sys_platform != 'win32'"
    host_held = tmp_path / "host_held"
    host_held.mkdir()
    seed = lock(host_held / "seed.lock", [("numpy", "2.0.0", None)])
    lock(host_held / ws.CORE_LOCK_RECORD, [("numpy", "1.26.4", win), ("numpy", "2.1.0", other)])
    core = lock(host_held / "core.lock", [("numpy", "2.2.0", None)])
    assert ws.core_lock_upgrades(core, seed) == ["numpy<=2.2.0"]
    if sys.platform != "win32":
        assert ws.core_lock_upgrades(core, seed, python=py) == ["numpy<=2.2.0"]

    for equal_ver in ("1.26.4", "2.1.0"):
        host_eq = tmp_path / f"host_eq_{equal_ver}"
        host_eq.mkdir()
        seed = lock(host_eq / "seed.lock", [("numpy", equal_ver, None)])
        lock(host_eq / ws.CORE_LOCK_RECORD, [("numpy", "1.26.4", win), ("numpy", "2.1.0", other)])
        core = lock(host_eq / "core.lock", [("numpy", "2.2.0", None)])
        assert ws.core_lock_upgrades(core, seed) == ["numpy==2.2.0"]


def test_unforked_core_bump_stays_exact_when_a_sibling_fork_matched_the_recorded_core_lock(tmp_path):
    """An unforked upgrade reaches every seed fork: the target fork diverging does not exempt its sibling."""
    def lock(path, packages):
        body = "".join(
            f'[[package]]\nname = "{n}"\nversion = "{v}"\nsource = {{ registry = "https://pypi.org/simple" }}\n'
            + (f"resolution-markers = [{json.dumps(marker)}]\n" if marker else "") + "\n"
            for n, v, marker in packages)
        path.write_text("version = 1\n\n" + body, encoding="utf-8")
        return path

    host = f"python_full_version {'>=' if sys.version_info >= (3, 13) else '<'} '3.13'"
    sibling = f"python_full_version {'<' if sys.version_info >= (3, 13) else '>='} '3.13'"
    seed = lock(tmp_path / "seed.lock", [("pkgb", "1.3", host), ("pkgb", "1.2", sibling)])
    lock(tmp_path / ws.CORE_LOCK_RECORD, [("pkgb", "1.2", None)])
    core = lock(tmp_path / "core.lock", [("pkgb", "1.4", None)])

    assert ws.core_lock_upgrades(core, seed) == ["pkgb==1.4"]
    assert ws.core_lock_upgrades(core, seed, python=Path(sys.executable)) == ["pkgb==1.4"]


def test_local_version_pins_stay_exact_in_core_lock_upgrades_and_prerecord_fallback(tmp_path):
    """PEP 440 forbids <= with a local version label (+cpu); keep == in upgrades and fallback."""
    def lock(path, packages):
        body = "".join(
            f'[[package]]\nname = "{n}"\nversion = "{v}"\nsource = {{ registry = "https://pypi.org/simple" }}\n\n'
            for n, v in packages
        )
        path.write_text("version = 1\n\n" + body, encoding="utf-8")
        return path

    # Held-below local version pin stays ==.
    held = tmp_path / "held"
    held.mkdir()
    seed = lock(held / "seed.lock", [("torch", "2.4.0+cpu")])
    lock(held / ws.CORE_LOCK_RECORD, [("torch", "2.4.1+cpu")])
    core = lock(held / "core.lock", [("torch", "2.5.0+cpu")])
    assert ws.core_lock_upgrades(core, seed) == ["torch==2.5.0+cpu"]

    # Newly-added local version pin stays ==.
    newly_added = tmp_path / "newly_added"
    newly_added.mkdir()
    seed = lock(newly_added / "seed.lock", [("torch", "2.4.0+cpu")])
    lock(newly_added / ws.CORE_LOCK_RECORD, [("other", "1.0.0")])
    core = lock(newly_added / "core.lock", [("torch", "2.5.0+cpu")])
    assert ws.core_lock_upgrades(core, seed) == ["torch==2.5.0+cpu"]

    # Pre-record fallback in lock_and_sync turns regular == into <= but preserves +local ==.
    source = tmp_path / "src"
    source.mkdir()
    (source / "pyproject.toml").write_text(
        '[project]\nname="core-proof"\nversion="1"\nrequires-python=">=3.11"\ndependencies=[]\n'
        '[tool.uv]\npackage=false\n',
        encoding="utf-8",
    )
    prerecord_seed = lock(tmp_path / "prerecord.lock", [("pkgb", "1.2"), ("torch", "2.4.0+cpu")])
    seen: list[list[str]] = []

    class _FakeEnv:
        python = Path(sys.executable)

        def sync(self, _root, *, extras, frozen, upgrade):
            seen.append(list(upgrade))
            if len(seen) == 1:
                raise ws.ResolutionConflict("venv", "conflict")

    ws.lock_and_sync(
        [],
        [],
        root=tmp_path / "gen",
        source=source,
        seed_lock=prerecord_seed,
        environment=_FakeEnv(),
        upgrade=["pkgb==1.4", "torch==2.5.0+cpu; (sys_platform == 'linux')"],
    )
    assert seen == [
        ["pkgb==1.4", "torch==2.5.0+cpu; (sys_platform == 'linux')"],
        ["pkgb<=1.4", "torch==2.5.0+cpu; (sys_platform == 'linux')"],
    ]


def test_a_bump_to_a_fork_this_python_never_installs_leaves_its_fork_on_cores_pin(update):
    """``-P`` unpins a name in every fork: a bump to the other fork must not float the host's."""
    from pm.environments import runtime_facts_path, venv_python
    from pm.lock import Facts

    core, _home, plugin, enable, sync, ship = update
    wheels = core.parent / "wheels"
    _fixtures._wheel(wheels, "pkgb", "2.0")
    manifest = core / "pyproject.toml"
    forked = json.dumps(["pkgb>=1.2,<2; python_version >= '3.14'", "pkgb>=2,<3; python_version < '3.14'"])
    manifest.write_text(manifest.read_text(encoding="utf-8").replace('dependencies=["pkga==1.0"]', f"dependencies={forked}"),
                        encoding="utf-8")
    subprocess.run([shutil.which("uv"), "lock", "--offline"], cwd=core, check=True, capture_output=True, timeout=120)
    plugin("unrelated", "pkgc>=1,<2")
    enable("unrelated")
    assert sorted(_versions(sync(), "pkgb")) == ["1.2", "2.0"]

    on_314 = sys.version_info >= (3, 14)
    ship("pkgb", "2.1" if on_314 else "1.3")  # core moves only the fork this interpreter doesn't run
    _fixtures._wheel(wheels, "pkgb", "1.9" if on_314 else "2.9")  # a release core's lock never took
    sync()

    environment = Path(Facts(runtime_facts_path(core), strict=True).get("venv")["environment"])
    installed = subprocess.run([str(venv_python(environment)), "-I", "-c", "import pkgb; print(pkgb.__version__)"],
                               check=True, capture_output=True, text=True, timeout=60).stdout.strip()
    assert installed == ("1.2" if on_314 else "2.0")
