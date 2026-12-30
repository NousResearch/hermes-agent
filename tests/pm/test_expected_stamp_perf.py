"""Performance and isolation tests for ``Venv.expected_stamp`` declaration and path resolution."""

from __future__ import annotations

import os
from pathlib import Path
import tomllib

from packaging.requirements import InvalidRequirement
import pytest

from hermes_cli import plugin_identity
from pm import workspace
import pm.plugin_declarations as declarations
import pm.plugins_state as pstate
from pm.packages import Venv


def _write_pyproject_plugin(plugin_dir: Path, name: str, deps: list[str], extra_toml: str = "") -> None:
    plugin_dir.mkdir(parents=True, exist_ok=True)
    (plugin_dir / "plugin.yaml").write_text(f"name: {name}\nversion: 1.0.0\n", encoding="utf-8")
    deps_repr = ", ".join(f'"{d}"' for d in deps)
    pyproject = f'[project]\nname = "{name}"\nversion = "0.1.0"\ndependencies = [{deps_repr}]\n{extra_toml}'
    (plugin_dir / "pyproject.toml").write_text(pyproject, encoding="utf-8")


def _write_core_repo(core: Path) -> None:
    core.mkdir(parents=True, exist_ok=True)
    (core / "pyproject.toml").write_text(
        '[project]\nname = "hermes-agent"\nversion = "0.1.0"\ndependencies = []\n',
        encoding="utf-8",
    )
    (core / "uv.lock").write_text("version = 1\n", encoding="utf-8")


def test_expected_stamp_reads_each_declaration_once_and_does_not_stale_cache(tmp_path, monkeypatch):
    import hermes_constants

    core = tmp_path / "core"
    _write_core_repo(core)
    default_home = tmp_path / "home"
    profiles_root = tmp_path / "profiles"
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: default_home)
    monkeypatch.setattr(pstate, "_profiles_root", lambda: profiles_root)
    monkeypatch.setattr(workspace.paths, "repo_root", lambda: core)

    plugin_dirs: list[Path] = []
    for idx, home in enumerate([default_home, profiles_root / "p1", profiles_root / "p2"]):
        pdir = home / "plugins" / "alpha"
        _write_pyproject_plugin(pdir, "alpha", ["not-in-core-pkg-xyz>=1.0"])
        (home / "config.yaml").write_text("plugins:\n  enabled: [alpha]\n", encoding="utf-8")
        if idx > 0:
            (home / ".profile").write_text(f"p{idx}\n", encoding="utf-8")
        plugin_dirs.append(pdir)

    reads: list[Path] = []
    real_uncached = declarations._read_python_declaration_uncached

    def counting(path: Path):
        reads.append(Path(path).resolve())
        return real_uncached(path)

    monkeypatch.setattr(declarations, "_read_python_declaration_uncached", counting)

    stamp_before = Venv(core).expected_stamp([])

    assert len(reads) == len(plugin_dirs), f"expected 1 read per plugin dir, got {len(reads)} for {len(plugin_dirs)}"
    assert set(reads) == {p.resolve() for p in plugin_dirs}

    # Editing a plugin after expected_stamp() must immediately invalidate the next call.
    (plugin_dirs[0] / "pyproject.toml").write_text(
        '[project]\nname = "alpha"\nversion = "0.1.0"\ndependencies = ["not-in-core-pkg-xyz>=2.0"]\n',
        encoding="utf-8",
    )
    reads.clear()
    stamp_after = Venv(core).expected_stamp([])

    assert stamp_after != stamp_before
    assert len(reads) == len(plugin_dirs)


def test_core_requirement_error_and_members_stamp_reuse_toml_cache(tmp_path, monkeypatch):
    tag = f"cache-probe-{tmp_path.name}"
    plugins: list[Path] = []
    for i in range(4):
        pdir = tmp_path / f"h{i}" / "plugins" / "demo"
        _write_pyproject_plugin(pdir, "demo", [f"demo-dep-{tag}>=1.0"])
        plugins.append(pdir)

    parse_calls = 0
    real_loads = tomllib.loads

    def counting_loads(text: str):
        nonlocal parse_calls
        if tag in text:
            parse_calls += 1
        return real_loads(text)

    monkeypatch.setattr(tomllib, "loads", counting_loads)

    with declarations.one_declaration_pass():
        decls = [declarations.read_python_declaration(p) for p in plugins]
        for decl in decls:
            assert workspace.core_requirement_error(decl, ()) is None
        stamp = workspace.members_stamp(plugins)

    assert stamp
    assert parse_calls == 1, f"identical pyproject.toml should parse once, parsed {parse_calls} times"


def test_core_requirement_error_skips_default_environment_without_pin_or_extras(tmp_path, monkeypatch):
    import packaging.markers

    pdir = tmp_path / "plain"
    _write_pyproject_plugin(pdir, "plain", ["requests>=2.0"])
    decl = declarations.read_python_declaration(pdir)

    monkeypatch.setattr(
        packaging.markers,
        "default_environment",
        lambda: (_ for _ in ()).throw(AssertionError("default_environment should not be called")),
    )
    assert workspace.core_requirement_error(decl, ()) is None


def test_core_requirement_error_still_evaluates_hermes_pin_and_extras(tmp_path, monkeypatch):
    import hermes_cli.plugins_manifest as pm_manifest

    monkeypatch.setattr(pm_manifest, "running_hermes_version", lambda: "1.0.0")

    pinned = tmp_path / "pinned"
    _write_pyproject_plugin(pinned, "pinned", ["hermes-agent>=99.0"])
    err = workspace.core_requirement_error(declarations.read_python_declaration(pinned), ())
    assert err is not None and "hermes-agent>=99.0" in err

    with_extra = tmp_path / "with_extra"
    _write_pyproject_plugin(
        with_extra,
        "with-extra",
        ["requests>=2.0"],
        extra_toml='\n[project.optional-dependencies]\nfull = ["hermes-agent>=99.0"]\n',
    )
    decl = declarations.read_python_declaration(with_extra)
    assert workspace.core_requirement_error(decl, ()) is None
    err_extra = workspace.core_requirement_error(decl, ("full",))
    assert err_extra is not None and "hermes-agent>=99.0" in err_extra


def test_applicable_requirements_and_self_references_cache_safely():
    specs = ("requests>=2.0", "hermes-agent>=1.0", "foo @ https://example.com/foo.whl")
    assert declarations.applicable_requirements(specs) == ("requests>=2.0",)

    decl = declarations.PythonDeclaration(files=(), pyproject=None, requirements=specs, manifest={})
    assert decl.install_requirements == ("requests>=2.0",)
    assert decl.installs_packages is True

    with pytest.raises(InvalidRequirement):
        declarations.applicable_requirements(("not a valid === req ???",))

    refs1 = declarations.self_references(("hermes-agent[extra1]>=1.0", "requests>=2.0"), "hermes-agent")
    assert len(refs1) == 1
    refs1[0].extras.add("mutated")
    refs2 = declarations.self_references(("hermes-agent[extra1]>=1.0", "requests>=2.0"), "hermes-agent")
    assert refs2[0].extras == {"extra1"}


def test_read_native_manifest_returns_isolated_copy(tmp_path):
    manifest_file = tmp_path / "plugin.yaml"
    manifest_file.write_text(
        "name: iso-test\nconfig:\n  nested: [1, 2]\n  flag: true\n",
        encoding="utf-8",
    )
    first = declarations.read_native_manifest(manifest_file)
    first["name"] = "mutated"
    first["config"]["nested"].append(99)
    first["config"]["flag"] = False

    second = declarations.read_native_manifest(manifest_file)
    assert second["name"] == "iso-test"
    assert second["config"]["nested"] == [1, 2]
    assert second["config"]["flag"] is True


def test_path_tree_skips_samefile_for_exact_and_missing_entries(tmp_path, monkeypatch):
    plugins_dir = tmp_path / "plugins"
    loaded_a = plugins_dir / "loaded-a"
    loaded_b = plugins_dir / "loaded-b"
    manifestless = plugins_dir / "plain-dir"
    for d in (loaded_a, loaded_b, manifestless):
        d.mkdir(parents=True)

    trees = {
        loaded_a: frozenset({"loaded-a"}),
        loaded_b: frozenset({"loaded-b"}),
    }

    samestat_calls = 0
    real_samestat = os.path.samestat

    def counting_samestat(s1, s2):
        nonlocal samestat_calls
        samestat_calls += 1
        return real_samestat(s1, s2)

    monkeypatch.setattr(os.path, "samestat", counting_samestat)

    # Exact hit in trees: skips without any samestat calls.
    assert plugin_identity.path_tree(plugins_dir, "loaded-a", trees) is None
    assert samestat_calls == 0

    # Missing directory: fails on single candidate.stat(), zero samestat calls.
    assert plugin_identity.path_tree(plugins_dir, "does-not-exist", trees) is None
    assert samestat_calls == 0

    # Existing manifest-less directory is still returned.
    found = plugin_identity.path_tree(plugins_dir, "plain-dir", trees)
    assert found is not None and found[0] == manifestless

    # Symlink to an already-loaded tree is still recognized as the same directory and skipped.
    alias = plugins_dir / "alias-to-a"
    alias.symlink_to(loaded_a)
    assert plugin_identity.path_tree(plugins_dir, "alias-to-a", trees) is None


@pytest.mark.parametrize(
    ("label", "extra_toml"),
    [
        ("dev-dependencies", '\n[tool.uv]\ndev-dependencies = ["pytest>=8.0"]\n'),
        ("default-groups", '\n[dependency-groups]\ndev = ["pytest>=8.0"]\n\n[tool.uv]\ndefault-groups = ["dev"]\n'),
        (
            "self-named-extra",
            '\n[project.optional-dependencies]\nfast = ["httpx>=0.27"]\nall = ["myplugin[fast]"]\n',
        ),
    ],
)
def test_workspace_member_does_not_mutate_cached_shared_inputs(tmp_path, label, extra_toml):
    core = tmp_path / "core"
    _write_core_repo(core)
    plugin = tmp_path / f"plugin-{label}"
    _write_pyproject_plugin(plugin, "myplugin", [f"dep-{label}-{tmp_path.name}>=1.0"], extra_toml=extra_toml)

    members_before = workspace.members_stamp([plugin])
    expected_before = Venv(core).expected_stamp([], plugin_dirs=[plugin])

    member_root = tmp_path / f"ws-{label}"
    workspace._workspace_member(plugin, member_root, identity=plugin)

    assert workspace.members_stamp([plugin]) == members_before
    assert Venv(core).expected_stamp([], plugin_dirs=[plugin]) == expected_before


def test_manifest_copies_keep_yaml_aliases_and_cycles(tmp_path):
    """A cached manifest is copied like ``copy.deepcopy``: YAML aliases stay shared and a cycle terminates."""
    manifest = tmp_path / "plugin.yaml"
    manifest.write_text(
        "name: demo\nshared: &shared {values: [1, 2]}\nalias: *shared\nloop: &loop [*loop]\n", encoding="utf-8",
    )

    first = declarations.read_native_manifest(manifest)
    assert first["alias"] is first["shared"]
    assert first["loop"][0] is first["loop"]

    first["shared"]["values"].append(3)
    second = declarations.read_native_manifest(manifest)
    assert second["shared"] == {"values": [1, 2]}
    assert second["loop"] is not first["loop"]
