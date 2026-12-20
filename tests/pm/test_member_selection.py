"""The workspace and admission paths agree on scoped keys and disabled plugins."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pm.workspace import enabled_member_dirs


def test_scoped_members_respect_disabled_and_keep_other_profiles(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HERMES_HOME", str(home))
    current = home / "plugins" / "group" / "plugin"
    other_home = home / "profiles" / "other"
    other = other_home / "plugins" / "same"
    for member in (current, other):
        member.mkdir(parents=True)
        (member / "pyproject.toml").write_text('[project]\nname="test"\nversion="1"\ndependencies=["fixturedep>=1"]\n')
    (home / "config.yaml").write_text('plugins:\n  enabled: [group/plugin]\n  disabled: []\n')
    (other_home / "config.yaml").write_text('plugins:\n  enabled: [same]\n')
    assert set(enabled_member_dirs()) == {current, other}
    (home / "config.yaml").write_text('plugins:\n  enabled: [group/plugin]\n  disabled: [group/plugin]\n')
    assert enabled_member_dirs() == [other]


def test_manifest_only_member_is_named_after_its_plugin_dir_and_stays_unique(tmp_path):
    """uv's conflict text names the workspace member (``hermes-plugin-<key> depends on …``);
    a bare path hash left the user with nothing to disable. Two same-named plugins from
    different homes are one member when they declare the same requirements, distinct otherwise."""
    import tomllib
    from pm.workspace import _workspace_member

    members = []
    for home, dependency in (("home-a", "left-pad-py"), ("home-b", "left-pad-py"), ("home-c", "right-pad-py")):
        plugin = tmp_path / home / "plugins" / "My Plugin!"
        plugin.mkdir(parents=True)
        (plugin / "plugin.yaml").write_text(f"name: my-plugin\npip_dependencies: [{dependency}]\n", encoding="utf-8")
        root = tmp_path / f"gen-{home}"
        root.mkdir()
        members.append(_workspace_member(plugin, root, identity=plugin))
    names = [tomllib.loads((m / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"] for m in members]
    assert all(name.startswith("hermes-plugin-my-plugin-") for name in names), names
    assert names[0] == names[1] and members[0].name == members[1].name
    assert names[0] != names[2]
    assert members[0].name != members[2].name


def test_pyproject_member_is_renamed_by_its_key_and_stays_unique(tmp_path):
    """A plugin that ships its own pyproject declares its real [project].name, and
    uv identifies workspace members by that name — enabling the plugin in two
    profiles then fails ``uv lock`` with "Two workspace members are both named
    …". Rename metadata-only members by their content key, like manifest-only
    ones (the same plugin in two profiles is one member); a buildable member keeps
    the name its package metadata reports."""
    import tomllib
    from pm.workspace import _workspace_member

    members = []
    for home, pin in (("home-a", ">=0.10.1"), ("home-b", ">=0.10.1"), ("home-c", ">=0.11")):
        plugin = tmp_path / home / "plugins" / "hindsight"
        plugin.mkdir(parents=True)
        (plugin / "pyproject.toml").write_text(
            '[project]\nname = "hermes-plugin-hindsight"\nversion = "1.0.0"\n'
            f'dependencies = ["hindsight-client{pin}"]\n',
            encoding="utf-8",
        )
        root = tmp_path / f"gen-{home}"
        root.mkdir()
        members.append(_workspace_member(plugin, root, identity=plugin))
    names = [tomllib.loads((m / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"] for m in members]
    assert all(name.startswith("hermes-plugin-hindsight-") for name in names), names
    assert names[0] == names[1]
    assert names[0] != names[2]
    document = tomllib.loads((members[0] / "pyproject.toml").read_text(encoding="utf-8"))
    assert document["project"]["version"] == "1.0.0"
    assert document["project"]["dependencies"] == ["hindsight-client>=0.10.1"]


def test_buildable_pyproject_member_keeps_its_declared_name(tmp_path):
    """uv verifies a buildable member's [project].name against the package metadata
    its backend produces, so renaming it breaks the build ("Package metadata name
    … does not match given name"); only metadata-only members may be renamed."""
    import tomllib
    from pm.workspace import _workspace_member

    plugin = tmp_path / "home" / "plugins" / "replay"
    plugin.mkdir(parents=True)
    (plugin / "pyproject.toml").write_text(
        '[project]\nname = "replay-plugin"\nversion = "1.0"\n'
        '[build-system]\nrequires = []\nbuild-backend = "backend"\n',
        encoding="utf-8",
    )
    root = tmp_path / "gen"
    root.mkdir()
    member = _workspace_member(plugin, root, identity=plugin)
    assert (member / "pyproject.toml").read_text(encoding="utf-8") == (
        plugin / "pyproject.toml").read_text(encoding="utf-8")


def test_virtual_member_without_project_metadata_gets_a_version(tmp_path):
    """A metadata-only member whose pyproject declares no [project] (lint config
    only) is emitted as ``[project] name = …``; uv rejects a [project] table
    without ``version`` (or ``dynamic``) at ``uv lock`` time, aborting the whole
    update. Generated virtual members carry the same inert version plugin-deps
    use."""
    import tomllib
    from pm.workspace import _workspace_member

    plugin = tmp_path / "home" / "plugins" / "hermes-lcm"
    plugin.mkdir(parents=True)
    (plugin / "pyproject.toml").write_text('[tool.ruff]\ntarget-version = "py311"\n', encoding="utf-8")
    root = tmp_path / "gen"
    root.mkdir()
    member = _workspace_member(plugin, root, identity=plugin)
    project = tomllib.loads((member / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["version"] == "0.0.0"


def test_virtual_member_declaring_dynamic_version_is_left_alone(tmp_path):
    """PEP 621 forbids supplying ``project.version`` while it is listed under
    ``project.dynamic`` ("You cannot provide a value for project.version and
    list it under project.dynamic at the same time"). A metadata-only member
    may legitimately declare ``dynamic = ["version"]``; the generated member
    must not gain a static version in that case, or ``uv lock`` rejects the
    conflicted manifest."""
    import tomllib
    from pm.workspace import _workspace_member

    plugin = tmp_path / "home" / "plugins" / "dynver"
    plugin.mkdir(parents=True)
    (plugin / "pyproject.toml").write_text(
        '[project]\nname = "dynver"\ndynamic = ["version"]\n', encoding="utf-8"
    )
    root = tmp_path / "gen"
    root.mkdir()
    member = _workspace_member(plugin, root, identity=plugin)
    project = tomllib.loads((member / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert "version" not in project
    assert project["dynamic"] == ["version"]


def test_buildable_member_without_a_version_gets_one_and_keeps_its_name(tmp_path):
    """uv rejects a [project] table with no version at parse time, buildable or not.
    A buildable member still keeps its declared name (uv checks it against its backend)."""
    import tomllib
    from pm.workspace import _workspace_member

    plugin = tmp_path / "home" / "plugins" / "noversion"
    plugin.mkdir(parents=True)
    (plugin / "pyproject.toml").write_text(
        '[project]\nname = "noversion-plugin"\n'
        '[build-system]\nrequires = []\nbuild-backend = "backend"\n',
        encoding="utf-8",
    )
    root = tmp_path / "gen"
    root.mkdir()
    member = _workspace_member(plugin, root, identity=plugin)
    project = tomllib.loads((member / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project == {"name": "noversion-plugin", "version": "0.0.0"}


def test_tooling_only_pyproject_with_dev_group_stages_the_manifest_dependencies(tmp_path):
    """A pyproject with no [project] table (lint config plus a dev group) is not the plugin's
    package: the generated member carries plugin.yaml's dependencies, not the dev group."""
    import tomllib
    from pm.workspace import _workspace_member

    plugin = tmp_path / "home" / "plugins" / "hermes-lcm"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: hermes-lcm\npip_dependencies: ['fixturedep>=1,<2']\n",
                                        encoding="utf-8")
    (plugin / "pyproject.toml").write_text(
        '[tool.ruff]\ntarget-version = "py311"\n[dependency-groups]\ndev = ["ruff"]\n', encoding="utf-8")
    root = tmp_path / "gen"
    root.mkdir()
    document = tomllib.loads((_workspace_member(plugin, root, identity=plugin) / "pyproject.toml").read_text(
        encoding="utf-8"))
    assert document["project"]["dependencies"] == ["fixturedep>=1,<2"]
    assert "dependency-groups" not in document


def test_identical_buildable_copies_in_two_homes_join_the_workspace_once(tmp_path):
    """A buildable member keeps its declared [project].name, so the same plugin in the default
    home and a cloned profile put one name into the workspace twice and every ``uv lock``
    failed with "Two workspace members are both named" (#142712). Copies that differ only in
    their install records build the same package and fold into the first; a copy whose code
    differs joins demoted — renamed and non-package, since one venv cannot install two
    versions of one package."""
    import sys
    import tomllib
    from pathlib import Path

    from pm.workspace import _generate_pyproject

    core = tmp_path / "core"
    core.mkdir()
    (core / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "1"\n', encoding="utf-8")

    def plugin_at(home: str, installed_at: str) -> Path:
        plugin = tmp_path / home / "plugins" / "custodian"
        plugin.mkdir(parents=True)
        (plugin / "pyproject.toml").write_text(
            '[project]\nname = "hermes-custodian-plugin"\nversion = "0.1.0"\ndependencies = ["httpx"]\n'
            '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n'
            # A dev-only sibling checkout: resolved per home, but the generation never installs it.
            '[dependency-groups]\ndev = ["devlib"]\n'
            '[tool.uv.sources]\ndevlib = { path = "../devlib", group = "dev" }\n', encoding="utf-8")
        (plugin / "__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
        (plugin / ".hermes-catalog.json").write_text(f'{{"installed_at": "{installed_at}"}}', encoding="utf-8")
        return plugin

    default = plugin_at("home", "2026-11-01")
    profile = plugin_at("home/profiles/bones", "2026-11-20")

    def members(root: Path) -> list[str]:
        _generate_pyproject([default, profile], root, source=core, python=Path(sys.executable))
        return tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"]["workspace"]["members"]

    folded = members(tmp_path / "gen")
    assert len(folded) == 1, folded
    kept = tomllib.loads((tmp_path / "gen" / folded[0] / "pyproject.toml").read_text(encoding="utf-8"))
    assert kept["project"]["name"] == "hermes-custodian-plugin"  # still buildable, not renamed

    (profile / "__init__.py").write_text("VALUE = 2\n", encoding="utf-8")  # the copies diverge
    diverged = members(tmp_path / "gen2")
    assert len(diverged) == 2
    # uv identifies members by [project].name: the second copy cannot keep the
    # declared name, so it joins demoted — renamed, non-package, deps intact.
    documents = [tomllib.loads((tmp_path / "gen2" / member / "pyproject.toml").read_text(encoding="utf-8"))
                 for member in diverged]
    names = [document["project"]["name"] for document in documents]
    assert len(set(names)) == 2, names
    demoted = next(document for document in documents if document["project"]["name"] != "hermes-custodian-plugin")
    assert demoted["project"]["name"].startswith("hermes-plugin-")
    assert demoted["tool"]["uv"]["package"] is False
    assert "build-system" not in demoted
    assert demoted["project"]["dependencies"] == ["httpx"]


# Packs every entry of the tree with its mode, as a backend packaging a root dotfile or a script
# does. The catalog install record is the one entry it leaves out, as real backends' package
# targets do: the fold treats only that record as a home's own.
_PACK_ALL_BACKEND = """\
import os, zipfile
from pathlib import Path

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = "hermes_custodian_plugin-1-py3-none-any.whl"
    dist = "hermes_custodian_plugin-1.dist-info/"
    with zipfile.ZipFile(Path(wheel_directory) / name, "w") as archive:
        for path in sorted(Path(".").rglob("*")):
            if path.is_file() and path.name != ".hermes-catalog.json" and "__pycache__" not in path.parts:
                info = zipfile.ZipInfo("data/" + path.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = os.stat(path).st_mode << 16
                archive.writestr(info, path.read_bytes())
        for meta, body in (("METADATA", "Metadata-Version: 2.1\\nName: hermes-custodian-plugin\\nVersion: 1\\n"),
                           ("WHEEL", "Wheel-Version: 1.0\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n"),
                           ("RECORD", "")):
            archive.writestr(zipfile.ZipInfo(dist + meta, date_time=(1980, 1, 1, 0, 0, 0)), body)
    return name
"""


def _diverge_install_record(tree, home):
    pass  # every copy already carries its own install time


def _diverge_root_dotfile(tree, home):
    (tree / ".hermes-settings.json").write_text(f'{{"home": "{home}"}}', encoding="utf-8")


def _diverge_symlink_against_file(tree, home):
    if home == "a":
        (tree / "alias.py").symlink_to("custodian_plugin.py")
    else:  # a file holding the link's target text
        (tree / "alias.py").write_text("custodian_plugin.py", encoding="utf-8")


def _diverge_exec_bit(tree, home):
    (tree / "custodian_plugin.py").chmod(0o755 if home == "b" else 0o644)


@pytest.mark.platforms("posix")
@pytest.mark.skipif(shutil.which("uv") is None, reason="uv not on PATH")
@pytest.mark.parametrize("diverge", [_diverge_install_record, _diverge_root_dotfile,
                                     _diverge_symlink_against_file, _diverge_exec_bit])
def test_buildable_copies_fold_exactly_when_their_real_builds_match(tmp_path, diverge):
    """Folding hands one home's tree to every home, so it is only sound when the trees build the
    same wheel. A root dotfile a backend packages, a symlink against a file holding its target
    text, and a changed executable bit each build a different wheel under real ``uv build``, so
    those copies stay separate members; copies differing only in the install record fold."""
    import tomllib
    import zipfile

    from pm.workspace import _generate_pyproject

    core = tmp_path / "core"
    core.mkdir()
    (core / "pyproject.toml").write_text('[project]\nname = "hermes-agent"\nversion = "1"\n', encoding="utf-8")
    trees = []
    for home in ("a", "b"):
        tree = tmp_path / home / "plugins" / "custodian"
        tree.mkdir(parents=True)
        (tree / "pyproject.toml").write_text(
            '[project]\nname = "hermes-custodian-plugin"\nversion = "1"\nrequires-python = ">=3.11"\n'
            '[build-system]\nrequires = []\nbuild-backend = "local_backend"\nbackend-path = ["."]\n',
            encoding="utf-8")
        (tree / "local_backend.py").write_text(_PACK_ALL_BACKEND, encoding="utf-8")
        (tree / "custodian_plugin.py").write_text("VALUE = 1\n", encoding="utf-8")
        (tree / ".hermes-catalog.json").write_text(f'{{"installed_at": "{home}"}}', encoding="utf-8")
        diverge(tree, home)
        trees.append(tree)

    def wheel(tree):
        out = tmp_path / "wheels" / tree.parent.parent.name
        subprocess.run(["uv", "build", "--wheel", "--offline", "--quiet", "--out-dir", str(out), str(tree)],
                       check=True, capture_output=True)
        (built,) = out.glob("*.whl")
        with zipfile.ZipFile(built) as archive:
            return {info.filename: (archive.read(info), info.external_attr) for info in archive.infolist()}

    _generate_pyproject(trees, tmp_path / "gen", source=core, python=Path(sys.executable))
    members = tomllib.loads((tmp_path / "gen" / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["uv"][
        "workspace"]["members"]
    same_build = wheel(trees[0]) == wheel(trees[1])
    assert same_build is (diverge is _diverge_install_record)
    assert (len(members) == 1) is same_build, members
    # Diverging copies still must not put one [project].name into the workspace twice.
    names = [tomllib.loads((tmp_path / "gen" / member / "pyproject.toml").read_text(encoding="utf-8"))["project"]["name"]
             for member in members]
    assert len(set(names)) == len(names), names


def test_folding_never_loads_a_plugin_file_into_memory(tmp_path):
    """A plugin can ship assets larger than the memory a sync has (model weights). The fold reads
    only plugins whose declared name another home repeats, and streams their files: hashing a
    96 MiB asset whole raised MemoryError under a 160 MiB address-space cap, even for a plugin
    no other home held."""
    import tracemalloc

    from pm.workspace import _fold_identical_copies

    def plugin(home: str, name: str) -> Path:
        tree = tmp_path / home / "plugins" / name
        tree.mkdir(parents=True)
        (tree / "pyproject.toml").write_text(
            f'[project]\nname = "{name}"\nversion = "1"\n'
            '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n', encoding="utf-8")
        with open(tree / "weights.bin", "wb") as asset:
            asset.truncate(64 * 1024 * 1024)
        return tree

    solo, twin_a, twin_b = plugin("a", "solo"), plugin("a", "twin"), plugin("b", "twin")
    for trees, expected in (([solo], 1), ([twin_a, twin_b], 1)):
        tracemalloc.start()
        try:
            kept, _demoted = _fold_identical_copies({tree: tree for tree in trees}, (), None)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert len(kept) == expected
        assert peak < 8 * 1024 * 1024, (trees, peak)
