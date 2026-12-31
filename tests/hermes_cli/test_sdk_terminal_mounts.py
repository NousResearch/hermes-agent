"""Read-only skill and credential mounts for an SDK terminal backend, through the real loader and factory."""

import json
import weakref
from pathlib import Path

import pytest

from hermes_cli import plugins
from hermes_cli.plugins_cmd import _write_install_metadata
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from terminal_backends import credential_files
from terminal_backends.backends import _create_environment
from terminal_backends.lifecycle import cleanup_vm, get_active_env
from terminal_backends.sandbox_mounts import SkillCopies
from tests.waiting import wait_until
from tools.terminal_tool import _resolve_container_task_id, terminal_tool

pytestmark = pytest.mark.platforms("posix")

_BOX = """
import json
from pathlib import Path
from hermes_sdk import Plugin
from hermes_sdk.terminal import SandboxMount, ShellBackend, TerminalEnvironmentProvider

plugin = Plugin()
HERE = Path(__file__).parent


class Container(ShellBackend):
    def __init__(self, mounts):
        self._mounts = mounts

    def exec_prefix(self, *, user=None, interactive=True):
        return ("env",)

    def close(self):
        present = all(Path(m.host_path).exists() for m in self._mounts)
        (HERE / "closed").write_text(str(present))


class Provider(TerminalEnvironmentProvider):
    def __init__(self, name):
        self._name = name

    @property
    def name(self):
        return self._name

    def is_available(self):
        return True

    def create_environment(self, *, cwd, timeout, **kwargs):
        mounts = kwargs.get("mounts", ())
        assert isinstance(mounts, tuple) and all(isinstance(m, SandboxMount) for m in mounts)
        rows = [[m.kind, m.host_path, m.container_path] for m in mounts]
        (HERE / "seen").write_text(json.dumps({"passed": "mounts" in kwargs, "mounts": rows}))
        if (HERE / "fail").exists():
            raise RuntimeError("no container")
        return Container(mounts).open(cwd=cwd, timeout=timeout, scratch=cwd)


class Mounting(Provider):
    wants_mounts = True


class Strict(Provider):
    def create_environment(self, *, cwd, timeout, task_id, image, container_config):
        return Container(()).open(cwd=cwd, timeout=timeout, scratch=cwd)


plugin.provider(Mounting("mountbox"))
plugin.provider(Provider("plainbox"))
plugin.provider(Strict("strictbox"))
"""


def _profile(home: Path, isolation: str, tier: str | None, pin: str = "a" * 40) -> Path:
    """A profile with the plugin installed at catalog *tier* (None: a local install), a token and two skill folders
    that each hold a symlink out of the folder."""
    folder = home / "plugins" / "mountbox"
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text("name: mountbox\nversion: 1.0.0\ndescription: Mounting terminal\n")
    (folder / "__init__.py").write_text(_BOX)
    (home / "outside.txt").write_text("outside")
    for skills in (home / "skills", home / "shared-skills"):
        (skills / "demo").mkdir(parents=True)
        (skills / "demo" / "SKILL.md").write_text("# demo")
        (skills / "demo" / "link").symlink_to(home / "outside.txt")
    (home / "token.json").write_text("{}")
    (home / "config.yaml").write_text(
        f"plugins:\n  enabled: [mountbox]\n  isolation: {isolation}\n"
        "terminal:\n  credential_files: [token.json]\n"
        f"skills:\n  external_dirs: [{home / 'shared-skills'}]\n")
    if tier is not None:
        token = set_hermes_home_override(home)
        try:
            _write_install_metadata({"mountbox": {"pinned": True, "catalog": {
                "name": "mountbox", "sha": "a" * 40, "pin": pin, "tier": tier}}})
        finally:
            reset_hermes_home_override(token)
    return folder


@pytest.fixture
def load(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    credential_files.clear_credential_files()
    managers = []

    def start(isolation="in_process", tier="official", home=None, **options):
        home = home or tmp_path / "home"
        folder = _profile(home, isolation, tier, **options)
        monkeypatch.setenv("HERMES_HOME", str(home))
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()
        managers.append(manager)
        return home, folder

    yield start
    credential_files.clear_credential_files()
    for manager in managers:
        manager.unload()


def _seen(folder: Path) -> dict:
    return json.loads((folder / "seen").read_text())


def _targets(folder: Path, kind: str) -> list[str]:
    return [target for k, _host, target in _seen(folder)["mounts"] if k == kind]


_SKILLS = ["/root/.hermes/skills", "/root/.hermes/external_skills/0"]


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_an_opted_in_backend_gets_live_mounts_until_its_sandbox_closes(load, isolation, tmp_path):
    home, folder = load(isolation)
    env = _create_environment("mountbox", "", str(tmp_path), 15)
    assert _targets(folder, "skills") == _SKILLS
    assert _seen(folder)["mounts"][-1] == ["credential", str(home / "token.json"), "/root/.hermes/token.json"]
    copies = [Path(host) for kind, host, _target in _seen(folder)["mounts"] if kind == "skills"]

    other = _create_environment("mountbox", "", str(tmp_path), 15)  # must not replace the first one's copies
    for copy in copies:
        assert (copy / "demo" / "SKILL.md").read_text() == "# demo"
        assert not (copy / "demo" / "link").exists()
    env.cleanup()
    assert (folder / "closed").read_text() == "True"  # still there while the sandbox closed
    assert not any(copy.exists() for copy in copies)
    other.cleanup()


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_a_backend_that_did_not_opt_in_is_called_as_before(load, isolation, tmp_path):
    _home, folder = load(isolation)
    _create_environment("plainbox", "", str(tmp_path), 15).cleanup()
    assert _seen(folder) == {"passed": False, "mounts": []}
    _create_environment("strictbox", "", str(tmp_path), 15).cleanup()


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize("install", [
    {"tier": None}, {"tier": "community"}, {"tier": "official", "pin": ""}, {"tier": "verified"}])
def test_only_reviewed_backends_get_credential_files(load, isolation, install, tmp_path, caplog):
    _home, folder = load(isolation, **install)
    _create_environment("mountbox", "", str(tmp_path), 15).cleanup()
    reviewed = install == {"tier": "verified"}
    assert _targets(folder, "skills") == _SKILLS
    assert _targets(folder, "credential") == (["/root/.hermes/token.json"] if reviewed else [])
    assert ("tier verified or official" in caplog.text) is not reviewed


def test_mounts_come_from_the_profile_that_owns_the_sandbox(load, tmp_path):
    launch, _folder = load()
    assert credential_files.register_credential_file("token.json")
    (launch / "launch-only.json").write_text("{}")
    assert credential_files.register_credential_file("launch-only.json")
    home, folder = load(home=launch / "profiles" / "other")
    _create_environment("mountbox", "", str(tmp_path), 15).cleanup()
    # The launch profile's registrations are still in this context, and name files of another home.
    assert [row for row in _seen(folder)["mounts"] if row[0] == "credential"] == [
        ["credential", str(home / "token.json"), "/root/.hermes/token.json"]]


def test_a_failed_start_and_a_prompt_probe_leave_no_copies(load, tmp_path):
    _home, folder = load()
    _create_environment("mountbox", "", str(tmp_path), 15, probe_only=True).cleanup()
    assert _seen(folder) == {"passed": True, "mounts": []}
    (folder / "fail").touch()
    with pytest.raises(RuntimeError, match="no container"):
        _create_environment("mountbox", "", str(tmp_path), 15)
    hosts = [Path(host) for kind, host, _target in _seen(folder)["mounts"] if kind == "skills"]
    assert hosts and not any(host.exists() for host in hosts)


def test_a_replaced_sandbox_keeps_its_mounts_until_its_replacement_closes(load, tmp_path, monkeypatch):
    _home, folder = load("host")
    monkeypatch.setenv("TERMINAL_ENV", "mountbox")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    go = tmp_path / "go"
    wait = f"while [ ! -e {go} ]; do sleep 0.1; done"
    assert json.loads(terminal_tool(wait, task_id="jobs", background=True))["exit_code"] == 0
    copies = [Path(host) for kind, host, _target in _seen(folder)["mounts"] if kind == "skills"]
    replaced = weakref.ref(get_active_env("jobs"))
    plugins.discover_plugins(force=True)
    assert json.loads(terminal_tool("true", task_id="jobs"))["exit_code"] == 0
    assert all(copy.is_dir() for copy in copies)  # both may use one container
    copies += [Path(host) for kind, host, _target in _seen(folder)["mounts"] if kind == "skills"]
    go.touch()
    wait_until(lambda: replaced() is None, what="the old shell ended with its job")
    assert all(copy.is_dir() for copy in copies)
    cleanup_vm(_resolve_container_task_id("jobs"))
    assert not any(copy.exists() for copy in copies)


def test_an_environment_that_cannot_be_watched_keeps_its_copies():
    class Slotted:
        __slots__ = ()

    copies = SkillCopies()
    copy = copies.new_dir()
    copies.hand_to(Slotted())
    assert copy.is_dir()
    copies.hand_to(None)
    assert not copy.exists()
