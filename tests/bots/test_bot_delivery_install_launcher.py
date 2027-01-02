"""Bot deliveries must not pin the caller's obsolete dependency generation."""
from pathlib import Path
import shlex
import sys

import pytest

from bots import relay as bot_relay


def _delivery_argv(profile, query_file):
    # Bot-chat delivery runs over the gateway here; the DM path (bots/dm_delivery.py) still spawns
    # ``_hermes_cli() -p <profile> ...``, so the launcher it picks is the invariant under test.
    return [bot_relay._hermes_cli(), "-p", profile, "--query-file", query_file]


@pytest.fixture
def launchers(tmp_path, monkeypatch):
    root = tmp_path / "source install"
    module = root / "bots" / "relay.py"
    module.parent.mkdir(parents=True)
    module.touch()
    monkeypatch.setattr("hermes_cli._startup_fast.project_root_str", lambda: str(root))
    old_bin = tmp_path / "old generation" / "bin"
    old_bin.mkdir(parents=True)
    name = "hermes.exe" if sys.platform == "win32" else "hermes"
    sibling = old_bin / name
    sibling.touch()
    monkeypatch.setattr(sys, "executable", str(old_bin / "python"))
    published = root / ".hermes" / "bin" / name
    published.parent.mkdir(parents=True)
    return published, sibling


def test_delivery_prefers_install_launcher_over_old_generation(launchers):
    published, sibling = launchers
    published.touch()
    argv = _delivery_argv("researcher", "message with spaces.txt")
    assert argv[0] == str(published)
    assert str(sibling) not in argv


def test_unpublished_install_retains_interpreter_sibling(launchers):
    _, sibling = launchers
    assert _delivery_argv("default", "body.txt")[0] == str(sibling)


@pytest.mark.platforms("windows")
def test_windows_delivery_does_not_select_batch_shims(launchers):
    published, sibling = launchers
    published.with_suffix(".cmd").touch()
    assert _delivery_argv("default", "body.txt")[0] == str(sibling)


@pytest.fixture
def packaged_python(tmp_path, monkeypatch):
    from tests.pm.test_user_facing import _seed_sealed_and_writable_python

    package, _, target, shipped, writable, name, _ = _seed_sealed_and_writable_python(
        tmp_path, monkeypatch, shipped_bytes=b"python", writable_bytes=b"python",
    )
    (shipped.parent / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("pm.user_facing.in_package", lambda: True)
    return package.binary(shipped / name, target), package.binary(writable / name, target)


@pytest.mark.platforms("windows")
def test_dm_runners_use_the_writable_copy_of_packaged_python(tmp_path, monkeypatch, packaged_python):
    """Git Bash cannot start the WindowsApps interpreter that admitted the message."""
    from types import SimpleNamespace

    from bots import dm_coordination, dm_delivery

    # The same install can also run under an interpreter outside the sealed store.
    external = dm_delivery._delivery_command(["hermes"], "message.txt", stdin_file=False)
    assert shlex.split(external)[0] == Path(sys.executable).as_posix()

    original, writable = packaged_python
    monkeypatch.setattr(sys, "executable", str(original))

    direct = dm_delivery._delivery_command(["hermes"], "message.txt", stdin_file=False)
    waiter = bot_relay.waiter_command(tmp_path, {"id": "a" * 32})
    commands = []
    monkeypatch.setattr(dm_delivery, "_dm_dir", lambda: tmp_path)
    monkeypatch.setattr(dm_delivery, "_spawn_delivery", lambda command, *a, **kw: commands.append(command) or "{}")
    entry = {"command": waiter, "label": "alice", "delivery_id": "a" * 32}
    dm_coordination._start_combined([entry], SimpleNamespace(task_id=None, agent=None))

    assert [shlex.split(cmd)[0] for cmd in (direct, waiter, *commands)] == [writable.as_posix()] * 3


@pytest.mark.platforms("windows")
def test_dm_runners_keep_packaged_python_when_copying_is_disabled(tmp_path, monkeypatch, packaged_python):
    from bots import dm_delivery

    original, _ = packaged_python
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(sys, "executable", str(original))
    monkeypatch.setattr("pm.paths.writable_store_root", lambda: empty)
    monkeypatch.setattr("pm.install.lazy_installs_allowed", lambda: False)

    command = dm_delivery._delivery_command(["hermes"], "message.txt", stdin_file=False)
    assert shlex.split(command)[0] == original.as_posix()


@pytest.mark.platforms("windows")
def test_dm_runners_require_the_matching_executable_in_the_copy(monkeypatch, packaged_python):
    from bots import dm_delivery
    from pm import user_facing

    original, writable = packaged_python
    pythonw = original.with_name("pythonw.exe")
    pythonw.touch()
    monkeypatch.setattr(sys, "executable", str(pythonw))
    assert user_facing.copies([str(original.parent)]) == [str(writable.parent)]

    command = dm_delivery._delivery_command(["hermes"], "message.txt", stdin_file=False)
    assert shlex.split(command)[0] == pythonw.as_posix()


def test_path_then_bare_fallback_remain_available(launchers, monkeypatch):
    _, sibling = launchers
    sibling.unlink()
    monkeypatch.setattr(bot_relay.shutil, "which", lambda name: "external-hermes")
    assert bot_relay._hermes_cli() == "external-hermes"
    monkeypatch.setattr(bot_relay.shutil, "which", lambda name: None)
    assert bot_relay._hermes_cli() == "hermes"


@pytest.mark.platforms("windows")
def test_real_delivery_launcher_imports_new_generation(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    from hermes_cli import _launchers
    from pm.environments import runtime_facts_path, site_packages

    real_python = Path(sys.executable)
    real_root = Path(bot_relay.__file__).resolve().parents[1]
    root = tmp_path / "install with spaces"
    package = root / "hermes_cli"
    package.mkdir(parents=True)
    # Load the checkout's constants before the launcher's bootstrap import;
    # an editable test interpreter may also expose an older installed checkout.
    import shutil
    shutil.copyfile(real_root / "hermes_constants.py", root / "hermes_constants.py")
    (package / "__init__.py").write_text(
        f"__path__.append({str(real_root / 'hermes_cli')!r})\n", encoding="utf-8")
    (package / "main.py").write_text(
        "import json, sys\n"
        "def main():\n"
        "    import plugin_generation_probe\n"
        "    print(json.dumps([plugin_generation_probe.VALUE, sys.argv[1:]]))\n"
        "    return 0\n", encoding="utf-8")
    # Keep the entry point local and non-networked, but run real PM selection.
    (root / "hermes_bootstrap.py").write_text(
        f"import sys\nsys.path.append({str(real_root)!r})\n"
        "from pathlib import Path\nfrom pm.environments import activate_dependencies\n"
        "activate_dependencies(Path(__file__).resolve().parent)\n", encoding="utf-8")
    runtime = tmp_path / "runtime"
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(runtime))
    out = root / ".hermes" / "bin"
    out.mkdir(parents=True)
    published = _launchers.mint_launcher("hermes", root, out, real_python, None)
    assert published is not None
    record = runtime_facts_path(root)
    record.parent.mkdir(parents=True, exist_ok=True)
    old_bin = tmp_path / "old" / "Scripts"
    old_bin.mkdir(parents=True)
    # Both choices are executable: the old console script reports missing deps.
    old_package = tmp_path / "old source" / "hermes_cli"
    old_package.mkdir(parents=True)
    (old_package / "__init__.py").write_text("", encoding="utf-8")
    (old_package / "main.py").write_text(
        "def main():\n    print('old-generation')\n    return 0\n", encoding="utf-8")
    (old_package.parent / "hermes_bootstrap.py").write_text("", encoding="utf-8")
    assert _launchers.mint_launcher("hermes", old_package.parent, old_bin, real_python, None)
    monkeypatch.setattr("hermes_cli._startup_fast.project_root_str", lambda: str(root))
    monkeypatch.setattr(sys, "executable", str(old_bin / "python.exe"))
    argv = _delivery_argv("researcher", str(tmp_path / "message&extra.txt"))
    for generation in ("first", "new-plugin"):
        selected = record.parent / "environments" / generation / "venv"
        packages = site_packages(selected)
        packages.mkdir(parents=True)
        (selected / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")
        (packages / "plugin_generation_probe.py").write_text(
            f"VALUE = {generation!r}\n", encoding="utf-8")
        record.write_text(json.dumps({"packages": {"venv": {"environment": str(selected)}}}), encoding="utf-8")
        result = subprocess.run(argv, cwd=tmp_path, env=dict(os.environ),
                                capture_output=True, text=True, timeout=30, check=False)
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stdout.strip() == json.dumps([generation, argv[1:]])
    # A broken selected generation must fail, never silently reuse the old CLI.
    record.write_text(json.dumps({"packages": {"venv": {"environment": str(record.parent / 'missing')}}}), encoding="utf-8")
    result = subprocess.run(argv, cwd=tmp_path, env=dict(os.environ),
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode != 0
    assert "dependency environment" in result.stderr
    assert "old-generation" not in result.stdout


@pytest.mark.parametrize("name", ["hermes", "hermes.exe"])
def test_launcher_shape_preserves_profile(tmp_path, monkeypatch, name):
    from bots import dm_delivery as bot_mode_dm, roster_probe as bot_mode_probe

    home = tmp_path / "home"
    target = home / "profiles" / "researcher"
    monkeypatch.setattr(bot_mode_dm, "_default_home", lambda: str(home))
    monkeypatch.setattr(bot_mode_probe, "_hermes_root", lambda path: home)
    monkeypatch.setattr(bot_mode_probe, "_roster", lambda root: [("researcher", target)])
    argv = [str(tmp_path / name), "-p", "researcher", "chat"]
    assert bot_mode_dm._local_delivery_home(argv) == target
    assert bot_mode_dm._local_delivery_home([f"C:\\venv\\Scripts\\{name}", "-p", "researcher", "chat"]) == target
    assert bot_mode_dm._local_delivery_home(["python", "-m", "whatever"]) is None
