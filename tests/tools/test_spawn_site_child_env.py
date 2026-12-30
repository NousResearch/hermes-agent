"""Real children started by the production spawn sites observe the secret scrub."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import pytest

from tests.tools._child_env_fixtures import child_env

_TIER1 = ("TELEGRAM_BOT_TOKEN", "GATEWAY_RELAY_SECRET")
_PROVIDER = "OPENAI_API_KEY"


def _plant(monkeypatch):
    for name in (*_TIER1, _PROVIDER):
        monkeypatch.setenv(name, f"fake-{name.lower()}")


def _probe_script(path: Path, out: Path, names) -> Path:
    path.write_text(
        f"#!{sys.executable}\nimport json, os\n"
        f"open({str(out)!r}, 'w').write(json.dumps({{n: os.environ.get(n) for n in {list(names)!r}}}))\n",
        encoding="utf-8")
    path.chmod(0o755)
    return path


def _compute_host_seen(child_env, monkeypatch, names):
    from tui_gateway.host_supervisor import HostSupervisor

    hello = ("import json, os, sys; print(json.dumps({'type': 'hello', 'seen': "
             f"{{n: os.environ.get(n) for n in {names!r}}}}}), flush=True); sys.stdin.readline()")
    sup = HostSupervisor(registry_path=child_env / "host.json", argv=[sys.executable, "-c", hello],
                         cwd=child_env, expected_build_sha="unknown", autostart=False)
    try:
        sup.start()
        return sup._hello["seen"]
    finally:
        sup.shutdown()


def test_compute_host_is_hermes_and_keeps_its_full_environment(child_env, monkeypatch):
    # It runs agent turns for the dashboard, so it needs what the turn needs: keys set only in the
    # process env (Docker -e, systemd) are not in any .env for it to reload (#65895).
    _plant(monkeypatch)
    names = [*_TIER1, _PROVIDER]
    assert _compute_host_seen(child_env, monkeypatch, names) == {n: f"fake-{n.lower()}" for n in names}


@pytest.mark.platforms("posix")  # the stand-in binaries are shebang scripts
@pytest.mark.parametrize("site", ["lsp_server", "lsp_go_install", "lsp_npm_install", "raft_bridge", "buzz_cli"])
def test_third_party_children_never_see_hermes_credentials(child_env, monkeypatch, site):
    _plant(monkeypatch)
    # Profile home mode (the container default) re-points HOME; the CLIs whose own logins live
    # under the user's HOME get it back, language servers and installers follow the terminal.
    monkeypatch.setenv("TERMINAL_HOME_MODE", "profile")
    (child_env / "hermes" / "home").mkdir(parents=True, exist_ok=True)
    out = child_env / "seen.json"
    own = {"lsp_server": "LSP_OWN_SETTING", "lsp_go_install": "GOBIN", "lsp_npm_install": "PATH",
           "raft_bridge": "RAFT_CHANNEL_TOKEN", "buzz_cli": "BUZZ_PRIVATE_KEY"}[site]
    probe = _probe_script(child_env / "probe", out, [*_TIER1, _PROVIDER, own, "HOME"])

    if site == "lsp_server":
        from agent.lsp.client import LSPClient

        async def _run():
            client = LSPClient(server_id="probe", workspace_root=str(child_env), command=[str(probe)],
                               env={"LSP_OWN_SETTING": "kept"})
            await client._spawn()
            await client._proc.wait()
            for task in (client._reader_task, client._stderr_task):
                task.cancel()
        asyncio.run(_run())
    elif site == "lsp_go_install":
        from agent.lsp import install

        with patch.object(install.shutil, "which", return_value=str(probe)):
            install._install_go("example.com/probe@latest", "probe")
    elif site == "lsp_npm_install":
        from agent.lsp import install

        with patch("pm.npm_command", side_effect=lambda env: (str(probe), env)):
            install._install_npm("probe-language-server", "probe")
    elif site == "buzz_cli":
        from plugins.platforms.buzz.adapter import _exec_buzz

        asyncio.run(_exec_buzz(str(probe), [], relay_url="wss://relay.invalid", private_key="buzz-own"))
    else:
        from gateway.config import PlatformConfig
        from plugins.platforms.raft.adapter import RaftAdapter

        monkeypatch.setenv("RAFT_PROFILE", "probe")
        config = PlatformConfig(enabled=True, extra={"bridge_token": "bridge-own", "runtime_session": "default", "port": 0})
        adapter = RaftAdapter(config)
        with patch("plugins.platforms.raft.adapter.shutil.which", return_value=str(probe)):
            adapter._spawn_bridge(4321)
        adapter._bridge_process.wait(timeout=30)

    seen = json.loads(out.read_text(encoding="utf-8-sig"))
    assert {k: seen[k] for k in (*_TIER1, _PROVIDER)} == dict.fromkeys((*_TIER1, _PROVIDER))
    assert seen[own]  # the child's own configuration still arrives
    user_home = site in ("raft_bridge", "buzz_cli")
    assert seen["HOME"] == str(child_env if user_home else child_env / "hermes" / "home")


@pytest.mark.usefixtures("child_env")
@pytest.mark.platforms("linux")  # xclip is the X11 tool; the stand-ins are shebang scripts
@pytest.mark.parametrize("site", ["copy_text", "paste_image", "convert_image", "simplex_thumbnail"])
def test_clipboard_and_image_tools_never_see_hermes_credentials(tmp_path, monkeypatch, site):
    from hermes_cli import clipboard
    from plugins.platforms.simplex.adapter import SimplexAdapter

    _plant(monkeypatch)
    # The user's HOME stays although Hermes keeps its own children's under the profile: an X11 tool
    # finds the display's cookie in ~/.Xauthority.
    monkeypatch.setenv("TERMINAL_HOME_MODE", "profile")
    (tmp_path / "hermes" / "home").mkdir(parents=True)
    monkeypatch.setenv("DISPLAY", ":7")
    monkeypatch.setattr(clipboard, "_is_wsl", lambda: False)
    monkeypatch.setitem(sys.modules, "PIL", None)  # the fallback of an install without Pillow
    log, tools = tmp_path / "seen.jsonl", tmp_path / "tools"
    tools.mkdir()
    names = [*_TIER1, _PROVIDER, "DISPLAY", "HOME"]
    for tool in ("xclip", "convert"):
        path = tools / tool
        path.write_text(
            f"#!{sys.executable}\nimport json, os, sys\n"
            f"open({str(log)!r}, 'a').write(json.dumps({{n: os.environ.get(n) for n in {names!r}}}) + '\\n')\n"
            "print('image/png')\n"
            "if os.path.basename(sys.argv[0]) == 'convert':\n"
            "    open(sys.argv[-1].removeprefix('png:'), 'w').write('image')\n", encoding="utf-8")
        path.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools))
    image = tmp_path / "picture.webp"
    image.write_bytes(b"image")

    if site == "copy_text":
        monkeypatch.delenv("HOME")  # a service without HOME: the account's home, not the profile's
        monkeypatch.setenv("HERMES_REAL_HOME", str(tmp_path))
        assert clipboard.write_clipboard_text("hello")
    elif site == "paste_image":
        assert clipboard.has_clipboard_image()
        assert clipboard.save_clipboard_image(tmp_path / "clip.png")
    elif site == "convert_image":
        assert clipboard._convert_to_png(image)
    else:
        sent, thumbnail = SimplexAdapter._prepare_image(str(image))
        assert (sent, bool(thumbnail)) == (str(image.with_suffix(".png")), True)

    seen = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(seen) == {"copy_text": 1, "paste_image": 3, "convert_image": 1, "simplex_thumbnail": 2}[site]
    for env in seen:
        assert env == {**dict.fromkeys((*_TIER1, _PROVIDER)), "DISPLAY": ":7", "HOME": str(tmp_path)}


@pytest.mark.usefixtures("child_env")
@pytest.mark.parametrize("site", ["copy_command", "simplex_png", "simplex_webp"])
@pytest.mark.parametrize("broken", ["plugin_manifest", "config_backend"])
def test_copy_and_image_sends_fall_back_without_a_tool_environment(tmp_path, monkeypatch, broken, site):
    """No scrubbed environment, no tool: /copy uses OSC 52 and SimpleX sends the file it was given."""
    from cli import HermesCLI
    from gateway.config import PlatformConfig
    from plugins.platforms.simplex.adapter import SimplexAdapter

    if broken == "plugin_manifest":
        manifest = tmp_path / "hermes" / "plugins" / "platforms" / "bad" / "plugin.yaml"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("name: bad\nkind: platform\nrequires_env: true\n", encoding="utf-8")
    else:
        monkeypatch.setenv("HERMES_CONFIG_BACKEND", "missing")  # its error is a SystemExit
        monkeypatch.setenv("HERMES_LANGUAGE", "en")  # /copy's own message needs no config then
    monkeypatch.setitem(sys.modules, "PIL", None)  # the fallback of an install without Pillow
    started = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **_kw: started.append(argv))

    if site == "copy_command":
        cli = HermesCLI.__new__(HermesCLI)
        cli.conversation_history = [{"role": "assistant", "content": "hello"}]
        cli._write_osc52_clipboard = Mock()
        cli._handle_copy_command("/copy")
        cli._write_osc52_clipboard.assert_called_once_with("hello")
    else:
        image = tmp_path / f"picture.{site.removeprefix('simplex_')}"
        image.write_bytes(b"image")
        adapter = SimplexAdapter(PlatformConfig(enabled=True, extra={"ws_url": "ws://127.0.0.1:9"}))
        adapter._send_items = AsyncMock(return_value="sent")
        assert asyncio.run(adapter.send_image_file("contact-42", str(image))) == "sent"
        [item] = adapter._send_items.await_args.args[1]
        assert (item["filePath"], item["msgContent"]["image"]) == (str(image), "")
    assert started == []
