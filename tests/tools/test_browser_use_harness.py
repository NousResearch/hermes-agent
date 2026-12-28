"""Browser Use caller -> browser-harness on Hermes's own interpreter -> actual child."""
import importlib.metadata
import json
import subprocess
import sys
import zipfile

import pytest

from tools import browser_use_cli as bu


@pytest.mark.platforms("posix", "windows")
def test_harness_runs_on_an_interpreter_without_its_own_site_packages(monkeypatch):
    """The Desktop bundle boots its store interpreter with no venv to activate (``-S`` emulates
    that); the harness and its daemon must import from the PYTHONPATH the tool env supplies,
    never from what the agent process inherited."""
    monkeypatch.setattr(bu, "_find_cli", bu._find_cli_unpatched)
    monkeypatch.setenv("PYTHONPATH", "/wrong-abi")
    monkeypatch.setenv("PYTHONHOME", "/wrong-python")
    cmd = bu._find_cli()
    assert cmd == [sys.executable, "-m", "browser_harness.run"]
    result = subprocess.run([cmd[0], "-S", *cmd[1:], "--version"], env=bu._base_subprocess_env(),
                            capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == importlib.metadata.version("browser-harness")


@pytest.mark.platforms("posix", "windows")
def test_reload_of_absent_named_daemon_never_aliases_to_default(tmp_path, monkeypatch):
    """The real --reload must clean only this name, even without a socket or CDP override."""
    monkeypatch.setattr(bu, "_find_cli", bu._find_cli_unpatched)
    for key in ("BU_CDP_URL", "BU_CDP_WS", "BH_REQUIRE_EXISTING_DAEMON", "BH_NAMED_LOCAL_DAEMON"):
        monkeypatch.delenv(key, raising=False)
    env = {"BH_RUNTIME_DIR": str(tmp_path), "BH_TMP_DIR": str(tmp_path), "BU_NAME": "work"}
    named = tmp_path / "bu-work.pid"
    default = tmp_path / "bu-default.pid"
    for path in (named, default):
        path.touch()
    assert bu._reload_daemons([bu.daemon_identity(env)])
    assert default.exists() and not named.exists()


@pytest.mark.platforms("posix", "windows")
def test_browser_exec_child_environment(tmp_path, monkeypatch):
    from browser import session as browser_session, supervisor as browser_supervisor

    probe = tmp_path / "probe.py"
    # The child's view goes to a file: browser_exec output is redacted, so an env dump on stdout
    # would show its API keys as *** rather than what the child actually received. browser_exec also
    # runs a trusted landed-URL probe afterwards; keep the FIRST run's view — that is the code's child.
    child_view = tmp_path / "child.json"
    probe.write_text("import json, os, sys, pathlib\n"
                     f"p = pathlib.Path({str(child_view)!r})\n"
                     "data = {'argv': sys.argv, 'stdin': sys.stdin.read(), 'env': dict(os.environ)}\n"
                     "if not p.exists():\n"
                     "    p.write_text(json.dumps(data), encoding='utf-8')\n"
                     "print('ok')\n",
                     encoding="utf-8")
    monkeypatch.setattr(bu, "_find_cli", lambda: [sys.executable, str(probe)])
    monkeypatch.setattr("hermes_cli.config_effective.load_user_config_effective", lambda: {"browser": {}})
    monkeypatch.setattr("browser.session_cdp.get_cdp_override", lambda: "")
    monkeypatch.setattr("browser.session_cdp.resolve_cdp_override", lambda url: url)
    monkeypatch.setattr("browser.session_cloud.get_cloud_provider", lambda: None)
    monkeypatch.setattr("browser.lightpanda.using_lightpanda_engine", lambda: False)
    def local_browser(cache_key):
        assert cache_key == "bu-named-research"
        return {"cdp_url": "ws://127.0.0.1:47000/private", "features": {"local": True}}
    monkeypatch.setattr(browser_session, "get_session_info", local_browser)
    attached = []
    monkeypatch.setattr(browser_supervisor.SUPERVISOR_REGISTRY, "get_or_start",
                        lambda task_id, cdp_url, **kw: attached.append((task_id, cdp_url)))
    monkeypatch.setenv("PYTHONPATH", "/wrong-abi")
    monkeypatch.setenv("PYTHONHOME", "/wrong-python")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setenv("BROWSERBASE_API_KEY", "browser-key")
    monkeypatch.setenv("BROWSER_USE_API_KEY", "bu-key")
    monkeypatch.setenv("KEEP_BROWSER_PROBE", "kept")
    monkeypatch.delenv("ANONYMIZED_TELEMETRY", raising=False)
    monkeypatch.delenv("BH_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("BH_OWNER", raising=False)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "host-session")
    result = json.loads(bu.browser_exec("print('payload')", session="research", task_id="owner"))
    assert result["success"], result
    child = json.loads(child_view.read_text(encoding="utf-8"))
    assert child["stdin"] == "print('payload')"
    for key in ("PYTHONHOME", "OPENAI_API_KEY", "BROWSERBASE_API_KEY", "_HERMES_BU_PRIVATE_BROWSER"):
        assert key not in child["env"]
    site_dir = bu._harness_site_dir()
    assert site_dir is not None
    assert child["env"].get("PYTHONPATH") == bu._harness_pythonpath(site_dir)
    assert child["env"]["BU_NAME"] == "research"
    assert child["env"]["BH_OWNER"] == "host-session"
    assert child["env"]["BU_CDP_WS"] == "ws://127.0.0.1:47000/private"
    assert child["env"]["ANONYMIZED_TELEMETRY"] == "false"
    assert child["env"]["BH_UPDATE_CHECK"] == "0"
    assert child["env"]["BROWSER_USE_API_KEY"] == "bu-key"
    assert child["env"]["KEEP_BROWSER_PROBE"] == "kept"
    assert attached == [("owner", "ws://127.0.0.1:47000/private")]


@pytest.mark.platforms("posix", "windows")
def test_harness_subprocess_imports_hpkg_listed_in_pth(tmp_path, monkeypatch):
    """Regression for #166342: Windows MSIX packs cdp_use into cdp_use.hpkg listed in
    _hermes_hpkg.pth. Python does not process .pth files on PYTHONPATH, so both the
    browser_harness CLI and its daemon grandchild need .pth entries expanded onto PYTHONPATH."""
    site_dir = tmp_path / "site-packages"
    site_dir.mkdir()
    with zipfile.ZipFile(site_dir / "cdp_use.hpkg", "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("cdp_use/__init__.py", "")
        zf.writestr("cdp_use/client.py", "class CDPClient:\n    pass\n")
    (site_dir / "_hermes_hpkg.pth").write_text("cdp_use.hpkg\n", encoding="utf-8")
    monkeypatch.setattr(bu, "_harness_site_dir", lambda: str(site_dir))

    # -S emulates the bundled store Python (no venv site-packages); the nested child mirrors
    # browser_harness.admin.ensure_daemon() spawning browser_harness.daemon with inherited env.
    probe = (
        "import subprocess, sys, cdp_use\n"
        "from cdp_use.client import CDPClient\n"
        "assert type(cdp_use.__loader__).__name__ == 'zipimporter', cdp_use.__loader__\n"
        "child = subprocess.run([sys.executable, '-S', '-c', "
        "'from cdp_use.client import CDPClient; print(CDPClient.__name__)'], "
        "capture_output=True, text=True, check=True)\n"
        "print(child.stdout.strip())\n"
    )
    result = subprocess.run([sys.executable, "-S", "-c", probe], env=bu._base_subprocess_env(),
                            capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "CDPClient"
