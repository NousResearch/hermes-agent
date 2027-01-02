"""Browser consumers use real PM facts, not ambient caches: the launcher's Chromium is PM's pinned
Chromium (or the user's explicit override), acquired through PM at most once per process."""

import json
import os
import sys
from pathlib import Path

import pytest

import pm
from pm import paths
from pm.artifact_mirror import resolve_artifacts
from tests.waiting import wait_until
from browser import launcher


@pytest.fixture(autouse=True)
def _no_chromium_download(monkeypatch):
    """Overrides the tools/conftest.py pin: these tests exercise the REAL one-shot auto-install, so the
    download boundary itself is the guard. Every test that permits acquisition replaces
    ``pm.client._request`` with a fake publish; any other route to it fails the test."""
    import pm.client

    monkeypatch.setattr(pm.client, "_request", lambda *a, **kw: pytest.fail("unexpected PM acquisition"))
    yield


@pytest.fixture
def browser_store(tmp_path, monkeypatch):
    home = tmp_path / "home with spaces"
    home.mkdir()
    store = home / "tools"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(store))
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1")
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("AGENT_BROWSER_EXECUTABLE_PATH", raising=False)
    monkeypatch.delenv("PLAYWRIGHT_BROWSERS_PATH", raising=False)
    monkeypatch.delenv("TERMUX_VERSION", raising=False)
    monkeypatch.setattr(launcher, "_autoinstall_attempted", False)
    lock = pm.Lockfile(paths.lockfile_path())
    target = pm.current_target()

    def publish(name, content="browser-fixture"):
        package = pm.get_package(name)
        version = lock.version(name)
        assert version is not None
        entry = store / package.store_entry(version, target)
        if name == "chromium":
            binary = entry / "browser" / ("chrome.exe" if os.name == "nt" else "chrome")
        else:
            binary = package.binary(entry, target)
        assert binary is not None
        binary.parent.mkdir(parents=True, exist_ok=True)
        binary.write_text(content)
        binary.chmod(0o755)
        pm.Facts(store / "facts.json").record(
            name, version, entry.name, package.env(entry, target), store,
            target=target, artifacts=[a["sha256"] for a in resolve_artifacts(lock.artifacts(name, target), target)],
        )
        installed = pm.installed_package(name)
        assert installed is not None and installed.binary == binary
        return binary

    return home, store, publish


def test_late_pm_install_is_visible_without_cache_reset(browser_store, monkeypatch):
    _, _, publish = browser_store
    monkeypatch.setenv("PATH", "")
    assert launcher.chromium_ready()[0] is False
    binary = publish("chromium")
    assert launcher.chromium_ready() == (True, "")
    assert launcher._resolve_executable() == str(binary)


def test_doctor_fix_publishes_and_reads_the_pm_browser(browser_store, monkeypatch, capsys):
    """Plain ``hermes doctor`` never acquires Chromium; ``--fix`` acquires it explicitly through PM and reports
    the published binary. Only the worker/download boundary is replaced: selection, admission, facts and
    environment composition are the actual PM implementation."""
    from hermes_cli import doctor_tools
    import pm.client

    _, _, publish = browser_store
    requests, published = [], []

    def request(operation, payload, **kwargs):
        requests.append((operation, payload))
        published.append(publish("chromium"))

    monkeypatch.setattr(pm.client, "_request", request)
    doctor_tools._check_chromium(False)
    assert requests == []
    assert "Chromium not installed" in capsys.readouterr().out
    doctor_tools._check_chromium(True)
    assert requests == [("ensure", {"name": "chromium", "explicit": True})]
    assert str(published[0]) in capsys.readouterr().out


@pytest.mark.parametrize("allow_lazy", [True, False])
def test_status_checks_count_the_chromium_first_use_would_install(browser_store, monkeypatch, capsys, allow_lazy):
    """Before the first browser use a bundle has no Chromium on disk. Doctor and the tool status report
    the browser as usable exactly when that first use would download it, and download nothing themselves."""
    from hermes_cli import doctor_tools, nous_subscription

    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0" if allow_lazy else "1")
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr("tools.browser_use_cli._find_cli", lambda: ["harness"])

    feature = nous_subscription._browser_feature({"cloud_provider": "local"}, True, False, False, False)
    assert feature.available is allow_lazy
    doctor_tools._check_chromium(False)
    report = capsys.readouterr().out
    assert ("cannot start a local browser" in report) is not allow_lazy
    assert ("downloads on first browser use" in report) is allow_lazy


def test_status_checks_stop_counting_on_a_failed_first_use_install(browser_store, monkeypatch):
    import pm.client
    from hermes_cli import nous_subscription

    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr("tools.browser_use_cli._find_cli", lambda: ["harness"])

    def request(operation, payload, **kwargs):
        raise pm.InstallError("chromium", "download failed")

    def available():
        return nous_subscription._browser_feature({"cloud_provider": "local"}, True, False, False, False).available

    monkeypatch.setattr(pm.client, "_request", request)
    assert available() is True
    assert launcher.chromium_ready()[0] is False
    assert available() is False


def test_status_checks_do_not_count_on_a_chromium_pm_does_not_build(browser_store, monkeypatch):
    from hermes_cli import nous_subscription

    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr("tools.browser_use_cli._find_cli", lambda: ["harness"])
    monkeypatch.setattr(pm.get_package("chromium"), "gaps", {pm.current_target(): "no build"})

    feature = nous_subscription._browser_feature({"cloud_provider": "local"}, True, False, False, False)
    assert feature.available is False


def test_status_checks_do_not_count_on_repairing_a_damaged_chromium(browser_store, monkeypatch, capsys):
    """PM still records the install after its executable is deleted, so a first-use install acquires nothing."""
    import pm.client
    from hermes_cli import doctor_tools, nous_subscription

    _, _, publish = browser_store
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr("tools.browser_use_cli._find_cli", lambda: ["harness"])
    monkeypatch.setattr(pm.client, "_request", lambda *args, **kwargs: pytest.fail("PM acquired Chromium"))
    publish("chromium").unlink()

    feature = nous_subscription._browser_feature({"cloud_provider": "local"}, True, False, False, False)
    assert feature.available is False
    doctor_tools._check_chromium(False)
    assert "cannot start a local browser" in capsys.readouterr().out
    assert launcher.chromium_ready()[0] is False


def test_termux_ownership_policy_never_provisions(browser_store, monkeypatch):
    # Exercise the real environment policy, not an emulated Android binary.
    from hermes_cli import doctor_tools

    monkeypatch.setenv("TERMUX_VERSION", "test")
    monkeypatch.setenv("PATH", "")
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)

    def forbidden(*args, **kwargs):
        pytest.fail("Termux browser installation is externally owned")

    monkeypatch.setattr(pm, "ensure", forbidden)
    assert launcher._maybe_autoinstall_chromium() is False
    assert launcher.chromium_ready()[0] is False
    doctor_tools._check_chromium(True)  # not even `hermes doctor --fix`


def test_cdp_override_does_not_require_pm_browser(browser_store, monkeypatch):
    from browser import session as browser_session

    monkeypatch.setenv("BROWSER_CDP_URL", "ws://127.0.0.1:9222/devtools/browser/test")
    monkeypatch.setattr(launcher, "launch_chromium",
                        lambda *a, **kw: pytest.fail("a CDP override must not launch a local Chromium"))
    session = browser_session._create_session_for_key("cdp-task", force_local=False)
    assert session["cdp_url"] == "ws://127.0.0.1:9222/devtools/browser/test"
    assert session["features"] == {"cdp_override": True}
    assert launcher.chromium_ready()[0] is False


def _pin_executable(path) -> None:
    """``browser.executable_path`` in this profile's config.yaml (the operator's browser pin)."""
    import json
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text(json.dumps({"browser": {"executable_path": str(path)}}))


def test_a_missing_pinned_browser_is_named_in_the_hint(browser_store, tmp_path):
    """The pin wins over pm's Chromium, so "install chromium" cannot help: the hint names the pinned path."""
    _, _, publish = browser_store
    publish("chromium")
    missing = tmp_path / "moved away" / "chrome"
    _pin_executable(missing)
    ok, hint = launcher.chromium_ready()
    assert ok is False
    assert "browser.executable_path" in hint and str(missing) in hint
    assert "hermes pm install chromium" not in hint


def test_status_checks_report_a_missing_pinned_browser(browser_store, monkeypatch, capsys, tmp_path):
    """Status agrees with the launcher about ``browser.executable_path``, and no repair downloads over the pin."""
    from hermes_cli import doctor_tools, nous_subscription
    from hermes_cli.tools_config_post_setup import _POST_SETUP_READY, _run_post_setup

    _, _, publish = browser_store
    publish("chromium")
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    monkeypatch.delenv("BROWSER_CDP_URL", raising=False)
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr("tools.browser_use_cli._find_cli", lambda: ["harness"])
    monkeypatch.setattr(pm, "ensure", lambda *a, **kw: pytest.fail("Chromium acquired over a pinned browser"))

    def status():
        feature = nous_subscription._browser_feature({"cloud_provider": "local"}, True, False, False, False)
        return feature.available, _POST_SETUP_READY["chromium"](), launcher.chromium_ready()[0]

    _pin_executable(tmp_path / "moved away" / "chrome")
    assert status() == (False, False, False)
    for should_fix in (False, True):
        doctor_tools._check_chromium(should_fix)
        report = capsys.readouterr().out
        assert "cannot start a local browser" in report and "browser.executable_path" in report
    assert _run_post_setup("chromium") is False
    assert "browser.executable_path" in capsys.readouterr().out

    on_path = tmp_path / ("pinned-browser.exe" if os.name == "nt" else "pinned-browser")
    on_path.touch()
    on_path.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    _pin_executable("pinned-browser")
    assert status() == (True, True, True)
    doctor_tools._check_chromium(False)
    assert "pinned-browser" in capsys.readouterr().out


def test_external_chromium_override_survives_pm_composition(browser_store, monkeypatch, tmp_path):
    _, _, publish = browser_store
    publish("chromium")
    override = tmp_path / "user browser"
    override.write_bytes(b"external")
    _pin_executable(override)
    assert launcher.chromium_ready() == (True, "")
    assert launcher._resolve_executable() == str(override)


_FAKE_PM_CHROMIUM = """#!{python}
import json, os, sys, time
udd = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--user-data-dir="))
with open(os.path.join(udd, "child.json"), "w") as f:
    json.dump({{"argv": sys.argv, "env": dict(os.environ)}}, f)
with open(os.path.join(udd, "DevToolsActivePort"), "w") as f:
    f.write("45679\\n/devtools/browser/pm-fixture\\n")
time.sleep(600)
"""


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass  # the fake PM Chromium is this test's own child
def test_exact_pm_child_receives_composed_scrubbed_environment(browser_store, monkeypatch, tmp_path):
    _, _, publish = browser_store
    chromium = publish("chromium", _FAKE_PM_CHROMIUM.format(python=sys.executable))
    records = tmp_path / "records"
    records.mkdir()
    monkeypatch.setattr(launcher, "_records_dir", lambda _home: records)
    monkeypatch.setattr(launcher, "needs_chromium_sandbox_bypass", lambda: False)
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    monkeypatch.setattr("browser.session_cloud.is_headed_mode", lambda: False)
    monkeypatch.setenv("PATH", str(tmp_path / "hostile-path"))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-browser")
    monkeypatch.setenv("BROWSERBASE_API_KEY", "browser-provider-key")
    before = dict(os.environ)
    browser, err = launcher.launch_chromium("pm-child", timeout=10)
    try:
        assert err is None
        child_file = Path(browser.user_data_dir, "child.json")
        wait_until(child_file.exists, what="the fake Chromium to write child.json")
        child = json.loads(child_file.read_text())
    finally:
        launcher.stop_browser("pm-child")
    assert Path(child["argv"][0]) == chromium
    assert "OPENAI_API_KEY" not in child["env"]
    assert "BROWSERBASE_API_KEY" not in child["env"]
    assert dict(os.environ) == before


@pytest.mark.parametrize("fails", [False, True])
def test_chromium_autoinstall_is_one_shot(browser_store, monkeypatch, fails):
    import pm.client

    _, _, publish = browser_store
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    calls = []

    def request(operation, payload, **kwargs):
        calls.append((operation, payload))
        if fails:
            raise pm.InstallError("chromium", "download failed")
        publish("chromium")

    monkeypatch.setattr(pm.client, "_request", request)
    assert launcher.chromium_ready()[0] is (not fails)
    assert launcher.chromium_ready()[0] is (not fails)
    assert calls == [("ensure", {"name": "chromium", "explicit": False})]


@pytest.mark.parametrize("declined", [
    {"security": {"allow_lazy_installs": False}},
    {"browser": {"executable_path": "no-such-browser"}},
])
def test_a_profile_that_declines_the_download_leaves_it_for_another_profile(browser_store, monkeypatch, tmp_path,
                                                                           declined):
    """One process serves several profiles: a launch that policy refuses has not used the one attempt."""
    import pm.client
    from agent.runtime_scope import bind_profile_scope

    _, _, publish = browser_store
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    calls = []

    def request(operation, payload, **kwargs):
        calls.append(operation)
        publish("chromium")

    monkeypatch.setattr(pm.client, "_request", request)
    other = tmp_path / "other-profile"
    other.mkdir()
    (other / "config.yaml").write_text(json.dumps(declined), encoding="utf-8")
    with bind_profile_scope(other, hydrate_secrets=False):
        assert launcher.chromium_ready()[0] is False
    assert calls == []

    assert launcher.chromium_installs_on_first_use() is True
    assert launcher.chromium_ready() == (True, "")
    assert calls == ["ensure"]


@pytest.mark.parametrize("policy", ["docker", "disabled", "termux", "override"])
def test_chromium_acquisition_policy(browser_store, monkeypatch, policy, tmp_path):
    import pm.client

    monkeypatch.setattr(launcher, "running_in_docker", lambda: policy == "docker")
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "1" if policy == "disabled" else "0")
    if policy == "termux":
        monkeypatch.setenv("TERMUX_VERSION", "test")
    if policy == "override":
        override = tmp_path / "external-chrome"
        override.touch()
        _pin_executable(override)
        assert launcher._resolve_executable() == str(override)
        override.unlink()
        assert launcher._resolve_executable() is None
    monkeypatch.setattr(pm.client, "_request", lambda *a, **kw: pytest.fail("forbidden acquisition"))
    assert not launcher._maybe_autoinstall_chromium()


def test_browser_readiness_ignores_ambient_chromium(browser_store, monkeypatch):
    home, _, publish = browser_store
    (home / "chromium_headless_shell-1234").mkdir()
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(home))
    ambient = home / ("chromium.exe" if os.name == "nt" else "chromium")
    ambient.touch()
    ambient.chmod(0o755)
    monkeypatch.setenv("PATH", str(home))
    assert launcher.chromium_ready()[0] is False
    publish("chromium")
    assert launcher.chromium_ready()[0] is True


@pytest.mark.parametrize("allow_lazy", [True, False])
def test_sealed_bundle_installs_chromium_into_writable_store_on_first_use(tmp_path, monkeypatch, allow_lazy):
    """A sealed desktop bundle ships no Chromium in its read-only payload store. First browser use
    acquires PM's pinned archive into the writable store without touching the payload when lazy
    installs are allowed, and refuses cleanly without writing when they are disabled."""
    import hashlib
    import zipfile
    from functools import partial
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
    import threading

    home = tmp_path / "home"
    home.mkdir()
    payload = tmp_path / "payload"
    shipped = payload / "tools"
    shipped.mkdir(parents=True)
    (payload / "manifest.json").write_text('{"repo":"hermes-agent","store":"tools","venv":"venv"}', encoding="utf-8")
    (shipped / "facts.json").write_text('{"schema": 1, "packages": {}}\n', encoding="utf-8")
    shipped_before = sorted(p.relative_to(shipped).as_posix() for p in shipped.rglob("*"))
    facts_before = (shipped / "facts.json").read_bytes()

    target = pm.current_target()
    version = "1254+158.0.8127.88"
    inner = "chrome-win64/chrome.exe" if target.startswith("win32") else "chrome-linux64/chrome"
    docroot = tmp_path / "mirror"
    docroot.mkdir()
    archive = docroot / "chrome-fixture.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        info = zipfile.ZipInfo(inner)
        info.external_attr = 0o755 << 16
        zf.writestr(info, b"#!/bin/sh\n")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=str(docroot)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        lock = pm.Lockfile(tmp_path / "lock.json")
        lock.set_pin("chromium", version, {
            target: {"url": f"http://127.0.0.1:{server.server_port}/{archive.name}", "sha256": digest},
        })
        lock.save()

        monkeypatch.setattr(Path, "home", lambda: home)
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
        monkeypatch.setenv("HERMES_RUNTIME_DIR", str(shipped))
        monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0" if allow_lazy else "1")
        monkeypatch.setenv("PATH", "")
        monkeypatch.delenv("TERMUX_VERSION", raising=False)
        monkeypatch.setattr(paths, "lockfile_path", lambda: lock.path)
        monkeypatch.setattr("pm.client.is_runtime", lambda: True)
        monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
        monkeypatch.setattr(launcher, "_autoinstall_attempted", False)

        ok, hint = launcher.chromium_ready()
        writable = paths.writable_store_root()
        assert writable != shipped
        assert sorted(p.relative_to(shipped).as_posix() for p in shipped.rglob("*")) == shipped_before
        assert (shipped / "facts.json").read_bytes() == facts_before

        if allow_lazy:
            assert (ok, hint) == (True, "")
            resolved = launcher._resolve_executable()
            assert resolved is not None
            assert Path(resolved).is_file()
            assert Path(resolved).resolve().is_relative_to(writable.resolve())
            fact = pm.Facts(writable / "facts.json").get("chromium")
            assert fact is not None and fact["entry"] == "chromium-1254"
            assert (writable / fact["entry"] / "INSTALLATION_COMPLETE").is_file()
        else:
            assert ok is False
            assert "hermes pm install chromium" in hint
            assert not (writable / "facts.json").exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_bundled_chromium_wins_over_an_earlier_first_use_copy(tmp_path, monkeypatch):
    """A Windows bundle built before its Chromium pin has a signed download ships one in the read-only
    payload store. A user updating from a bundle that left Chromium to the first-use install still has
    that unsigned copy, at the same pin, in the writable store: the launcher must run the bundle's copy
    and acquire nothing."""
    home = tmp_path / "home"
    home.mkdir()
    payload = tmp_path / "payload"
    shipped = payload / "tools"
    shipped.mkdir(parents=True)
    (payload / "manifest.json").write_text('{"repo":"hermes-agent","store":"tools","venv":"venv"}', encoding="utf-8")
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("HERMES_HOME", str(home / ".hermes"))
    monkeypatch.setenv("HERMES_RUNTIME_DIR", str(shipped))
    monkeypatch.setenv("HERMES_DISABLE_LAZY_INSTALLS", "0")
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv("TERMUX_VERSION", raising=False)
    monkeypatch.setattr(launcher, "running_in_docker", lambda: False)
    monkeypatch.setattr(launcher, "_autoinstall_attempted", False)
    writable = paths.writable_store_root()
    assert writable != shipped
    lock = pm.Lockfile(paths.lockfile_path())
    target = pm.current_target()
    package = pm.get_package("chromium")
    version = lock.version("chromium")

    def publish(store, content):
        entry = store / package.store_entry(version, target)
        binary = entry / "browser" / ("chrome.exe" if target.startswith("win32") else "chrome")
        binary.parent.mkdir(parents=True)
        binary.write_text(content)
        binary.chmod(0o755)
        pm.Facts(store / "facts.json").record(
            "chromium", version, entry.name, package.env(entry, target), store,
            target=target, artifacts=[a["sha256"] for a in resolve_artifacts(lock.artifacts("chromium", target), target)],
        )
        return binary

    def resolved():
        found = launcher._resolve_executable()
        return Path(found) if found is not None else None

    first_use = publish(writable, "unsigned first-use copy")
    assert resolved() == first_use
    bundled = publish(shipped, "signed bundle copy")
    assert resolved() == bundled
    assert launcher.chromium_ready() == (True, "")
