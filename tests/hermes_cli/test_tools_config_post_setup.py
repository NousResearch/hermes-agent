"""Provider setup delegates package policy to PM and external server owners."""

import json
import os
import sys
from types import ModuleType
from unittest.mock import patch

import pm
import pytest

from hermes_cli.tools_config_post_setup import _run_post_setup


@pytest.mark.platforms('linux')
@pytest.mark.parametrize('provider,docker_image,playwright', [
    ('browserbase', False, False), ('chromium', False, True),
    ('chromium', False, False), ('chromium', True, False),
])
def test_browser_setup_respects_provider_and_native_owner(monkeypatch, capsys, tmp_path, provider, docker_image,
                                                          playwright):
    baked = tmp_path / 'chromium-executable-path'
    if docker_image:
        baked.write_text('/opt/hermes/chromium/chrome', encoding='utf-8')
    found = iter([None, None if docker_image else '/pm/chromium/chrome'])
    with (
        patch('tools.browser_use_cli._find_cli', return_value=['harness']) as install,
        patch('hermes_cli.browser_runtime.BAKED_EXECUTABLE_FILE', baked),
        patch('hermes_cli.browser_runtime.chromium_executable', side_effect=lambda **_kw: next(found)) as chromium,
        patch('hermes_constants.is_termux', return_value=False),
        patch('hermes_platform.host.runtime.is_termux', return_value=False),
        patch('importlib.util.find_spec', return_value=object() if playwright else None),
        patch('shutil.which', return_value='/usr/bin/apt-get'),
        patch('pm.ensure') as ensure, patch('subprocess.run') as run,
    ):
        before = dict(os.environ)
        _run_post_setup(provider)
        assert dict(os.environ) == before
    install.assert_called_once()
    run.assert_not_called()
    if provider == 'browserbase':
        chromium.assert_not_called()
    if provider == 'browserbase' or docker_image:
        ensure.assert_not_called()
    else:
        ensure.assert_called_once_with('chromium', explicit=True)
    output = capsys.readouterr().out
    if docker_image:
        assert 'image' in output
    elif provider == 'chromium':
        assert '/pm/chromium/chrome' in output
        assert 'system' in output and 'npx' not in output
        if playwright:
            assert sys.executable in output and '-m playwright install-deps chromium' in output
        else:
            assert 'https://playwright.dev/python/docs/browsers#install-system-dependencies' in output


@pytest.mark.parametrize('harness,chromium,ready', [
    (True, '/pm/chromium/chrome', True), (True, None, False), (False, '/pm/chromium/chrome', False),
])
def test_local_browser_row_ready_only_when_setup_would_be_a_noop(harness, chromium, ready):
    from hermes_cli.tools_config_post_setup import _POST_SETUP_READY

    with (
        patch('tools.browser_use_cli._find_cli', return_value=['harness'] if harness else None),
        patch('hermes_cli.browser_runtime.chromium_executable', return_value=chromium),
    ):
        assert _POST_SETUP_READY['chromium']() is ready
        # Cloud rows need only browser_exec's engine: the vendor hosts Chromium.
        assert _POST_SETUP_READY['browserbase']() is harness


@pytest.mark.platforms('windows')
def test_windows_offers_chromium_despite_a_baked_path_file(capsys, tmp_path):
    """No image bakes one on Windows, and any account may create ``<drive>:\\etc\\hermes``."""
    baked = tmp_path / 'chromium-executable-path'
    baked.write_text('C:\\chrome.exe', encoding='utf-8')
    found = iter([None, 'C:\\pm\\chromium\\chrome.exe'])
    with (
        patch('tools.browser_use_cli._find_cli', return_value=['harness']),
        patch('hermes_cli.browser_runtime.BAKED_EXECUTABLE_FILE', baked),
        patch('hermes_cli.browser_runtime.chromium_executable', side_effect=lambda **_kw: next(found)),
        patch('pm.ensure') as ensure,
    ):
        _run_post_setup('chromium')
    ensure.assert_called_once_with('chromium', explicit=True)
    assert 'Chromium ready' in capsys.readouterr().out


@pytest.mark.parametrize("key,extra", [
    ("ddgs", "ddgs"), ("faster_whisper", "stt-whisper"),
    ("kittentts", "kittentts"), ("piper", "piper"),
])
@pytest.mark.parametrize("refused", [False, True])
def test_importable_sdk_does_not_bypass_pm_constraints(monkeypatch, capsys, key, extra, refused):
    sdk = ModuleType(key)
    sdk.__version__ = "0.0.0"
    monkeypatch.setitem(sys.modules, key, sdk)
    error = pm.InstallError("venv", "outside frozen feature set") if refused else None
    with patch("pm.sync_venv", side_effect=error) as sync:
        _run_post_setup(key)

    sync.assert_called_once_with([extra], explicit=True)
    output = capsys.readouterr().out
    if refused:
        assert "outside frozen feature set" in output
        assert "Retry with: hermes tools" in output
        assert "Restart Hermes" not in output
    else:
        assert "Restart Hermes" in output


def _commit_generation(modules):
    """Commit a dependency generation for this checkout under the test's HERMES_HOME, holding ``modules``."""
    from pm.environments import install_state_dir, site_packages
    from pm.paths import repo_root

    venv = install_state_dir(repo_root()) / "environments" / "after-install" / "venv"
    site_packages(venv).mkdir(parents=True)
    for module in modules:
        (site_packages(venv) / module).mkdir()
        (site_packages(venv) / module / "__init__.py").write_text("", encoding="utf-8")
    (venv / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")
    (install_state_dir(repo_root()) / "facts.json").write_text(
        json.dumps({"packages": {"venv": {"environment": str(venv)}}}), encoding="utf-8")


@pytest.mark.parametrize("committed,status", [
    (("ddgs",), "needs_restart"), (("piper",), "needs_setup"), (None, "needs_setup")])
def test_a_finished_install_this_process_cannot_load_needs_a_restart(monkeypatch, committed, status):
    """A post-setup installs into a new dependency generation that a running process never switches
    to (pm.environments.activate_dependencies): until a restart the row must read ``needs_restart``,
    not the ``needs_setup`` of a module present in neither."""
    from hermes_cli import tools_config_post_setup
    from hermes_cli.tools_config_providers import provider_readiness_status

    monkeypatch.setattr(tools_config_post_setup, "_module_installed", lambda name: False)
    if committed is not None:
        _commit_generation(committed)
    assert provider_readiness_status({"name": "DuckDuckGo (ddgs)", "post_setup": "ddgs"}, {}) == status
