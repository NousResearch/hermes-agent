"""Provider setup delegates package policy to PM and external server owners."""

import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pm
import pytest

from hermes_cli import tools_config_post_setup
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
        assert _run_post_setup(key) is not refused

    sync.assert_called_once_with([extra], explicit=True)
    output = capsys.readouterr().out
    if refused:
        assert "outside frozen feature set" in output
        assert "Retry with: hermes tools" in output
        assert "Restart Hermes" not in output
    else:
        assert "Restart Hermes" in output


def test_failed_post_setup_hook_exits_nonzero(capsys):
    """The Desktop runner trusts the exit code: a hook that reports failure must not exit 0."""
    with patch.dict(tools_config_post_setup._POST_SETUP_HOOKS, {"chromium": lambda: False}):
        code = tools_config_post_setup.run_post_setup_command(SimpleNamespace(post_setup_key="chromium"))

    assert code == 1
    output = capsys.readouterr().out
    assert "did not complete" in output
    assert "Post-setup 'chromium' complete" not in output


def test_successful_post_setup_hook_exits_zero():
    with patch.dict(tools_config_post_setup._POST_SETUP_HOOKS, {"chromium": lambda: True}):
        assert tools_config_post_setup.run_post_setup_command(
            SimpleNamespace(post_setup_key="chromium")) == 0


def test_cua_driver_install_failure_propagates():
    with patch.object(tools_config_post_setup, "install_cua_driver", return_value=False):
        assert tools_config_post_setup._run_post_setup("cua_driver") is False


def test_valid_post_setup_keys_includes_plugin_tts_providers(monkeypatch):
    from hermes_cli import tools_config

    monkeypatch.setattr(tools_config, "_plugin_tts_providers", lambda: [{"post_setup": "plugin_tts_hook"}])

    assert "plugin_tts_hook" in tools_config_post_setup.valid_post_setup_keys()
