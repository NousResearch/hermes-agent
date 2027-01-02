"""A browser Hermes starts does not get the user's ``AWS_*`` variables.

The shared child policy keeps them for the terminal on purpose. A browser runs web pages and has no use for them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from browser import launcher, lightpanda
from tests.browser.browser_launcher_fakes import write_fake_chromium

_AWS = {
    "AWS_ACCESS_KEY_ID": "aws-test-id",
    "AWS_SECRET_ACCESS_KEY": "aws-test-secret",
    "AWS_SESSION_TOKEN": "aws-test-session",
    "AWS_PROFILE": "aws-test-profile",
    "AWS_WEB_IDENTITY_TOKEN_FILE": "/nonexistent/aws-test-token",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI": "http://127.0.0.1:9/aws-test",
    "Aws_Not_Listed_Anywhere": "aws-test-other",
}
# What the stand-in browsers record of their environment: only the names this test is about.
_RECORD = "env | grep -iE '^(aws_|browser_env_test_marker)'"


@pytest.fixture
def aws_env(monkeypatch):
    for name, value in _AWS.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("BROWSER_ENV_TEST_MARKER", "kept")


def _script(path: Path, body: str) -> Path:
    path.write_text("#!/bin/sh\n" + body)
    path.chmod(0o755)
    return path


def _names(dump: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in dump.read_text().splitlines() if "=" in line)


def _assert_no_aws(env: dict[str, str]) -> None:
    assert [name for name in env if name.upper().startswith("AWS_")] == []
    assert env["BROWSER_ENV_TEST_MARKER"] == "kept"  # the rest of the environment still arrives


@pytest.mark.platforms("posix")
@pytest.mark.live_system_guard_bypass  # the fake browser is ours to stop
def test_chromium_starts_without_aws_variables(aws_env, tmp_path, monkeypatch):
    monkeypatch.setattr("browser.session_cloud.chromium_args", list)
    monkeypatch.setattr("browser.session_cloud.is_headed_mode", lambda: False)
    fake, dump = write_fake_chromium(tmp_path / "fake-chromium"), tmp_path / "chromium.env"
    wrapper = _script(tmp_path / "chromium", f'{_RECORD} > "{dump}"\nexec "{fake}" "$@"\n')
    try:
        browser, err = launcher.launch_chromium("aws-env", executable=str(wrapper))
        assert err is None and browser is not None
        _assert_no_aws(_names(dump))
    finally:
        launcher.stop_all_browsers()


@pytest.mark.platforms("posix")
def test_lightpanda_starts_without_aws_variables(aws_env, tmp_path, monkeypatch):
    dump = tmp_path / "lightpanda.env"
    binary = _script(tmp_path / "lightpanda", f'[ "$1" = serve ] && {_RECORD} > "{dump}"\nexit 1\n')
    monkeypatch.setattr(lightpanda, "find_lightpanda_binary", lambda: str(binary))
    server, err = lightpanda.launch_lightpanda("aws-env")
    assert server is None and "exited with code 1" in err  # the stand-in serves nothing
    _assert_no_aws(_names(dump))


def test_browser_exec_code_keeps_aws_variables_like_the_terminal(aws_env):
    from tools.browser_use_cli import _base_subprocess_env
    env = _base_subprocess_env()
    assert {name: env.get(name) for name in _AWS} == _AWS
