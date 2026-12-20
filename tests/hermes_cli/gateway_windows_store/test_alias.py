"""Which program a Microsoft Store (MSIX) install's sign-in launcher runs (#154335).

Windows runs files under ``WindowsApps`` only for processes that carry the package's identity.
Task Scheduler and Explorer start the sign-in launcher without it, so a launcher that runs the
bundled ``python.exe`` never starts the gateway; one that runs the package's app execution alias
does. Paths are Windows spellings handled with ``ntpath``, so these run on every host.
"""
import pytest

from hermes_cli import gateway_windows_store
from hermes_cli.gateway_windows_store import (
    AliasUnavailable,
    LogonProgram,
    logon_program,
)
from tests.hermes_cli.gateway_windows_store.packaged import (
    ALIASES,
    PER_PACKAGE,
    PER_PACKAGE_GATEWAY,
    PYTHON,
    SHARED,
    SHARED_GATEWAY,
)

pytestmark = pytest.mark.platforms("any")

_READ_ALIAS_NAME = gateway_windows_store._alias_name


@pytest.mark.parametrize("found", [{PER_PACKAGE_GATEWAY}, {PER_PACKAGE_GATEWAY, SHARED_GATEWAY}])
def test_a_store_install_runs_its_per_package_alias(store, found):
    store.present.update(found)
    assert logon_program(PYTHON) == LogonProgram((PER_PACKAGE,), requires=PER_PACKAGE_GATEWAY)


def test_the_shared_alias_is_never_used(store):
    """The Store build and the direct-download build declare the same alias name, and the shared path
    starts whichever package claimed it last: a launcher running it could later start another build."""
    store.present.update({SHARED, SHARED_GATEWAY})
    with pytest.raises(AliasUnavailable):
        logon_program(PYTHON)


def test_an_ordinary_install_runs_python(store):
    python = r"C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe"
    assert logon_program(python) == LogonProgram((python, "-m", "hermes_cli.main"))


def test_without_the_alias_the_user_is_told_what_to_turn_on(store):
    with pytest.raises(AliasUnavailable) as raised:
        logon_program(PYTHON)
    message = str(raised.value)
    assert "Settings > Apps > Advanced app settings > App execution aliases > Hermes (hermes-canary-gateway.exe)" in message
    assert "starts when you open the Hermes desktop app" in message


@pytest.mark.parametrize("error", [RuntimeError("payload launcher escapes its root"),
                                   ValueError("lstat: embedded null character in path")])
def test_an_unreadable_launcher_name_falls_back_to_the_stable_alias(store, monkeypatch, error):
    """A manifest naming a launcher that cannot be resolved must not break status, drift or ensure."""
    from pm import environments

    def broken_manifest(_root):
        raise error

    monkeypatch.setattr(environments, "cli_command_name", broken_manifest)
    monkeypatch.setattr(gateway_windows_store, "_alias_name", _READ_ALIAS_NAME)
    assert gateway_windows_store.own_alias(PYTHON) == rf"{ALIASES}\NousResearchInc.HermesAgent_sznbd6dv1j3v4\hermes.exe"
