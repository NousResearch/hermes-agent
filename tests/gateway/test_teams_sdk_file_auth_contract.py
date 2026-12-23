"""The microsoft-teams-apps file-credential API the Teams adapter relies on, checked against the real SDK."""

import importlib.util
import inspect

import pytest


def _sdk_installed() -> bool:
    try:
        return importlib.util.find_spec("microsoft_teams.apps") is not None
    except (ImportError, ValueError):
        return False


@pytest.mark.skipif(not _sdk_installed(), reason="needs the teams extra (microsoft-teams-apps)")
def test_sdk_takes_our_file_credential_options_and_issues_sharepoint_tokens():
    from plugins.platforms.teams.adapter import _FILE_CREDENTIAL_ENV, _suppress_third_party_dotenv
    with _suppress_third_party_dotenv():  # the SDK loads a cwd .env at import (#62935)
        from microsoft_teams.apps.options import AppOptions
        from microsoft_teams.apps.token_manager import TokenManager
    assert set(_FILE_CREDENTIAL_ENV) <= set(AppOptions.__annotations__)
    assert list(inspect.signature(TokenManager.get_sharepoint_token).parameters) == ["self", "scope", "tenant_id"]
