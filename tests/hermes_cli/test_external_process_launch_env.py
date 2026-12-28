"""Launch-env policy for external-process (ACP) providers comes from their profiles' ``process_*`` fields."""

import pytest

import providers
from providers.base import ProviderProfile


@pytest.fixture
def vendor_profiles(monkeypatch):
    profiles = [
        ProviderProfile(name="vendor-acp", auth_type="external_process", process_command="vendor",
                        process_command_env_vars=("VENDOR_ACP_COMMAND", "VENDOR_CLI_PATH"),
                        process_args_env_var="VENDOR_ACP_ARGS"),
        ProviderProfile(name="vendor-api", auth_type="api_key", env_vars=("VENDOR_API_KEY",)),
    ]
    monkeypatch.setattr(providers, "list_providers", lambda: list(profiles))
    return profiles


@pytest.mark.parametrize("name", ["VENDOR_ACP_COMMAND", "VENDOR_CLI_PATH", "VENDOR_ACP_ARGS"])
def test_env_writer_refuses_a_provider_executable_override(vendor_profiles, name):
    from hermes_cli.config import validate_env_var_name_for_write

    with pytest.raises(ValueError, match="writer denylist"):
        validate_env_var_name_for_write(name)
    validate_env_var_name_for_write("VENDOR_API_KEY")  # an ordinary provider secret stays writable
