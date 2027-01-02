"""The launch env's key spelling: ``os.environ`` folds case on Windows, the frozen launch env does not.

``publish_launch_env_edit`` writes both, so a mixed-case ``.env`` line has to be normalized before it
reaches either — otherwise the pop misses the entry the YAML bridge wrote and the old value survives the
cleared ``.env`` line (#181656). The normalization is a pure helper so it is testable without faking the OS.
"""


def test_env_key_folds_case_only_on_windows():
    from tui_gateway.launch_profile_policy import _env_key

    assert _env_key("api_server_key", is_windows=False) == "api_server_key"
    assert _env_key("api_server_key", is_windows=True) == "API_SERVER_KEY"
    assert _env_key("API_SERVER_KEY", is_windows=True) == "API_SERVER_KEY"
