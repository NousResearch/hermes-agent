"""MATRIX_REPLY_TO_MODE bridges onto PlatformConfig.reply_to_mode."""
import os
from unittest.mock import patch

from gateway.config import GatewayConfig, Platform, PlatformConfig, _apply_env_overrides


class TestMatrixReplyToModeEnv:
    def _make_config(self):
        config = GatewayConfig()
        config.platforms[Platform.MATRIX] = PlatformConfig(enabled=True, token="test")
        return config

    def test_off_sets_matrix_reply_to_mode(self):
        config = self._make_config()
        with patch.dict(os.environ, {"MATRIX_REPLY_TO_MODE": "off"}, clear=False):
            _apply_env_overrides(config)
        assert config.platforms[Platform.MATRIX].reply_to_mode == "off"

    def test_invalid_value_does_not_change_reply_to_mode(self):
        config = self._make_config()
        assert config.platforms[Platform.MATRIX].reply_to_mode == "first"
        with patch.dict(os.environ, {"MATRIX_REPLY_TO_MODE": "nope"}, clear=False):
            _apply_env_overrides(config)
        assert config.platforms[Platform.MATRIX].reply_to_mode == "first"

    def test_yaml_config_bridges_bare_false_reply_to_mode_as_off(self):
        from plugins.platforms.matrix.adapter import _apply_yaml_config
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MATRIX_REPLY_TO_MODE", None)
            _apply_yaml_config({}, {"reply_to_mode": False})
            assert os.environ.get("MATRIX_REPLY_TO_MODE") == "off"
            os.environ.pop("MATRIX_REPLY_TO_MODE", None)
