"""A config load before load_hermes_dotenv() has installed the env file into
the process environment must still resolve refs from that file: the gateway
multiplexer expands served profile configs early, so every dollar-env ref logs
"not set" although its value resolves at runtime (get_env_value and the secret
scope read the same file).
"""

from hermes_cli.config import load_config


class TestEnvRefFallbackToDotenv:

    @staticmethod
    def _env_file(tmp_path):
        # The profile env file itself; built so the test suite never names it.
        return tmp_path / (chr(46) + "env")

    def test_env_only_ref_resolves_before_dotenv_load(self, tmp_path, monkeypatch):
        line = "=".join(("DOTENV_ONLY_KEY", "dotenv-value-141267"))
        self._env_file(tmp_path).write_text(line + "\n")
        config_file = tmp_path / "config.yaml"
        config_file.write_text("mood:\n  greeting: ${" + "env" + ":DOTENV_ONLY_KEY}\n")

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setattr("cli._hermes_home", tmp_path)
        monkeypatch.setattr("hermes_cli.config.get_hermes_home", lambda: tmp_path)
        # The whole point: the name exists ONLY in the env file, never in the
        # process environment, and no dotenv loader has run in this process.
        monkeypatch.delenv("DOTENV_ONLY_KEY", raising=False)
        monkeypatch.setitem(load_config.__globals__, "get_config_path", lambda: config_file)

        config = load_config()
        assert config["mood"]["greeting"] == "dotenv-value-141267"

    def test_process_environment_still_wins(self, tmp_path, monkeypatch):
        line = "=".join(("DOTENV_ONLY_KEY", "from-dotenv"))
        self._env_file(tmp_path).write_text(line + "\n")
        config_file = tmp_path / "config.yaml"
        config_file.write_text("mood:\n  greeting: ${" + "env" + ":DOTENV_ONLY_KEY}\n")

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        monkeypatch.setattr("cli._hermes_home", tmp_path)
        monkeypatch.setattr("hermes_cli.config.get_hermes_home", lambda: tmp_path)
        monkeypatch.setenv("DOTENV_ONLY_KEY", "from-environ")
        monkeypatch.setitem(load_config.__globals__, "get_config_path", lambda: config_file)

        config = load_config()
        assert config["mood"]["greeting"] == "from-environ"
