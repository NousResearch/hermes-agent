"""Tests for ``resolve_provider_secret`` — the single owner of STT/TTS
provider key resolution (#68003).

Keys added via ``hermes auth add <provider>`` live in the credential pool /
auth store and used to be invisible to the voice tools, which only read
``os.environ`` + ``~/.hermes/.env`` via ``get_env_value``. The shared
resolver falls back to the pool; env still wins when set; an explicit
config.yaml value wins over both; and under a multiplexed gateway turn the
profile secret scope stays authoritative (no pool borrow).
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from tools.tool_backend_helpers import resolve_provider_secret


def _fake_pool(key: str = "", *, has: bool = True):
    entry = SimpleNamespace(runtime_api_key=key, access_token=key) if key else None
    return SimpleNamespace(
        has_credentials=lambda: has and bool(key),
        peek=lambda: entry,
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for var in (
        "GROQ_API_KEY", "MISTRAL_API_KEY", "ELEVENLABS_API_KEY",
        "DEEPINFRA_API_KEY", "MINIMAX_API_KEY", "GEMINI_API_KEY",
        "GOOGLE_API_KEY", "XAI_API_KEY", "OPENAI_API_KEY",
        "VOICE_TOOLS_OPENAI_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    yield


@pytest.fixture(autouse=True)
def _no_dotenv(monkeypatch):
    """Keep the developer's real ~/.hermes/.env out of these tests."""
    import hermes_cli.config as config_mod

    monkeypatch.setattr(config_mod, "load_env", dict)
    yield


class TestPoolFallback:
    """Each provider's key resolves from the credential pool when env is empty."""

    @pytest.mark.parametrize(
        "env_var,provider_id",
        [
            ("GROQ_API_KEY", "groq"),
            ("MISTRAL_API_KEY", "mistral"),
            ("ELEVENLABS_API_KEY", "elevenlabs"),
            ("DEEPINFRA_API_KEY", "deepinfra"),
            ("MINIMAX_API_KEY", "minimax"),
            ("GEMINI_API_KEY", "gemini"),
            ("XAI_API_KEY", "xai"),
            ("OPENAI_API_KEY", "openai-api"),
        ],
    )
    def test_pool_entry_resolves_when_env_empty(self, env_var, provider_id):
        pool_key_seen = []

        def fake_load_pool(pid):
            pool_key_seen.append(pid)
            if pid == provider_id:
                return _fake_pool(f"pool-key-{provider_id}")
            return _fake_pool("")

        with patch("agent.credential_pool.load_pool", side_effect=fake_load_pool):
            assert resolve_provider_secret(env_var, provider_id) == (
                f"pool-key-{provider_id}"
            )
        assert provider_id in pool_key_seen


    def test_pool_read_failure_never_raises(self):
        with patch(
            "agent.credential_pool.load_pool", side_effect=Exception("disk error")
        ):
            assert resolve_provider_secret("MISTRAL_API_KEY", "mistral") == ""


class TestEnvPrecedence:
    """Env / .env still wins over the pool when set — unchanged behaviour."""

    def test_env_wins_over_pool(self, monkeypatch):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "env-key")
        with patch(
            "agent.credential_pool.load_pool",
            return_value=_fake_pool("pool-key"),
        ) as lp:
            assert (
                resolve_provider_secret("ELEVENLABS_API_KEY", "elevenlabs")
                == "env-key"
            )
        lp.assert_not_called()

    def test_env_getter_is_consulted(self):
        """Callers can pass their module-level get_env_value wrapper."""
        with patch(
            "agent.credential_pool.load_pool", return_value=_fake_pool("")
        ):
            assert (
                resolve_provider_secret(
                    "GROQ_API_KEY",
                    "groq",
                    env_getter=lambda name: "dotenv-key",
                )
                == "dotenv-key"
            )


class TestConfigPrecedence:
    def test_config_value_wins_over_env_and_pool(self, monkeypatch):
        monkeypatch.setenv("MISTRAL_API_KEY", "env-key")
        with patch(
            "agent.credential_pool.load_pool",
            return_value=_fake_pool("pool-key"),
        ):
            assert (
                resolve_provider_secret(
                    "MISTRAL_API_KEY", "mistral", config_value="cfg-key"
                )
                == "cfg-key"
            )


class TestMultiplexScope:
    """Under multiplexing the profile scope is authoritative — no pool borrow."""

    @pytest.fixture(autouse=True)
    def _reset_multiplex(self):
        from agent import secret_scope as ss

        ss.set_multiplex_active(False)
        yield
        ss.set_multiplex_active(False)

    def test_scope_value_wins(self, monkeypatch):
        from agent import secret_scope as ss

        monkeypatch.setenv("MISTRAL_API_KEY", "sk-other-profile")
        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"MISTRAL_API_KEY": "sk-this-profile"})
        try:
            assert (
                resolve_provider_secret("MISTRAL_API_KEY", "mistral")
                == "sk-this-profile"
            )
        finally:
            ss.reset_secret_scope(token)

    def test_scope_miss_does_not_fall_through_to_pool(self):
        from agent import secret_scope as ss

        ss.set_multiplex_active(True)
        token = ss.set_secret_scope({"UNRELATED": "x"})
        try:
            with patch(
                "agent.credential_pool.load_pool",
                return_value=_fake_pool("pool-key"),
            ) as lp:
                assert resolve_provider_secret("MISTRAL_API_KEY", "mistral") == ""
            lp.assert_not_called()
        finally:
            ss.reset_secret_scope(token)

    def test_profile_reads_its_own_pool_but_never_the_root_fallback(self, tmp_path, monkeypatch):
        """#156913: a pool-only OpenAI key stays usable for the profile that owns it once the
        process multiplexes; a profile with no rows of its own still gets nothing."""
        import json

        from agent import secret_scope as ss
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from tools.tool_backend_helpers import resolve_openai_audio_api_key

        root, other = tmp_path / "hermes", tmp_path / "hermes" / "profiles" / "b"
        other.mkdir(parents=True)
        row = {"id": "aa1111", "label": "k", "auth_type": "api_key", "priority": 0,
               "source": "manual", "access_token": "sk-root-pool"}
        legacy = {**row, "id": "bb2222", "access_token": "sk-root-legacy"}
        (root / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {
            "openai-api": [row], "custom:groq": [legacy]}}))
        (other / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {}}))
        monkeypatch.setenv("HERMES_HOME", str(root))
        ss.set_multiplex_active(True)
        resolved = {}
        for name, home in (("root", root), ("other", other)):
            home_token = set_hermes_home_override(str(home))
            token = ss.set_secret_scope({}, profile_home=str(home))
            try:
                resolved[name] = resolve_openai_audio_api_key()
            finally:
                ss.reset_secret_scope(token)
                reset_hermes_home_override(home_token)
        assert resolved == {"root": "sk-root-pool", "other": ""}
        # No bound scope: no owning profile, so not even the launch profile's own pool answers.
        assert resolve_provider_secret("GROQ_API_KEY", "groq") == ""
        # The row actually selected must be one of the profile's own (a row removed between the
        # ownership read and the pool load must not hand over a fallback row).
        foreign = SimpleNamespace(has_credentials=lambda: True,
                                  peek=lambda: SimpleNamespace(id="root99", runtime_api_key="sk-x", access_token="sk-x"))
        home_token = set_hermes_home_override(str(root))
        token = ss.set_secret_scope({}, profile_home=str(root))
        try:
            with patch("agent.credential_pool.load_pool", return_value=foreign):
                assert resolve_openai_audio_api_key() == ""
        finally:
            ss.reset_secret_scope(token)
            reset_hermes_home_override(home_token)


class TestToolWiring:
    """The tools' module-level helpers delegate to the shared resolver."""

    def test_transcription_tools_delegates(self):
        from speech.transcription import transcriber as tt

        def fake_load_pool(pid):
            return _fake_pool("stt-pool-key" if pid == "groq" else "")

        with patch("agent.credential_pool.load_pool", side_effect=fake_load_pool):
            assert tt._resolve_provider_key("GROQ_API_KEY", "groq") == "stt-pool-key"


    def test_openai_audio_key_falls_back_to_pool(self):
        from tools.tool_backend_helpers import resolve_openai_audio_api_key

        def fake_load_pool(pid):
            return _fake_pool("oai-pool-key" if pid == "openai-api" else "")

        with patch("agent.credential_pool.load_pool", side_effect=fake_load_pool):
            assert resolve_openai_audio_api_key() == "oai-pool-key"


class TestNamedProviderKeyEnv:
    """A key the Add-provider screen stored under the entry's own ``key_env`` is found (#166980)."""

    KEY_ENV = "HERMES_PROVIDER_GROQ_0B79CF2D_API_KEY"

    @staticmethod
    def _entries(*pairs):
        return patch("agent.credential_pool._iter_custom_providers", return_value=iter(pairs))

    @staticmethod
    def _empty_pool():
        return patch("agent.credential_pool.load_pool", return_value=_fake_pool(""))

    def test_key_env_of_matching_entry_resolves(self, monkeypatch):
        monkeypatch.setenv(self.KEY_ENV, "gsk-from-key-env")
        with self._empty_pool(), self._entries(("groq", {"name": "Groq", "key_env": self.KEY_ENV})):
            assert resolve_provider_secret("GROQ_API_KEY", "groq") == "gsk-from-key-env"

    def test_api_key_env_spelling_resolves(self, monkeypatch):
        monkeypatch.setenv(self.KEY_ENV, "gsk-api-key-env")
        with self._empty_pool(), self._entries(("groq", {"name": "Groq", "api_key_env": self.KEY_ENV})):
            assert resolve_provider_secret("GROQ_API_KEY", "groq") == "gsk-api-key-env"

    def test_canonical_variable_still_wins(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "canonical")
        monkeypatch.setenv(self.KEY_ENV, "from-key-env")
        with self._empty_pool(), self._entries(("groq", {"name": "Groq", "key_env": self.KEY_ENV})):
            assert resolve_provider_secret("GROQ_API_KEY", "groq") == "canonical"

    def test_other_providers_key_env_is_not_borrowed(self, monkeypatch):
        monkeypatch.setenv(self.KEY_ENV, "gsk-groq-only")
        with self._empty_pool(), self._entries(("groq", {"name": "Groq", "key_env": self.KEY_ENV})):
            assert resolve_provider_secret("MISTRAL_API_KEY", "mistral") == ""

    def test_entry_without_a_value_resolves_to_nothing(self):
        with self._empty_pool(), self._entries(("groq", {"name": "Groq", "key_env": self.KEY_ENV})):
            assert resolve_provider_secret("GROQ_API_KEY", "groq") == ""
