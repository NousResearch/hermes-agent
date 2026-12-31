"""The env-key auto-detect iteration is shared by the resolver and the retry-time ambiguity
hint (#30797): same canonical row order, same eligibility, so the picked provider is always
the first enumerated candidate."""

import hermes_cli.auth as auth_mod
import hermes_cli.auth_env_candidates as candidates_mod


def _reader(keys):
    def read(var):
        return keys.get(var, "")
    return read


def test_env_key_auto_detected_is_the_first_shared_candidate():
    keys = {"GLM_API_KEY": "zai-key-1", "DEEPSEEK_API_KEY": "deepseek-key-1"}
    read = _reader(keys)

    listed = list(candidates_mod._env_key_candidates(read))
    assert listed == [("zai", "GLM_API_KEY"), ("deepseek", "DEEPSEEK_API_KEY")]
    assert listed[0][0] == auth_mod._env_key_auto_detected(read, None)


def test_env_key_candidates_exclude_ambient_and_non_auto_providers(monkeypatch):
    """copilot reads the ambient GH_TOKEN and lmstudio is never auto-detected: neither may be
    named as a configured alternative by the timeout hint."""
    keys = {"GLM_API_KEY": "zai-key-1", "GH_TOKEN": "gh-token-1", "LM_API_KEY": "lm-key-1"}

    assert [pid for pid, _ in candidates_mod._env_key_candidates(_reader(keys))] == ["zai"]


def test_env_key_provider_candidates_reads_the_scoped_env(monkeypatch):
    monkeypatch.setattr(auth_mod, "_scoped_key_env_reader", lambda: _reader({"GLM_API_KEY": "zai-key-1"}))

    assert candidates_mod.env_key_provider_candidates() == [("zai", "GLM_API_KEY", "zai-key-1")]
