"""``get_env_value_prefer_dotenv`` reads the profile's ``.env`` once per call, and still sees every edit and
records the profile's own redaction policy."""
from __future__ import annotations

import pytest

from agent import redact
from hermes_cli import config, profile_env, secret_snapshot
from hermes_constants import get_hermes_home, hermes_home_key, reset_hermes_home_override, set_hermes_home_override


@pytest.fixture(params=["own", "secondary"])
def home(request, _isolate_hermes_home):
    if request.param == "own":
        yield get_hermes_home()
        return
    home = get_hermes_home() / "profiles" / "p1"
    home.mkdir(parents=True)
    (get_hermes_home() / ".env").write_text("DEMO_API_KEY=launch\n")
    token = set_hermes_home_override(str(home))
    yield home
    reset_hermes_home_override(token)


def test_one_read_per_lookup(home, monkeypatch):
    (home / ".env").write_text("DEMO_API_KEY=one\n")
    reads, real = [], profile_env.load_env_file

    def counted(path, **kwargs):
        reads.append(path)
        return real(path, **kwargs)

    monkeypatch.setattr(profile_env, "load_env_file", counted)
    monkeypatch.setattr(config, "load_env_file", counted)
    assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == "one"
    assert reads == [home / ".env"]


def test_every_lookup_sees_the_file_as_it_is_now(home, monkeypatch):
    monkeypatch.delenv("DEMO_API_KEY", raising=False)
    env = home / ".env"
    for text, want in (("DEMO_API_KEY=one\n", "one"), ("DEMO_API_KEY=two\n", "two"), ("", None),
                       ("BASE=b\nDEMO_API_KEY=${BASE}-x\n", "b-x")):
        env.write_text(text)
        assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") == want
        assert secret_snapshot.current_profile_secret_snapshot().values.get("DEMO_API_KEY") == want
    env.unlink()
    assert config.get_env_value_prefer_dotenv("DEMO_API_KEY") is None


def test_the_profiles_redaction_policy_is_still_noted(home, monkeypatch):
    """A secondary profile's snapshot drops the process-global ``HERMES_REDACT_SECRETS``, so the policy must
    keep coming from the ``.env`` itself."""
    noted = []
    monkeypatch.setattr(redact, "note_env_policy", lambda key, raw: noted.append((key, raw)))
    (home / ".env").write_text("HERMES_REDACT_SECRETS=true\nDEMO_API_KEY=one\n")
    config.get_env_value_prefer_dotenv("DEMO_API_KEY")
    assert noted == [(hermes_home_key(home), "true")]


def test_a_read_of_another_file_is_not_used(home):
    """Under a secret scope bound to another home the snapshot is that home's, whatever was just read."""
    (home / ".env").write_text("DEMO_API_KEY=mine\n")
    other = home.parent / "elsewhere" / ".env"
    snapshot = secret_snapshot.current_profile_secret_snapshot(read=(other, {"DEMO_API_KEY": "theirs"}))
    assert snapshot.values["DEMO_API_KEY"] == "mine"
