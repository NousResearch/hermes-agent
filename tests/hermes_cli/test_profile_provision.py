from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import profile_provision, profiles
from hermes_cli.profile_provision import ProfileCreateRequest, provision_profile


@pytest.fixture()
def launch(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))
    (home / "config.yaml").write_text("model:\n  default: m\n  provider: openrouter\n")
    (home / ".env").write_text("OPENROUTER_API_KEY=sk-or-x\nTELEGRAM_BOT_TOKEN=1:x\n")
    (home / "auth.json").write_text('{"version": 1, "providers": {}, "credential_pool": {}}')
    monkeypatch.setattr(profiles, "seed_profile_skills", lambda path, quiet=True, problems=None: {"copied": ["s"]})
    monkeypatch.setattr(profiles, "check_alias_collision", lambda name: None)
    monkeypatch.setattr(profiles, "create_wrapper_script", lambda name: Path("/wrapper") / name)
    return home


def test_default_is_the_bot_page_default_keys_copied_auth_shared(launch):
    """The Desktop bot page's ticked "Share keys & accounts": provider keys copied (bot token
    stripped), auth.json shared not copied."""
    result = provision_profile(ProfileCreateRequest(name="work"))
    assert result.path == launch / "profiles" / "work"
    assert result.skills_seeded == {"copied": ["s"]}
    assert result.alias_path == Path("/wrapper/work")
    env = (result.path / ".env").read_text()
    assert "OPENROUTER_API_KEY=sk-or-x" in env
    assert "TELEGRAM_BOT_TOKEN" not in env
    assert result.mirrored["env"] is True
    assert result.mirrored["auth"] == "shared"
    assert not (result.path / "auth.json").exists()
    assert result.warnings == []


def test_isolated_auth_copies_auth_once(launch):
    """The bot page's box unticked: an isolated snapshot copy."""
    result = provision_profile(ProfileCreateRequest(name="work", share_auth=False))
    assert result.mirrored["auth"] is True
    assert (result.path / "auth.json").exists()


def test_no_credentials_copies_nothing_from_the_launch_profile(launch):
    # An inline endpoint key in the launch config must not ride in on core's model seed either.
    (launch / "config.yaml").write_text("model:\n  default: m\n  provider: lab\n"
                                        "providers:\n  lab:\n    base_url: http://lab\n    api_key: sk-inline\n")
    result = provision_profile(ProfileCreateRequest(name="work", mirror_credentials=False))
    assert "OPENROUTER_API_KEY" not in (result.path / ".env").read_text()
    config = result.path / "config.yaml"
    assert not config.exists() or "sk-inline" not in config.read_text()
    assert not (result.path / "auth.json").exists()
    # No auth.json of its own: it still reads the root's logins, and says so.
    assert result.mirrored == {"env": False, "auth": "shared", "model_inherited": False, "voice": False}


def test_clone_all_brings_its_own_auth_so_it_is_not_reported_shared(launch):
    result = provision_profile(ProfileCreateRequest(name="work", clone_all=True))
    assert (result.path / "auth.json").exists()
    assert result.mirrored["auth"] is False


def test_a_named_launch_profile_copies_its_logins_instead_of_sharing_the_roots(launch, monkeypatch):
    """Sharing means reading the root's auth.json; from launch profile ``b`` that would pair b's keys
    with the root's logins, so b's auth.json is copied."""
    b = launch / "profiles" / "b"
    b.mkdir(parents=True)
    (b / "config.yaml").write_text("model:\n  default: m\n  provider: openrouter\n")
    (b / ".env").write_text("OPENROUTER_API_KEY=sk-or-b\n")
    (b / "auth.json").write_text('{"version": 1, "providers": {"b-only": {}}, "credential_pool": {}}')
    monkeypatch.setenv("HERMES_HOME", str(b))
    result = provision_profile(ProfileCreateRequest(name="child"))
    assert result.path == launch / "profiles" / "child"
    assert "OPENROUTER_API_KEY=sk-or-b" in (result.path / ".env").read_text()
    assert result.mirrored["auth"] is True
    assert "b-only" in (result.path / "auth.json").read_text()
    assert result.warnings == []


def test_a_named_launch_profiles_subscription_login_is_not_copied_and_says_so(launch, monkeypatch):
    b = launch / "profiles" / "b"
    b.mkdir(parents=True)
    (b / "auth.json").write_text('{"version": 1, "providers": {}, "credential_pool": {"anthropic": '
                                 '[{"id": "x", "auth_type": "oauth", "refresh_token": "rt", "access_token": "at"}]}}')
    monkeypatch.setenv("HERMES_HOME", str(b))
    result = provision_profile(ProfileCreateRequest(name="child"))
    assert "anthropic" not in (result.path / "auth.json").read_text()
    assert any("subscription logins not carried over (anthropic)" in w for w in result.warnings)
    from tui_gateway import server
    rpc = server._methods["profiles.create"](1, {"name": "child2", "no_alias": True})["result"]
    assert any("anthropic" in w for w in rpc["warnings"])


def _named_source(launch, name="src"):
    src = launch / "profiles" / name
    src.mkdir(parents=True)
    (src / "config.yaml").write_text("model:\n  default: m\n  provider: openrouter\n")
    (src / ".env").write_text("OPENROUTER_API_KEY=sk-or-src\n")
    (src / "auth.json").write_text(
        '{"version": 1, "providers": {}, "credential_pool": {"openrouter": [{"id": "src-key", "auth_type": '
        '"api_key", "access_token": "sk-or-src"}], "anthropic": [{"id": "g", "auth_type": "oauth", '
        '"refresh_token": "rt-src", "access_token": "at-src"}]}}')
    return src


@pytest.mark.parametrize("launch_from_source", [False, True], ids=["clone-from", "p-src-clone"])
def test_a_clone_of_a_named_profile_copies_its_logins_not_the_roots(launch, monkeypatch, launch_from_source):
    """``--clone-from src`` (and ``-p src ... --clone``) copies src's keys; reading the root's auth.json
    would pair them with the root's logins, so src's auth.json is copied, single-use grants dropped."""
    _named_source(launch)
    if launch_from_source:
        monkeypatch.setenv("HERMES_HOME", str(launch / "profiles" / "src"))
    result = provision_profile(ProfileCreateRequest(
        name="c", clone_from=None if launch_from_source else "src", clone_config=True))
    auth = (result.path / "auth.json").read_text()
    assert "src-key" in auth and "rt-src" not in auth
    assert result.mirrored["auth"] is True
    assert any("subscription logins not carried over (anthropic)" in w for w in result.warnings)
    from hermes_cli.auth import read_credential_pool
    monkeypatch.setenv("HERMES_HOME", str(result.path))
    assert [e["id"] for e in read_credential_pool("openrouter")] == ["src-key"]


def test_a_clone_that_keeps_an_api_key_row_says_it_uses_that_key(launch, monkeypatch):
    """src has an Anthropic login and an Anthropic API key: the login is not copied, the key is, and the
    clone reads its own key, not the default profile's login, so the warning says so."""
    src = _named_source(launch)
    (src / "auth.json").write_text(
        '{"version": 1, "providers": {}, "credential_pool": {"anthropic": [{"id": "g", "auth_type": "oauth", '
        '"refresh_token": "rt-src", "access_token": "at-src"}, {"id": "k", "auth_type": "api_key", '
        '"access_token": "sk-ant-src"}], "xai-oauth": [{"id": "x", "auth_type": "oauth", "refresh_token": "rt-x", '
        '"access_token": "at-x"}]}}')
    (launch / "auth.json").write_text('{"version": 1, "providers": {}, "credential_pool": {"anthropic": [{"id": '
                                      '"root-login", "auth_type": "oauth", "refresh_token": "rt-root"}]}}')
    result = provision_profile(ProfileCreateRequest(name="c", clone_from="src", clone_config=True))
    from hermes_cli.auth import read_credential_pool
    monkeypatch.setenv("HERMES_HOME", str(result.path))
    assert [e["id"] for e in read_credential_pool("anthropic")] == ["k"]
    assert any("(anthropic): the profile uses the credential copied with it" in w for w in result.warnings)
    assert any("(xai-oauth): the profile uses the default profile's login" in w for w in result.warnings)
    assert not any("anthropic" in w and "default profile" in w for w in result.warnings)


def test_a_clone_of_the_root_still_shares_its_logins(launch, monkeypatch):
    _named_source(launch)
    monkeypatch.setenv("HERMES_HOME", str(launch / "profiles" / "src"))
    result = provision_profile(ProfileCreateRequest(name="c", clone_from="default", clone_config=True))
    assert not (result.path / "auth.json").exists()
    assert result.mirrored["auth"] == "shared"
    assert result.warnings == []


@pytest.mark.parametrize("launch_from_source", [False, True], ids=["clone-from", "p-src-fresh"])
def test_isolated_auth_from_a_profile_without_its_own_logins_copies_the_roots_it_reads(
        launch, monkeypatch, launch_from_source):
    """A profile with no auth.json signs in with the root's (the auth fallback): sharing keeps reading it,
    ``--isolated-auth`` copies it."""
    (launch / "auth.json").write_text('{"version": 1, "providers": {}, "credential_pool": {"openrouter": '
                                      '[{"id": "root-key", "auth_type": "api_key", "access_token": "sk-or-x"}]}}')
    (_named_source(launch) / "auth.json").unlink()
    if launch_from_source:
        monkeypatch.setenv("HERMES_HOME", str(launch / "profiles" / "src"))
    source = {} if launch_from_source else {"clone_from": "src", "clone_config": True}
    assert provision_profile(ProfileCreateRequest(name="shared", **source)).mirrored["auth"] == "shared"
    isolated = provision_profile(ProfileCreateRequest(name="isolated", share_auth=False, **source))
    assert isolated.mirrored["auth"] is True
    assert "root-key" in (isolated.path / "auth.json").read_text()
    assert isolated.warnings == []


@pytest.mark.parametrize("share_auth", [True, False], ids=["shared", "isolated-auth"])
def test_a_clone_of_a_profile_on_its_own_logins_gets_none_of_the_roots(launch, share_auth):
    """``auth.inherit_default_logins: false`` travels with the source's config, so the clone reads no root
    login either, and the receipt does not call the logins shared."""
    (launch / "auth.json").write_text('{"version": 1, "providers": {}, "credential_pool": {"openrouter": '
                                      '[{"id": "root-key", "auth_type": "api_key", "access_token": "sk-or-x"}]}}')
    source = _named_source(launch)
    (source / "auth.json").unlink()
    with (source / "config.yaml").open("a") as handle:
        handle.write("auth:\n  inherit_default_logins: false\n")
    result = provision_profile(ProfileCreateRequest(name="work", clone_from="src", clone_config=True, share_auth=share_auth))
    assert result.mirrored["auth"] is False
    assert not (result.path / "auth.json").exists()


def test_a_clone_on_its_own_logins_is_not_told_it_uses_the_default_profiles(launch):
    """The source's subscription login can't be copied, and the clone does not fall back to the root's."""
    with (_named_source(launch) / "config.yaml").open("a") as handle:
        handle.write("auth:\n  inherit_default_logins: false\n")
    result = provision_profile(ProfileCreateRequest(name="work", clone_from="src", clone_config=True))
    warning = next(w for w in result.warnings if "anthropic" in w)
    assert "the profile uses no login for them" in warning and "default profile" not in warning


@pytest.mark.parametrize("share_auth", [True, False], ids=["shared", "isolated-auth"])
def test_a_clone_source_gone_before_the_logins_step_copies_no_logins(launch, monkeypatch, share_auth):
    """The source is re-read for its logins after the core create. If it is gone by then, the profile gets
    no auth.json: never the named launch profile's, which would sign it in as that profile's account."""
    _named_source(launch)
    launch_profile = launch / "profiles" / "lp"
    launch_profile.mkdir(parents=True)
    (launch_profile / "auth.json").write_text('{"version": 1, "providers": {}, "credential_pool": {"openrouter": '
                                              '[{"id": "launch-key", "auth_type": "api_key", "access_token": "x"}]}}')
    monkeypatch.setenv("HERMES_HOME", str(launch_profile))
    created, resolve = profiles.create_profile, profiles._resolve_clone_source

    def create_then_lose_the_source(*args, **kwargs):
        path = created(*args, **kwargs)
        def gone(clone_from):
            raise FileNotFoundError(f"Source profile '{clone_from}' does not exist")
        monkeypatch.setattr(profiles, "_resolve_clone_source", gone)
        return path
    monkeypatch.setattr(profiles, "create_profile", create_then_lose_the_source)
    result = provision_profile(ProfileCreateRequest(name="c", clone_from="src", clone_config=True,
                                                    share_auth=share_auth))
    assert not (result.path / "auth.json").exists()
    assert result.mirrored["auth"] == "shared"
    assert result.warnings == ["logins source: Source profile 'src' does not exist"]
    assert resolve is not profiles._resolve_clone_source


def test_shared_logins_with_no_launch_auth_json_still_report_shared(launch):
    (launch / "auth.json").unlink(missing_ok=True)
    result = provision_profile(ProfileCreateRequest(name="work", share_auth=False))
    assert not (result.path / "auth.json").exists()
    assert result.mirrored["auth"] == "shared"


def test_only_a_fresh_profile_gets_bundled_skills(launch):
    cloned = provision_profile(ProfileCreateRequest(name="a", clone_from="default", clone_config=True))
    full = provision_profile(ProfileCreateRequest(name="b", clone_all=True))
    assert (cloned.skills_seeded, full.skills_seeded) == (None, None)


def test_a_rejected_model_pick_is_reported_and_the_create_still_succeeds(launch, monkeypatch):
    from hermes_cli.model_switch import ModelSwitchResult
    monkeypatch.setattr("hermes_cli.model_switch.switch_model",
                        lambda **_kw: ModelSwitchResult(success=False, error_message="Unknown provider 'nope'."))
    result = provision_profile(ProfileCreateRequest(name="work", provider="nope", model="m"))
    assert (result.model_set, result.model_error, result.warnings) == (False, "Unknown provider 'nope'.", [])
    assert result.path.is_dir()


def test_alias_collision_is_reported_not_written(launch, monkeypatch):
    monkeypatch.setattr(profiles, "check_alias_collision", lambda name: "taken")
    result = provision_profile(ProfileCreateRequest(name="work"))
    assert (result.alias_path, result.alias_collision) == (None, "taken")


def test_a_failing_step_is_a_warning_and_the_profile_stays(launch, monkeypatch):
    def boom(path, quiet=True, problems=None):
        raise OSError("disk full")
    monkeypatch.setattr(profiles, "seed_profile_skills", boom)
    result = provision_profile(ProfileCreateRequest(name="work"))
    assert result.path.is_dir()
    assert result.warnings == ["bundled skills: disk full"]
    assert result.alias_path == Path("/wrapper/work")


def test_core_create_errors_propagate(launch):
    provision_profile(ProfileCreateRequest(name="work"))
    with pytest.raises(FileExistsError):
        provision_profile(ProfileCreateRequest(name="work"))


def _cli_args(*argv):
    """Parse ``hermes profile create ...`` with the real parser, so a misnamed flag dest fails here."""
    import argparse
    from hermes_cli.subcommands.profile import build_profile_parser
    parser = argparse.ArgumentParser()
    build_profile_parser(parser.add_subparsers(), cmd_profile=lambda args: None)
    return parser.parse_args(["profile", "create", *argv])


def test_every_surface_has_both_opt_outs(launch, monkeypatch):
    """CLI flags, dashboard fields and RPC params map onto the same two request fields."""
    import asyncio
    from hermes_cli import profile_cmd
    from hermes_cli.web_models import ProfileCreate
    from hermes_cli.web_routers.profiles import create_profile_endpoint
    from tui_gateway import server
    seen = []
    real = profile_provision.provision_profile

    def spy(request):
        seen.append(request)
        return real(request)

    monkeypatch.setattr(profile_provision, "provision_profile", spy)
    profile_cmd._profile_create(_cli_args("c1", "--no-alias", "--isolated-auth"))
    profile_cmd._profile_create(_cli_args("c2", "--no-alias", "--no-credentials"))
    asyncio.run(create_profile_endpoint(ProfileCreate(name="r1", share_auth=False)))
    asyncio.run(create_profile_endpoint(ProfileCreate(name="r2", mirror_credentials=False)))
    server._methods["profiles.create"](1, {"name": "t1", "no_alias": True, "share_auth": False})
    server._methods["profiles.create"](1, {"name": "t2", "no_alias": True, "mirror_credentials": False})
    assert [(r.name, r.mirror_credentials, r.share_auth) for r in seen] == [
        ("c1", True, False), ("c2", False, True), ("r1", True, False), ("r2", False, True),
        ("t1", True, False), ("t2", False, True)]


def test_a_clone_reaches_the_selected_memory_providers_create_hook_once(launch, monkeypatch):
    import plugins.memory as memory_pkg
    from agent.memory_provider import MemoryProvider
    from hermes_constants import get_hermes_home

    calls = []

    class Recorder(MemoryProvider):
        name = "recorder"

        def is_available(self):
            return True

        def initialize(self, session_id, **kwargs):
            pass

        def get_tool_schemas(self):
            return []

        def on_profile_created(self, profile_name, hermes_home):
            calls.append((profile_name, hermes_home, str(get_hermes_home())))

    monkeypatch.setattr(memory_pkg, "load_memory_provider", lambda name, **kw: Recorder() if name == "recorder" else None)
    (launch / "config.yaml").write_text("memory:\n  provider: recorder\n")
    provision_profile(ProfileCreateRequest(name="fresh"))
    result = provision_profile(ProfileCreateRequest(name="work", clone_config=True))
    assert calls == [("work", str(result.path), str(result.path))]
    assert result.warnings == []


def test_the_cli_does_not_say_no_keys_when_it_copied_them(launch, capsys):
    from hermes_cli import profile_cmd
    profile_cmd._profile_create(_cli_args("keys", "--no-alias"))
    out = capsys.readouterr().out
    assert "Copied API keys from 'default'" in out
    assert "shared with the default profile" in out
    assert "no API keys yet" not in out
    profile_cmd._profile_create(_cli_args("bare", "--no-alias", "--no-credentials"))
    out = capsys.readouterr().out
    assert "no API keys yet" in out
    assert "--isolated-auth copies" not in out  # the hint only where it would change something
    # --clone-from without --clone clones the source's .env, so it has keys too.
    profile_cmd._profile_create(_cli_args("cf", "--no-alias", "--clone-from", "keys"))
    assert "no API keys yet" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        profile_cmd._profile_create(_cli_args("cn", "--no-alias", "--clone", "--no-credentials"))
    assert "cannot be combined" in capsys.readouterr().err
    assert not (launch / "profiles" / "cn").exists()



def test_the_cli_names_the_launch_profile_for_keys_and_the_clone_source_for_logins(launch, monkeypatch, capsys):
    """``--clone-from src`` copies src's logins, but the keys over src's empty .env and the model come
    from the launch profile ('work' here), so each line names where its item came from."""
    from hermes_cli import profile_cmd
    src = _named_source(launch)
    (src / ".env").write_text("# no keys\n")
    (src / "config.yaml").write_text("{}\n")
    work = launch / "profiles" / "work"
    work.mkdir()
    (work / "config.yaml").write_text("model:\n  default: wm\n  provider: openrouter\n")
    (work / ".env").write_text("OPENROUTER_API_KEY=sk-or-work\n")
    monkeypatch.setenv("HERMES_HOME", str(work))
    profile_cmd._profile_create(_cli_args("c", "--no-alias", "--clone-from", "src"))
    out = capsys.readouterr().out
    assert "Copied API keys from 'work'" in out
    assert "Model inherited from 'work'" in out
    assert "Copied logins from 'src'" in out


def test_validating_in_another_home_runs_under_multiplex_semantics(launch, monkeypatch):
    from agent.secret_scope import is_multiplex_active
    from hermes_cli.model_switch import ModelSwitchResult
    other = launch / "profiles" / "other"
    other.mkdir(parents=True)
    (other / "config.yaml").write_text("{}\n", encoding="utf-8")
    seen: list[bool] = []

    def switch(**_kw):
        seen.append(is_multiplex_active())
        return ModelSwitchResult(success=False, error_message="no")

    monkeypatch.setattr("hermes_cli.model_switch.switch_model", switch)
    provision_profile(ProfileCreateRequest(name="a", provider="p", model="m", model_validate_in=launch))
    provision_profile(ProfileCreateRequest(name="b", provider="p", model="m", model_validate_in=other))
    assert (seen, is_multiplex_active()) == ([False, True], False)


def _switch(monkeypatch, **result):
    """The catalog's answer to a pick; records which home it was asked in."""
    from hermes_cli.model_switch import ModelSwitchResult
    from hermes_constants import get_hermes_home
    asked: list[Path] = []

    def switch(**kw):
        asked.append(Path(get_hermes_home()))
        return ModelSwitchResult(**{"success": True, "new_model": kw["raw_input"],
                                    "target_provider": kw["explicit_provider"], **result})

    monkeypatch.setattr("hermes_cli.model_switch.switch_model", switch)
    return asked


@pytest.mark.parametrize("source", [{}, {"clone_from": "src", "clone_config": True},
                                    {"clone_from": "src", "clone_all": True}], ids=["fresh", "clone", "clone-all"])
def test_a_required_model_never_lands_in_a_profile_that_took_the_name(launch, monkeypatch, source):
    """The pick is in the config the profile is published with, so replacing the profile right after
    leaves the replacement alone. Its keys' home (the clone's source, else the launch one) vouches."""
    import shutil
    src = _named_source(launch)
    asked = _switch(monkeypatch)
    published = []
    real = profiles.create_profile

    def create_then_replaced(**kw):
        path = real(**kw)
        published.append(profiles._read_config_model(path))
        shutil.rmtree(path)
        path.mkdir()
        (path / "config.yaml").write_text("model:\n  default: theirs\n  provider: openrouter\n")
        return path

    monkeypatch.setattr(profiles, "create_profile", create_then_replaced)
    result = provision_profile(ProfileCreateRequest(
        name="work", provider="anthropic", model="opus", require_model=True, **source))
    assert (published, result.model_set) == ([("opus", "anthropic")], True)
    assert profiles._read_config_model(result.path) == ("theirs", "openrouter")
    assert asked == [src if source else launch]


def test_a_required_model_that_is_rejected_creates_nothing(launch, monkeypatch):
    _switch(monkeypatch, success=False, error_message="Unknown provider 'nope'.")
    with pytest.raises(ValueError, match="Unknown provider 'nope'"):
        provision_profile(ProfileCreateRequest(name="work", provider="nope", model="m", require_model=True))
    with pytest.raises(ValueError, match="go together"):
        provision_profile(ProfileCreateRequest(name="work", model="m", require_model=True))
    assert not list((launch / "profiles").glob("*"))  # nor a hidden staging directory
    assert not list((launch / "profiles").glob(".*"))


def test_a_required_custom_endpoint_comes_with_its_definition(launch, monkeypatch):
    from hermes_cli.providers import resolve_custom_provider
    from hermes_cli.config import get_compatible_custom_providers
    (launch / "config.yaml").write_text(
        "model:\n  default: m\n  provider: openrouter\ncustom_providers:\n"
        "  - {name: lab, base_url: 'http://lab.invalid/v1', key_env: LAB_KEY}\n"
        "  - {name: other, base_url: 'http://other.invalid/v1'}\n")
    _switch(monkeypatch, base_url="http://lab.invalid/v1")
    pick = {"provider": "custom:lab", "model": "lab-m", "require_model": True}
    made = profiles._load_yaml_dict(provision_profile(ProfileCreateRequest(name="work", **pick)).path / "config.yaml")
    assert made["model"]["default"] == "lab-m"
    entries = get_compatible_custom_providers(made)
    assert resolve_custom_provider(made["model"]["provider"], entries) is not None
    assert [e["name"] for e in entries] == ["lab"]  # only the picked one
    with pytest.raises(ValueError, match="--no-credentials does not copy"):
        provision_profile(ProfileCreateRequest(name="bare", mirror_credentials=False, **pick))
    assert not (launch / "profiles" / "bare").exists()


def test_the_cli_model_flags_set_the_model_or_refuse(launch, monkeypatch, capsys):
    from hermes_cli import profile_cmd
    _switch(monkeypatch)
    profile_cmd._profile_create(_cli_args("work", "--no-alias", "--provider", "anthropic", "--model", "opus"))
    assert "Model set from --provider and --model" in capsys.readouterr().out
    assert profiles._read_config_model(launch / "profiles" / "work") == ("opus", "anthropic")
    for half in (("--model", "opus"), ("--provider", "anthropic"), ("--provider", " ", "--model", "opus")):
        with pytest.raises(SystemExit):
            profile_cmd._profile_create(_cli_args("half", "--no-alias", *half))
        assert "--provider and --model go together" in capsys.readouterr().err
    assert not (launch / "profiles" / "half").exists()
