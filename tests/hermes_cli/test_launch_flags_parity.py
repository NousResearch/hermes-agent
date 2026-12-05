"""The flags typed on ``chat -c <title> --create-if-missing`` mean what they mean on a built CLI (#185).

``typed_launch`` runs before any ``HermesCLI`` exists; ``_gateway_launch`` reads the built one. If
they disagree, the session the title creates is frozen with one policy and the CLI that resumes it
asks for another, so it refuses its own flags (``-s``, alias + ``--api-key``, ``--reasoning " high "``
were such cases). Both now go through ``hermes_cli.launch_flags``; this suite proves the parity on the
real ``HermesCLI`` rather than on a fake of it.

Real: ``cli._build_cli_from_args`` (the actual constructor), ``resolve_startup_model_route`` with a
seeded alias table, ``_creation_policy``. No gateway is contacted.
"""
import logging
import types

import pytest

ARG_DEFAULTS = dict(model=None, provider=None, toolsets=None, reasoning=None, api_key=None, base_url=None,
                    max_turns=None, run_budget=None, verbose=None, checkpoints=False,
                    pass_session_id=False, ignore_rules=False, skills=None)


@pytest.fixture
def cli_env(monkeypatch):
    import cli as cli_mod
    from hermes_cli import model_switch
    monkeypatch.setitem(cli_mod.CLI_CONFIG, "skills", {"auto_load": ["auto1"]})
    monkeypatch.setitem(cli_mod.CLI_CONFIG, "model", {"default": "cfg-model", "provider": "custom",
                                                       "base_url": "http://127.0.0.1:1/v1"})
    monkeypatch.setattr(model_switch, "_ensure_direct_aliases", lambda: None)
    monkeypatch.setitem(model_switch.DIRECT_ALIASES, "fast", model_switch.DirectAlias(
        model="b-model", provider="custom", base_url="http://127.0.0.1:2/v1"))
    for name in ("HERMES_IGNORE_RULES", "HERMES_YOLO_MODE", "HERMES_ACCEPT_HOOKS"):
        monkeypatch.delenv(name, raising=False)
    return cli_mod


def _built(cli_mod, flags):
    f = {**ARG_DEFAULTS, **flags}
    return cli_mod._build_cli_from_args(
        f["model"], f["toolsets"], f["provider"], f["reasoning"], f["api_key"], f["base_url"],
        f["max_turns"], f["run_budget"], f["verbose"], False, None, f["checkpoints"],
        f["pass_session_id"], f["ignore_rules"], f["skills"])


def _typed(launch):
    return {key: value for key, value in launch.items() if value is not None and value is not False}


CASES = {
    "none": {},
    "turns+pass+budget": {"max_turns": 3, "pass_session_id": True, "run_budget": 9.0},
    "max_turns zero": {"max_turns": 0},
    "checkpoints": {"checkpoints": True},
    "toolsets": {"toolsets": "terminal,file"},
    "model": {"model": "a-model"},
    "model+provider": {"model": "a-model", "provider": "custom"},
    "provider only": {"provider": "custom"},
    "alias": {"model": "fast"},
    "alias+key": {"model": "fast", "api_key": "sk-parity-fake"},
    "alias+base_url": {"model": "fast", "base_url": "http://127.0.0.1:3/v1"},
    "moa": {"model": "moa:duo"},
    "reasoning": {"reasoning": "high"},
    "reasoning padded": {"reasoning": " high "},
    "skills": {"skills": "demo, other"},
    "skills repeated": {"skills": ["demo", "demo,other", "demo"]},
    "skills with auto_load": {"skills": "auto1,demo"},
    "skills ignore_rules": {"skills": "auto1,demo", "ignore_rules": True},
    "everything": {"model": "fast", "api_key": "sk-parity-fake", "max_turns": 2, "pass_session_id": True,
                   "reasoning": "low", "skills": "demo", "toolsets": "file"},
}


@pytest.mark.parametrize("name", CASES)
def test_launch_from_args_is_what_the_built_cli_asks_for(cli_env, name):
    from hermes_cli.cli_init_mixin import _gateway_launch
    from hermes_cli.launch_flags import typed_launch
    flags = CASES[name]
    expected = _typed(_gateway_launch(_built(cli_env, flags)))
    got = typed_launch(types.SimpleNamespace(**{**ARG_DEFAULTS, **flags}))
    # ``ignore_rules`` from HERMES_IGNORE_RULES is added by ``_creation_policy`` on both sides.
    assert _typed(got) == expected


@pytest.mark.parametrize("name", CASES)
def test_the_resume_that_follows_a_create_accepts_the_policy_it_froze(cli_env, name):
    """What ``open_session`` does for the resumed CLI, against the policy ``session.create`` froze."""
    from hermes_cli import gateway_session_store as gss
    from hermes_cli.cli_init_mixin import _gateway_launch
    from hermes_cli.launch_flags import typed_launch
    flags = CASES[name]
    frozen = {k: v for k, v in gss._creation_policy(typed_launch(
        types.SimpleNamespace(**{**ARG_DEFAULTS, **flags}))).items() if k != "api_key"}
    cli = _built(cli_env, flags)
    snapshot = {"info": {"launch_request": frozen}}
    gss._check_resume_launch({**_gateway_launch(cli), "toolsets": cli._typed_toolsets,
                              "ignore_rules": cli._explicit_ignore_rules or None}, snapshot)


def test_an_invalid_reasoning_is_ignored_with_the_historic_warning_on_both_sides(cli_env, caplog):
    from hermes_cli.cli_init_mixin import _gateway_launch
    from hermes_cli.launch_flags import typed_launch
    with caplog.at_level(logging.WARNING):
        got = typed_launch(types.SimpleNamespace(**{**ARG_DEFAULTS, "reasoning": "bogus", "max_turns": 2}))
        built = _gateway_launch(_built(cli_env, {"reasoning": "bogus", "max_turns": 2}))
    assert "reasoning" not in _typed(got) and not built["reasoning"]
    assert "Unknown --reasoning 'bogus'" in caplog.text  # the message the built CLI always gave


def test_an_invalid_reasoning_is_warned_about_once_across_create_and_build(cli_env, caplog):
    """``-c <title> --create-if-missing --reasoning bogus`` normalises the flag twice (the create, then
    the built CLI): the user reads the historic warning once, from the built CLI."""
    from hermes_cli.launch_flags import typed_launch
    with caplog.at_level(logging.WARNING):
        typed_launch(types.SimpleNamespace(**{**ARG_DEFAULTS, "reasoning": "bogus"}))
        _built(cli_env, {"reasoning": "bogus"})
    assert caplog.text.count("Unknown --reasoning 'bogus'") == 1


def test_the_environment_opt_in_keeps_auto_load_names_in_skills_like_the_built_cli(cli_env, monkeypatch):
    """HERMES_IGNORE_RULES is not a typed flag (``ignore_rules`` stays out of the policy) but, as on the
    built CLI, it skips ``skills.auto_load``: ``-s auto1,demo`` then names both."""
    from hermes_cli.cli_init_mixin import _gateway_launch
    from hermes_cli.launch_flags import typed_launch
    monkeypatch.setenv("HERMES_IGNORE_RULES", "1")
    flags = {"skills": "auto1,demo"}
    got = typed_launch(types.SimpleNamespace(**{**ARG_DEFAULTS, **flags}))
    assert got == {"skills": ["auto1", "demo"]}
    assert _typed(_gateway_launch(_built(cli_env, flags)))["skills"] == got["skills"]


def test_the_creation_policy_under_a_default_alias_is_what_a_new_built_cli_asks_for(cli_env, monkeypatch):
    """``model.default`` is an alias with its own endpoint and no flag overrides it: the created session
    is frozen with the route a fresh CLI sends, while ``typed_launch`` (what the user typed) stays empty."""
    from hermes_cli import model_switch
    from hermes_cli.cli_init_mixin import _gateway_launch
    from hermes_cli.launch_flags import creation_launch, typed_launch
    monkeypatch.setitem(cli_env.CLI_CONFIG, "model", {"default": "fast", "provider": "custom"})
    args = types.SimpleNamespace(**ARG_DEFAULTS)
    assert typed_launch(args) == {}
    got = creation_launch(args)
    assert got == _typed(_gateway_launch(_built(cli_env, {})))
    assert got["base_url"] == "http://127.0.0.1:2/v1" and got["model"] == "b-model"
