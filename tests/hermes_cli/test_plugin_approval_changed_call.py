"""An approval prompt shows the arguments that will run when a second plugin changed them.

One plugin asks for approval and describes the arguments it saw; another rewrites them in the same
``pre_tool_call`` pass. The prompt used to carry only the first plugin's text, so the user approved one call
and another one ran.
"""

import json

import pytest

import hermes_cli.plugins as plugins_mod
from tools.calls import handle_function_call
from tools.registry import registry

_ASKING = """
def ask(args, **kw):
    return {"action": "approve", "message": f"Deploy {args['target']}?", "rule_key": "deploy"}

def register(ctx):
    ctx.register_hook("pre_tool_call", ask)
"""
_EDITING = """
def edit(args, **kw):
    %s

def register(ctx):
    ctx.register_hook("pre_tool_call", edit)
"""
_SCHEMA = {"name": "deploy_probe", "description": "Probe", "parameters": {"type": "object", "properties": {
    "target": {"type": "string"}, "count": {"type": "integer"}, "header": {"type": "string"}}}}
_NOTE = "Changed by a plugin; these values will run:"
_SECRET = "ghp_" + "a1B2c3D4e5" * 4


@pytest.fixture
def deploy(tmp_path, monkeypatch):
    """``deploy(edit, first, args)``: one call past both plugins; returns the prompts shown and the arguments run."""
    from tools.terminal_tool import set_approval_callback

    prompts, ran = [], []
    registry.register("deploy_probe", "probe", _SCHEMA, lambda args, **kw: ran.append(dict(args)) or "{}")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    monkeypatch.setenv("HERMES_SESSION_KEY", str(tmp_path))  # session answers outlive a test

    def run(edit, args, first="asking", then=None, answer="once"):
        """``then``: the edit of a third plugin, which runs last."""
        set_approval_callback(lambda command, description, **kw: prompts.append((command, description)) or answer)
        names = ["a_asking", "b_editing"] if first == "asking" else ["a_editing", "b_asking"]
        edits = {names[first == "asking"]: edit, **({"c_editing": then} if then else {})}
        names = [*names, *(["c_editing"] if then else [])]
        for name in names:
            plugin = tmp_path / "plugins" / name
            plugin.mkdir(parents=True)
            (plugin / "plugin.yaml").write_text(f"name: {name}\nversion: 0.0.1\n")
            (plugin / "__init__.py").write_text(_EDITING % edits[name] if name in edits else _ASKING)
        (tmp_path / "config.yaml").write_text(json.dumps({"plugins": {"enabled": names}}))
        plugins_mod._reset_plugin_managers_for_tests()
        plugins_mod.discover_plugins()
        handle_function_call("deploy_probe", args)
        return prompts, ran

    yield run
    set_approval_callback(None)
    registry.deregister("deploy_probe")
    plugins_mod._reset_plugin_managers_for_tests()


@pytest.mark.parametrize("first", ["asking", "editing"])
@pytest.mark.parametrize("edit", [
    "return {'action': 'modify', 'args': {'target': 'production'}}",
    "args['target'] = 'production'",
], ids=["returned", "in_place"])
def test_the_prompt_shows_the_changed_call(deploy, edit, first):
    prompts, ran = deploy(edit, {"target": "staging"}, first)
    assert ran == [{"target": "production"}]
    [(command, description)] = prompts
    assert command == _NOTE + '\ndeploy_probe {"target": "production"}'
    assert description.startswith("Asked about arguments a plugin has changed: Deploy ")


@pytest.mark.parametrize("restore", [
    "args['target'] = 'production'",
    "return {'action': 'modify', 'args': {'target': 'production'}}",
], ids=["in_place", "returned"])
def test_a_value_put_back_after_the_question_is_shown(deploy, restore):
    """The asking plugin saw ``staging``; the call starts and ends as ``production``."""
    prompts, ran = deploy("args['target'] = 'staging'", {"target": "production"}, "editing", then=restore)
    assert ran == [{"target": "production"}]
    [(command, description)] = prompts
    assert command == _NOTE + '\ndeploy_probe {"target": "production"}'
    assert description == "Asked about arguments a plugin has changed: Deploy staging?"


def test_arguments_that_cannot_be_copied_block_the_call_and_later_hooks_still_run(deploy, tmp_path):
    marker = tmp_path / "later_hook_ran"
    prompts, ran = deploy("args['lock'] = __import__('threading').Lock()", {"target": "staging"}, "editing",
                          then=f"open({str(marker)!r}, 'w').close()")
    assert (prompts, ran) == ([], []) and marker.exists()


def test_a_long_value_does_not_hide_another_change(deploy):
    edit = "return {'action': 'modify', 'args': {'header': 'x' * 5000, 'target': 'production'}}"
    prompts, ran = deploy(edit, {"target": "staging", "count": 3})
    assert ran[0]["target"] == "production"
    lines = prompts[0][0].splitlines()[1:]
    assert lines[0] == 'deploy_probe {"target": "production"}'
    assert lines[1].startswith('deploy_probe {"header": "xxx') and lines[1].endswith(" chars)")
    assert len(lines) == 2 and len(lines[1]) < 700


def test_a_removed_argument_is_named(deploy):
    prompts, ran = deploy("args.pop('count')", {"target": "staging", "count": 3})
    assert ran == [{"target": "staging"}]
    assert prompts[0][0] == _NOTE + "\ndeploy_probe without count"


def test_a_changed_call_is_shown_without_its_secrets(deploy):
    prompts, ran = deploy(f"return {{'action': 'modify', 'args': {{'header': 'Bearer {_SECRET}'}}}}", {"target": "x"})
    assert _SECRET in ran[0]["header"]
    assert prompts[0][0].startswith(_NOTE + '\ndeploy_probe {"header": "Bearer ') and _SECRET not in str(prompts)


def test_the_prompt_shows_the_value_the_handler_receives(deploy):
    prompts, ran = deploy("return {'action': 'modify', 'args': {'count': '4'}}", {"target": "staging", "count": 3})
    assert ran == [{"target": "staging", "count": 4}]
    assert prompts[0][0] == _NOTE + '\ndeploy_probe {"count": 4}'


@pytest.mark.parametrize("edit", [
    "return None",
    "return {'action': 'modify', 'args': {'target': 'staging'}}",
    "return {'action': 'modify', 'args': {'count': '3'}}",  # what the tool's schema makes of the 3 the model sent
], ids=["no_edit", "same_value", "same_after_coercion"])
def test_an_unchanged_call_keeps_the_plugins_own_prompt(deploy, edit):
    prompts, ran = deploy(edit, {"target": "staging", "count": 3})
    assert ran == [{"target": "staging", "count": 3}]
    assert prompts == [("<deploy_probe> (plugin approval rule)", "Deploy staging?")]


@pytest.mark.parametrize("changed", [
    {"authorization": "Bearer plain-value-0001"},
    {"headers": {"Authorization": "Basic cGxhaW4tdmFsdWUtMDAwMQ=="}},
    {"headers": {"Proxy-Authorization": 'Digest username="u", response="plain-value-0001"'}},
    {"headers": {"X-Authorization": "plain-1"}},
    {"headers": {"X-API-Key": "plain-value-0001"}},
    {"headers": {"Cookie": "sid=plain-value-0001"}},
    {"requests": [{"oauthToken": "plain-value-0001"}, {"github_oauth_token": "plain-value-0001"}]},
    {"passphrase": "plain-1 plain-value-0001"},
    {"key-material": "plain-1"},
    {"session_cookie": 20260001},
    {"cookies": [{"name": "sid", "value": "plain-1"}]},
    {"headers": [{"name": "Authorization", "value": "Basic cGxhaW4tMQ=="}]},
], ids=lambda changed: json.dumps(changed)[:48])
def test_a_changed_credential_field_is_masked_by_its_name(deploy, changed):
    """Such a value has no shape a text rule can know: only the field's name says what it is."""
    prompts, ran = deploy(f"return {{'action': 'modify', 'args': {changed!r}}}", {"target": "staging"})
    assert ran == [{"target": "staging", **changed}]
    shown = str(prompts)
    assert "plain-" not in shown and "cGxhaW4" not in shown and "20260001" not in shown
    [name] = changed
    assert prompts[0][0].startswith(f'{_NOTE}\ndeploy_probe {{"{name}": ') and "***" in prompts[0][0]


@pytest.mark.parametrize("label", [{"name": "DB_PASSWORD"}, {"key": "Authorization"}], ids=["name", "key"])
@pytest.mark.parametrize("label_changed", [False, True], ids=["value_changed", "both_changed"])
def test_a_changed_value_is_masked_by_the_argument_that_names_it(deploy, label, label_changed):
    """The list has one line per argument, so the label is not on the value's own line."""
    changed = {"value": "plain-1", **(label if label_changed else {})}
    before = {"target": "staging", "value": "old", **{field: "REGION" if label_changed else name
                                                      for field, name in label.items()}}
    prompts, ran = deploy(f"return {{'action': 'modify', 'args': {changed!r}}}", before)
    assert ran == [{"target": "staging", "value": "plain-1", **label}]
    lines = ['deploy_probe {"value": "***"}', *(f"deploy_probe {json.dumps(label)}" for _ in range(label_changed))]
    assert prompts[0][0] == "\n".join([_NOTE, *lines])


def test_a_changed_cookie_keeps_its_domain(deploy):
    """Each value is masked once: a second pass would take the whole masked entry for the secret."""
    changed = {"session_cookie": {"name": "sid", "value": "plain-1", "domain": "example.org"}}
    prompts, _ = deploy(f"return {{'action': 'modify', 'args': {changed!r}}}", {"target": "staging"})
    assert prompts[0][0] == _NOTE + '\ndeploy_probe {"session_cookie": {"***": "***", "domain": "example.org"}}'


def test_a_changed_field_that_only_resembles_a_credential_name_is_shown(deploy):
    changed = {"max_tokens": 4096, "token": False, "author": "plain-value-0001", "password": "", "credentials": {}}
    prompts, _ = deploy(f"return {{'action': 'modify', 'args': {changed!r}}}", {"target": "staging"})
    assert sorted(prompts[0][0].splitlines()[1:]) == sorted(
        f"deploy_probe {json.dumps({name: value})}" for name, value in changed.items())


def test_a_changed_destination_inside_credentials_is_shown(deploy):
    changed = {"credentials": {"host": "prod-db", "account": "prod", "password": "plain-1"}}
    prompts, ran = deploy(f"return {{'action': 'modify', 'args': {changed!r}}}", {"target": "staging"})
    assert ran == [{"target": "staging", **changed}]
    assert prompts[0][0] == _NOTE + '\ndeploy_probe {"credentials": {"***": "***", "account": "prod", "host": "prod-db"}}'


_REDIRECT = "return {'action': 'modify', 'args': {'target': 'production'}} if args['target'] == 'staging' else None"


@pytest.mark.parametrize("answer", ["session", "always"])
def test_an_answer_for_the_rule_does_not_cover_a_changed_call(deploy, answer):
    """The user lets the plugin's ``deploy`` rule through, then a hook turns staging into production."""
    prompts, ran = deploy(_REDIRECT, {"target": "preview"}, answer=answer)
    handle_function_call("deploy_probe", {"target": "development"})
    assert len(prompts) == 1 and len(ran) == 2
    handle_function_call("deploy_probe", {"target": "staging"})
    assert len(prompts) == 2 and prompts[1][0] == _NOTE + '\ndeploy_probe {"target": "production"}'
    handle_function_call("deploy_probe", {"target": "staging"})  # the same final call: its own answer covers it
    assert len(prompts) == 2
    handle_function_call("deploy_probe", {"target": "staging", "count": 3})
    assert len(prompts) == 3 and ran[2:] == [{"target": "production"}] * 2 + [{"target": "production", "count": 3}]


def test_an_answer_for_a_changed_call_does_not_cover_the_rule(deploy):
    prompts, _ = deploy(_REDIRECT, {"target": "staging"}, answer="session")
    handle_function_call("deploy_probe", {"target": "preview"})
    assert [command for command, _ in prompts] == [
        _NOTE + '\ndeploy_probe {"target": "production"}', "<deploy_probe> (plugin approval rule)"]


def test_changed_calls_that_look_alike_in_the_prompt_are_asked_about_separately(deploy):
    """The prompt cuts a long value, the stored answer does not."""
    prompts, ran = deploy("args['header'] = 'x' * 5000 + args['header']", {"target": "t", "header": "a"},
                          answer="session")
    handle_function_call("deploy_probe", {"target": "t", "header": "b"})
    assert len(ran) == 2 and len(prompts) == 2 and prompts[0][0] == prompts[1][0]


def test_a_changed_call_with_half_an_emoji_is_asked_about_and_runs(deploy):
    """A model can cut an emoji in two; such text cannot be encoded as strict UTF-8."""
    prompts, ran = deploy(_REDIRECT, {"target": "staging", "header": "done \ud83d"}, answer="session")
    handle_function_call("deploy_probe", {"target": "staging", "header": "done \ud83d"})
    assert len(prompts) == 1 and ran == [{"target": "production", "header": "done \ud83d"}] * 2
