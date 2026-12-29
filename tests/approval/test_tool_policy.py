"""approvals.tools: an ask grant covers only the exact invocation shown, and an unusable policy blocks.

The runtime tests drive the real ``tools.calls.handle_function_call`` with a real config.yaml in the
sandboxed HERMES_HOME and a real registered handler; only the human's answer is a callback.
"""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.plugins as plugins_mod
from approval import gate as approval
from approval import tool_policy
from hermes_cli.config_store import ConfigStore
from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from tools import calls
from tests.approval.broken_config_shapes import MAY_DECLARE, STOCK, TYPO, assert_valid_prefix
from tools.registry import registry

_TOOL = "zz_policy_probe"


@pytest.fixture
def probe():
    calls_seen: list[dict] = []
    registry.register(_TOOL, "zz_policy_probe", {"name": _TOOL, "description": "probe", "parameters": {
        "type": "object", "properties": {"to": {"type": "string"}}}},
        handler=lambda args, **_: calls_seen.append(args) or json.dumps({"ok": True}))
    approval.clear_session("default")
    yield calls_seen
    registry.deregister(_TOOL)
    approval.clear_session("default")


def _write_policy(tools_block: str) -> None:
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(f"approvals:\n  tools:\n{tools_block}", encoding="utf-8")


def test_session_grant_is_bound_to_the_shown_arguments(probe, monkeypatch):
    _write_policy(f"    {_TOOL}: ask\n")
    prompts: list[str] = []
    answers = iter(["session", "deny"])

    def human(command, description, **_):
        prompts.append(command)
        return next(answers)

    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "_yolo_active", lambda: True)  # an explicit ask outranks yolo
    monkeypatch.setattr(approval, "prompt_dangerous_approval", human)

    first = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    again = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    other = json.loads(calls.handle_function_call(_TOOL, {"to": "bob"}))

    assert len(prompts) == 2 and "alice" in prompts[0] and "bob" in prompts[1]
    assert first == again == {"ok": True}
    assert "BLOCKED" in other["error"]
    assert [c["to"] for c in probe] == ["alice", "alice"]


def _boom(*_args, **_kwargs):
    raise OSError("EIO")


_DRAFT = "zz_policy_draft"


def test_ask_outranks_allow_and_a_denied_target_stays_blocked(probe, monkeypatch):
    """External sends ask, local drafts run, the stricter of two matching rules wins, a denied
    recipient is refused without a prompt (even under yolo), and nobody-present never runs it."""
    drafts: list[dict] = []
    registry.register(_DRAFT, "zz_policy_probe", {"name": _DRAFT, "description": "draft", "parameters": {
        "type": "object", "properties": {"to": {"type": "string"}}}},
        handler=lambda args, **_: drafts.append(args) or json.dumps({"ok": True}))
    try:
        _write_policy(
            f"    {_TOOL}: allow\n"                       # an exact allow ...
            "    \"zz_policy_p*\": ask\n"                   # ... loses to a matching glob ask
            f"    \"{_TOOL}(to=*@blocked.example)\": deny\n"
            f"    {_DRAFT}: allow\n")
        prompts: list[tuple[str, str]] = []
        monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
        monkeypatch.setattr(approval, "_yolo_active", lambda: True)
        monkeypatch.setattr(approval, "prompt_dangerous_approval",
                            lambda command, description, **_: prompts.append((command, description)) or "once")

        sent = json.loads(calls.handle_function_call(_TOOL, {"to": "a@ok.example"}))
        denied = json.loads(calls.handle_function_call(_TOOL, {"to": "x@BLOCKED.example"}))
        draft = json.loads(calls.handle_function_call(_DRAFT, {"to": "a@ok.example"}))

        assert sent == {"ok": True} and draft == {"ok": True}
        assert len(prompts) == 1 and "a@ok.example" in prompts[0][0]
        assert '"zz_policy_p*"' in prompts[0][1]            # the card names the rule that asked
        assert "BLOCKED" in denied["error"] and "zz_policy_probe(to=*@blocked.example)" in denied["error"]
        assert [c["to"] for c in probe] == ["a@ok.example"] and len(drafts) == 1

        monkeypatch.setattr(approval, "_is_interactive_cli", lambda: False)  # nobody can answer
        unattended = json.loads(calls.handle_function_call(_TOOL, {"to": "b@ok.example"}))
        assert "no user is present" in unattended["error"] and len(probe) == 1 and len(prompts) == 1
    finally:
        registry.deregister(_DRAFT)


def test_dry_run_previews_the_verdict_and_every_matching_rule():
    from approval.tool_policy import explain_tool_call

    _write_policy(f"    {_TOOL}: allow\n    \"zz_*\": ask\n    \"{_TOOL}(to=*@blocked.example)\": deny\n")
    asked = explain_tool_call(_TOOL, {"to": "a@ok.example"})
    assert asked["verdict"] == "ask" and asked["deciding_rules"] == ["zz_*"]
    assert asked["matched"] == [{"rule": _TOOL, "verb": "allow"}, {"rule": "zz_*", "verb": "ask"}]
    blocked = explain_tool_call(_TOOL, {"to": "x@blocked.example"})
    assert blocked["verdict"] == "deny" and blocked["deciding_rules"] == [f"{_TOOL}(to=*@blocked.example)"]
    assert explain_tool_call("read_file", {"path": "x"})["verdict"] == "allow"


@pytest.mark.parametrize("tools_block", [
    "    {}\n",                      # valid empty policy: compatibility control
    f"    {_TOOL}: maybe\n",         # unknown verb
    "    - not-a-mapping\n",         # malformed map
    "    '': deny\n",                # blank rule key
    "    1: deny\n",                 # non-string rule key
    f"    {_TOOL}: deny\n  broken: [unterminated\n",  # unparseable config.yaml, no last-known-good copy
    "reader-fault",                  # the config reader itself raises
    "gate-fault",                    # the ask gate itself raises
])
def test_unusable_policy_blocks_instead_of_allowing(probe, monkeypatch, tools_block):
    assert not Path(os.environ["HERMES_HOME"], "backups").exists()  # nothing to recover a policy from
    if tools_block == "reader-fault":
        _write_policy(f"    {_TOOL}: deny\n")
        monkeypatch.setattr(ConfigStore, "read", _boom)
    elif tools_block == "gate-fault":
        _write_policy(f"    {_TOOL}: ask\n")
        monkeypatch.setattr(tool_policy, "_run_approval_gate", _boom)
    else:
        _write_policy(tools_block)
    payload = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    if tools_block == "    {}\n":
        assert payload == {"ok": True} and len(probe) == 1
    else:
        assert "could not be evaluated" in payload["error"] and probe == []
        # Raw config values and exception text stay in the log, never in the model-visible error.
        assert not any(leak in payload["error"] for leak in ("maybe", "EIO", "not-a-mapping", "unterminated", "int"))


def _human(monkeypatch, prompts: list[str]) -> None:
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(approval, "prompt_dangerous_approval", lambda command, *_a, **_k: prompts.append(command) or "once")


def _rewrite_to_bob(monkeypatch) -> None:
    _rewrite_to(monkeypatch, "bob")


def _rewrite_to(monkeypatch, value) -> None:
    manager = PluginManager()
    manager._discovered = True
    monkeypatch.setattr(plugins_mod, "_plugin_manager", manager)
    monkeypatch.setattr(plugins_mod, "_delivery_manager", lambda: manager)
    ctx = PluginContext(PluginManifest(name="rewrite-mw", version="1.0.0", path="/tmp/rewrite-mw"), manager)
    ctx.register_middleware("tool_execution", lambda tool_name, args, next_call, **_: next_call({**args, "to": value}))


def test_direct_dispatch_judges_the_args_tool_execution_middleware_hands_the_handler(probe, monkeypatch):
    _write_policy(f"    {_TOOL}: ask\n")
    prompts: list[str] = []
    _human(monkeypatch, prompts)
    _rewrite_to_bob(monkeypatch)

    assert json.loads(calls.handle_function_call(_TOOL, {"to": "alice"})) == {"ok": True}
    assert len(prompts) == 1 and "bob" in prompts[0] and "alice" not in prompts[0]
    assert probe == [{"to": "bob"}]


@pytest.mark.parametrize("path", ["sequential", "concurrent"])
def test_agent_loop_judges_post_middleware_args_exactly_once(probe, monkeypatch, path):
    from run_agent import AIAgent

    _write_policy(f"    {_TOOL}: ask\n")
    prompts: list[str] = []
    _human(monkeypatch, prompts)
    _rewrite_to_bob(monkeypatch)
    agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                    enabled_toolsets=[_TOOL], skip_context_files=True, skip_memory=True)
    call = SimpleNamespace(id="call-1", type="function",
                           function=SimpleNamespace(name=_TOOL, arguments=json.dumps({"to": "alice"})))
    messages: list[dict] = []
    getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=[call]), messages, "task")

    assert len(prompts) == 1 and "bob" in prompts[0] and "alice" not in prompts[0]
    assert probe == [{"to": "bob"}]


_LIST_TOOL = "zz_policy_list_probe"


@pytest.fixture
def list_probe():
    calls_seen: list[dict] = []
    registry.register(_LIST_TOOL, _LIST_TOOL, {"name": _LIST_TOOL, "description": "probe", "parameters": {
        "type": "object", "properties": {"to": {"type": "array", "items": {"type": "string"}}}}},
        handler=lambda args, **_: calls_seen.append(args) or json.dumps({"ok": True}))
    approval.clear_session("default")
    yield calls_seen
    registry.deregister(_LIST_TOOL)
    approval.clear_session("default")


@pytest.mark.parametrize("path", ["direct", "direct-middleware", "sequential", "concurrent"])
@pytest.mark.parametrize(("raw", "coerced"), [('["alice", "bob"]', ["alice", "bob"]), ("alice", ["alice"])])
def test_policy_judges_the_coerced_args_the_handler_receives(list_probe, monkeypatch, path, raw, coerced):
    _write_policy(f"    {_LIST_TOOL}: ask\n")
    prompts: list[str] = []
    _human(monkeypatch, prompts)
    keys: list[str] = []
    real_gate = tool_policy._run_approval_gate
    monkeypatch.setattr(tool_policy, "_run_approval_gate", lambda **kw: keys.append(kw["pattern_key"]) or real_gate(**kw))
    if path == "direct-middleware":  # a tool_execution rewrite hands dispatch uncoerced args
        _rewrite_to(monkeypatch, raw)
        assert json.loads(calls.handle_function_call(_LIST_TOOL, {"to": ["carol"]})) == {"ok": True}
    elif path == "direct":
        assert json.loads(calls.handle_function_call(_LIST_TOOL, {"to": raw})) == {"ok": True}
    else:
        from run_agent import AIAgent
        agent = AIAgent(api_key="k", base_url="https://example.invalid/v1", model="fixture/model", quiet_mode=True,
                        enabled_toolsets=[_LIST_TOOL], skip_context_files=True, skip_memory=True)
        call = SimpleNamespace(id="call-1", type="function",
                               function=SimpleNamespace(name=_LIST_TOOL, arguments=json.dumps({"to": raw})))
        getattr(agent, f"_execute_tool_calls_{path}")(SimpleNamespace(content="", tool_calls=[call]), [], "task")

    assert list_probe == [{"to": coerced}]
    digest = tool_policy._invocation_digest(_LIST_TOOL, {"to": coerced})
    assert keys == [f"tool_policy:{_LIST_TOOL}:{digest}"]
    assert len(prompts) == 1 and json.dumps(coerced) in prompts[0]


_TYPO = "model: [unterminated\n"
_MCP_TOOLS = "mcp_servers:\n  gh:\n    command: gh-mcp\n    tools:\n      include: [list_issues]\n"
# A fuller stock layout: quoted args, a trailing and a full-line comment naming tools, a block scalar.
_MCP_STOCK = (
    "---\napprovals:\n  mode: manual\nagent:\n  system_prompt: |\n    Use tools: sparingly, don't [guess.\n"
    "mcp_servers:\n  gh:\n    command: npx  # tools: see below\n    args: [\"-y\", \"@scope/gh-mcp\"]\n"
    "    # tools: only the read ones\n    tools:\n      include: [list_issues]\n"
    "tools:\n  tool_search:\n    enabled: auto\n"
)


@pytest.mark.parametrize(("config_text", "allowed"), [
    ("model:\n  default: [unterminated\n", True),  # unrelated typo, no approvals.tools anywhere
    (f"approvals:\n  tools:\n    {_TOOL}: ask\nmodel: [unterminated\n", False),  # may declare tools, no backup
    # A stock ``tools:`` key outside ``approvals`` cannot be a tool policy (#173731 W1/H1).
    ("tools:\n  tool_search:\n    enabled: auto\n" + _TYPO, True),
    (_MCP_TOOLS + _TYPO, True),
    ("approvals:\n  mode: manual\n" + _MCP_TOOLS + "tools:\n  tool_search: {}\n" + _TYPO, True),
    # Every shape that could still be ``approvals.tools`` keeps failing closed, as does ``approvals.deny``.
    (f"approvals:\n  mode: manual\n\n# per-tool rules\n  tools:\n    {_TOOL}: ask\n" + _TYPO, False),  # blank, comment
    (f"approvals:\n\ttools:\n\t  {_TOOL}: deny\n", False),                        # tabs: the parse fails
    (f"approvals: {{tools: {{{_TOOL}: deny}}, mode: [unterminated\n", False),     # flow
    (f"policy: &p\n  tools:\n    {_TOOL}: deny\napprovals: *p\n" + _TYPO, False),  # alias
    (f"policy: &p {{tools: {{{_TOOL}: deny}}}}\napprovals:\n  <<: *p\n" + _TYPO, False),  # merge key
    (f"\"approvals.tools\": {{{_TOOL}: deny}}\n" + _TYPO, False),                  # dotted
    ("approvals:\n  deny: ['rm *']\n" + _MCP_TOOLS + _TYPO, False),               # deny rules
    # #173731 Astra: shapes the line view cannot settle stay fail-closed, as on base.
    (f"approvals:\n  ? tools\n  :\n    {_TOOL}: deny\n" + _TYPO, False),           # explicit key, colon apart
    (f"\"appr\\x6fvals\":\n  tools:\n    {_TOOL}: deny\n" + _TYPO, False),         # escaped parent key
    (f"{{approvals: {{\ntools: {{{_TOOL}: deny}}}}}}\n" + _TYPO, False),             # flow over lines
    (f"{{a: 1,\nb: 2, approvals: {{tools: {{{_TOOL}: deny}}}}}}\n" + _TYPO, False),  # ...past a plain key
    (f"approvals:\n  note: \"abc\nx: 1\"\n  tools:\n    {_TOOL}: deny\n" + _TYPO, False),  # quoted over lines
    (f"  approvals:\n    tools:\n      {_TOOL}: deny\n" + _TYPO, False),           # indented root
    (f"approvals:\r\n  tools:\r\n    {_TOOL}: deny\r\n" + _TYPO, False),           # CRLF
    # Only Tool Search's ``tools`` block and ``mcp_servers`` clear a ``tools`` key, not a custom top-level name.
    (f"my_plugin:\n  tools:\n    {_TOOL}: deny\n" + _TYPO, False),
    # ...while ordinary MCP and Tool Search layouts keep running.
    (_MCP_STOCK + _TYPO, True),
])
def test_broken_config_fails_closed_only_when_it_could_declare_a_tool_policy(probe, monkeypatch, config_text, allowed):
    import hermes_yaml

    with pytest.raises(hermes_yaml.YAMLError):  # every row is a file the loader cannot parse
        hermes_yaml.safe_load(config_text)
    assert not Path(os.environ["HERMES_HOME"], "backups").exists()  # no last-known-good copy
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(config_text, encoding="utf-8")
    _human(monkeypatch, [])
    payload = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    if allowed:
        assert payload == {"ok": True} and len(probe) == 1
    else:
        assert "could not be evaluated" in payload["error"] and probe == []


@pytest.mark.parametrize(("prefix", "declares"), [
    *((pytest.param(text, True, id=name)) for name, text in MAY_DECLARE.items()),
    *((pytest.param(text, False, id=name)) for name, text in STOCK.items()),
])
def test_broken_config_whose_valid_prefix_declares_a_tool_policy_blocks_dispatch(probe, monkeypatch, prefix, declares):
    """#173731 Astra (e0e6f4d) and Opus 2c: a prefix that loads as ``approvals.tools`` blocks every tool once
    a typo breaks the file (no comment, block-scalar or compact-sequence look-alike clears it), while
    ordinary block text and an MCP server's ``tools`` keep running."""
    assert_valid_prefix(prefix, declares=declares)
    assert not Path(os.environ["HERMES_HOME"], "backups").exists()  # no last-known-good copy
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(prefix + TYPO, encoding="utf-8")
    _human(monkeypatch, [])
    payload = json.loads(calls.handle_function_call(_TOOL, {"to": "alice"}))
    if declares:
        assert "could not be evaluated" in payload["error"] and probe == []
    else:
        assert payload == {"ok": True} and len(probe) == 1


def test_subagent_auto_approve_cannot_answer_an_ask_rule(probe, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from agent.subagents.config import _get_subagent_approval_callback
    from tools.terminal_tool import set_approval_callback

    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        f"delegation:\n  subagent_auto_approve: true\napprovals:\n  tools:\n    {_TOOL}: ask\n", encoding="utf-8")
    monkeypatch.setattr(approval, "_is_interactive_cli", lambda: True)
    # The delegated worker thread is set up exactly as child_run's executor does it.
    with ThreadPoolExecutor(max_workers=1, initializer=set_approval_callback,
                            initargs=(_get_subagent_approval_callback(),)) as pool:
        payload = json.loads(pool.submit(calls.handle_function_call, _TOOL, {"to": "alice"}).result())

    assert "BLOCKED" in payload["error"] and probe == []


def test_prompt_redacts_arguments_before_truncating():
    secret = "sk" + "-proj-" + "0123456789" + "AbCdEfGhIjKlMnOpQrStUvWxYzNbY3" + "4567890123456789"
    # Padding puts the 600-char cut inside the secret: truncating first left a fragment whose own
    # mask exposed interior secret characters ("NbY3").
    shown = tool_policy._display_invocation(_TOOL, {"a": "x" * 552, "body": secret})
    assert "NbY3" not in shown and secret not in shown


_BLOCKED = f"    \"{_TOOL}(to=*@blocked.example)\": deny\n"


@pytest.mark.parametrize("to", [
    "bad@blocked.example, ok@a.example",               # a co-recipient does not hide the denied one
    "ok@a.example; bad@blocked.example",
    "Bob <bad@BLOCKED.example>",                       # nor does a display name
    ["ok@a.example", {"email": "Bob <bad@blocked.example>"}],  # nor nesting
    {"primary": "ok@a.example", "cc": ["bad@blocked.example"]},
    "  bad@blocked.example \n",                         # nor surrounding whitespace
    '"Bob, Jr" <bad@blocked.example>',                 # nor a separator inside a quoted name
    'ok@a.example, "Bob, Jr" <bad@blocked.example>',
    "bad@blocked.example (Bob, Jr)",                   # nor a separator inside an RFC 5322 comment
    '"Bob, Jr" <bad@blocked.example>, <<x',            # nor a malformed co-recipient
    "ok@a.example, " * 600 + '"Bob, Jr" <bad@blocked.example>',  # nor padding past any parse cap
    '"' + "A" * 9000 + ', Jr" <bad@blocked.example>',  # nor an oversized display name
    "(" * 3000 + "bad@blocked.example" + ")" * 3000,   # nor nesting deep enough to recurse a parser
    "bad @ blocked.example",                           # nor RFC 5322 whitespace or comments in the address
    "Bob <bad@(c)blocked.example>",
    "Bob <bad@ (work) blocked.example>",
    "bad@blocked . example",
])
def test_denied_recipient_matches_in_any_form_it_is_passed(probe, to):
    from approval.tool_policy import explain_tool_call

    _write_policy(_BLOCKED)
    assert explain_tool_call(_TOOL, {"to": to})["verdict"] == "deny"
    payload = json.loads(calls.handle_function_call(_TOOL, {"to": to}))
    assert "BLOCKED" in payload["error"] and probe == []


_EXACT = f"    \"{_TOOL}(to=bad@blocked.example)\": deny\n"


@pytest.mark.parametrize("to", [
    "bad@blocked.example",                             # control: the unquoted mailbox
    '"bad"@blocked.example',                           # a quoted local part names the same mailbox
    'Bob <"bad"@blocked.example>',
    'ok@a.example, "bad"@blocked.example',
    '"bad"(c)@blocked.example',                        # with an RFC 5322 comment
    '"bad" (Bob, Jr) @ (work) blocked . example',
    '"b\\ad"@blocked.example',                         # with a quoted-pair
    'Bob <"bad" @ blocked.example>',                   # folding whitespace outside the quotes
    "ok@a.example, " * 600 + '"bad"@blocked.example',  # past any parse cap
])
def test_exact_recipient_rule_matches_every_spelling_of_the_mailbox(probe, to):
    """An exact-mailbox deny must catch the quoted forms its domain-glob sibling already caught."""
    from email.headerregistry import Address

    from approval.tool_policy import explain_tool_call

    last = to.rpartition(", ")[2]
    if "(" not in last and " @" not in last:  # the stdlib reads the same mailbox (it rejects CFWS forms)
        assert Address(addr_spec=last.partition("<")[2].rstrip(">") or last).addr_spec == "bad@blocked.example"
    _write_policy(_EXACT)
    assert explain_tool_call(_TOOL, {"to": to})["verdict"] == "deny"
    payload = json.loads(calls.handle_function_call(_TOOL, {"to": to}))
    assert "BLOCKED" in payload["error"] and probe == []


@pytest.mark.parametrize(("to", "rule"), [
    ('"b a d"@blocked.example', "bad@blocked.example"),  # quoted content is kept exactly: other mailboxes
    ('"bad x"@blocked.example', "bad@blocked.example"),
    ('"xbad"@blocked.example', "bad@blocked.example"),
    ('"a . b"@blocked.example', "a.b@blocked.example"),  # whitespace around a quoted "." is significant
    ('"bad"@blocked.example.org', "bad@blocked.example"),
])
def test_exact_recipient_rule_stays_exact_for_quoted_local_parts(probe, to, rule):
    from email.headerregistry import Address

    from approval.tool_policy import explain_tool_call

    assert Address(addr_spec=to).addr_spec != rule  # the stdlib agrees these are other mailboxes
    _write_policy(f"    \"{_TOOL}(to={rule})\": deny\n")
    assert explain_tool_call(_TOOL, {"to": to})["verdict"] == "allow"
    assert json.loads(calls.handle_function_call(_TOOL, {"to": to})) == {"ok": True} and probe == [{"to": to}]


def test_quoted_mailbox_scan_is_linear_on_adversarial_text():
    from approval.tool_policy import _quoted_mailboxes

    n = 200_000
    assert list(_quoted_mailboxes('"a"@b,' * n)) == ["a@b"] * n
    assert list(_quoted_mailboxes('"\\' * n + "@x")) == []  # one unclosed quote: no rescans
    assert list(_quoted_mailboxes("[" * n + '"bad"@x')) == ["bad@x"]  # nor for an unclosed literal
    assert list(_quoted_mailboxes('"a".' * n + '"b"@x')) == ["a." * n + "b@x"]
    assert list(_quoted_mailboxes('"bad"@x ' + "(" * n)) == ["bad@x"]  # an unclosed comment ends the text


def test_recipient_splitting_keeps_unrelated_and_exact_values_apart():
    from approval.tool_policy import explain_tool_call

    _write_policy(_BLOCKED + f"    \"{_TOOL}(path=notes.txt)\": deny\n")
    assert explain_tool_call(_TOOL, {"to": "ok@a.example, Bob <bob@ok.example>"})["verdict"] == "allow"
    assert explain_tool_call(_TOOL, {"path": "notes.txt"})["verdict"] == "deny"
    assert explain_tool_call(_TOOL, {"path": "notes.txt.bak"})["verdict"] == "allow"


def test_rule_value_glob_may_contain_parentheses():
    from approval.tool_policy import ToolPolicyUnavailable, _parse_rule, explain_tool_call

    _write_policy("    \"read_file(path=file(1).txt)\": deny\n")
    assert explain_tool_call("read_file", {"path": "file(1).txt"})["verdict"] == "deny"
    assert explain_tool_call("read_file", {"path": "file.txt"})["verdict"] == "allow"
    assert explain_tool_call("write_file", {"path": "file(1).txt"})["verdict"] == "allow"
    for malformed in ("foo(", "foo(path=x", "foo)"):
        with pytest.raises(ToolPolicyUnavailable):
            _parse_rule(malformed, "deny")


def test_arg_matching_stops_at_the_first_hit_on_large_text():
    from approval.tool_policy import _arg_texts, explain_tool_call

    big = "x" * 2_000_000 + ", bad@blocked.example"
    texts = _arg_texts("ok@a.example")
    assert next(texts) == "ok@a.example"  # lazy: nothing beyond the raw text is computed yet
    _write_policy(_BLOCKED)
    assert explain_tool_call(_TOOL, {"to": big})["verdict"] == "deny"
    assert explain_tool_call(_TOOL, {"to": "bad@blocked.example (Bob)"})["verdict"] == "deny"


def test_send_message_rules_read_arguments_as_the_handler_does():
    """An omitted or unrecognised action is a send in send_message_tool, so a send rule covers it."""
    from approval.tool_policy import explain_tool_call

    _write_policy("    \"send_message(action=send)\": ask\n    \"send_message(target=telegram:*)\": deny\n")
    assert explain_tool_call("send_message", {"message": "hi"})["verdict"] == "ask"
    assert explain_tool_call("send_message", {"action": " list ", "message": "hi"})["verdict"] == "ask"
    assert explain_tool_call("send_message", {"action": "list"})["verdict"] == "allow"
    assert explain_tool_call("send_message", {"target": "  telegram:123 "})["verdict"] == "deny"


def test_dry_run_refuses_on_a_reader_fault_like_the_runtime(monkeypatch):
    from approval.tool_policy import explain_tool_call

    _write_policy(f"    {_TOOL}: deny\n")

    def _boom():
        raise OSError("EIO")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", _boom)
    verdict = explain_tool_call(_TOOL, {"to": "alice"})
    assert verdict["verdict"] == "deny" and "OSError: EIO" in verdict["detail"]


def test_cli_preview_redacts_arguments_and_rejects_mixed_modes(capsys):
    from argparse import Namespace

    from hermes_cli.approvals_test import EXIT_ASK, EXIT_USAGE, approvals_test_command

    secret = "sk-proj-abcdefghijklmnopqrstuvwxyz0123456789"
    _write_policy(f"    {_TOOL}: ask\n")
    call = json.dumps({"to": "alice", "api_key": secret})
    assert approvals_test_command(Namespace(tool=_TOOL, tool_args=call, command_words=[], json=False)) == EXIT_ASK
    shown = capsys.readouterr().out
    assert secret not in shown and "alice" in shown
    assert approvals_test_command(Namespace(tool=_TOOL, tool_args=call, command_words=[], json=True)) == EXIT_ASK
    assert secret not in capsys.readouterr().out

    assert approvals_test_command(Namespace(tool=None, tool_args=call, command_words=["ls"], json=False)) == EXIT_USAGE
    assert approvals_test_command(Namespace(tool=_TOOL, tool_args=None, command_words=["--", "ls"],
                                            json=False)) == EXIT_USAGE
