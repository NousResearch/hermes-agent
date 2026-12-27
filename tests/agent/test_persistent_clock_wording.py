"""Persistent turn text never points at ``clock.curr_time`` in a request that carries no hosted clock tool."""
from types import SimpleNamespace

import pytest

from agent import codex_persistent_turn as cpt
from agent import codex_service_tiers as tiers

CLOCK = "You can use clock.curr_time to check current time after long periods of thinking."
DATE = "You can run `date -u` to check current time after long periods of thinking."
BUDGET = {"instructions": f"# Instructions\n\nBe thorough within that time budget. {CLOCK}",
          "deadline_template": "The task deadline is {{ deadline }}.", "budget_seconds": 86400,
          "refresh_interval_seconds": 43200}
T0 = 1_700_000_000.0
TERMINAL = {"type": "function", "name": "terminal", "parameters": {}}
OTHER = {"type": "function", "name": "read_file", "parameters": {}}
HOSTED_CLOCK = {"type": "clock"}
TOOL_ROUND = [{"type": "function_call", "call_id": "c", "name": "x", "arguments": "{}"},
              {"type": "function_call_output", "call_id": "c", "output": "ok"}]


class Meta:
    def __init__(self):
        self.rows = {}

    def get(self, key):
        return self.rows.get(key)

    def set(self, key, value):
        self.rows[key] = value


def _agent(monkeypatch, budget=BUDGET, instructions="Catalog persistent text."):
    catalog = {"slug": "gpt-6.3-astra", "supported_reasoning_levels": [{"effort": "max"}, {"effort": "persistent"}],
               "model_messages": {"persistent_instructions": instructions, "persistent_turn_budget": budget}}
    monkeypatch.setattr(tiers, "persistent_messages_for_model",
                        lambda token, base, model: tiers._advertised_persistent_messages(catalog))
    return SimpleNamespace(provider="openai-codex", api_mode="codex_responses", api_key="tok", session_id="s1",
                           base_url="https://chatgpt.com/backend-api/codex", model="gpt-6.3-astra",
                           _current_turn_id="turn-1", _session_db=SimpleNamespace(state_meta=Meta()))


@pytest.fixture
def agent(monkeypatch):
    return _agent(monkeypatch)


def user(text):
    return {"role": "user", "content": [{"type": "input_text", "text": text}]}


def req(items, tools, effort="disabled"):
    return {"model": "gpt-6.3-astra", "input": [dict(i) for i in items], "tools": [dict(t) for t in tools],
            "reasoning": {"effort": effort, "summary": "auto"}}


def dev_texts(kwargs):
    return [i["content"][0]["text"] for i in kwargs["input"] if i.get("role") == "developer"]


def rebuilt(agent):
    """The agent built after a restart: same session and store, nothing in memory."""
    return SimpleNamespace(**{k: v for k, v in vars(agent).items() if not k.startswith("_codex_persistent")})


def other_chat(agent):
    """The same route with nothing stored yet."""
    return SimpleNamespace(**{**vars(rebuilt(agent)), "_session_db": SimpleNamespace(state_meta=Meta())})


def test_with_a_terminal_tool_the_sentence_says_date(agent):
    sent = cpt.apply_codex_persistent_turn(req([user("hi")], [OTHER, TERMINAL]), agent, now=T0)
    budget = dev_texts(sent)[1]
    assert budget == (f"<developer_instructions># Instructions\n\nBe thorough within that time budget. {DATE}"
                      f"</developer_instructions>\n\nThe task deadline is {cpt.format_deadline(T0 + 86400)}.")
    assert "clock.curr_time" not in str(sent["input"])


def test_without_a_terminal_tool_the_sentence_goes(agent):
    for tools in ([OTHER], []):
        sent = cpt.apply_codex_persistent_turn(req([user("hi")], tools), other_chat(agent), now=T0)
        assert dev_texts(sent)[1] == (
            "<developer_instructions># Instructions\n\nBe thorough within that time budget."
            f"</developer_instructions>\n\nThe task deadline is {cpt.format_deadline(T0 + 86400)}.")


def test_removing_an_inline_clock_hint_preserves_the_deadline_and_other_clauses(monkeypatch):
    budget = dict(BUDGET, deadline_template="Deadline: {{ deadline }}; check clock.curr_time.")
    agent = _agent(monkeypatch, budget, instructions="Keep going; check clock.curr_time; then report.")
    sent = cpt.apply_codex_persistent_turn(req([user("hi")], []), agent, now=T0)
    mode, budget_text = dev_texts(sent)
    assert budget_text.endswith(f"\n\nDeadline: {cpt.format_deadline(T0 + 86400)}.")
    assert mode == "<persistent_mode>\nKeep going; then report.\n</persistent_mode>"


def test_with_the_hosted_clock_tool_the_text_stays(agent):
    sent = cpt.apply_codex_persistent_turn(req([user("hi")], [TERMINAL, HOSTED_CLOCK]), agent, now=T0)
    assert dev_texts(sent)[1].startswith(f"<developer_instructions>{BUDGET['instructions']}</developer_instructions>")
    # A client function that happens to be called ``clock`` is not the hosted tool.
    named = {"type": "function", "name": "clock", "parameters": {}}
    sent = cpt.apply_codex_persistent_turn(req([user("hi")], [TERMINAL, named]), other_chat(agent), now=T0)
    assert DATE in dev_texts(sent)[1] and "clock.curr_time" not in dev_texts(sent)[1]


def test_text_without_the_tool_name_is_sent_as_the_catalog_has_it(monkeypatch):
    plain = dict(BUDGET, instructions="Work until done. Check the clock now and then.")
    sent = cpt.apply_codex_persistent_turn(req([user("hi")], [TERMINAL]), _agent(monkeypatch, plain), now=T0)
    assert dev_texts(sent) == ["<persistent_mode>\nCatalog persistent text.\n</persistent_mode>",
                               "<developer_instructions>Work until done. Check the clock now and then."
                               f"</developer_instructions>\n\nThe task deadline is {cpt.format_deadline(T0 + 86400)}."]


def test_the_mode_block_follows_the_same_rule(monkeypatch):
    agent = _agent(monkeypatch, instructions="Keep going.\nCheck clock.curr_time before you stop!\nThen report.")
    sent = cpt.apply_codex_persistent_turn(req([user("hi")], [TERMINAL]), agent, now=T0)
    assert dev_texts(sent)[0] == "<persistent_mode>\nKeep going.\nCheck `date -u` before you stop!\nThen report.\n</persistent_mode>"


def test_a_stored_item_is_replayed_as_stored_when_the_tools_change(agent):
    history = [user("hi")]
    first = cpt.apply_codex_persistent_turn(req(history, [TERMINAL]), agent, now=T0)["input"]
    history += TOOL_ROUND
    # The terminal tool is gone mid-chat, then the hosted clock appears: nothing is re-rendered or re-sent.
    for tools, at in (([OTHER], 60), ([TERMINAL, HOSTED_CLOCK], 120), ([TERMINAL], 180)):
        later = cpt.apply_codex_persistent_turn(req(history, tools), agent, now=T0 + at)["input"]
        assert later[:len(first)] == first and len(dev_texts({"input": later})) == 2


def test_an_item_stored_with_the_old_wording_is_replayed_byte_for_byte(agent):
    history = [user("hi")]
    # What a build without this rule stored: the catalog sentence as it came.
    old = cpt.apply_codex_persistent_turn(req(history, [TERMINAL, HOSTED_CLOCK]), agent, now=T0)["input"]
    assert CLOCK in dev_texts({"input": old})[1]
    stored = agent._session_db.state_meta.rows[cpt.META_PREFIX + "s1"]
    history += TOOL_ROUND
    after_restart = rebuilt(agent)
    replayed = cpt.apply_codex_persistent_turn(req(history, [TERMINAL]), after_restart, now=T0 + 600)["input"]
    assert replayed[:len(old)] == old and len(dev_texts({"input": replayed})) == 2
    assert agent._session_db.state_meta.rows[cpt.META_PREFIX + "s1"] == stored
    # The next turn's budget is a new item: it is rendered for the request it is first sent in.
    after_restart._current_turn_id = "turn-2"
    history += [{"role": "assistant", "content": [{"type": "output_text", "text": "ok"}]}, user("next")]
    turn_two = cpt.apply_codex_persistent_turn(req(history, [TERMINAL]), after_restart, now=T0 + 900)["input"]
    assert turn_two[:len(replayed)] == replayed
    assert DATE in dev_texts({"input": turn_two})[-1] and CLOCK in dev_texts({"input": turn_two})[1]


def test_restart_replays_the_reworded_item_identically(agent):
    history = [user("hi")]
    first = cpt.apply_codex_persistent_turn(req(history, [TERMINAL]), agent, now=T0)["input"]
    history += TOOL_ROUND
    for tools in ([TERMINAL], [OTHER]):
        again = cpt.apply_codex_persistent_turn(req(history, tools), rebuilt(agent), now=T0 + 3600)["input"]
        assert again[:len(first)] == first and len(dev_texts({"input": again})) == 2


def test_a_renewal_follows_the_same_rule(monkeypatch):
    budget = dict(BUDGET, deadline_template="The task deadline is {{ deadline }}. Use clock.curr_time to see what is left.")
    agent = _agent(monkeypatch, budget)
    history = [user("hi")]
    first = cpt.apply_codex_persistent_turn(req(history, [TERMINAL]), agent, now=T0)["input"]
    history += TOOL_ROUND
    renewed = cpt.apply_codex_persistent_turn(req(history, [TERMINAL]), agent, now=T0 + 43200)["input"]
    assert renewed[:len(first)] == first
    assert dev_texts({"input": renewed})[-1] == (
        f"<developer_instructions>The task deadline is {cpt.format_deadline(T0 + 43200 + 86400)}."
        " Use `date -u` to see what is left. This replaces the previous task deadline.</developer_instructions>")
    # Renewed again without a terminal: the deadline is restated, the clock sentence is not.
    last = cpt.apply_codex_persistent_turn(req(history, [OTHER]), agent, now=T0 + 86400)["input"]
    assert last[:len(renewed)] == renewed
    assert dev_texts({"input": last})[-1] == (
        f"<developer_instructions>The task deadline is {cpt.format_deadline(T0 + 86400 + 86400)}."
        " This replaces the previous task deadline.</developer_instructions>")


UP_NEXT = "Call `update_up_next` before sleep. Use `functions.send_message_to_user_async` when available."


def test_codex_app_tools_the_request_lacks_are_called_off_once(monkeypatch):
    agent = _agent(monkeypatch, instructions=UP_NEXT)
    first = cpt.apply_codex_persistent_turn(req([user("hi")], [OTHER, TERMINAL]), agent, now=T0)
    mode = dev_texts(first)[0]
    assert UP_NEXT in mode and mode.endswith(cpt.PERSISTENT_CLOSE)
    assert "no `update_up_next` or `send_message_to_user_async` tool" in mode and "run `sleep`" in mode
    # A restart and a changed tool list replay the stored text, so the cached prefix holds.
    again = cpt.apply_codex_persistent_turn(req([user("hi"), *TOOL_ROUND], [OTHER]), rebuilt(agent), now=T0 + 60)
    assert again["input"][:len(first["input"])] == first["input"]


def test_mode_text_that_names_no_missing_tool_is_sent_as_is(agent):
    sent = cpt.apply_codex_persistent_turn(req([user("hi")], [TERMINAL]), agent, now=T0)
    assert dev_texts(sent)[0] == f"{cpt.PERSISTENT_OPEN}\nCatalog persistent text.\n{cpt.PERSISTENT_CLOSE}"
