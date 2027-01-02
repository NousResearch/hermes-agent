"""A model that refused content is not asked again while that content is in the conversation (#176778).

Real agents, a real store and local model servers: the gateway drops its cached agent after a fallback
turn, so every turn here (unless stated) is a fresh agent over history reloaded from the store. Each test
runs on the history as a CLI resume loads it and as the gateway rebuilds it, which keeps fewer fields.
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from gateway.run import _build_gateway_agent_history
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence_assembly import open_persistence, profile_scope
from run_agent import AIAgent

SESSION = "refused-route"
TRIGGER = "REFUSE-ME"


class _Models:
    """OpenAI-compatible servers, one per model; those in ``refusing`` refuse any request holding TRIGGER."""

    def __init__(self, names, refusing, refusal):
        self.asked: list[str] = []
        self.bodies: list[str] = []
        self.down: set[str] = set()  # answer 503
        self.servers = [ThreadingHTTPServer(("127.0.0.1", 0), self._handler(n, n in refusing, refusal)) for n in names]
        for server in self.servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
        self.routes = [
            {"provider": "custom", "model": n, "base_url": f"http://127.0.0.1:{s.server_port}/v1",
             "api_key": "x", "api_mode": "chat_completions"} for n, s in zip(names, self.servers)]

    def close(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()

    def _handler(self, name, refuses, refusal):
        models = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def _json(self, payload, status=200):
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._json({"data": [{"id": name, "object": "model", "context_length": 400000}]})

            def do_POST(self):
                body = self.rfile.read(int(self.headers["content-length"])).decode()
                request = json.loads(body)
                if name in models.down:
                    return self._json({"error": {"message": "overloaded"}}, 503)
                if not request.get("stream"):  # auxiliary call (session title)
                    message = {"role": "assistant", "content": "ok"}
                    return self._json({"id": "x", "object": "chat.completion", "created": 1, "model": name,
                                       "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]})
                models.asked.append(name)
                models.bodies.append(body)
                refused = refuses and TRIGGER in json.dumps(request["messages"])
                policy = {"error": {"message": "Content Exists Risk", "type": "invalid_request_error"}}
                if refused and refusal == "http_400":
                    return self._json(policy, 400)

                def chunk(delta, finish=None):
                    return {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": name,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if not refused:
                    events = [chunk({"role": "assistant", "content": f"answer from {name}"}), chunk({}, "stop")]
                elif refusal == "cut_stream":
                    events = [chunk({"role": "assistant", "content": "Partial "}), policy]
                else:
                    events = [chunk({"role": "assistant", "content": ""}), chunk({}, "content_filter")]
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.end_headers()
                for event in events:
                    self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        return Handler


@pytest.fixture(params=["stored", "gateway"])
def chat(tmp_path, request):
    """``start(names, refusing=..., refusal=...)`` gives a chat whose first model is the primary."""
    opened = []

    def start(names=("primary", "fallback"), refusing=("primary",), refusal="content_filter"):
        chat = _Chat(_Models(names, refusing, refusal), open_persistence(profile_scope(home=tmp_path)),
                     gateway=request.param == "gateway")
        opened.append(chat)
        return chat

    yield start
    for chat in opened:
        chat.models.close()
        chat.db.close()


class _Chat:
    def __init__(self, models, db, gateway):
        self.models, self.db, self.gateway, self.notices = models, db, gateway, []

    def agent(self, routes=None):
        primary, *fallbacks = routes or self.models.routes
        return AIAgent(
            **primary, fallback_model=fallbacks, enabled_toolsets=[], quiet_mode=True, skip_context_files=True,
            skip_memory=True, session_db=self.db, persistence=self.db, session_id=SESSION,
            stream_delta_callback=lambda *_a: None,
            status_callback=lambda kind, text, *a, **k: self.notices.append(str(text)))

    def history(self):
        if not self.gateway:
            return [m.as_openai_message() for m in self.db.messages.read_conversation(SESSION)]
        rows = self.db.messages.read_conversation(SESSION, ConversationRequest(repair_alternation=True))
        return _build_gateway_agent_history([m.as_openai_message() for m in rows])[0]

    def resent(self):
        """The conversation as an API client sends it back: the visible text, without Hermes' own fields."""
        return [{"role": m["role"], "content": m["content"]} for m in self.history()
                if m["role"] in ("user", "assistant") and m["content"]]

    def say(self, text, agent=None, routes=None, history=None, **turn):
        """Send one message; return the models asked, in order."""
        self.models.asked.clear()
        history = self.history() if history is None else history
        agent = agent or self.agent(routes)
        agent.run_conversation(text, conversation_history=history, **turn)
        return list(self.models.asked)


@pytest.mark.parametrize("refusal", ["content_filter", "http_400", "cut_stream"])
def test_later_turns_skip_the_primary_that_refused(chat, refusal, caplog):
    c = chat(refusal=refusal)
    assert c.say(f"please {TRIGGER}") == ["primary", "fallback"]
    # The cut stream has its own recovery path; make sure this case went through it.
    assert ("Content filter terminated the stream" in caplog.text) is (refusal == "cut_stream")
    assert c.say("hi") == ["fallback"]
    assert c.say("thanks") == ["fallback"]


def test_a_long_lived_agent_skips_the_primary_too(chat):
    c = chat()
    agent = c.agent()
    assert c.say(f"please {TRIGGER}", agent) == ["primary", "fallback"]
    assert c.say("hi", agent) == ["fallback"]
    assert c.say("thanks", agent) == ["fallback"]


def test_every_model_that_refused_is_skipped(chat):
    c = chat(names=("primary", "second", "third"), refusing=("primary", "second"))
    assert c.say(f"please {TRIGGER}") == ["primary", "second", "third"]
    assert c.say("hi") == ["third"]


def test_a_long_lived_agent_can_go_back_to_an_earlier_fallback(chat):
    """Skipping the primary must not leave the chain at its end: a fallback that failed one turn is tried again."""
    c = chat(names=("primary", "second", "third"))
    agent = c.agent()
    agent._api_max_retries = 1
    assert c.say(f"please {TRIGGER}", agent) == ["primary", "second"]
    c.models.down = {"second"}
    assert c.say("hi", agent)[-1] == "third"
    c.models.down = {"third"}
    assert c.say("still there?", agent)[-1] == "second"


def test_the_switch_is_announced_once(chat):
    c = chat()
    c.say(f"please {TRIGGER}")
    assert len([n for n in c.notices if "Model fallback" in n]) == 1
    c.say("hi")
    c.say("thanks")
    assert len([n for n in c.notices if "Model fallback" in n]) == 1


def test_a_switch_made_on_a_background_turn_is_announced_on_the_next_user_turn(chat):
    c = chat()
    c.say(f"job output {TRIGGER}", persist_user_display_kind="process_complete")
    assert not [n for n in c.notices if "Model fallback" in n]
    assert c.say("job done", persist_user_display_kind="process_complete") == ["fallback"]
    assert not [n for n in c.notices if "Model fallback" in n]
    assert c.say("hi") == ["fallback"]
    assert c.say("thanks") == ["fallback"]
    assert len([n for n in c.notices if "Model fallback" in n]) == 1


def test_the_primary_stays_skipped_when_the_refused_turn_follows_an_unanswered_one(chat):
    """The gateway merges the two user rows into one."""
    c = chat()
    c.say("hello")
    c.db.messages.append(SESSION, NewMessage.from_live({"role": "user", "content": "never answered"}))
    c.say(f"please {TRIGGER}")
    assert c.say("hi") == ["fallback"]


def test_undoing_the_refused_turn_brings_the_primary_back(chat):
    c = chat()
    assert c.say("hello") == ["primary"]
    c.say(f"please {TRIGGER}")
    c.db.messages.rewind_user_turn(SESSION, -1)
    assert TRIGGER not in json.dumps(c.history())
    assert c.say("hi") == ["primary"]


def test_compacting_the_refused_turn_away_brings_the_primary_back(chat):
    c = chat()
    c.say(f"please {TRIGGER}")
    summary = [{"role": "user", "content": "summary of earlier work"}, {"role": "assistant", "content": "understood"}]
    c.db.messages.compact(SESSION, [NewMessage.from_live(m) for m in summary])
    assert TRIGGER not in json.dumps(c.history())
    assert c.say("hi") == ["primary"]


def _api_agent(c):
    agent = c.agent()
    agent.platform = "api_server"
    return agent


def test_an_api_client_that_resends_the_refused_turn_stays_on_the_fallback(chat):
    c = chat()
    assert c.say(f"please {TRIGGER}", _api_agent(c)) == ["primary", "fallback"]
    c.notices.clear()
    assert c.say("hi", _api_agent(c), history=c.resent()) == ["fallback"]
    assert c.say("thanks", _api_agent(c), history=c.resent()) == ["fallback"]
    assert not [n for n in c.notices if "Model fallback" in n]


def test_an_api_client_that_edited_the_refused_turn_away_gets_the_primary_back(chat):
    c = chat()
    c.say(f"please {TRIGGER}", _api_agent(c))
    edited = [{"role": "user", "content": "please"}, {"role": "assistant", "content": "sure"}]
    assert c.say("hi", _api_agent(c), history=edited) == ["primary"]


def test_an_api_client_that_leaves_the_tool_results_out_gets_the_primary_back(chat):
    """The refused text may have been in a tool result the client never sends back."""
    c = chat()
    c.say(f"please {TRIGGER}", _api_agent(c))
    marked = c.history()[0]
    c.db.messages.compact(SESSION, [NewMessage.from_live(m) for m in (
        {**marked, "content": "read the note"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": TRIGGER},
        {"role": "assistant", "content": "it says something"})])
    whole = [{k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "tool_call_id")} for m in c.history()]
    assert c.say("hi", _api_agent(c), history=c.resent()) == ["primary"]
    assert c.say("hi", _api_agent(c), history=whole) == ["fallback"]


def test_a_model_that_did_not_refuse_is_used_when_picked(chat):
    c = chat(names=("primary", "fallback", "picked"))
    c.say(f"please {TRIGGER}", routes=c.models.routes[:2])
    assert c.say("hi", routes=[c.models.routes[2], c.models.routes[1]]) == ["picked"]


def test_picking_the_model_that_refused_asks_it_again(chat):
    """``/model`` on a chat whose agent is live. A new refusal skips it again."""
    c = chat()
    agent = c.agent()
    c.say(f"please {TRIGGER}", agent)
    assert c.say("hi", agent) == ["fallback"]
    primary = c.models.routes[0]
    agent.switch_model(primary["model"], primary["provider"], api_key="x", base_url=primary["base_url"])
    c.notices.clear()
    assert c.say("are you back?", agent) == ["primary", "fallback"]
    assert len([n for n in c.notices if "Model fallback" in n]) == 1
    assert c.say("ok", agent) == ["fallback"]


def test_a_pick_saved_without_a_live_agent_asks_the_model_again(chat):
    from agent.refused_routes import forget_refusals
    c = chat()
    c.say(f"please {TRIGGER}")
    forget_refusals(c.db, SESSION, "fallback")
    assert c.say("hi") == ["fallback"]
    forget_refusals(c.db, SESSION, "primary")
    assert c.say("are you back?") == ["primary", "fallback"]
    assert c.say("ok") == ["fallback"]


def test_the_marker_is_never_sent_to_a_provider(chat):
    from agent.refused_routes import REFUSED_ROUTES_KEY
    c = chat()
    c.say(f"please {TRIGGER}")
    c.say("hi")
    assert any(REFUSED_ROUTES_KEY in (m.get("display_metadata") or {}) for m in c.history())
    assert not any(REFUSED_ROUTES_KEY in body for body in c.models.bodies)
