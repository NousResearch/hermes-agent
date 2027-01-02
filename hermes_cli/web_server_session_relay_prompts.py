"""Approval and clarify prompts for an older client on a relayed ``/api/ws`` socket.

The gateway opens a prompt with an ``approval.request`` / ``clarify.request`` event and takes the answer
through ``approval.respond`` / ``clarify.respond`` carrying ``prompt_id`` and ``execution_generation``.
A client older than that wire (Desktop before v0.23.0, a dashboard tab loaded before the update) only
answers the in-process dispatcher's server-to-client requests (``approval`` / ``clarify``, a response
frame or ``clarify.lock``), or, older still, sends ``approval.respond`` with just ``request_id``. Left
as is, the prompt is never shown and the turn waits out its timeout.

One :class:`OldPromptWire` per relayed socket translates both ways:

- every prompt event is remembered (``prompt_id`` -> session, generation, kind), so an answer that
  names only ``request_id`` gets the canonical fields filled in, on any socket;
- once the socket has shown it speaks the old wire (``mark_old``: the relay rewrote one of its old
  request shapes), a prompt event goes to the client as the matching server request, its ``*.settled``
  as ``request.cancel``, and the client's response frame or ``clarify.lock`` as the gateway's respond
  call. The gateway's replies to those calls are dropped here. A socket that never sent an old shape
  (a current client) gets every frame unchanged.
"""

from __future__ import annotations

import itertools
import json
import logging
from typing import Any

_log = logging.getLogger("hermes_cli.web_server")

_REQUEST_ID = "relay-prompt-"  # server requests minted here: relay-prompt-<prompt_id>
_ANSWER_ID = "relay-answer-"  # the gateway respond calls sent for them
_OPEN = {"approval.request": "approval", "clarify.request": "clarify"}
_SETTLED = {"approval.settled", "clarify.settled"}
_APPROVAL_FIELDS = ("command", "description", "choices", "timeout_s", "edit", "effect")


def _frame(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _dump(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False)


class OldPromptWire:
    def __init__(self) -> None:
        self.old = False
        #: prompt_id -> {"session_id", "execution_generation", "kind"} for every prompt still open.
        self._prompts: dict[str, dict[str, Any]] = {}
        #: prompt ids whose server request was sent to this client and not yet answered.
        self._asked: set[str] = set()
        self._ids = itertools.count(1)

    def mark_old(self) -> None:
        self.old = True

    # --- gateway -> client ------------------------------------------------------------------

    def to_client(self, text: str) -> str | None:
        """The frame to send the client for one gateway text frame, or None to drop it."""
        if _ANSWER_ID not in text and ".request" not in text and ".settled" not in text:
            return text  # the cheap test first: frames can be transcript-sized
        frame = _frame(text)
        if frame is None:
            return text
        if str(frame.get("id") or "").startswith(_ANSWER_ID) and "method" not in frame:
            if "error" in frame:
                _log.info("session relay: an older client's prompt answer was refused: %s", frame["error"])
            return None
        params = frame.get("params") if frame.get("method") == "event" else None
        if not isinstance(params, dict) or not isinstance(params.get("payload"), dict):
            return text
        kind, payload = _OPEN.get(str(params.get("type"))), params["payload"]
        prompt_id = payload.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            return text
        if kind is not None:
            generation = payload.get("execution_generation", params.get("execution_generation"))
            self._prompts[prompt_id] = {"session_id": params.get("session_id"), "execution_generation": generation,
                                        "kind": kind, "jobs": [job.get("index") for job in payload.get("jobs") or ()
                                                               if isinstance(job, dict)]}
            if not self.old:
                return text
            self._asked.add(prompt_id)
            return _dump(self._request(kind, params.get("session_id"), prompt_id, payload))
        if params.get("type") in _SETTLED:
            prompt = self._prompts.pop(prompt_id, None)
            if not self.old:
                return text
            if prompt_id not in self._asked:
                return None
            self._asked.discard(prompt_id)
            return _dump({"jsonrpc": "2.0", "method": "event", "params": {
                "type": "request.cancel", "session_id": params.get("session_id"),
                "payload": {"id": _REQUEST_ID + prompt_id, "method": (prompt or {}).get("kind") or
                            params["type"].split(".", 1)[0],
                            "reason": "timeout" if payload.get("reason") == "timeout" else "resolved"}}})
        return text

    @staticmethod
    def _request(kind: str, session_id: Any, prompt_id: str, payload: dict) -> dict:
        if kind == "approval":
            params = {"session_id": session_id, "request_id": prompt_id,
                      **{key: payload[key] for key in _APPROVAL_FIELDS if key in payload}}
        else:
            params = {"session_id": session_id, "questions": [{
                "qid": prompt_id, "question": payload.get("question", ""), "choices": payload.get("choices") or None,
                "multi_select": bool(payload.get("multi_select"))}]}
        return {"jsonrpc": "2.0", "id": _REQUEST_ID + prompt_id, "method": kind, "params": params}

    # --- client -> gateway ------------------------------------------------------------------

    def to_gateway(self, text: str) -> tuple[str | None, str | None]:
        """``(frame for the gateway or None, frame answered straight back to the client or None)``."""
        if _REQUEST_ID not in text and ".respond" not in text:
            return text, None
        frame = _frame(text)
        if frame is None:
            return text, None
        method, rid = frame.get("method"), frame.get("id")
        if method is None and isinstance(rid, str) and rid.startswith(_REQUEST_ID):
            return self._answer(rid[len(_REQUEST_ID):], frame), None
        params = frame.get("params")
        if not isinstance(params, dict):
            return text, None
        if method == "clarify.lock" and str(params.get("request_id") or "").startswith(_REQUEST_ID):
            prompt_id = str(params["request_id"])[len(_REQUEST_ID):]
            answer = self._respond(prompt_id, {"answer": _text(params.get("answer"))})
            reply = {"status": "ok", "remaining": []} if answer is not None else {"status": "expired"}
            return answer, _dump({"jsonrpc": "2.0", "id": rid, "result": reply})
        if method in {"approval.respond", "clarify.respond"} and "prompt_id" not in params:
            prompt = self._prompts.get(str(params.get("request_id") or ""))
            if prompt is not None:
                answer = (_approval(prompt, params) if method == "approval.respond"
                          else {"answer": _text(params.get("answer"))})
                return _dump({**frame, "params": {
                    "session_id": prompt["session_id"], "execution_generation": prompt["execution_generation"],
                    "prompt_id": params["request_id"], **answer}}), None
        return text, None

    def _answer(self, prompt_id: str, frame: dict) -> str | None:
        """The client's response frame to a server request minted here."""
        result = frame.get("result")
        if "error" in frame or not isinstance(result, dict):
            return None  # no handler / declined: the prompt stays open for other viewers, then times out
        prompt = self._prompts.get(prompt_id)
        if prompt is None or prompt["kind"] == "approval":
            return self._respond(prompt_id, _approval(prompt or {}, result))
        answers = result.get("answers")
        return self._respond(prompt_id, {"answer": _text(answers.get(prompt_id) if isinstance(answers, dict) else None)})

    def _respond(self, prompt_id: str, answer: dict) -> str | None:
        prompt = self._prompts.get(prompt_id)
        if prompt is None or prompt_id not in self._asked:
            return None  # already settled, or answered once (a clarify.lock and then its closing response)
        self._asked.discard(prompt_id)
        method = "approval.respond" if prompt["kind"] == "approval" else "clarify.respond"
        return _dump({"jsonrpc": "2.0", "id": f"{_ANSWER_ID}{next(self._ids)}", "method": method, "params": {
            "session_id": prompt["session_id"], "execution_generation": prompt["execution_generation"],
            "prompt_id": prompt_id, **answer}})


def _approval(prompt: dict, answer: dict) -> dict:
    """An older client's approval answer on the current wire. A batched schedule card is allowed with the
    jobs it keeps: the client's own ``include`` when it sends one, else every job the card listed (an
    older client shows no ticks, and the gateway refuses an allow of a job list that names none)."""
    choice = str(answer.get("choice") or "deny")
    include = answer.get("include") if isinstance(answer.get("include"), list) else prompt.get("jobs")
    return {"choice": choice, **({"include": include} if include and choice != "deny" else {})}


def _text(value: Any) -> str:
    """A clarify skip (null) is the empty answer; anything not a string is sent as its JSON."""
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
