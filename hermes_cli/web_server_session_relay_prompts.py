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

from collections import OrderedDict
import itertools
import json
import logging
from typing import Any

from hermes_constants import PROFILE_ID_RE, profile_name_for_home

_log = logging.getLogger("hermes_cli.web_server")

_REQUEST_ID = "relay-prompt-"  # server requests minted here: relay-prompt-<prompt_id>
_ANSWER_ID = "relay-answer-"  # the gateway respond calls sent for them
_OPEN = {"approval.request": "approval", "clarify.request": "clarify"}
_SETTLED = {"approval.settled", "clarify.settled"}
_APPROVAL_FIELDS = ("command", "description", "choices", "timeout_s", "edit", "effect")
_MAX_ADMISSION_PROFILES = 256


def _frame(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _dump(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False)


def _profile_selector(value: Any) -> str | None:
    """Resolve an authoritative profile home path or named selector to a routable profile name.

    Production admission receipts store the authority's filesystem home path in
    ``ref.profile_id``, whereas the gateway dispatcher's ``profile`` param expects
    a canonical named profile selector (``"default"`` or ``PROFILE_ID_RE``).
    Unrecognized paths return ``None`` (fail-closed, omitting ``profile``).
    """
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if "/" not in text and "\\" not in text:
        return text if text == "default" or PROFILE_ID_RE.match(text) else None
    resolved = profile_name_for_home(text)
    if resolved and (resolved == "default" or PROFILE_ID_RE.match(resolved)):
        return resolved
    return None


class OldPromptWire:
    def __init__(self) -> None:
        self.old = False
        #: prompt_id -> {"session_id", "execution_generation", "kind", "admission_id", "profile"} for open prompts.
        self._prompts: dict[str, dict[str, Any]] = {}
        #: server-minted admission_id -> canonical profile selector resolved from receipt ref.profile_id.
        self._admission_profiles: OrderedDict[str, str] = OrderedDict()
        #: prompt ids whose server request was sent to this client and not yet answered.
        self._asked: set[str] = set()
        self._ids = itertools.count(1)

    def mark_old(self) -> None:
        self.old = True

    def _record_receipt_profile(self, record: Any) -> None:
        if not isinstance(record, dict):
            return
        admission_id = record.get("admission_id")
        ref = record.get("ref")
        profile_id = ref.get("profile_id") if isinstance(ref, dict) else None
        selector = _profile_selector(profile_id)
        if isinstance(admission_id, str) and admission_id and selector:
            self._admission_profiles[admission_id] = selector
            self._admission_profiles.move_to_end(admission_id)
            while len(self._admission_profiles) > _MAX_ADMISSION_PROFILES:
                self._admission_profiles.popitem(last=False)

    def _record_admission_profiles(self, frame: dict[str, Any]) -> None:
        if "method" not in frame:
            result = frame.get("result")
            if isinstance(result, dict):
                self._record_receipt_profile(result)
                pending = result.get("pending")
                if isinstance(pending, list):
                    for row in pending:
                        self._record_receipt_profile(row)
        elif frame.get("method") == "event":
            params = frame.get("params")
            payload = params.get("payload") if isinstance(params, dict) else None
            pending = payload.get("pending") if isinstance(payload, dict) else None
            if isinstance(pending, list):
                for row in pending:
                    self._record_receipt_profile(row)

    def _prompt_profile(self, prompt: dict[str, Any]) -> str | None:
        profile = prompt.get("profile")
        if isinstance(profile, str) and profile:
            return profile
        admission_id = prompt.get("admission_id")
        if isinstance(admission_id, str) and admission_id:
            return self._admission_profiles.get(admission_id)
        return None

    # --- gateway -> client ------------------------------------------------------------------

    def to_client(self, text: str) -> str | None:
        """The frame to send the client for one gateway text frame, or None to drop it."""
        if (
            _ANSWER_ID not in text
            and ".request" not in text
            and ".settled" not in text
            and '"profile_id"' not in text
        ):
            return text  # the cheap test first: frames can be transcript-sized
        frame = _frame(text)
        if frame is None:
            return text
        if str(frame.get("id") or "").startswith(_ANSWER_ID) and "method" not in frame:
            if "error" in frame:
                _log.info("session relay: an older client's prompt answer was refused: %s", frame["error"])
            return None
        if '"profile_id"' in text:
            self._record_admission_profiles(frame)
        params = frame.get("params") if frame.get("method") == "event" else None
        if not isinstance(params, dict) or not isinstance(params.get("payload"), dict):
            return text
        kind, payload = _OPEN.get(str(params.get("type"))), params["payload"]
        prompt_id = payload.get("prompt_id")
        if not isinstance(prompt_id, str) or not prompt_id:
            return text
        if kind is not None:
            generation = payload.get("execution_generation", params.get("execution_generation"))
            session_id = params.get("session_id")
            admission_id = params.get("admission_id") or payload.get("admission_id")
            profile = _profile_selector(params.get("profile") or payload.get("profile"))
            if not profile:
                profile = (
                    self._admission_profiles.get(admission_id)
                    if isinstance(admission_id, str) and admission_id
                    else None
                )
            self._prompts[prompt_id] = {
                "session_id": session_id,
                "execution_generation": generation,
                "kind": kind,
                "admission_id": admission_id if isinstance(admission_id, str) and admission_id else None,
                "profile": profile,
            }
            if not self.old:
                return text
            self._asked.add(prompt_id)
            return _dump(self._request(kind, session_id, prompt_id, payload))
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
                            params["type"].split(".", 1)[0], "reason": "resolved"}}})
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
            answer = self._respond(prompt_id, {"answer": params.get("answer")})
            reply = {"status": "ok", "remaining": []} if answer is not None else {"status": "expired"}
            return answer, _dump({"jsonrpc": "2.0", "id": rid, "result": reply})
        if method in {"approval.respond", "clarify.respond"} and "prompt_id" not in params:
            prompt = self._prompts.get(str(params.get("request_id") or ""))
            if prompt is not None:
                answer = ({"choice": params.get("choice") or "deny"} if method == "approval.respond"
                          else {"answer": _text(params.get("answer"))})
                respond_params = {
                    "session_id": prompt["session_id"], "execution_generation": prompt["execution_generation"],
                    "prompt_id": params["request_id"], **answer}
                profile = _profile_selector(params.get("profile"))
                resolved_profile = profile or self._prompt_profile(prompt)
                if resolved_profile:
                    respond_params["profile"] = resolved_profile
                return _dump({**frame, "params": respond_params}), None
        return text, None

    def _answer(self, prompt_id: str, frame: dict) -> str | None:
        """The client's response frame to a server request minted here."""
        result = frame.get("result")
        if "error" in frame or not isinstance(result, dict):
            return None  # no handler / declined: the prompt stays open for other viewers, then times out
        prompt = self._prompts.get(prompt_id)
        if prompt is None or prompt["kind"] == "approval":
            return self._respond(prompt_id, {"choice": result.get("choice") or "deny"})
        answers = result.get("answers")
        return self._respond(prompt_id, {"answer": answers.get(prompt_id) if isinstance(answers, dict) else None})

    def _respond(self, prompt_id: str, answer: dict) -> str | None:
        prompt = self._prompts.get(prompt_id)
        if prompt is None or prompt_id not in self._asked:
            return None  # already settled, or answered once (a clarify.lock and then its closing response)
        self._asked.discard(prompt_id)
        method = "approval.respond" if prompt["kind"] == "approval" else "clarify.respond"
        key, value = next(iter(answer.items()))
        params: dict[str, Any] = {
            "session_id": prompt["session_id"], "execution_generation": prompt["execution_generation"],
            "prompt_id": prompt_id, key: _text(value)}
        profile = self._prompt_profile(prompt)
        if profile:
            params["profile"] = profile
        return _dump({"jsonrpc": "2.0", "id": f"{_ANSWER_ID}{next(self._ids)}", "method": method, "params": params})


def _text(value: Any) -> str:
    """A clarify skip (null) is the empty answer; anything not a string is sent as its JSON."""
    if value is None:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
