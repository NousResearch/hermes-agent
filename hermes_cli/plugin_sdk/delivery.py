"""Delivery rules shared by synchronous, asynchronous and held plugin hooks."""

import logging
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from hermes_sdk.hooks import Hook

logger = logging.getLogger("hermes_cli.plugins")


class UninspectableEvent(ValueError):
    """Hermes could not build a hook's event, so the plugin never saw it. The text is the same on every
    call, because repeated failures are logged once per message."""


on_event_delivered: ContextVar[Callable[[], None] | None] = ContextVar("on_event_delivered", default=None)
"""Called once the plugin has its event. Until then the time spent is Hermes's, not the plugin's."""


asked_args: ContextVar[list[Any] | None] = ContextVar("asked_args", default=None)
"""Set to a list by the approval path. The first native ``pre_tool_call`` callback that asks for approval leaves
a copy of the arguments there as they were when it returned: later callbacks can change the shared dict again."""


def event_delivered() -> None:
    report = on_event_delivered.get()
    if report is not None:
        report()


@dataclass(frozen=True, slots=True, eq=False)
class SdkCallback:
    callback: Callable
    hook: "Hook"
    hold_stream: bool = False

    def __call__(self, **kwargs: Any) -> Any:
        # Project before the host wire turns live provider and gateway objects into opaque values.
        if self.hook.name in _PRICED:
            from .facts import event_cost

            kwargs = {**kwargs, "cost": event_cost(kwargs)}
        if self.hook.name == "post_api_request" and not isinstance(kwargs.get("assistant_message"), dict):
            from .facts import readable_reasoning

            kwargs = {**kwargs, "assistant_reasoning": readable_reasoning(kwargs.get("assistant_message"))}
        try:
            event = self.hook.snapshot(kwargs)
        except (TypeError, ValueError) as exc:
            raise UninspectableEvent(str(exc)) from exc
        answer = self.callback(event, str(kwargs.get("session_id") or ""))
        if isinstance(answer, dict) and "uninspectable" in answer:  # the plugin host could not rebuild the event
            raise UninspectableEvent(answer["uninspectable"])
        return answer


_PRICED = frozenset({"post_api_request", "post_auxiliary_call"})

_TRANSFORM_FIELDS = MappingProxyType({
    "transform_llm_output": "response_text",
    "transform_tool_result": "result",
    "transform_terminal_output": "output",
})


_WITHHELD = MappingProxyType({
    "transform_llm_output": "This reply",
    "transform_tool_result": "The tool ran, but its result",
    "transform_terminal_output": "The output of this command",
})


def _is_edit(answer: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(answer, dict) and answer.get("action") == "modify" and isinstance(answer.get("args"), dict)


def _rebound(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Whether a key was set or removed. Nested edits already reach the caller through shared values."""
    return before.keys() != after.keys() or any(after[key] is not value for key, value in before.items())


class Delivery:
    """One emission. All-native lists retain their existing first-result and merge rules.

    It finishes with the callbacks it started with. During a plugin reload, a callback that is no longer
    registered may belong to a plugin about to register again, so skipping it could bypass a veto.
    """

    def __init__(
        self,
        name: str,
        callbacks: Iterable[Callable],
        payload: dict[str, Any],
        *,
        held: bool = False,
    ) -> None:
        self.name = name
        self.callbacks = tuple(callbacks)
        self.payload = payload
        self.results: list[Any] = []
        self.field = _TRANSFORM_FIELDS.get(name)
        self.held = held
        self.withheld = False  # once set, the notice is final: no later transform sees or replaces it
        if held and not any(isinstance(cb, SdkCallback) and cb.hold_stream for cb in self.callbacks):
            self.field = None

    def calls(self) -> Iterator[tuple[Callable, dict[str, Any]]]:
        if self.field:
            for callback in self.callbacks:
                if not isinstance(callback, SdkCallback):
                    yield callback, self.payload
            # Native transforms all see the original. Their first usable answer feeds the SDK chain.
            for value in self.results:
                if isinstance(value, str) and (value or self.field != "response_text"):
                    self.payload = {**self.payload, self.field: value}
                    break
            for callback in self.callbacks:
                if self.withheld:
                    return
                if isinstance(callback, SdkCallback):
                    yield callback, self.payload
            return
        if self.name != "pre_tool_call":
            for callback in self.callbacks:
                yield callback, self.payload
            return
        yield from self._tool_calls()

    def _tool_calls(self) -> Iterator[tuple[Callable, dict[str, Any]]]:
        subscribers = [cb for cb in self.callbacks if isinstance(cb, SdkCallback)]
        caller_args = self.payload.get("args")
        for editor in subscribers:
            if editor.hook.phase == "edit":
                yield editor, self._typed()
        edited = bool(self.results)
        decisions = [cb for cb in subscribers if cb.hook.phase == "decide"]
        # A native hook may keep ``args`` and change it later. With an SDK edit or policy in the call it gets a
        # copy, and its edits are copied out again below, so nothing it kept is part of what is approved and run.
        isolate = isinstance(caller_args, dict) and any(cb.hook.phase != "observe" for cb in subscribers)
        if isolate and not self._detach():
            return
        # Native callbacks share one mutable, uncoerced ``args`` and may edit it in place, SDK plugins or not.
        # All of them see the same payload even when one returns an edit.
        shared = self.payload
        before = dict(shared["args"]) if isinstance(shared.get("args"), dict) else {}
        start = len(self.results)
        asked = asked_args.get()
        for callback in self.callbacks:
            if not isinstance(callback, SdkCallback):
                answered = len(self.results)
                yield callback, shared
                if asked == [] and any(isinstance(r, dict) and r.get("action") == "approve"
                                       for r in self.results[answered:]):
                    try:
                        asked.append(deepcopy(shared.get("args")))
                    except (Exception, SystemExit):
                        logger.exception("Cannot copy arguments for %s", self.name)
                        self.results.append({"action": "block", "message": "Cannot copy tool arguments"})
        if not subscribers:
            return
        in_place = not edited or _rebound(before, shared["args"])
        if isolate and not self._detach():
            return
        answers = self.results[start:]
        if isolate and in_place:
            # The caller's own dict is where an in-place edit lands when no SDK plugin is enabled. A returned
            # edit could not remove a key.
            for key in caller_args.keys() - self.payload["args"].keys():
                del caller_args[key]
            caller_args.update(self.payload["args"])
            self.payload = {**self.payload, "args": caller_args}
            self.results[:start] = [r for r in self.results[:start] if not _is_edit(r)]
        for answer in answers:
            self._apply_edit(answer)
        typed = self._typed()
        if (edited and not in_place) or ((edited or decisions) and typed is not self.payload):
            self.results.append({"action": "modify", "args": typed["args"]})  # run what the policies judge
        self.payload = typed
        for observer in subscribers:
            if observer.hook.phase == "observe":
                yield observer, self.payload
        if (edited or decisions) and self._validate():
            for decision in decisions:
                yield decision, self.payload

    def _detach(self) -> bool:
        """Copy the arguments and every returned edit away from the plugins; block the call if that fails."""
        try:
            args, edits = deepcopy((self.payload["args"], [r["args"] for r in self.results if _is_edit(r)]))
        except (Exception, SystemExit):
            logger.exception("Cannot isolate arguments for %s", self.name)
            self.results.append({"action": "block", "message": "Cannot isolate tool arguments"})
            return False
        self.payload = {**self.payload, "args": args}
        copies = iter(edits)
        self.results[:] = [{"action": "modify", "args": next(copies)} if _is_edit(r) else r for r in self.results]
        return True

    def _typed(self) -> dict[str, Any]:
        """The payload SDK subscribers see: ``args`` coerced to the tool's schema, the native dict untouched."""
        args = self.payload.get("args")
        if not isinstance(args, dict):
            return self.payload
        from tools.arg_coercion import coerce_tool_args

        repaired = coerce_tool_args(self.payload["tool_name"], args.copy())
        return self.payload if repaired == args else {**self.payload, "args": repaired}

    def _validate(self) -> bool:
        # A block without a message is not a veto to the caller, so the policies must still run.
        if any(
            isinstance(r, dict) and r.get("action") == "block" and isinstance(r.get("message"), str) and r["message"]
            for r in self.results
        ):
            return False
        from tools.arg_validation import check_tool_args
        from tools.registry import registry

        try:
            args = self.payload["args"]
            entry = registry.get_entry(self.payload["tool_name"])
            refusal, _, _ = check_tool_args(entry, args)
            if refusal:
                self.results.append({"action": "block", "message": refusal})
                return False
            if entry is not None and entry.validate_args is not None:
                entry.validate_args(deepcopy(args))
        except (TypeError, ValueError) as exc:
            self.results.append(
                {"action": "block", "message": f"Invalid final tool arguments: {exc}"}
            )
            return False
        except (Exception, SystemExit):
            logger.exception("Final argument validation failed for %s", self.payload.get("tool_name"))
            self.results.append({"action": "block", "message": "Tool argument validation failed"})
            return False
        return True

    def accept(self, callback: Callable, answer: Any) -> None:
        if answer is None or self.withheld:
            return
        if self.field and isinstance(callback, SdkCallback):
            if isinstance(answer, str) and (answer or self.field != "response_text"):
                self.payload = {**self.payload, self.field: answer}
                self.results[:] = [answer]
            return
        if self.name == "pre_tool_call" and isinstance(callback, SdkCallback):
            self._apply_edit(answer)
        self.results.append(answer)

    def refuse_uninspectable(self, callback: Callable, exc: BaseException, owner: str | None) -> None:
        """Stop the turn, or withhold the output, that an SDK plugin could have refused or rewritten but never
        saw. ``pre_tool_call`` blocks on any failure in the dispatcher, ``run_held_transforms`` settles a held
        reply itself, and other hooks only report it."""
        if not isinstance(callback, SdkCallback) or not isinstance(exc, UninspectableEvent):
            return
        plugin = f"plugin '{owner}'" if owner else "a plugin"
        if self.name == "pre_llm_call":
            self.results.append({
                "action": "block",
                "message": f"This turn was not started because {plugin} could not inspect it: {exc}",
            })
        elif self.name in _WITHHELD and not self.held:
            notice = f"{_WITHHELD[self.name]} was withheld because {plugin} could not inspect it: {exc}"
            if self.name == "transform_tool_result":
                from tools.registry import tool_error

                notice = tool_error(notice)
            self.results[:] = [notice]
            self.withheld = True

    def _apply_edit(self, answer: object) -> None:
        if _is_edit(answer):
            self.payload = {**self.payload, "args": {**self.payload.get("args", {}), **answer["args"]}}
