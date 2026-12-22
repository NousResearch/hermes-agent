"""Delivery rules shared by synchronous, asynchronous and held plugin hooks."""

import logging
from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from hermes_sdk.hooks import Hook

logger = logging.getLogger("hermes_cli.plugins")


@dataclass(frozen=True, slots=True, eq=False)
class SdkCallback:
    callback: Callable
    hook: "Hook"
    hold_stream: bool = False

    def __call__(self, **kwargs: Any) -> Any:
        # Project before the host wire turns live provider and gateway objects into opaque values.
        from hermes_sdk.projection import UnrepresentableValue

        if self.hook.name in _PRICED:
            from .facts import event_cost

            kwargs = {**kwargs, "cost": event_cost(kwargs)}
        try:
            event = self.hook.snapshot(kwargs)
        except (UnrepresentableValue, TypeError):
            if self.hook.phase in ("edit", "observe"):
                return None
            raise
        return self.callback(event, str(kwargs.get("session_id") or ""))


_PRICED = frozenset({"post_api_request", "post_auxiliary_call"})

_TRANSFORM_FIELDS = MappingProxyType({
    "transform_llm_output": "response_text",
    "transform_tool_result": "result",
    "transform_terminal_output": "output",
})


def _is_edit(answer: object) -> TypeGuard[dict[str, Any]]:
    return isinstance(answer, dict) and answer.get("action") == "modify" and isinstance(answer.get("args"), dict)


def _rebound(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Whether a key was set or removed. Nested edits already reach the caller through shared values."""
    return before.keys() != after.keys() or any(after[key] is not value for key, value in before.items())


class Delivery:
    """One emission. All-native lists retain their existing first-result and merge rules."""

    def __init__(
        self,
        name: str,
        callbacks: Iterable[Callable],
        payload: dict[str, Any],
        *,
        held: bool = False,
        registered: Callable[[], Iterable[Callable]] | None = None,
    ) -> None:
        """``registered`` reads the live registrations: a callback its plugin has since removed is
        skipped. Without it the given callbacks all run (a held turn keeps its set across a reload)."""
        self.name = name
        self.registered = registered
        self.callbacks = tuple(callbacks)
        self.payload = payload
        self.results: list[Any] = []
        self.field = _TRANSFORM_FIELDS.get(name)
        if held and not any(isinstance(cb, SdkCallback) and cb.hold_stream for cb in self.callbacks):
            self.field = None

    def calls(self) -> Iterator[tuple[Callable, dict[str, Any]]]:
        # Checked just before each call: a plugin can unload while an earlier callback runs or is awaited.
        for callback, payload in self._ordered():
            if self._is_live(callback):
                yield callback, payload

    def _is_live(self, callback: Callable) -> bool:
        return self.registered is None or any(cb is callback for cb in self.registered())

    def _ordered(self) -> Iterator[tuple[Callable, dict[str, Any]]]:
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
        # Native callbacks share one mutable, uncoerced ``args`` and may edit it in place, SDK plugins or not.
        # All of them see the same payload even when one returns an edit.
        shared = self.payload
        before = dict(shared["args"]) if isinstance(shared.get("args"), dict) else {}
        start = len(self.results)
        for callback in self.callbacks:
            if not isinstance(callback, SdkCallback):
                yield callback, shared
        if not subscribers:
            return
        answers = self.results[start:]
        if isinstance(caller_args, dict) and shared["args"] is not caller_args and _rebound(before, shared["args"]):
            # Native hooks edited the SDK edits' copy in place: move all of it into the caller's own dict,
            # which is where an in-place edit lands when no SDK edit ran.
            caller_args.clear()
            caller_args.update(shared["args"])
            self.payload = {**shared, "args": caller_args}
            self.results[:start] = [r for r in self.results[:start] if not _is_edit(r)]
        for answer in answers:
            self._apply_edit(answer)
        decisions = [cb for cb in subscribers if cb.hook.phase == "decide" and self._is_live(cb)]
        typed = self._typed()
        if (edited or decisions) and typed is not self.payload:
            self.results.append({"action": "modify", "args": typed["args"]})  # run what the policies judge
        self.payload = typed
        for observer in subscribers:
            if observer.hook.phase == "observe":
                yield observer, self.payload
        if (edited or decisions) and self._validate():
            for decision in decisions:
                yield decision, self.payload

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
        if answer is None:
            return
        if self.field and isinstance(callback, SdkCallback):
            if isinstance(answer, str) and (answer or self.field != "response_text"):
                self.payload = {**self.payload, self.field: answer}
                self.results[:] = [answer]
            return
        if self.name == "pre_tool_call" and isinstance(callback, SdkCallback):
            self._apply_edit(answer)
        self.results.append(answer)

    def _apply_edit(self, answer: object) -> None:
        if _is_edit(answer):
            self.payload = {**self.payload, "args": {**self.payload.get("args", {}), **answer["args"]}}
