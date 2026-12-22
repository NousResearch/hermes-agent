"""Delivery rules shared by synchronous, asynchronous and held plugin hooks."""

import logging
from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hermes_sdk.hooks import Hook

logger = logging.getLogger("hermes_cli.plugins")


@dataclass(frozen=True, slots=True, eq=False)
class SdkCallback:
    callback: Callable
    hook: "Hook"
    hold_stream: bool = False

    @property
    def is_policy(self) -> bool:
        """Whether this subscriber can change or refuse the call; an observer only watches it."""
        return self.hook.phase != "observe"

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


class Delivery:
    """One emission. All-native lists retain their existing first-result and merge rules."""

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
        if held and not any(isinstance(cb, SdkCallback) and cb.hold_stream for cb in self.callbacks):
            self.field = None
        self.isolate_args = name == "pre_tool_call" and any(
            isinstance(cb, SdkCallback) and cb.is_policy for cb in self.callbacks
        )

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
                if isinstance(callback, SdkCallback):
                    yield callback, self.payload
            return
        if self.name != "pre_tool_call":
            yield from self._calls(self.callbacks)
            return
        subscribers = [cb for cb in self.callbacks if isinstance(cb, SdkCallback)]
        if subscribers and isinstance(args := self.payload.get("args"), dict):
            from tools.arg_coercion import coerce_tool_args

            repaired = coerce_tool_args(self.payload["tool_name"], args.copy())
            if repaired != args:
                self.payload = {**self.payload, "args": repaired}
                self.results.append({"action": "modify", "args": repaired})
        before_edits = len(self.results)
        for editor in subscribers:
            if editor.hook.phase == "edit":
                yield editor, self.payload
        edited = len(self.results) > before_edits
        native = (cb for cb in self.callbacks if not isinstance(cb, SdkCallback))
        start = len(self.results)
        yield from self._calls(native)
        if not subscribers:
            return
        for answer in self.results[start:]:
            self._apply_edit(answer)
        decisions = [cb for cb in subscribers if cb.hook.phase == "decide"]
        for observer in subscribers:
            if observer.hook.phase == "observe":
                yield observer, self.payload
        if (edited or decisions) and self._validate():
            for decision in decisions:
                yield decision, self.payload

    def _calls(self, callbacks: Iterable[Callable]) -> Iterator[tuple[Callable, dict[str, Any]]]:
        # Native pre-tool callbacks see the same inputs even when one returns an edit.
        payload = self.payload
        for callback in callbacks:
            if (
                not self.isolate_args
                or "args" not in payload
                or isinstance(callback, SdkCallback)
            ):
                yield callback, payload
                continue
            try:
                isolated = deepcopy(payload["args"])
            except (Exception, SystemExit):
                logger.exception("Cannot isolate arguments for %s", self.name)
                if self.name == "pre_tool_call":
                    self.results.append({"action": "block", "message": "Cannot isolate tool arguments"})
                return
            yield callback, {**payload, "args": isolated}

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
        if isinstance(answer, dict) and answer.get("action") == "modify" and isinstance(answer.get("args"), dict):
            self.payload = {**self.payload, "args": {**self.payload.get("args", {}), **answer["args"]}}
