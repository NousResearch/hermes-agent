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

    def __call__(self, **kwargs: Any) -> Any:
        # Project before the host wire turns live provider and gateway objects into opaque values.
        from hermes_sdk.projection import UnrepresentableValue

        try:
            event = self.hook.snapshot(kwargs)
        except (UnrepresentableValue, TypeError):
            if self.hook.phase == "edit":
                return None
            raise
        return self.callback(event, str(kwargs.get("session_id") or ""))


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
        typed = tuple(cb for cb in self.callbacks if isinstance(cb, SdkCallback))
        # A non-holding subscriber must not change a native holder's first-winner rule.
        chain = any(cb.hold_stream for cb in typed) if held else bool(typed)
        self.field = _TRANSFORM_FIELDS.get(name) if chain else None
        self.policy = name == "pre_tool_call" and bool(typed)
        self.validated = False
        self.legacy_approval = False
        if self.policy:
            # A native callback can return either an edit or a verdict. Run it once,
            # after explicit edits and before the read-only decision subscribers.
            self.callbacks = tuple(sorted(self.callbacks, key=_phase))

    def calls(self) -> Iterator[tuple[Callable, dict[str, Any]]]:
        for callback in self.callbacks:
            if self.policy and _phase(callback) == 2 and not self._validate():
                return
            if (
                self.name in ("pre_tool_call", "on_tool_start")
                and "args" in self.payload
            ):
                try:
                    isolated = deepcopy(self.payload["args"])
                except (Exception, SystemExit):
                    logger.exception("Cannot isolate arguments for %s", self.name)
                    if self.name == "pre_tool_call":
                        self.results.append(
                            {
                                "action": "block",
                                "message": "Cannot isolate tool arguments",
                            }
                        )
                    return
                yield callback, {**self.payload, "args": isolated}
            else:
                yield callback, self.payload
        if self.policy and any(isinstance(r, dict) and r.get("action") == "modify" for r in self.results):
            self._validate()

    def _validate(self) -> bool:
        if self.validated:
            return True
        self.validated = True
        if any(
            isinstance(r, dict) and r.get("action") == "block" for r in self.results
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
        if self.field:
            if isinstance(answer, str) and (answer or self.field != "response_text"):
                self.payload = {**self.payload, self.field: answer}
                self.results[:] = [answer]
            return
        if self.policy and isinstance(answer, dict):
            if answer.get("action") == "approve" and not isinstance(
                callback, SdkCallback
            ):
                self.legacy_approval = True
            if answer.get("action") == "modify" and isinstance(
                answer.get("args"), dict
            ):
                if self.legacy_approval:
                    self.results.append(
                        {
                            "action": "block",
                            "message": "Tool arguments changed after approval was requested",
                        }
                    )
                    return
                answer = deepcopy(answer)
                self.payload = {
                    **self.payload,
                    "args": {**self.payload["args"], **answer["args"]},
                }
        self.results.append(answer)


def _phase(callback: Callable) -> int:
    if not isinstance(callback, SdkCallback):
        return 1
    return 0 if callback.hook.phase == "edit" else 2
