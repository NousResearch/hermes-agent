import json
from dataclasses import dataclass, field
from typing import Any

from tools.computer_use.notebook import Notebook

_NAME_CHARS = 60
_DRAG_ENDS = ("from_element", "to_element")
_ROLES_WHOSE_LABEL_IS_NOT_THEIR_CONTENT = frozenset((
    "button", "pushbutton", "togglebutton", "menubutton", "switch", "checkbox", "radiobutton",
    "menuitem", "checkmenuitem", "radiomenuitem", "menubaritem", "tab", "pagetab", "tabitem", "link", "hyperlink"))


def _one_printable_line(text: str) -> str:
    line = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return line if len(line) <= _NAME_CHARS else line[:_NAME_CHARS] + "…"


def _label_is_safe_to_show(role: str) -> bool:
    return "".join(filter(str.isalpha, role.removeprefix("AX"))).lower() in _ROLES_WHOSE_LABEL_IS_NOT_THEIR_CONTENT


def _name(row: dict[str, Any]) -> str:
    role = _one_printable_line(row["role"])
    label = _one_printable_line(row["label"]) if _label_is_safe_to_show(row["role"]) else ""
    return " ".join(([json.dumps(label, ensure_ascii=False)] if label else []) + ([f"({role})"] if role else []))


def control_names(book: Any) -> dict[int, str]:
    return {row["index"]: name for row in book.elements if (name := _name(row))} if isinstance(book, Notebook) else {}


def _numbers_on_the_prompt(args: dict[str, Any]) -> tuple[str, ...]:
    if args.get("action") == "drag":
        return _DRAG_ENDS if all(args.get(k) is not None for k in _DRAG_ENDS) else ()
    return () if args.get("action") == "scroll" else ("element",)


def worded_for_prompt(args: dict[str, Any], names: dict[int, str]) -> dict[str, Any]:
    return {**args, **{k: f"{args[k]} {names[args[k]]}" for k in _numbers_on_the_prompt(args)
                       if type(args.get(k)) is int and args[k] in names}}


@dataclass(frozen=True)
class Shown:
    target: dict[str, int] | None = None
    names: dict[int, str] = field(default_factory=dict)

    def capture_the_answer_depends_on(self, args: dict[str, Any]) -> dict[str, int] | None:
        return self.target if worded_for_prompt(args, self.names) != args else None


def shown_controls(book: Any, session_id: str, epoch: int | None) -> Shown:
    if not session_id or not isinstance(book, Notebook) or book.owner != (session_id, epoch):
        return Shown()
    target_before_names = book.target
    return Shown(target_before_names, control_names(book)) if target_before_names else Shown()


def summarize_gesture(action: str, args: dict[str, Any]) -> str:
    button = "left" if action in ("right_click", "middle_click") else str(args.get("button") or "left").lower()
    held = args.get("modifiers")
    return ((f" with the {button} button" if button != "left" else "")
            + (f" holding {'+'.join(map(str, held))!r}" if held else ""))


def summarize_click(action: str, args: dict[str, Any], fg: str) -> str:
    where = (f" element #{args['element']}" if args.get("element") is not None
             else f" at {tuple(args['coordinate'])}" if args.get("coordinate") else "")
    if not where and args.get("bound_label"):
        where = f" named control {args['bound_label']!r} in window {args.get('window_id')}"
    return f"{action}{where}{summarize_gesture(action, args)}{fg}"
