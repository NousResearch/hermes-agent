"""Accessibility-tree helpers that browser_exec adds to browser-harness: ``read_tree()``, ``click_ref()``,
``fill_ref()``.

The page as text, one line per element (``role "name" [ref=N]``), where ``N`` is Chrome's backend DOM
node id, so a ref stays valid across browser_exec calls for as long as the element lives. Re-reading the
same page prints only the lines that changed, and an action on a ref that cannot work raises with the
reason (gone, no layout box, covered by an overlay) instead of clicking blind. Inspired by Perplexity's
Agent API browser tool (``browser_read_tree`` / ``browser_click_ref``, Dec 2026), which measured a
text-tree-with-refs harness 8.6-24 points above screenshot harnesses on BU Bench V2.1.

Like ``browser_use_shot``, this file is loaded by path inside the harness process (no Hermes checkout on
its ``sys.path``), so it imports nothing from Hermes and reaches the browser only through the harness's
helpers module, looked up at call time so a wrapped ``cdp`` (target tracking) is the one used.
"""

from __future__ import annotations

import contextlib
import difflib
import json
import os
from typing import Any

#: Roles a script acts on: these lines carry a ``[ref=N]``.
ACTION_ROLES = frozenset({
    "link", "button", "textbox", "searchbox", "combobox", "checkbox", "radio", "menuitem", "menuitemcheckbox",
    "menuitemradio", "tab", "option", "switch", "slider", "spinbutton", "listbox", "treeitem",
})
#: Landmarks kept by the default (interactive) filter for orientation.
_LANDMARKS = frozenset({"heading", "RootWebArea", "dialog", "alert", "alertdialog"})
#: Structure and text the ``filter="all"`` view adds.
_CONTENT = frozenset({
    "img", "table", "row", "cell", "columnheader", "rowheader", "listitem", "StaticText", "paragraph",
    "navigation", "main", "form", "list",
})
#: Containers shown even without a name (``filter="all"``), so their children read as a group.
_UNNAMED_OK = frozenset({"RootWebArea", "dialog", "table", "row", "list", "form"})
_STATES = ("checked", "selected", "expanded", "pressed")
_NAME_CAP = 120
_STATE_FILE = ".hermes_read_tree_{name}.json"


def _value(node: dict, key: str) -> Any:
    return (node.get(key) or {}).get("value")


def _line(node: dict, role: str, name: str) -> str:
    bits = [role]
    if name:
        bits.append(f'"{name[:_NAME_CAP]}{"…" if len(name) > _NAME_CAP else ""}"')
    value = _value(node, "value")
    if value not in (None, ""):
        bits.append(f"value={str(value)[:80]!r}")
    for prop in node.get("properties") or []:
        pname, pval = prop.get("name"), (prop.get("value") or {}).get("value")
        if pname in _STATES and pval not in (None, False, "false"):
            bits.append(f"{pname}={pval}")
        elif pname == "disabled" and pval:
            bits.append("disabled")
        elif pname == "level" and role == "heading":
            bits.append(f"h{pval}")
    if node.get("backendDOMNodeId") and role in ACTION_ROLES:
        bits.append(f"[ref={node['backendDOMNodeId']}]")
    return " ".join(bits)


def tree_lines(nodes: list[dict], interactive: bool = True) -> list[str]:
    """Render ``Accessibility.getFullAXTree`` nodes as text lines (indented by nesting when not
    ``interactive``). Ignored nodes, unnamed decoration, and text inside a control (already its name or
    value) are left out."""
    by_id = {n.get("nodeId"): n for n in nodes}
    shown_roles = ACTION_ROLES | _LANDMARKS | (frozenset() if interactive else _CONTENT)
    out: list[str] = []
    root = next((n for n in nodes if not n.get("parentId")), None)
    # Iterative walk (deep pages blow the recursion limit): (node, depth, parent is a control).
    stack = [(root, 0, False)] if root else []
    while stack:
        node, depth, in_control = stack.pop()
        role = str(_value(node, "role") or "")
        name = " ".join(str(_value(node, "name") or "").split())
        shown = not node.get("ignored") and role in shown_roles
        if (role == "StaticText" and (not name or in_control)) or (
                shown and not name and role not in ACTION_ROLES and role not in _UNNAMED_OK):
            shown = False
        if shown:
            out.append("  " * depth + _line(node, role, name))
        child_depth = depth + (1 if shown and not interactive else 0)
        children = [by_id[c] for c in node.get("childIds") or [] if c in by_id]
        stack.extend((c, child_depth, in_control or role in ACTION_ROLES) for c in reversed(children))
    return out


def tree_diff(old: list[str], new: list[str]) -> str:
    """What changed between two reads of one page, by ordered line sequence (a moved row or one more copy of
    a repeated line counts): added lines with ``+``, removed with ``-``."""
    added: list[str] = []
    removed: list[str] = []
    unchanged = 0
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if op == "equal":
            unchanged += i2 - i1
            continue
        removed.extend(old[i1:i2])
        added.extend(new[j1:j2])
    if not added and not removed:
        return (f"(unchanged since the last read_tree() of this page: {len(new)} lines; "
                "read_tree(full=True) prints them)")
    head = (f"(changes since the last read_tree() of this page; {unchanged} lines unchanged; "
            "read_tree(full=True) prints all)")
    return "\n".join([head] + ["+ " + line for line in added] + ["- " + line.strip() for line in removed])


def _state_path() -> str:
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in os.environ.get("BU_NAME", "default"))
    return os.path.join(os.environ.get("BH_AGENT_WORKSPACE") or os.getcwd(), _STATE_FILE.format(name=name))


def _swap_last_read(key: str, lines: list[str]):
    """Return the previous read of ``key`` and store ``lines`` in its place (one page per session)."""
    path = _state_path()
    try:
        with open(path, encoding="utf-8-sig") as f:
            prev = json.load(f)
    except (OSError, ValueError):
        prev = {}
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({key: lines}, f)
    except OSError:
        pass
    return prev.get(key) if isinstance(prev, dict) else None


def make_helpers(h: Any) -> dict[str, Any]:
    """The three helpers, bound to the harness helpers module ``h`` (``cdp``, ``page_info``,
    ``click_at_xy`` are looked up on it per call)."""

    def read_tree(filter="interactive", full=False):
        """The page as text lines `role "name" [ref=N]`. filter='interactive' (default) lists controls,
        links and headings; 'all' adds text, lists and tables, indented by nesting. Re-reading the same
        page returns only the lines that changed; full=True returns everything. Frames are not included."""
        # Lightpanda and some remotes have no enable; getFullAXTree still answers.
        with contextlib.suppress(RuntimeError, OSError):
            h.cdp("Accessibility.enable")
        nodes = h.cdp("Accessibility.getFullAXTree").get("nodes") or []
        lines = tree_lines(nodes, interactive=filter != "all")
        key = f"{filter}|{(h.page_info() or {}).get('url', '')}"
        previous = _swap_last_read(key, lines)
        if full or previous is None:
            return "\n".join(lines)
        return tree_diff(previous, lines)

    def _box_center(ref):
        try:
            h.cdp("DOM.scrollIntoViewIfNeeded", backendNodeId=int(ref))
        except RuntimeError as e:
            raise RuntimeError(f"ref={ref} is gone (the page changed or navigated): call read_tree() again ({e})") from None
        try:
            quad = h.cdp("DOM.getBoxModel", backendNodeId=int(ref))["model"]["content"]
        except (RuntimeError, KeyError):
            raise RuntimeError(f"ref={ref} has no layout box (hidden, display:none or zero-size)") from None
        xs, ys = quad[0::2], quad[1::2]
        return (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2

    def _covering_element(ref, x, y):
        """The element on top at (x, y) when it is neither the target nor inside/around it, else ''."""
        try:
            hit = h.cdp("DOM.getNodeForLocation", x=int(x), y=int(y), includeUserAgentShadowDOM=True)
            hit_id = hit.get("backendNodeId")
            if not hit_id or hit_id == int(ref):
                return ""
            target = h.cdp("DOM.resolveNode", backendNodeId=int(ref))["object"]["objectId"]
            top = h.cdp("DOM.resolveNode", backendNodeId=hit_id)["object"]["objectId"]
            res = h.cdp("Runtime.callFunctionOn", objectId=target, arguments=[{"objectId": top}],
                        returnByValue=True, functionDeclaration=_DESCRIBE_COVER_JS)
            return str((res.get("result") or {}).get("value") or "")
        except (RuntimeError, KeyError, TypeError):
            return ""  # no hit-test on this browser: click and let the page decide

    def click_ref(ref, force=False):
        """Click the element read_tree() listed as [ref=N]. Raises with the reason when it cannot
        (gone, no layout box, covered by another element; force=True clicks the covered spot anyway)."""
        x, y = _box_center(ref)
        cover = "" if force else _covering_element(ref, x, y)
        if cover:
            raise RuntimeError(f"ref={ref} is covered by <{cover[:80]}> at ({int(x)},{int(y)}): close that overlay or "
                               "scroll first (click_ref(ref, force=True) clicks whatever is on top)")
        h.click_at_xy(x, y)
        return {"clicked": int(ref), "x": int(x), "y": int(y)}

    def fill_ref(ref, text):
        """Replace the contents of the text field read_tree() listed as [ref=N] (fires input + change)."""
        _box_center(ref)
        obj = h.cdp("DOM.resolveNode", backendNodeId=int(ref))["object"]["objectId"]
        res = h.cdp("Runtime.callFunctionOn", objectId=obj, arguments=[{"value": str(text)}], returnByValue=True,
                    functionDeclaration=_FILL_JS)
        outcome = (res.get("result") or {}).get("value")
        if outcome != "ok":
            raise RuntimeError(f"ref={ref}: {outcome or 'fill failed'}")
        return {"filled": int(ref)}

    return {"read_tree": read_tree, "click_ref": click_ref, "fill_ref": fill_ref}


# Containment walks out of shadow roots (``parentNode`` or the root's ``host``): a control whose hit test lands
# on its own shadow content is not covered, nor is an input under its own <label>.
_DESCRIBE_COVER_JS = (
    "function(t){const inside=(a,b)=>{for(let n=a;n;n=n.parentNode||n.host)if(n===b)return true;return false};"
    "if(inside(t,this)||inside(this,t))return '';const l=t.closest&&t.closest('label');"
    "if(l&&l.control===this)return '';"
    "const c=typeof t.className==='string'&&t.className.trim()?'.'+t.className.trim().split(/\\s+/).join('.'):'';"
    "return (t.tagName||'').toLowerCase()+(t.id?'#'+t.id:'')+c}"
)
# The native value setter, so framework-managed inputs (React, Vue) see the change; composed events reach a
# listener on a shadow host or the document.
_FILL_JS = (
    "function(v){this.focus();const d=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(this),'value');"
    "if(!d||!d.set){if(this.isContentEditable){this.textContent=v;"
    "this.dispatchEvent(new InputEvent('input',{bubbles:true,composed:true}));return 'ok'}return 'not a text field'}"
    "d.set.call(this,v);this.dispatchEvent(new Event('input',{bubbles:true,composed:true}));"
    "this.dispatchEvent(new Event('change',{bubbles:true,composed:true}));return 'ok'}"
)


def install(helpers: Any) -> None:
    """Add the helpers to ``browser_harness.helpers`` before ``browser_harness.run`` star-imports it. A
    same-named function the agent defined in its workspace ``agent_helpers.py`` (already loaded) wins."""
    for name, fn in make_helpers(helpers).items():
        if not hasattr(helpers, name):
            setattr(helpers, name, fn)
