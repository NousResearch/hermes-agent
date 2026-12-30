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
import hashlib
import json
import os
import re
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


def _shown_value(value: Any) -> str:
    """A field's text, in a form Hermes's exact-match secret redaction still recognizes: never cut short, and a
    card number the page has grouped (``4111 1111 …``) only by its last digits."""
    text = str(value).replace("\n", " ")
    digits = re.sub(r"[ -]", "", text)
    if re.fullmatch(r"\d{13,19}", digits) and sum(
            sum(divmod(int(d) * 2, 10)) if i % 2 else int(d) for i, d in enumerate(reversed(digits))) % 10 == 0:
        return f"(card number ending {digits[-4:]})"
    return text if len(text) <= 80 else f"({len(text)} characters)"


def _line(node: dict, role: str, name: str) -> str:
    bits = [role]
    if name:
        bits.append(f'"{name[:_NAME_CAP]}{"…" if len(name) > _NAME_CAP else ""}"')
    value = _value(node, "value")
    if value not in (None, ""):
        bits.append(f"value='{_shown_value(value)}'")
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


_VALUE = re.compile(r" value='.*'")
_REF = re.compile(r"\[ref=(\d+)\]$")


def remember(lines: list[str]) -> list[list[str]]:
    """What the state file keeps of a read: per line a hash without its field value, and its ref. The file
    outlives the page, and a field may hold a card number or a one-time code, short enough to guess from a hash."""
    return [[hashlib.sha256(_VALUE.sub(" value", line).encode("utf-8", "replace")).hexdigest()[:16],
             (_REF.search(line) or ["", ""])[1]] for line in lines]


def tree_diff(old: list[list[str]], new: list[str]) -> str:
    """What changed since the ``remember``-ed read, by ordered line sequence (a moved row or one more copy of a
    repeated line counts): added lines with ``+``, removed ones by ref. Values are not remembered, so a field
    that has one is always listed (``=`` when the rest of its line is unchanged)."""
    rows = remember(new)
    listed: list[str] = []
    gone: list[str] = []
    removed = added = unchanged = 0
    matcher = difflib.SequenceMatcher(a=[r[0] for r in old], b=[r[0] for r in rows], autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "equal":
            unchanged += i2 - i1
            listed.extend("= " + line for line in new[j1:j2] if _VALUE.search(line))
            continue
        removed, added = removed + i2 - i1, added + j2 - j1
        gone.extend(ref for _, ref in old[i1:i2] if ref)
        listed.extend("+ " + line for line in new[j1:j2])
    note = "; = fields with a value" if any(line.startswith("= ") for line in listed) else ""
    if not added and not removed:
        head = f"(unchanged since the last read_tree() of this page: {len(new)} lines; read_tree(full=True) prints them{note})"
        return "\n".join([head, *listed])
    head = (f"(changes since the last read_tree() of this page; {unchanged} lines unchanged; "
            f"read_tree(full=True) prints all{note})")
    here = {ref for _, ref in rows}
    gone = [ref for ref in gone if ref not in here]
    tail = [f"- {removed} old lines" + (f", refs gone: {', '.join(gone)}" if gone else "")] if removed else []
    return "\n".join([head, *listed, *tail])


def _state_path() -> str:
    # BH_OWNER is the conversation: two of them can share a workspace and a browser name.
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in "-".join(
        (os.environ.get("BU_NAME") or "default", os.environ.get("BH_OWNER") or "default")))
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
            json.dump({key: remember(lines)}, f)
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
        # Hashed: a URL can carry a token.
        key = hashlib.sha256(f"{filter}|{(h.page_info() or {}).get('url', '')}".encode("utf-8", "replace")).hexdigest()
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

    def _call_on(ref, js, *arguments):
        obj = h.cdp("DOM.resolveNode", backendNodeId=int(ref))["object"]["objectId"]
        res = h.cdp("Runtime.callFunctionOn", objectId=obj, arguments=list(arguments), returnByValue=True,
                    functionDeclaration=js)
        return (res.get("result") or {}).get("value")

    def _covering_element(ref, x, y):
        """The element on top at (x, y) when it is neither the target nor inside/around it, else ''."""
        try:
            # The hit test takes document coordinates; the box and the click are in viewport ones.
            scroll_x, scroll_y = _call_on(ref, "function(){return [window.scrollX,window.scrollY]}")
            hit = h.cdp("DOM.getNodeForLocation", x=int(x + scroll_x), y=int(y + scroll_y),
                        includeUserAgentShadowDOM=True)
            hit_id = hit.get("backendNodeId")
            if not hit_id or hit_id == int(ref):
                return ""
            top = h.cdp("DOM.resolveNode", backendNodeId=hit_id)["object"]["objectId"]
            return str(_call_on(ref, _DESCRIBE_COVER_JS, {"objectId": top}) or "")
        except (RuntimeError, KeyError, TypeError):
            return ""  # no hit-test on this browser: click and let the page decide

    def click_ref(ref, force=False):
        """Click the element read_tree() listed as [ref=N]. Raises with the reason when it cannot
        (gone, no layout box, disabled, covered by another element; force=True clicks the spot anyway)."""
        x, y = _box_center(ref)
        if not force and _call_on(ref, "function(){return !!this.matches&&this.matches(':disabled')}"):
            raise RuntimeError(f"ref={ref} is disabled")
        cover = "" if force else _covering_element(ref, x, y)
        if cover:
            raise RuntimeError(f"ref={ref} is covered by <{cover[:80]}> at ({int(x)},{int(y)}): close that overlay or "
                               "scroll first (click_ref(ref, force=True) clicks whatever is on top)")
        h.click_at_xy(x, y)
        return {"clicked": int(ref), "x": int(x), "y": int(y)}

    def fill_ref(ref, text):
        """Replace the contents of the text field read_tree() listed as [ref=N], or pick a dropdown's option by
        its label or value (fires input + change). Raises when the field cannot take the text or did not keep it."""
        _box_center(ref)
        outcome = _call_on(ref, _FILL_JS, {"value": str(text)})
        if outcome != "ok":
            raise RuntimeError(f"ref={ref}: {outcome or 'fill failed'}")
        return {"filled": int(ref)}

    return {"read_tree": read_tree, "click_ref": click_ref, "fill_ref": fill_ref}


# Containment follows what is rendered: out of a <slot> to the component around it, and out of a shadow root to its
# host. A control under its own (slotted) content is not covered, nor is an input under its own <label>.
_DESCRIBE_COVER_JS = (
    "function(t){const up=n=>n.assignedSlot||n.parentNode||n.host;"
    "for(let n=t;n;n=up(n))if(n===this||(n.localName==='label'&&n.control===this))return '';"
    "for(let n=this;n;n=up(n))if(n===t)return '';"
    "const c=typeof t.className==='string'&&t.className.trim()?'.'+t.className.trim().split(/\\s+/).join('.'):'';"
    "return (t.tagName||'').toLowerCase()+(t.id?'#'+t.id:'')+c}"
)
# The native value setter, so framework-managed inputs (React, Vue) see the change; composed events reach a
# listener on a shadow host or the document. A page may reformat what it is given, so only an emptied or replaced
# field counts as a failed fill.
_FILL_JS = """function(v){
  const tag=this.localName, type=(this.type||'').toLowerCase();
  const fire=k=>this.dispatchEvent(new (k==='input'?InputEvent:Event)(k,{bubbles:true,composed:true}));
  if(this.matches&&this.matches(':disabled'))return 'this field is disabled';
  if(this.readOnly)return 'this field is read-only';
  if(tag==='select'){
    const open=[...this.options].filter(o=>!o.matches(':disabled')), label=o=>o.label.trim();
    const pick=open.find(o=>label(o)===v.trim())||open.find(o=>o.value===v);
    if(!pick)return 'no option '+JSON.stringify(v)+' to pick; options: '+open.slice(0,40).map(label).join(', ');
    this.focus();pick.selected=true;
  }else if(tag==='textarea'||(tag==='input'&&!/^(checkbox|radio|button|submit|reset|image|file|hidden)$/.test(type))){
    const set=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(this),'value').set, old=this.value;
    this.focus();set.call(this,v);
    if(v&&!this.value){set.call(this,old);return 'a '+type+' field does not take '+JSON.stringify(v)}
  }else if(this.isContentEditable){this.focus();this.textContent=v}
  else return 'not a text field or dropdown (use click_ref)';
  fire('input');if(!this.isContentEditable)fire('change');
  if(!this.isConnected)return 'the page replaced this field during the fill: call read_tree() to see what it holds';
  if(v&&tag!=='select'&&!(this.isContentEditable?this.textContent:this.value))return 'the page emptied this field after the fill';
  return 'ok'}"""


def install(helpers: Any) -> None:
    """Add the helpers to ``browser_harness.helpers`` before ``browser_harness.run`` star-imports it. A
    same-named function the agent defined in its workspace ``agent_helpers.py`` (already loaded) wins."""
    for name, fn in make_helpers(helpers).items():
        if not hasattr(helpers, name):
            setattr(helpers, name, fn)
