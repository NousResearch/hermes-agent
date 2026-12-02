# Tool adapters — running this skill on a different agent

The workflow needs three host capabilities. Every mainstream agent has
its own tool names for them; the procedure never changes.

| Capability | Hermes | Claude Code | Codex CLI | Gemini CLI | Cursor / generic |
|---|---|---|---|---|---|
| Screenshot of a window | `computer_use(action="capture", mode="vision", app=…)` | MCP screenshot / computer-use server | shell screenshot script | computer-use API | MCP screenshot |
| Accessibility tree of a window | `computer_use(action="capture", mode="ax", app=…)` | MCP AX / computer-use server | `axe`/`uia` via shell | accessibility API | MCP |
| Keyboard / click into a window | `computer_use(action="key"/"click", delivery_mode="foreground")` | shell `SendInput` / MCP | shell input | computer-use API | MCP |
| Read a PNG with vision | `vision_analyze` | Read tool (Claude reads images) | image-capable model via Read | image input | model input |

## Substitutions that matter

**The AX tree is optional but valuable.** Without it you lose heading
detection, table-caption detection and column ordering. Without it:
screenshot each page, read it directly, and infer structure by hand
(slower, but the pipeline still works). `scripts/ax_content_map.py` is
the fastest way to get structure when AX is available — it expects the
JSON dumped by Hermes' `computer_use` capture. Any tool that returns an
element list with `role`, `label` and `bounds` fields works: adapt the
loader in `ax_content_map.py` / `ax_text_extract.py` (both read a JSON
file and look for `elements` / `nodes` / `items`).

**Foreground input needs consent on every platform.** Bringing another
app's window to the front interrupts the user. Say so once and get
approval before the loop starts.

**Scripts are platform-neutral.** They are plain Python 3 and Node with
no Hermes import. Paths are passed as arguments; nothing is hardcoded
except the optional Mermaid renderer location, which the exporter
rewrites to a relative path.

## Screenshots vs. the AX tree — what each gives you

- Screenshot: everything, including text drawn as pixels (scanned
  figures, rasterized tables). You must read it with a vision model.
- AX tree: text only, but structured and free of OCR error. Long
  paragraphs may be truncated per element; tables that are images are
  absent entirely.

Best result: AX for structure and prose, cropped screenshot regions for
anything the AX tree cannot express (table cells, figures, code).

## If the host agent has no desktop control at all

The skill still applies to any content reachable through a screenshot or
a DOM:

- A web-based viewer: use the browser tools to capture and read the
  rendered page, then follow Steps 2–3 unchanged.
- A PDF in a browser tab: same.
- Only files on disk: use the `pdf` skill instead — this skill is for
  the case where the content is *only* visible in a running app.
