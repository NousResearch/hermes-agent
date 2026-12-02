# YES24 eBook viewer — concrete runbook

Confirmed on this machine (Windows 11, `YES24eBook.exe`, WebView2 shell).
Everything below was verified by running it, not assumed.

## Window identification

`computer_use(action="list_windows")` shows the viewer as `YES24eBook.exe`
with **one window per open book**. Titles are the book title. When two
books are open at once, each is a separate window with its own page
count and spread position.

The AX tree of one window contains **the other window's pages too**
(elements at negative x are the second window's off-screen pages). So:

- Always pass `app="YES24eBook.exe"` **and** verify the `window_title`
  in the response matches the book you want.
- The tool's `app` filter picks the frontmost window of that process —
  if two books are open, target the right one explicitly by
  `window_id` from `list_windows`.

## The two-up spread

The reader shows two pages per screen ("42-43", "42·43"). One screen
advance = two pages. Quote the range in the same units the user sees, or
state the conversion.

**Coverage arithmetic:** one screen = two pages, so a book of *N* pages
needs roughly *N/2* captures. Verify coverage as `files × 2` against the
page total, and confirm the first and last page numbers in the capture
metadata (`<!-- reader-page: N -->`). Do not expect one file per page.

## Page navigation

AX elements that advance the reader:

| Element | Role |
|---|---|
| `NextNaviButton` / `PreNaviButton` | click zones on the right/left page edge |
| `pageSlider` | jump bar at the bottom |
| `DecreaseLarge` / `IncreaseLarge` | the same slider as buttons |
| `text_Page` / `text_TotPage` | current page and total, as text |
| the page input + `GO` | jump to an arbitrary page |

### Use UIA `Invoke()`, not mouse coordinates

**Measured on this machine: mouse clicks at screen coordinates did
nothing at all.** The viewer sat on a second monitor, the capture was
scaled, and the display coordinate space did not match the app's
internal one. Every capture came back with an identical MD5 and the
page indicator never moved.

What works is invoking the accessibility element directly:

```python
# pywinauto / uia backend
next_btn = dlg.child_window(auto_id="NextNaviButton")
next_btn.iface_invoke.Invoke()      # -> indicator goes 17 -> 19
```

Verified behaviours:

- `NextNaviButton.Invoke()` advances one **spread** (indicator +2).
- `PreNaviButton.Invoke()` goes back one spread.
- Setting `text_Page` to an arbitrary page and invoking `GO` jumps straight to it.

Clicking by **element index** is more reliable than keypresses, but the
index is only valid for the capture that produced it — re-capture AX each
page and use the fresh index. `Invoke()` on a stable `auto_id` survives
re-captures.

Key input (`PageDown`, `→`) requires `delivery_mode="foreground"`.
Background delivery is refused for this window class with
`code: "background_unavailable"`. Foreground briefly raises the viewer and
restores focus — get the user's OK once, up front.

**Always read the page indicator back after `Invoke()`** and assert it
changed before capturing. A silent no-op here wastes an entire run.

## Verifying the page moved

The AX tree carries the reader chrome as `Text` elements, including the
page indicator and the book title. After advancing, re-capture AX and
confirm the indicator changed before writing the next page. When the
indicator is not exposed, fall back to the caption text at the top of the
new page.

## Text extraction that actually works

Confirmed working order for this app:

1. `computer_use(action="capture", mode="ax", app="YES24eBook.exe")` →
   read `elements_file` (full labels, not the truncated inline list).
2. `scripts/ax_text_extract.py <elements_file>` → text grouped into
   columns, in reading order. Output is close to complete prose for this
   book; individual long paragraphs are the only lossy part.
3. `computer_use(action="capture", mode="vision")` → read the pixels
   yourself for anything AX mangled: tables, code blocks, bullet glyphs,
   paragraphs that ran long.

Clipboard copy is **blocked**: `ctrl+a` + `ctrl+c` → clipboard reads back
empty. Don't burn time on copy/paste variants.

## Full-book OCR pipeline (when the AX text is not enough)

For a whole book the AX tree is too lossy to rely on, so the rendered
surface is captured at **native resolution** and OCR'd. This path
extracted a full book end to end.

### Capture at native resolution, not the scaled screenshot

`computer_use(action="capture", mode="vision")` returns an image scaled
to ~1456×869. Body text in a two-up spread is then ~7px tall — not
readable, and OCR on it is garbage. `PrintWindow` against the viewer's
own HWND returns the window's **true backing size** (here 3872×2312):

```python
hwnd = <viewer hwnd>
w, h = GetClientRect(hwnd)            # native size, not the scaled shot
hdc  = GetWindowDC(hwnd)
mem  = CreateCompatibleDC(hdc)
bmp  = CreateCompatibleBitmap(hdc, w, h)
SelectObject(mem, bmp)
ok   = PrintWindow(hwnd, mem, PW_RENDERFULLCONTENT)   # returns 1 on success
```

Capture the whole window and split the two book columns from the image
afterwards — no cropping coordinates needed, the columns are simply the
left and right halves.

### OCR settings

Windows OCR (WinRT `Windows.Media.Ocr`) on a **2× upscale** of the
native capture beat both 1× and 3×. Split the image into the left and
right book columns and OCR them **separately** — one OCR call over the
full spread mixes the column order and the running text.

Emit one line per OCR line with its coordinates, so the rewrite step
knows which lines belong to which block:

```
<!-- reader-page: 40 | section: 1.2.3 | columns: 2 -->
[y= 284 x= 542] 입력값을 검증하는 로직을 추가해줘. 테스트 먼저.
```

### OCR confusions to repair

Korean OCR at 2× upscale mis-reads Latin brand/tool names badly (a
capital letter becomes a Hangul syllable, `I` becomes `l` or `1`, `|` and
`S` get confused), and it drops the dots in decimal section numbers.

**Build the confusion list for YOUR book** and hand it to the rewriting
agent, so the garbled tokens are corrected rather than shipped. The
mechanical rules:

| Pattern | Example | Fix |
|---|---|---|
| Latin brand name rendered as Hangul | a tool name read as a Korean word | restore the Latin spelling |
| `l` / `1` / `I` / `|` swapped inside an identifier | `AGENTS.md` → `A\|ENTS.md` | restore the intended characters |
| `S` vs `5`, `l` vs `I` inside a camelCase name | `Skill` → `SkiIl` | restore the camelCase form |
| decimal points dropped in a dotted number | `1.2.3` → `12.3` | restore the dots |
| a Hangul syllable substituted for a short word | a common verb misread | correct it in context |

Keep the corrected spelling **as the section's own vocabulary** — it is
the reader's term, not a quotation from the source.

### Interpreter note

`read_file` / `write_file` may fail with "Terminal environment
unavailable" on this machine. Fall back to `execute_code` and plain
Python (`open(path, encoding="utf-8").read()`). Keep the OCR
dependencies in a **separate virtualenv** (`ocrvenv/`) — pywinauto
pulls in `six`, and installing it into the main environment breaks
scripts that expect a clean interpreter. Delete the venv at cleanup.

## DRM cache

`~/Documents/YES24eBook/<uuid>/` holds `rights.xml` (UNDRMINFO with
`ORD`, `SVR`, `LTIME`), a `.PDF` (encrypted — `pdftotext` fails with
"Couldn't read xref table"), and for EPUB a `META-INF/encryption.xml`
listing every `OEBPS/Text/*.xhtml` under
`http://www.un-drm.com/enc#yspc` (encrypted binary on disk).

**Do not try to decrypt these.** Work from the rendered surface.

## Practical flow for a range

1. Confirm book + range + output format (see SKILL.md Step 0).
2. `pages/` dir in the working folder; one `page_NNNN.md` per screen,
   following `templates/page-template.md`.
3. Loop: capture AX + vision → classify blocks
   (`scripts/ax_content_map.py`) → crop the table/figure regions
   (`scripts/crop_region.py`) → write the page file → advance → verify
   indicator → repeat.
4. Spot-check the first 2–3 pages against the saved files before running
   the whole range.
5. `scripts/assemble_final.py pages final.md --title "…" --toc`
   → prints `BLOCKTYPES=` so you can confirm which content kinds the
   range actually contained.
6. `scripts/table_check.py final.md` and
   `scripts/mermaid_check.py final.md --render out/` → both `ISSUES=0`.
7. `scripts/to_docx.py final.md final.docx [--render-dir out/]`

## Coordinate caveat (measured, do not trust AX bounds for cropping)

The AX tree reports `bounds` as `[x, y, width, height]` in **native
desktop pixels**, and the tree spans **every window of the app**: with
two books open, one window's pages sit at negative x (e.g. -4950) and
the other's at x 1900-5600. A `capture(mode="vision", app=...)` image is
the **window**, resized to 1456x869. The two coordinate spaces do not
line up, and the `Document` element's rectangle is not a reliable frame.

Practical consequence: **do not** compute a crop rectangle from AX
bounds. Read the region off the image instead:
`scripts/crop_region.py page.png out.png --x0 0.02 --y0 0.30 --x1 0.48
--y1 0.80 --scale 3` (fractions of the image). Use `--grid` once to find
the region, then crop without it.

What AX bounds ARE good for: block ordering, grouping into page
columns (x), and role classification (box height + caption marker).

## Interpreter note (this machine)

Two Pythons are on PATH and they are NOT the same environment:

| Command | Interpreter | pip | python-docx |
|---|---|---|---|
| `python` | Hermes venv (3.14.9) | **missing** | not installed |
| `python3` | Hermes tools (3.14.9) | present | install with `python3 -m pip install python-docx` |

Run these scripts with **`python3`**. `python -m pip` fails on the venv
interpreter ("No module named pip"). `pymupdf` is not installed; PDF
export goes through LibreOffice (`soffice.exe`) if present — check
`C:\Program Files\LibreOffice\program\soffice.exe`, otherwise the
deliverable stays DOCX and you should say so.

Also note `python3 -m pip install` may pick up a `PYTHONPATH`/`PYTHONHOME`
set by the calling shell and install into the wrong tree. Clear both
before installing, and verify the import path afterwards:

```bash
PYTHONPATH= PYTHONHOME= python3 -m pip install python-docx
```

## Practical flow for a whole book

1. Confirm book + range + output format (see SKILL.md Step 0).
2. Capture + OCR every spread into `source/page_NNNN.md` (one file per
   spread, ~2 pages each). Keep the AX capture as a cross-check for
   the OCR, and to read anything the OCR mangles.
3. Build the chapter map from the captured table of contents, then
   chunk the source into rewrite packs (`references/large-scale-extraction.md`).
4. Rewrite the packs into `sections/section_NN.md` via subagents.
5. Assemble `final.md`, then run the repair loop until `VERBATIM=0`.
6. Run all four gates on the assembled document:
   `verbatim_check`, `structure_check`, `table_check`,
   `mermaid_check --render out/`, plus `check_sync.py`.
7. `scripts/to_docx.py final.md final.docx --render-dir out/` — the
   `--render-dir` flag is what embeds the diagrams as images. Without
   it the Mermaid source is left as text in the DOCX.
8. **Delete `source/`, `scratch/`, the capture folder and the OCR
   virtualenv only after the gates pass.**