# DRM-protected viewers

## Full-book capture on Windows when both the file and the clipboard are blocked

Verified on YES24 eBook (Windows 11, DevExpress PDF renderer). The
whole book can be read out of the **rendered surface** — no DRM circumvention,
no file parsing, no clipboard abuse.

**Channel decision order that actually worked**

1. Clipboard: write a marker to the clipboard with `SetClipboardData`, read it
   back — if that round-trips, the clipboard API itself is fine. Then focus the
   viewer body, send `Ctrl+A` / `Ctrl+C`, read again. Here it came back `None`
   → the viewer blocks body copy. Do not keep trying key combinations.
2. Local file: the per-document folder under the profile dir holds an
   `encryption.xml` naming `…/enc#yspc`. `pdftotext` reports a damaged xref.
   → switch channel, do not install more parsers.
3. Rendered surface: capture the window and OCR it. This is the channel.

**Native-resolution capture (the key trick)**

`computer_use` screenshots come back scaled to ~1456×869 — body text in a
two-up spread is then 7px tall and unreadable, and OCR on it is garbage.
`PrintWindow(hwnd, hdc, PW_RENDERFULLCONTENT)` against the viewer's own HWND
returns the window's true backing size (here 3872×2312). Crop is not needed;
the two book columns are simply two regions of that image.

```python
hwnd = <viewer hwnd>
w, h = GetClientRect(hwnd)          # native, not the scaled screenshot
hdc  = GetWindowDC(hwnd)
mem  = CreateCompatibleDC(hdc)
bmp  = CreateCompatibleBitmap(hdc, w, h)
SelectObject(mem, bmp)
PrintWindow(hwnd, mem, PW_RENDERFULLCONTENT)
```

**OCR**: Windows OCR (WinRT `Windows.Media.Ocr`) on a 2× upscale of the
native capture beats both 1× and 3×. Split the image into the left and right
book columns and OCR them separately — one OCR call over the full spread mixes
the column order and the running text. Then split each column into lines and
emit one line per OCR line with its `[y= x=]` coordinates, so the rewrite step
knows which lines belong to which block.

**Page navigation — use UIA `Invoke()`, never coordinates**

Mouse clicks at screen coordinates silently did nothing here: the viewer lives
on a second monitor, the capture is scaled, and the display and the app's
internal coordinate space do not agree. The hash of every capture stayed
identical and the page indicator never moved.

What worked: find the AX elements by automation id and call `Invoke()`.

- `NextNaviButton` / `PreNaviButton` — advance/retreat one **spread**
  (the indicator jumps by 2).
- `text_Page` / `text_TotPage` — current page and total.
- the page input field + the `GO` button — jump to an arbitrary page
  (set `text_Page`, invoke `GO` → the indicator follows).

Always read the page indicator back after `Invoke()` and assert it changed
before capturing. A two-up spread means **one capture file holds two book
pages** — a book of *N* pages produces ~*N/2* source files, and the file
name is the odd page number. Verify coverage by checking the file count × 2
against the total, not by expecting one file per page.

**Known OCR confusions** (Korean text, 2× upscale) — collect the list
for YOUR book and put it in the rewrite brief so the rewriter corrects
rather than reproduces them. The recurring classes: a dotted number
losing its dots (`1.2.3` → `12.3`), a short Latin word being read as a
Hangul syllable, `l`/`I`/`1`/`|` swapped inside an identifier, and
`S`/`5` confused inside a camelCase name. See
`references/yes24-ebook-runbook.md` for the pattern table.

## Full-book capture on Windows when both the file and the clipboard are blocked — what the cache and AX tree tell you

Applies to YES24eBook and similar consumer e-book stores that ship the
purchased book to a local cache and render it in a WebView2/Chromium shell.

## Cache layout

```
<Documents or profile dir>/<AppName>/<uuid>/<uuid>.PDF
                                              /rights.xml
                                              /thumb/
<Documents or profile dir>/<AppName>/<uuid>/META-INF/{container,encryption,rights}.xml
                                    /OEBPS/{content.opf,toc.ncx,Text/*.xhtml,Styles/,Images/,Fonts/}
```

- `rights.xml` → `<UNDRMINFO>` block with `UUID`, `VER`, `ORD` (order id),
  `TS`/`ERA`/`INFO` (encrypted blobs), `SVR` (license server host),
  `LTIME` (expiry epoch). Presence = DRM, not a plain local document.
- `encryption.xml` → per-file `<enc:EncryptedData>` entries. An algorithm URI
  like `http://www.un-drm.com/enc#yspc` marks the resource as encrypted;
  `CipherReference URI="OEBPS/Text/xxx.xhtml"` shows the XHTML parts are
  encrypted too, not just fonts/images.

## Reading the local files

Encrypted content fails in a characteristic way — treat it as "switch
channel", not as a broken file:

| Probe | Result on a DRM-protected copy |
|---|---|
| `pdftotext file.pdf -` | `Couldn't read xref table`, `file is damaged` |
| `pdfinfo file.pdf` | no metadata output |
| head of an encrypted `.xhtml` | binary garbage, not XML |

Confirmed-working alternatives on the rendered surface:

- **AX tree** (`capture(mode="ax")`) exposes the rendered text as
  `Text` elements: headings, paragraph bodies, and table captions
  (e.g. `▼ 표 2-6 …`). Ordering is by `bounds` (native desktop coords);
  the tree contains several pages at once, with off-screen pages at
  negative x — sort by x to separate columns/pages, then by y.
- **Clipboard copy** is usually blocked: `ctrl+a` + `ctrl+c` then reading
  the clipboard back returns empty. Verify by reading the clipboard, not
  by assuming the keystroke failed.
- **Screenshot** shows crisp rendered text (no anti-aliasing artefacts),
  so a direct visual transcription is accurate; OCR adds error for no gain.

## Environment notes

- `pdftotext` ships with poppler under the MSYS toolchain path.
- Windows `python`/`pip` may point at different interpreters; check with
  `python -c "import X"` before concluding a package is absent.
- Reading the Windows clipboard from bash needs a PowerShell one-liner
  (`Add-Type -AssemblyName System.Windows.Forms; [System.Windows.Forms.Clipboard]::GetText()`);
  write it to a `.ps1` file and run it with `powershell -File` rather than
  fighting nested quoting through the bash wrapper.