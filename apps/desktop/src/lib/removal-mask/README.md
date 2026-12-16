# Removal mask (WORK-031)

The removal brush in the image lightbox: while marking corrections, the user can
switch from Pins to **Remove area**, paint over part of the image, undo/redo every
stroke, and send one confirmed, lossless mask in the image's original pixel space.
The source file is never modified; the backend writes the result as a new image.

| File | Role |
|---|---|
| `orientation.ts` | EXIF orientation 1–8: display ↔ original coordinates, display size |
| `exif.ts` | The EXIF orientation Chromium applies: JPEG Exif, PNG `eXIf` before `IDAT`; WebP EXIF and a late `eXIf` → 1 (the backend mirrors this) |
| `mask.ts` | Stroke document, pure reducer (begin/extend/commit/cancel/undo/redo), rasteriser |
| `png.ts` | Lossless PNG encoding with fixed-Huffman DEFLATE for repeated mask pixels; decoding verifies checksums and size |
| `capability.ts` | Explicit `removal_mask` gate, alpha-transparent export, chunked base64 |
| `../../components/removal-brush/removal-brush-editor.tsx` | SVG paint surface + Paint/Erase/Undo/Redo controls (localized via `t.imagePins`) |
| `../../components/chat/image-removal-brush.tsx` | Lightbox hook, tool switch, overlay and confirmed Remove panel |

## Invariants

- **Explicit support only.** The brush (and the Pins | Remove area switch) exists
  only when `GET /api/image-pins/target` returns a top-level
  `removal_mask: {format: 'alpha-transparent', max_pixels}` for the image's owner
  profile AND the adapter implements `submitRemoval`. `null`/absent, any other
  format, or an adapter without `submitRemoval` offers nothing. No provider or model
  name is inspected, and no model is switched or suggested.
- **Bound to the bytes.** When the brush opens it reads the source bytes once:
  SHA-256 (sent as `source.sha256`), EXIF orientation, and the stored size (the
  browser's natural box, swapped back for orientations 5–8). New bytes behind the
  viewer drop the strokes. A `source_changed` refusal clears them and records the
  refused digest on the owner's draft; whichever lightbox is mounted (a reopened
  one too) then re-reads the file on the confirmed owner's gateway, shows that
  read instead of the cached source, and offers a repaint only when its digest
  differs from the refused one.
- **Original space.** Strokes are stored in ORIGINAL space; pointer input arrives
  in display space (the surface rides the image's zoom/pan transform) and is
  converted once, on capture. The mask is the stored image's size, binary, RGBA
  with alpha 0 = remove and 255 = keep, encoded without any canvas step (no colour
  management, premultiplication or resampling).
- **Exact undo/redo.** The stroke list is the source of truth; a new stroke after
  undo drops the redo branch. The preview tint is drawn from the same list.
- **`max_pixels`.** A stored image larger than the declared limit shows why and
  offers no surface.
- **Confirmed, no fallback.** Remove opens an inline confirm naming provider and
  model; only Confirm submits, once. A refusal is shown as-is: no retry through
  `/edit`, no text-only regeneration, no other backend.
- **Original retained.** Success shows the new image (owner-pinned media read)
  with Save; the original stays where it was.

## Wire contract

Production adapter: `src/lib/image-pins/api-adapter.ts` (same owner route,
connection and profile as pinned edits; see `src/lib/image-pins/README.md`).

```
POST /api/image-pins/remove?profile=<owner>
{
  "source": {"path": "<absolute file path>", "sha256": "<hex of the brushed bytes>"},
  "target": {"provider": "...", "model": "...", "provider_id": "..."},   // echoed from /target
  "confirmed": true,
  "mask_png_base64": "<RGBA PNG>",
  "mask_format": "alpha-transparent",
  "space": "original",
  "width": 4032, "height": 3024                                          // stored (pre-EXIF) size
}
```

The response carries the same `image`/`target` keys as `/api/image-pins/edit`.
`buildImagePinRemovalRequest` produces this body (typed `ImagePinRemovalRequest`)
and refuses to build one whose mask format or space disagrees with the confirmed
declaration.
