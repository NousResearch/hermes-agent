# Lightbox correction pins (WORK-030)

Users mark spots on an image in the lightbox, write one correction per spot,
and send the whole batch as one image-edit request.

## Invariants

- **Pins bind to bytes, not URLs.** `source-hash.ts` hashes the bytes the
  lightbox source serves (SHA-256, hex). A new hash for the same source
  (re-opened, re-loaded, replaced on disk) clears the pins and the panel says
  why. If the bytes can't be read, no pins can be placed. The source is the one the
  lightbox displays: after a removal brush's `source_changed` refresh that is the
  owner's re-read file, not the cached transcript source, and the batch is sent
  with that source and the digest this mount verified on it. While the re-read is
  pending (and on a fresh mount, until the hash lands) no pin can be added or sent.
- **Drafts belong to an owner, not a URL.** `store/image-pins.ts` keys each draft (pins,
  digest binding, pending send and its result) by the chat owner's gateway connection +
  profile, the stored session and the gateway-side source path (`draft-owner.ts`). Display
  URLs (data URLs included) are never keys. A send's result lands on the draft it came from,
  through close/reopen; only pins still exactly as sent are consumed, later edits stay.
  Limits match the backend: 20 pins, 500 characters per note (code points), both shown.
- **Image space, not screen space.** Pins are stored as normalized `x`/`y`
  (0..1, origin top-left) measured against the image's transformed box, so
  zoom, pan and window resize never move a pin off its target.
- **Explicit mode.** Pins exist only in "Mark corrections" mode
  (`ImageLightbox pinEditing`, on for transcript and generated images, off for
  the user's own attachments). In that mode a click places a pin instead of
  closing the viewer, and gallery stepping is paused.
- **No fallback.** Without a registered adapter, or with a provider that
  can't edit images, Send stays disabled and the panel names the reason. Text-only
  regeneration and fake success are never offered.
- **Explicit confirm.** Send opens an inline confirmation naming the provider
  and how many corrections will be sent. Only Confirm calls `submit()`, once
  per batch.

## Backend wiring

`api-adapter.ts` is the production adapter (used unless a test registers another one):

- `capability(source)` resolves the chat's owner with `resolveSessionOwner(sessionId)` (the
  authoritative session route, never the window's active profile), then
  `GET /api/image-pins/target?profile=<owner>` on that connection. The source must be an absolute
  file path the gateway can read (`file:` URLs are converted); URLs and relative paths report
  `source-not-local` without a request.
- The confirm line names the provider AND model from that response.
- `submit()` posts `{confirmed, target, source: {path, sha256}, pins}` to
  `POST /api/image-pins/edit` on the same route. `sha256` is the digest of the bytes the pins were
  placed on; the backend re-hashes the file. `source_changed` clears the pins, `stale_target`
  re-reads the backend and asks to confirm again. Success shows the edited image (owner-pinned
  media read) with Save.
- `capability()` also carries the target's top-level `removal_mask` as `removalMask` (null when
  absent); `submitRemoval()` posts the masked removal to `POST /api/image-pins/remove` on the same
  route. The removal brush is documented in `src/lib/removal-mask/README.md`.
