'use client'

import { useStore } from '@nanostores/react'
import { type KeyboardEvent, type ReactNode, useCallback, useEffect, useState } from 'react'

import { Dialog, DialogContent, DialogTitle } from '@/components/ui/dialog'
import { Textarea } from '@/components/ui/textarea'
import { useImageDownload } from '@/hooks/use-image-download'
import { useI18n } from '@/i18n'
import type { ImagePinsCopy } from '@/i18n/types_image_pins'
import { Send, Trash2 } from '@/lib/icons'
import {
  $imagePinEditAdapter,
  buildImagePinEditBatch,
  type ImagePinDraftOwner,
  type ImagePinEditAdapter,
  type ImagePinEditCapability,
  type ImagePinRoute,
  type ImagePinSourceRef,
  resolveImagePinEditCapability
} from '@/lib/image-pins/adapter'
import { imagePinApiAdapter, imagePinResultSrc } from '@/lib/image-pins/api-adapter'
import { imagePinDraftOwner } from '@/lib/image-pins/draft-owner'
import {
  addImagePin,
  applySourceHash,
  applySourceHashError,
  canPlacePins,
  type ImagePin,
  type ImagePinSession,
  MAX_IMAGE_PIN_NOTE_CHARS,
  MAX_IMAGE_PINS,
  moveImagePin,
  normalizePoint,
  noteLength,
  removeImagePin,
  removeSentImagePins,
  updateImagePinNote
} from '@/lib/image-pins/pins'
import { hashImageSource, type ImageBytesReader } from '@/lib/image-pins/source-hash'
import { cn } from '@/lib/utils'
import {
  $imagePinDrafts,
  emptyImagePinDraft,
  imagePinDraft,
  imagePinDraftKey,
  type ImagePinSendState,
  isCurrentImagePinHashTicket,
  nextImagePinHashTicket,
  setImagePinSend,
  updateImagePinSession
} from '@/store/image-pins'

const NUDGE = 0.01
const NUDGE_FAST = 0.05

const ARROWS: Record<string, [number, number]> = {
  ArrowDown: [0, 1],
  ArrowLeft: [-1, 0],
  ArrowRight: [1, 0],
  ArrowUp: [0, -1]
}

/** A capability answer is only trusted for the draft it was asked for. */
interface CapabilityAnswer {
  capability: ImagePinEditCapability
  key: null | string
}

const OWNER_MOVED: ImagePinEditCapability = { detail: 'owner changed during lookup', kind: 'error' }

async function draftKeyFor(adapter: ImagePinEditAdapter, source: ImagePinSourceRef | null): Promise<null | string> {
  const owner = source ? await imagePinDraftOwner(adapter, source).catch(() => null) : null

  return owner ? imagePinDraftKey(owner) : null
}

/** A confirmed route must name the draft's owner: a route resolved for another owner never edits this draft. */
function capabilityNamesOwner(capability: ImagePinEditCapability, owner: ImagePinDraftOwner): boolean {
  if (capability.kind !== 'supported' || !capability.route) {
    return true
  }

  const { route, sourcePath } = capability
  const connectionId = route.connectionId ?? `untagged:${route.servedBy ?? ''}`

  return (
    connectionId === owner.connectionId &&
    route.profile === owner.profile &&
    (!sourcePath || sourcePath === owner.sourcePath)
  )
}

/**
 * Pin editing state for one lightbox source: the owner-scoped draft (pins, hash
 * binding, pending send), and the backend capability. `rehash()` runs on every
 * image load while editing, so new bytes behind the same file drop the old pins.
 */
export function useImagePinEditor({
  editing,
  pinSource,
  readBytes,
  src
}: {
  editing: boolean
  /** The file the image came from and its chat; without one the edit cannot be routed. */
  pinSource?: ImagePinSourceRef | null
  readBytes?: ImageBytesReader
  src: string
}) {
  const drafts = useStore($imagePinDrafts)
  // A registered adapter (tests, alternative hosts) wins; production talks to /api/image-pins.
  const adapter = useStore($imagePinEditAdapter) ?? imagePinApiAdapter
  const sourcePath = pinSource?.path ?? ''
  const sourceSession = pinSource?.sessionId ?? null
  // Draft key per source request; null key = no owner or no editable file, so nothing is drafted.
  const [owned, setOwned] = useState<{ key: null | string; for: string } | null>(null)
  const [answer, setAnswer] = useState<CapabilityAnswer | null>(null)
  const [capabilityTick, setCapabilityTick] = useState(0)
  const request = `${sourcePath}\u0000${sourceSession ?? ''}`
  const key = editing && owned?.for === request ? owned.key : null
  const draft = key ? (drafts[key] ?? emptyImagePinDraft()) : emptyImagePinDraft()
  const capability = answer && answer.key === key ? answer.capability : null
  // After a `source_changed` removal refusal the lightbox shows the owner's re-read file,
  // not the transcript's cached `src`: pins hash and send exactly those displayed bytes.
  // While that re-read is pending (`refused`), nothing is bound, so nothing can be sent.
  const refreshing = Boolean(draft.removal?.refused)
  const shown = draft.removal?.shown ?? null
  const displaySrc = shown?.src ?? src
  // The hash this mount verified for the displayed source. A remount starts unverified, so a
  // `ready` digest left in the store from other bytes never builds a batch on its own.
  const [verified, setVerified] = useState<{ key: string; sha256: string; src: string } | null>(null)
  const bound = Boolean(
    key &&
      !refreshing &&
      verified?.key === key &&
      verified.src === displaySrc &&
      draft.session.source.kind === 'ready' &&
      draft.session.source.sha256 === verified.sha256
  )

  // Owner and capability resolve as ONE answer: the owner is read before and after the
  // capability lookup, and the capability is kept only when both reads name the same draft
  // and its route names that owner. A recheck (e.g. after `stale_target`) re-reads the owner
  // too, so a route resolved for owner B never sends or refreshes owner A's draft.
  useEffect(() => {
    if (!editing) {
      return
    }

    let live = true
    const source = sourcePath ? { path: sourcePath, sessionId: sourceSession } : null

    void (async () => {
      const owner = source ? await imagePinDraftOwner(adapter, source).catch(() => null) : null
      const asked = owner ? imagePinDraftKey(owner) : null

      if (!live) {
        return
      }

      setOwned({ for: request, key: asked })
      const capability = await resolveImagePinEditCapability(adapter, source)
      const now = await draftKeyFor(adapter, source)

      if (!live) {
        return
      }

      if (now !== asked) {
        // The owner moved during the lookup: neither draft gets this answer; ask again.
        setOwned({ for: request, key: now })
        setCapabilityTick(tick => tick + 1)

        return
      }

      setAnswer({ capability: !owner || capabilityNamesOwner(capability, owner) ? capability : OWNER_MOVED, key: asked })
    })()

    return () => {
      live = false
    }
  }, [adapter, capabilityTick, editing, request, sourcePath, sourceSession])

  /** Re-read the owner now: true only while `draftKey` still names this source's owner. */
  const ownerIsCurrent = useCallback(
    async (draftKey: string) =>
      (await draftKeyFor(adapter, sourcePath ? { path: sourcePath, sessionId: sourceSession } : null)) === draftKey,
    [adapter, sourcePath, sourceSession]
  )

  const rehash = useCallback(() => {
    if (!key || !displaySrc) {
      return
    }

    // The hash lands on the draft it was started for, and only if no newer hash started there.
    const ticket = nextImagePinHashTicket(key)

    if (refreshing) {
      // The new ticket also voids any hash still in flight for the stale bytes.
      return
    }

    updateImagePinSession(key, current =>
      current.source.kind === 'ready' ? current : { ...current, source: { kind: 'hashing' } }
    )
    hashImageSource(displaySrc, readBytes).then(
      sha256 => {
        if (!isCurrentImagePinHashTicket(key, ticket)) {
          return
        }

        if (shown && shown.sha256 !== sha256) {
          // The displayed source no longer reads as the verified owner bytes.
          updateImagePinSession(key, applySourceHashError)

          return
        }

        updateImagePinSession(key, current => applySourceHash(current, sha256))
        setVerified({ key, sha256, src: displaySrc })
      },
      () => isCurrentImagePinHashTicket(key, ticket) && updateImagePinSession(key, applySourceHashError)
    )
  }, [displaySrc, key, readBytes, refreshing, shown])

  useEffect(() => {
    rehash()
  }, [rehash])

  const update = (fn: (session: ImagePinSession) => ImagePinSession) => key && updateImagePinSession(key, fn)

  const place = (clientX: number, clientY: number, img: HTMLElement | null) => {
    const point = bound && img ? normalizePoint(clientX, clientY, img.getBoundingClientRect()) : null

    if (point) {
      update(current => addImagePin(current, point))
    }
  }

  return {
    adapter,
    /** True only while the pins' digest was verified on the bytes the lightbox shows now. */
    bound,
    capability,
    /** The source the lightbox shows and the pins are bound to (the owner re-read after a refresh). */
    displaySrc,
    /** Draft key, or null while the owner resolves or when the source has none. */
    draftKey: key,
    /** Re-resolve owner AND backend, e.g. after a stale target; nothing is sendable meanwhile. */
    recheck: () => {
      setAnswer(null)
      setCapabilityTick(tick => tick + 1)
    },
    ownerIsCurrent,
    placeAtCenter: () => bound && update(current => addImagePin(current, { x: 0.5, y: 0.5 })),
    place,
    rehash,
    send: draft.send,
    session: draft.session,
    update
  }
}

export type ImagePinEditor = ReturnType<typeof useImagePinEditor>

/** Numbered markers, drawn inside the box that carries the image's own zoom/pan transform. */
export function ImagePinMarkers({ editor, scale }: { editor: ImagePinEditor; scale: number }) {
  const { t } = useI18n()
  const copy = t.imagePins

  const onKeyDown = (pin: ImagePin) => (event: KeyboardEvent<HTMLButtonElement>) => {
    const arrow = ARROWS[event.key]

    if (arrow) {
      event.preventDefault()
      event.stopPropagation()
      const step = event.shiftKey ? NUDGE_FAST : NUDGE
      editor.update(session => moveImagePin(session, pin.id, arrow[0] * step, arrow[1] * step))

      return
    }

    if (event.key === 'Delete' || event.key === 'Backspace') {
      event.preventDefault()
      event.stopPropagation()
      editor.update(session => removeImagePin(session, pin.id))
    }
  }

  return (
    <>
      {editor.session.pins.map(pin => (
        <button
          aria-label={pin.note.trim() ? `${copy.pinLabel(pin.number)}: ${pin.note.trim()}` : copy.pinLabel(pin.number)}
          className="pointer-events-auto absolute grid size-6 place-items-center rounded-full border-2 border-white bg-primary text-[0.6875rem] font-semibold text-primary-foreground shadow-md focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring"
          data-pin-number={pin.number}
          data-slot="image-pin-marker"
          key={pin.id}
          onClick={event => event.stopPropagation()}
          onKeyDown={onKeyDown(pin)}
          onPointerDown={event => event.stopPropagation()}
          style={{
            left: `${pin.x * 100}%`,
            top: `${pin.y * 100}%`,
            transform: `translate(-50%, -50%) scale(${1 / scale})`
          }}
          type="button"
        >
          {pin.number}
        </button>
      ))}
    </>
  )
}

function capabilityMessage(copy: ImagePinsCopy, capability: ImagePinEditCapability | null): string | null {
  if (!capability) {
    return copy.checkingSupport
  }

  if (capability.kind === 'error') {
    return copy.supportError
  }

  if (capability.kind === 'unsupported') {
    switch (capability.reason) {
      case 'recipient-unsupported':
        return copy.recipientUnsupported
      case 'provider-cannot-edit':
        return capability.provider ? copy.providerCannotEdit(capability.provider) : copy.noBackend
      case 'provider-not-registered':
        return capability.provider ? copy.providerMissing(capability.provider) : copy.noBackend
      case 'source-not-local':
        return copy.sourceNotLocal
      case 'no-profile':
        return copy.noProfile
      default:
        return copy.noBackend
    }
  }

  return null
}

function sourceMessage(copy: ImagePinsCopy, editor: ImagePinEditor): string | null {
  const { session } = editor

  if (session.source.kind === 'hashing' || (editor.draftKey && session.source.kind === 'ready' && !editor.bound)) {
    return copy.hashing
  }

  if (session.source.kind === 'error') {
    return copy.hashFailed
  }

  return session.invalidated ? copy.invalidated : null
}

function canAddPin(editor: ImagePinEditor) {
  return Boolean(editor.bound && canPlacePins(editor.session) && editor.session.pins.length < MAX_IMAGE_PINS)
}

/** The edited image, read through the same owner-pinned media path as transcript images, and savable. */
export function ImagePinResult({ copy, image, route }: { copy: ImagePinsCopy; image: string; route?: ImagePinRoute }) {
  const [display, setDisplay] = useState('')
  const [preview, setPreview] = useState(false)
  const { download, saving } = useImageDownload(display || undefined)

  useEffect(() => {
    let live = true
    void imagePinResultSrc(image, route).then(
      src => live && setDisplay(src),
      () => live && setDisplay('')
    )

    return () => {
      live = false
    }
  }, [image, route])

  return (
    <div className="flex items-center gap-2" data-image-pin-result={image} data-slot="image-pin-result">
      {display && (
        <>
          <button
            aria-haspopup="dialog"
            aria-label={copy.resultReady}
            className="cursor-zoom-in"
            onClick={() => setPreview(true)}
            type="button"
          >
            <img alt={copy.resultReady} className="h-24 w-32 rounded-md object-contain" src={display} />
          </button>
          <Dialog onOpenChange={setPreview} open={preview}>
            <DialogContent bodyClassName="p-2" className="w-auto max-w-[95vw]">
              <DialogTitle className="sr-only">{copy.resultReady}</DialogTitle>
              <img
                alt={copy.resultReady}
                className="max-h-[78dvh] max-w-[90vw] object-contain"
                data-slot="pin-preview"
                src={display}
              />
            </DialogContent>
          </Dialog>
        </>
      )}
      <span className="min-w-0 flex-1 text-xs [overflow-wrap:anywhere]" title={image}>
        {copy.resultReady}
      </span>
      <button
        className="rounded-md border border-border/70 px-2 py-1 text-xs hover:bg-accent disabled:opacity-50"
        disabled={!display || saving}
        onClick={() => void download()}
        type="button"
      >
        {copy.saveResult}
      </button>
    </div>
  )
}

/** Bind the batch to the digest verified on the displayed bytes, never the original thumbnail. */
function verifiedPinBatch(editor: ImagePinEditor) {
  return editor.bound ? buildImagePinEditBatch(editor.session, editor.displaySrc) : null
}

/**
 * Notes for every pin plus the single, confirmed Send for the whole batch. `tools` (the
 * Pins | Remove area switch) renders first; `override` (the removal brush panel) replaces
 * the pin controls while that tool is active.
 */
export function ImagePinPanel({
  editor,
  override,
  tools
}: {
  editor: ImagePinEditor
  override?: ReactNode
  tools?: ReactNode
}) {
  const { t } = useI18n()
  const copy = t.imagePins
  const { capability, session } = editor
  const { draftKey, send } = editor
  const setSend = (next: ImagePinSendState) => draftKey && setImagePinSend(draftKey, next)
  const batch = verifiedPinBatch(editor)
  const supported = capability?.kind === 'supported' ? capability : null
  const status = sourceMessage(copy, editor)
  const unsupported = capabilityMessage(copy, capability)

  const confirm = async () => {
    const adapter = editor.adapter
    // The result belongs to the draft this batch came from, even if the lightbox
    // closed, re-opened or moved to another image while the request was pending.
    const key = draftKey

    const current = key ? imagePinDraft(key) : null

    // Re-read at click time: a refusal may have started a refresh since this render.
    if (!batch || !supported || !adapter || !key || !current || current.send.kind === 'sending' || current.removal?.refused) {
      return
    }

    const settle = (next: ImagePinSendState) => setImagePinSend(key, next)
    settle({ kind: 'sending' })

    try {
      // The owner may have moved since this capability was answered: never send this
      // draft's pins on a route resolved for, or now reaching, another owner.
      if (!(await editor.ownerIsCurrent(key))) {
        editor.recheck()
        settle({ kind: 'failed', message: copy.staleTarget })

        return
      }

      const result = await adapter.submit({ ...batch, confirmed: supported })

      if (result.ok) {
        updateImagePinSession(key, current => removeSentImagePins(current, batch.pins))
        settle({ image: result.image, kind: 'sent', route: result.route })
      } else if (result.code === 'source_changed') {
        // The file on disk is not the image the pins were placed on: never re-apply them.
        updateImagePinSession(key, current => ({ ...current, invalidated: true, pins: [] }))
        editor.draftKey === key && editor.rehash()
        settle({ kind: 'failed', message: copy.sourceChanged })
      } else if (result.code === 'stale_target') {
        editor.recheck()
        settle({ kind: 'failed', message: copy.staleTarget })
      } else {
        settle({ kind: 'failed', message: result.error })
      }
    } catch (error) {
      settle({ kind: 'failed', message: error instanceof Error ? error.message : String(error) })
    }
  }

  const atPinLimit = session.pins.length >= MAX_IMAGE_PINS

  return (
    <div
      aria-label={copy.markCorrections}
      className="relative z-50 flex max-h-[44dvh] w-full max-w-[30rem] flex-col gap-2 overflow-y-auto lg:col-start-2 lg:row-span-2 lg:row-start-1 lg:max-h-full rounded-xl border border-border/70 bg-background/95 p-3 text-sm shadow-lg backdrop-blur"
      data-slot="image-pin-panel"
      onClick={event => event.stopPropagation()}
      onPointerDown={event => event.stopPropagation()}
      role="region"
    >
      {tools}
      {override ?? (
        <>
          <p aria-live="polite" className="text-xs text-muted-foreground" role="status">
            {status ?? copy.placeHint}
          </p>
          <button
            className="self-start rounded-md border border-border/70 px-2 py-1 text-xs hover:bg-accent disabled:opacity-50"
            disabled={!canAddPin(editor)}
            onClick={editor.placeAtCenter}
            type="button"
          >
            {copy.addPinAtCenter}
          </button>
          {session.pins.length > 0 && (
            <ol className="flex shrink-0 flex-col gap-2">
              {session.pins.map(pin => (
                <li className="flex items-start gap-2" key={pin.id}>
                  <span
                    aria-hidden
                    className="mt-1.5 grid size-5 shrink-0 place-items-center rounded-full bg-primary text-[0.625rem] font-semibold text-primary-foreground"
                  >
                    {pin.number}
                  </span>
                  <Textarea
                    aria-label={copy.pinNoteLabel(pin.number)}
                    className="min-h-9 flex-1 resize-none text-sm"
                    onChange={event =>
                      editor.update(current => updateImagePinNote(current, pin.id, event.target.value))
                    }
                    placeholder={copy.pinNotePlaceholder}
                    rows={1}
                    value={pin.note}
                  />
                  {noteLength(pin.note) >= MAX_IMAGE_PIN_NOTE_CHARS && (
                    <span className="sr-only" role="status">
                      {copy.noteLimit(MAX_IMAGE_PIN_NOTE_CHARS)}
                    </span>
                  )}
                  <button
                    aria-label={copy.removePin(pin.number)}
                    className="mt-1 grid size-7 shrink-0 place-items-center rounded-full text-muted-foreground hover:bg-accent hover:text-foreground"
                    onClick={() => editor.update(current => removeImagePin(current, pin.id))}
                    type="button"
                  >
                    <Trash2 className="size-3.5" />
                  </button>
                </li>
              ))}
            </ol>
          )}
          {atPinLimit && (
            <p className="text-xs text-muted-foreground" data-slot="image-pin-limit" role="status">
              {copy.pinLimit(MAX_IMAGE_PINS)}
            </p>
          )}
          {session.pins.some(pin => noteLength(pin.note) >= MAX_IMAGE_PIN_NOTE_CHARS) && (
            <p className="text-xs text-muted-foreground" data-slot="image-pin-note-limit">
              {copy.noteLimit(MAX_IMAGE_PIN_NOTE_CHARS)}
            </p>
          )}
          <p className="text-xs text-muted-foreground">{copy.approximate}</p>
          {unsupported && (
            <p className="text-xs text-muted-foreground" data-slot="image-pin-unavailable">
              {unsupported}
            </p>
          )}
          {send.kind === 'sent' && (
            <>
              <p role="status">{copy.sent}</p>
              <ImagePinResult copy={copy} image={send.image} route={send.route} />
            </>
          )}
          {send.kind === 'failed' && (
            <p className="text-destructive" role="alert">
              {copy.sendFailed(send.message)}
            </p>
          )}
          {send.kind === 'confirm' && supported && batch ? (
            <div aria-live="polite" className="flex items-center gap-2" role="group">
              <span className="flex-1 font-medium">
                {copy.confirmTitle(batch.pins.length, supported.provider, supported.model)}
              </span>
              <button
                className="rounded-md px-2 py-1 text-xs hover:bg-accent"
                onClick={() => setSend({ kind: 'idle' })}
                type="button"
              >
                {copy.cancel}
              </button>
              <button
                autoFocus
                className="rounded-md bg-primary px-2 py-1 text-xs text-primary-foreground"
                onClick={() => void confirm()}
                type="button"
              >
                {copy.confirmSend}
              </button>
            </div>
          ) : (
            <button
              className={cn(
                'inline-flex items-center gap-1.5 self-end rounded-md bg-primary px-3 py-1.5 text-xs text-primary-foreground disabled:opacity-50'
              )}
              disabled={!supported || !batch || send.kind === 'sending'}
              onClick={() => setSend({ kind: 'confirm' })}
              type="button"
            >
              <Send className="size-3.5" />
              {send.kind === 'sending' ? copy.sending : copy.send(batch?.pins.length ?? 0)}
            </button>
          )}
          {supported && !batch && session.pins.length > 0 && (
            <p className="text-xs text-muted-foreground">{copy.needNote}</p>
          )}
        </>
      )}
    </div>
  )
}
