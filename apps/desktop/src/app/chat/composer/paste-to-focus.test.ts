// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  ackComposerAttachPastedText,
  claimActiveComposer,
  markActiveComposer,
  onComposerAttachImagesRequest,
  onComposerAttachPastedTextRequest,
  onComposerFocusRequest,
  onComposerInsertRequest,
  requestComposerAttachPastedText
} from './focus'
import { LARGE_PASTE_ATTACHMENT_THRESHOLD } from './large-paste'
import { handleWindowPaste, routeClipboardToComposer } from './paste-to-focus'

/** Minimal DataTransfer stand-in: text/plain + optional image file items. */
function clipboard({ files = [] as File[], text = '' } = {}): DataTransfer {
  return {
    files: { item: (i: number) => files[i] ?? null, length: files.length },
    getData: (type: string) => (type === 'text' || type === 'text/plain' ? text : ''),
    items: files.map(file => ({ getAsFile: () => file, kind: 'file', type: file.type }))
  } as unknown as DataTransfer
}

const image = (name = 'shot.png') => new File([new Uint8Array(8192)], name, { type: 'image/png' })

/** The bus defers dispatch a macrotask; flush it. */
const flushBus = () => new Promise(resolve => setTimeout(resolve, 1))

function pasteEvent(clip: DataTransfer, target: EventTarget = document.body): ClipboardEvent {
  const event = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent

  Object.defineProperty(event, 'clipboardData', { value: clip })
  Object.defineProperty(event, 'target', { value: target })

  return event
}

const releases: Array<() => void> = []

afterEach(() => {
  while (releases.length > 0) {
    releases.pop()?.()
  }
  markActiveComposer('main')
  document.body.replaceChildren()
  vi.restoreAllMocks()
})

describe('routeClipboardToComposer', () => {
  it('routes pasted text to the composer as an insert', async () => {
    const inserts: string[] = []
    const off = onComposerInsertRequest(({ text }) => inserts.push(text))

    expect(routeClipboardToComposer(clipboard({ text: 'hello there' }))).toBe(true)
    await flushBus()
    off()

    expect(inserts).toEqual(['hello there'])
  })

  it('chips a pasted link the same way a focused paste does', async () => {
    const inserts: string[] = []
    const off = onComposerInsertRequest(({ text }) => inserts.push(text))

    routeClipboardToComposer(clipboard({ text: 'see https://example.com/docs' }))
    await flushBus()
    off()

    expect(inserts[0]).toContain('@url:')
  })

  it('attaches clipboard images and pulls focus on an image-only paste', async () => {
    const attached: Blob[][] = []
    const focused: boolean[] = []
    const offAttach = onComposerAttachImagesRequest(({ blobs }) => attached.push(blobs))
    const offFocus = onComposerFocusRequest(() => focused.push(true))

    expect(routeClipboardToComposer(clipboard({ files: [image()] }))).toBe(true)
    await flushBus()
    offAttach()
    offFocus()

    expect(attached).toHaveLength(1)
    expect(attached[0]).toHaveLength(1)
    expect(focused).toHaveLength(1)
  })

  it('takes both from a mixed paste — images attach AND the text inserts', async () => {
    const attached: Blob[][] = []
    const inserts: string[] = []
    const offAttach = onComposerAttachImagesRequest(({ blobs }) => attached.push(blobs))
    const offInsert = onComposerInsertRequest(({ text }) => inserts.push(text))

    routeClipboardToComposer(clipboard({ files: [image()], text: 'look at this' }))
    await flushBus()
    offAttach()
    offInsert()

    expect(attached).toHaveLength(1)
    expect(inserts).toEqual(['look at this'])
  })

  it('reports an empty clipboard as unhandled', () => {
    expect(routeClipboardToComposer(clipboard())).toBe(false)
  })
})

describe('large paste on non-editable chrome', () => {
  const HUGE = 'z'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD + 1)

  const attachHandler = (result: boolean, received: string[]) =>
    onComposerAttachPastedTextRequest(detail => {
      detail.claimed = true
      received.push(detail.text)
      ackComposerAttachPastedText(detail.token, result)
    })

  it('turns a paste past the threshold into an attachment instead of composer text', async () => {
    const received: string[] = []
    const offAttach = attachHandler(true, received)
    const inserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => inserts.push(text))

    expect(routeClipboardToComposer(clipboard({ text: HUGE }))).toBe(true)
    await flushBus()
    await flushBus()
    offAttach()
    offInsert()

    expect(received).toEqual([HUGE])
    expect(inserts).toEqual([])
  })

  it('keeps a paste at or under the threshold inline', async () => {
    const received: string[] = []
    const offAttach = attachHandler(true, received)
    const inserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => inserts.push(text))

    const atThreshold = 'y'.repeat(LARGE_PASTE_ATTACHMENT_THRESHOLD)
    routeClipboardToComposer(clipboard({ text: atThreshold }))
    await flushBus()
    offAttach()
    offInsert()

    expect(received).toEqual([])
    expect(inserts).toEqual([atThreshold])
  })

  it('falls back to inline insertion with @url chipping when the target composer returns false', async () => {
    const hugeWithUrl = `https://example.com/docs ${HUGE}`
    const offAttach = attachHandler(false, [])
    const inserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => inserts.push(text))

    routeClipboardToComposer(clipboard({ text: hugeWithUrl }))
    await flushBus()
    await flushBus()
    offAttach()
    offInsert()

    expect(inserts).toHaveLength(1)
    expect(inserts[0]).toContain('@url:')
  })

  it('falls back immediately to inline insertion when no surface claims pasted text (e.g. inline edit)', async () => {
    const inserts: string[] = []
    const offInsert = onComposerInsertRequest(({ target, text }) => {
      if (target === 'tile:no-attach') {
        inserts.push(text)
      }
    })

    markActiveComposer('tile:no-attach')
    routeClipboardToComposer(clipboard({ text: HUGE }))
    await flushBus()
    await flushBus()
    offInsert()

    expect(inserts).toEqual([HUGE])
  })

  it('routes an active group-room paste to the room inline without leaking to the background chat', async () => {
    const room = document.createElement('div')
    document.body.append(room)
    releases.push(claimActiveComposer('room:group-1', room, feature => feature === 'focus' || feature === 'insert'))

    const mainAttachReceived: string[] = []
    const offAttach = onComposerAttachPastedTextRequest(detail => {
      if (detail.target === 'main') {
        detail.claimed = true
        mainAttachReceived.push(detail.text)
        ackComposerAttachPastedText(detail.token, true)
      }
    })
    const roomInserts: string[] = []
    const offInsert = onComposerInsertRequest(({ target, text }) => {
      if (target === 'room:group-1') {
        roomInserts.push(text)
      }
    })

    routeClipboardToComposer(clipboard({ text: HUGE }))
    await flushBus()
    await flushBus()
    offAttach()
    offInsert()

    expect(mainAttachReceived).toEqual([])
    expect(roomInserts).toEqual([HUGE])
  })

  it('settles false on the timeout when a claimant stops responding, and ignores a late ack', async () => {
    vi.useFakeTimers()
    const acks: Array<(ok: boolean) => void> = []
    const offAttach = onComposerAttachPastedTextRequest(detail => {
      detail.claimed = true
      acks.push(ok => ackComposerAttachPastedText(detail.token, ok))
    })

    try {
      const pending = requestComposerAttachPastedText(HUGE)
      await vi.advanceTimersByTimeAsync(6_000)
      await expect(pending).resolves.toBe(false)

      acks.forEach(ack => ack(true))
      await Promise.resolve()
      await expect(pending).resolves.toBe(false)
    } finally {
      offAttach()
      vi.useRealTimers()
    }
  })

  it('handles image-only and mixed image + large-text pastes cleanly', async () => {
    const receivedText: string[] = []
    const offAttach = attachHandler(true, receivedText)
    const attachedImages: Blob[][] = []
    const offImages = onComposerAttachImagesRequest(({ blobs }) => attachedImages.push(blobs))
    const inserts: string[] = []
    const offInsert = onComposerInsertRequest(({ text }) => inserts.push(text))

    routeClipboardToComposer(clipboard({ files: [image('first.png')] }))
    await flushBus()
    expect(receivedText).toEqual([])
    expect(attachedImages).toHaveLength(1)

    routeClipboardToComposer(clipboard({ files: [image('second.png')], text: HUGE }))
    await flushBus()
    await flushBus()
    offAttach()
    offImages()
    offInsert()

    expect(attachedImages).toHaveLength(2)
    expect(receivedText).toEqual([HUGE])
    expect(inserts).toEqual([])
  })
})

describe('handleWindowPaste', () => {
  it('swallows a routed paste on non-editable chrome', () => {
    const event = pasteEvent(clipboard({ text: 'hi' }))

    handleWindowPaste(event)

    expect(event.defaultPrevented).toBe(true)
  })

  it('yields to editable targets — they own their own paste', () => {
    const input = document.createElement('input')
    document.body.append(input)
    const event = pasteEvent(clipboard({ text: 'hi' }), input)

    handleWindowPaste(event)

    expect(event.defaultPrevented).toBe(false)
  })

  it('yields while a dialog covers the chat, like type-to-focus', () => {
    const dialog = document.createElement('div')
    dialog.setAttribute('role', 'dialog')
    document.body.append(dialog)
    const event = pasteEvent(clipboard({ text: 'hi' }))

    handleWindowPaste(event)

    expect(event.defaultPrevented).toBe(false)
  })

  it('leaves an already-handled or empty paste alone', () => {
    const handled = pasteEvent(clipboard({ text: 'hi' }))
    handled.preventDefault()
    const before = handled.defaultPrevented

    handleWindowPaste(handled)
    expect(before).toBe(true)

    const empty = pasteEvent(clipboard())
    handleWindowPaste(empty)
    expect(empty.defaultPrevented).toBe(false)
  })
})
