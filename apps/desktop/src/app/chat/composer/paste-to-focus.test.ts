// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  ackComposerAttachPastedText,
  markActiveComposer,
  onComposerAttachImagesRequest,
  onComposerAttachPastedTextRequest,
  onComposerFocusRequest,
  onComposerInsertRequest
} from './focus'
import { useActiveComposerClaim } from './hooks/use-active-composer-claim'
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

const track = <T extends () => void>(release: T): T => {
  releases.push(release)

  return release
}

afterEach(() => {
  cleanup()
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
    const off = track(onComposerInsertRequest(({ text }) => inserts.push(text)))

    expect(routeClipboardToComposer(clipboard({ text: 'hello there' }))).toBe(true)
    await flushBus()
    off()

    expect(inserts).toEqual(['hello there'])
  })

  it('chips a pasted link the same way a focused paste does', async () => {
    const inserts: string[] = []
    const off = track(onComposerInsertRequest(({ text }) => inserts.push(text)))

    routeClipboardToComposer(clipboard({ text: 'see https://example.com/docs' }))
    await flushBus()
    off()

    expect(inserts[0]).toContain('@url:')
  })

  it('attaches clipboard images and pulls focus on an image-only paste', async () => {
    const attached: Blob[][] = []
    const focused: boolean[] = []
    const offAttach = track(onComposerAttachImagesRequest(({ blobs }) => attached.push(blobs)))
    const offFocus = track(onComposerFocusRequest(() => focused.push(true)))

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
    const offAttach = track(onComposerAttachImagesRequest(({ blobs }) => attached.push(blobs)))
    const offInsert = track(onComposerInsertRequest(({ text }) => inserts.push(text)))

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
    track(
      onComposerAttachPastedTextRequest(detail => {
        detail.claimed = true
        received.push(detail.text)
        ackComposerAttachPastedText(detail.token, result)
      })
    )

  it('turns a paste past the threshold into an attachment instead of composer text', async () => {
    const received: string[] = []
    const offAttach = attachHandler(true, received)
    const inserts: string[] = []
    const offInsert = track(onComposerInsertRequest(({ text }) => inserts.push(text)))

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
    const offInsert = track(onComposerInsertRequest(({ text }) => inserts.push(text)))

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
    const offInsert = track(onComposerInsertRequest(({ text }) => inserts.push(text)))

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
    const offInsert = track(
      onComposerInsertRequest(({ target, text }) => {
        if (target === 'tile:no-attach') {
          inserts.push(text)
        }
      })
    )

    markActiveComposer('tile:no-attach')
    routeClipboardToComposer(clipboard({ text: HUGE }))
    await flushBus()
    await flushBus()
    offInsert()

    expect(inserts).toEqual([HUGE])
  })

  it('routes an active group-room paste inline when unlocked and falls back to the background chat when locked', async () => {
    const room = document.createElement('div')
    document.body.append(room)
    const surfaceRef = { current: room }

    const mainAttachReceived: string[] = []
    const offAttach = track(
      onComposerAttachPastedTextRequest(detail => {
        if (detail.target === 'main') {
          detail.claimed = true
          mainAttachReceived.push(detail.text)
          ackComposerAttachPastedText(detail.token, true)
        }
      })
    )
    const roomInserts: string[] = []

    const { rerender } = renderHook(
      ({ locked }: { locked: boolean }) =>
        useActiveComposerClaim(surfaceRef, {
          available: feature => !locked || feature !== 'insert',
          focus: vi.fn(),
          insert: text => {
            roomInserts.push(text)

            return true
          },
          target: 'room:group-1'
        }),
      { initialProps: { locked: false } }
    )

    act(() => {
      room.dispatchEvent(new Event('pointerdown', { bubbles: true }))
    })

    routeClipboardToComposer(clipboard({ text: HUGE }))
    await flushBus()
    await flushBus()

    expect(mainAttachReceived).toEqual([])
    expect(roomInserts).toEqual([HUGE])

    mainAttachReceived.length = 0
    roomInserts.length = 0

    rerender({ locked: true })

    routeClipboardToComposer(clipboard({ text: HUGE }))
    await flushBus()
    await flushBus()
    offAttach()

    expect(mainAttachReceived).toEqual([HUGE])
    expect(roomInserts).toEqual([])
  })

  it('does not time out a claimed slow attach into a duplicate inline paste', async () => {
    vi.useFakeTimers()
    const acks: Array<(ok: boolean) => void> = []
    const inserts: string[] = []
    const offAttach = track(
      onComposerAttachPastedTextRequest(detail => {
        detail.claimed = true
        acks.push(ok => ackComposerAttachPastedText(detail.token, ok))
      })
    )
    const offInsert = track(onComposerInsertRequest(({ text }) => inserts.push(text)))

    try {
      routeClipboardToComposer(clipboard({ text: HUGE }))
      await vi.advanceTimersByTimeAsync(10_000)

      expect(acks).toHaveLength(1)
      expect(inserts).toEqual([])

      acks[0]!(true)
      await vi.advanceTimersByTimeAsync(10)
      expect(inserts).toEqual([])

      routeClipboardToComposer(clipboard({ text: HUGE }))
      await vi.advanceTimersByTimeAsync(10_000)

      expect(acks).toHaveLength(2)
      expect(inserts).toEqual([])

      acks[1]!(false)
      await vi.advanceTimersByTimeAsync(10)
      expect(inserts).toEqual([HUGE])
    } finally {
      offAttach()
      offInsert()
      vi.useRealTimers()
    }
  })

  it('handles image-only and mixed image + large-text pastes cleanly', async () => {
    const receivedText: string[] = []
    const offAttach = attachHandler(true, receivedText)
    const attachedImages: Blob[][] = []
    const offImages = track(onComposerAttachImagesRequest(({ blobs }) => attachedImages.push(blobs)))
    const inserts: string[] = []
    const offInsert = track(onComposerInsertRequest(({ text }) => inserts.push(text)))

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
