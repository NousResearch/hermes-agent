import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { type ImagePinEditAdapter, registerImagePinEditAdapter } from '@/lib/image-pins/adapter'
import { sha256Hex } from '@/lib/image-pins/source-hash'
import {
  $imagePinDrafts,
  imagePinDraftKey,
  type ImageRemovalDraft,
  resetImagePinSessions,
  updateImageRemovalDraft
} from '@/store/image-pins'
import { resetTranscriptLightbox } from '@/store/transcript-lightbox'

import { ZoomableImage } from './zoomable-image'

const SRC = 'https://example.com/generated.png'
const ALT = 'generated scene'
const SOURCE_PATH = '/home/u/.hermes/cache/images/generated.png'
let served = 'pixels-v1'

// Owner of each stored session, as the session-owner ladder would resolve it.
const OWNERS: Record<string, { connectionId: string; profile: string }> = {
  'stored-1': { connectionId: 'local', profile: 'default' },
  'stored-2': { connectionId: 'local', profile: 'work' }
}

const draftOwner: NonNullable<ImagePinEditAdapter['draftOwner']> = async source =>
  source.sessionId && OWNERS[source.sessionId] ? { ...OWNERS[source.sessionId], sessionId: source.sessionId, sourcePath: source.path } : null

function withOwnerAdapter(adapter: Omit<ImagePinEditAdapter, 'draftOwner'>) {
  registerImagePinEditAdapter({ ...adapter, draftOwner })
}

async function openEditor({
  ready = true,
  sessionId = 'stored-1',
  src = SRC
}: { ready?: boolean; sessionId?: string; src?: string } = {}) {
  await act(async () => {
    render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <ZoomableImage alt={ALT} pinSource={{ path: SOURCE_PATH, sessionId }} src={src} />
      </I18nProvider>
    )
  })
  await act(async () => {
    fireEvent.click(screen.getByAltText(ALT).closest('button')!)
  })
  const dialog = screen.getByRole('dialog')
  const toggle = within(dialog).getByRole('button', { name: 'Mark corrections' })
  expect(toggle.getAttribute('aria-pressed')).toBe('false')
  await act(async () => {
    fireEvent.click(toggle)
  })
  ready &&
    (await waitFor(() =>
      expect(within(dialog).getByRole('button', { name: 'Add pin at center' })).toHaveProperty('disabled', false)
    ))

  return dialog
}

// The draft `openEditor()` edits by default (stored-1 → local/default).
const DRAFT_KEY = imagePinDraftKey({ connectionId: 'local', profile: 'default', sessionId: 'stored-1', sourcePath: SOURCE_PATH })

/** What the removal brush records on the shared draft after `source_changed` (refusal, then owner re-read). */
async function setRemoval(patch: Partial<ImageRemovalDraft>) {
  await act(async () => updateImageRemovalDraft(DRAFT_KEY, current => ({ ...current, ...patch })))
}

async function writePin(dialog: HTMLElement, number: number, note: string) {
  await act(async () => {
    fireEvent.click(within(dialog).getByRole('button', { name: 'Add pin at center' }))
  })
  fireEvent.change(within(dialog).getByRole('textbox', { name: `Correction for pin ${number}` }), { target: { value: note } })
}

const sendButton = (dialog: HTMLElement) => within(dialog).getByRole('button', { name: /Send \d+ correction/ })

function setImageBox(dialog: HTMLElement, box: { height: number; left: number; top: number; width: number }) {
  const img = within(dialog).getByRole('img') as HTMLImageElement
  img.getBoundingClientRect = () =>
    ({ ...box, bottom: box.top + box.height, right: box.left + box.width, x: box.left, y: box.top, toJSON: () => box }) as DOMRect

  return img
}

function clickImageAt(img: HTMLElement, clientX: number, clientY: number) {
  const stage = img.parentElement!
  fireEvent.pointerDown(stage, { button: 0, clientX, clientY, pointerId: 1 })
  fireEvent.pointerUp(stage, { button: 0, clientX, clientY, pointerId: 1 })
  fireEvent.click(stage, { clientX, clientY })
}

function markers(dialog: HTMLElement) {
  return Array.from(dialog.querySelectorAll<HTMLElement>('[data-slot="image-pin-marker"]')).map(marker => ({
    left: marker.style.left,
    number: marker.dataset.pinNumber,
    top: marker.style.top
  }))
}

describe('lightbox correction pins', () => {
  beforeEach(() => {
    served = 'pixels-v1'
    vi.stubGlobal('fetch', vi.fn(async () => new Response(new TextEncoder().encode(served))))
    withOwnerAdapter({
      capability: async () => ({ kind: 'unsupported', reason: 'no-backend' }),
      submit: async () => ({ error: 'unused', ok: false })
    })
  })

  afterEach(() => {
    cleanup()
    registerImagePinEditAdapter(null)
    resetImagePinSessions()
    resetTranscriptLightbox()
    vi.unstubAllGlobals()
  })

  it('keeps two zoomed pins on target through a resize and drops them when the bytes change', async () => {
    const dialog = await openEditor()

    // Pin 1 at fit size: 25% across, 50% down.
    let img = setImageBox(dialog, { height: 400, left: 100, top: 100, width: 800 })
    await act(async () => clickImageAt(img, 300, 300))

    // Zoom in, then pin 2 on the transformed (larger, panned) box: 75% / 25%.
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Zoom in' }))
    })
    img = setImageBox(dialog, { height: 800, left: -300, top: -100, width: 1600 })
    await act(async () => clickImageAt(img, -300 + 1600 * 0.75, -100 + 800 * 0.25))

    // The dialog is still open: a click while marking places a pin, it never closes.
    expect(screen.getByRole('dialog')).toBeTruthy()
    const placed = markers(dialog)
    expect(placed).toEqual([
      { left: '25%', number: '1', top: '50%' },
      { left: '75%', number: '2', top: '25%' }
    ])

    // A window resize only changes the on-screen box; pins are stored in image space.
    setImageBox(dialog, { height: 150, left: 0, top: 0, width: 300 })
    await act(async () => {
      window.dispatchEvent(new Event('resize'))
    })
    expect(markers(dialog)).toEqual(placed)

    // The same URL now serves different bytes: old pins must not land on new pixels.
    served = 'pixels-v2'
    await act(async () => {
      fireEvent.load(img)
    })
    await waitFor(() => expect(markers(dialog)).toEqual([]))
    expect(within(dialog).getByText('The image changed, so the earlier pins were cleared.')).toBeTruthy()
  })

  it('keeps Send unavailable without an editing backend and needs an explicit confirm when one exists', async () => {
    const dialog = await openEditor()

    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Add pin at center' }))
    })
    fireEvent.change(within(dialog).getByRole('textbox', { name: 'Correction for pin 1' }), {
      target: { value: 'make the sky orange' }
    })

    // A provider that cannot edit images: still unavailable, named, no text-only fallback.
    const submit = vi.fn<ImagePinEditAdapter['submit']>(async () => ({ image: '/home/u/.hermes/cache/images/edited.png', ok: true }))
    await act(async () => {
      withOwnerAdapter({
        capability: async () => ({ kind: 'unsupported', provider: 'TextOnly', reason: 'provider-cannot-edit' }),
        submit
      })
    })
    await waitFor(() => expect(within(dialog).getByText(/TextOnly cannot edit images/)).toBeTruthy())
    expect(within(dialog).getByRole('button', { name: /Send 1 correction/ })).toHaveProperty('disabled', true)

    await act(async () => {
      withOwnerAdapter({
        capability: async () => ({ kind: 'supported', model: 'edit-1', provider: 'PixelEdit' }),
        submit
      })
    })
    const send = await waitFor(() => {
      const button = within(dialog).getByRole('button', { name: /Send 1 correction/ })
      expect(button).toHaveProperty('disabled', false)

      return button
    })

    await act(async () => {
      fireEvent.click(send)
    })
    expect(submit).not.toHaveBeenCalled()
    expect(within(dialog).getByText('Send 1 correction to PixelEdit (edit-1)?')).toBeTruthy()

    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Send' }))
    })
    expect(submit).toHaveBeenCalledTimes(1)
    expect(submit.mock.calls[0][0]).toMatchObject({
      coordinateSpace: 'normalized',
      pins: [{ note: 'make the sky orange', number: 1, x: 0.5, y: 0.5 }],
      confirmed: { model: 'edit-1', provider: 'PixelEdit' },
      sourceUrl: SRC
    })
    expect(submit.mock.calls[0][0].sourceSha256).toMatch(/^[0-9a-f]{64}$/)
    expect(within(dialog).getByText('Corrections sent.')).toBeTruthy()
    expect(dialog.querySelector('[data-slot="image-pin-result"]')?.getAttribute('data-image-pin-result')).toBe(
      '/home/u/.hermes/cache/images/edited.png'
    )
  })

  it('moves and removes a focused pin from the keyboard', async () => {
    const dialog = await openEditor()

    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Add pin at center' }))
    })
    const marker = within(dialog).getByRole('button', { name: 'Pin 1' })
    fireEvent.keyDown(marker, { key: 'ArrowRight', shiftKey: true })
    fireEvent.keyDown(marker, { key: 'ArrowUp' })
    const [moved] = markers(dialog)
    expect(parseFloat(moved.left)).toBeCloseTo(55, 6)
    expect(parseFloat(moved.top)).toBeCloseTo(49, 6)

    fireEvent.keyDown(within(dialog).getByRole('button', { name: 'Pin 1' }), { key: 'Delete' })
    expect(markers(dialog)).toEqual([])
  })

  it('keeps drafts apart per owner for the same data URL, and never keys them by it', async () => {
    const dataUrl = `data:image/png;base64,${'A'.repeat(4096)}`
    let dialog = await openEditor({ sessionId: 'stored-1', src: dataUrl })
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Add pin at center' }))
    })
    fireEvent.change(within(dialog).getByRole('textbox', { name: 'Correction for pin 1' }), {
      target: { value: 'default profile note' }
    })

    // Same bytes, same URL, another profile's chat: an empty draft, not the first chat's note.
    cleanup()
    resetTranscriptLightbox()
    dialog = await openEditor({ sessionId: 'stored-2', src: dataUrl })
    expect(markers(dialog)).toEqual([])

    // Back to the first chat: its note is still there.
    cleanup()
    resetTranscriptLightbox()
    dialog = await openEditor({ sessionId: 'stored-1', src: dataUrl })
    await waitFor(() =>
      expect(within(dialog).getByRole('textbox', { name: 'Correction for pin 1' })).toHaveProperty('value', 'default profile note')
    )
    expect(Object.keys($imagePinDrafts.get()).some(key => key.includes('data:'))).toBe(false)
  })

  it('keeps edits made while a send is pending, and its result across close and reopen', async () => {
    let finish: (value: Awaited<ReturnType<ImagePinEditAdapter['submit']>>) => void = () => {}
    const submit = vi.fn<ImagePinEditAdapter['submit']>(() => new Promise(resolve => (finish = resolve)))
    withOwnerAdapter({ capability: async () => ({ kind: 'supported', model: 'edit-1', provider: 'PixelEdit' }), submit })
    let dialog = await openEditor()

    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Add pin at center' }))
    })
    fireEvent.change(within(dialog).getByRole('textbox', { name: 'Correction for pin 1' }), { target: { value: 'sent note' } })
    const send = await waitFor(() => {
      const button = within(dialog).getByRole('button', { name: /Send 1 correction/ })
      expect(button).toHaveProperty('disabled', false)

      return button
    })
    await act(async () => {
      fireEvent.click(send)
    })
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Send' }))
    })
    expect(submit).toHaveBeenCalledTimes(1)

    // While the request is pending: a second pin with its own note.
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Add pin at center' }))
    })
    fireEvent.change(within(dialog).getByRole('textbox', { name: 'Correction for pin 2' }), { target: { value: 'later note' } })

    // Close the lightbox, let the edit finish, reopen.
    cleanup()
    resetTranscriptLightbox()
    await act(async () => finish({ image: '/home/u/.hermes/cache/images/edited.png', ok: true }))
    dialog = await openEditor()

    await waitFor(() => expect(within(dialog).getByText('Corrections sent.')).toBeTruthy())
    expect(within(dialog).queryByRole('textbox', { name: 'Correction for pin 1' })).toBeNull()
    expect(within(dialog).getByRole('textbox', { name: 'Correction for pin 2' })).toHaveProperty('value', 'later note')
  })

  it('caps pins at 20 and notes at 500 characters, and says so', async () => {
    const dialog = await openEditor()
    const add = within(dialog).getByRole('button', { name: 'Add pin at center' })

    for (let i = 0; i < 21; i += 1) {
      await act(async () => {
        fireEvent.click(add)
      })
    }

    expect(markers(dialog)).toHaveLength(20)
    expect(add).toHaveProperty('disabled', true)
    expect(within(dialog).getByText('Up to 20 pins per edit.')).toBeTruthy()

    const note = within(dialog).getByRole('textbox', { name: 'Correction for pin 1' })
    fireEvent.change(note, { target: { value: '🙂'.repeat(600) } })
    expect(Array.from((note as HTMLTextAreaElement).value)).toHaveLength(500)
    expect(within(dialog).getAllByText('Notes are limited to 500 characters.').length).toBeGreaterThan(0)
  })

  it('binds pins to the owner re-read the lightbox shows, not the cached transcript source, across a remount', async () => {
    const FRESH = 'data:image/png;base64,ZnJlc2g='
    const freshText = 'pixels-fresh'
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => new Response(new TextEncoder().encode(url === FRESH ? freshText : served)))
    )
    const submit = vi.fn<ImagePinEditAdapter['submit']>(async () => ({ image: '/home/u/.hermes/cache/images/edited.png', ok: true }))
    withOwnerAdapter({ capability: async () => ({ kind: 'supported', model: 'edit-1', provider: 'PixelEdit' }), submit })
    let dialog = await openEditor()
    await writePin(dialog, 1, 'placed on the cached bytes')

    // A brush refresh replaced the stale cache with the owner's file; the lightbox reopens on it.
    cleanup()
    resetTranscriptLightbox()
    await setRemoval({ shown: { sha256: await sha256Hex(new TextEncoder().encode(freshText).buffer), src: FRESH } })
    dialog = await openEditor()

    expect(within(dialog).getByAltText(ALT).getAttribute('src')).toBe(FRESH)
    await waitFor(() => expect(markers(dialog)).toEqual([]))
    expect(within(dialog).getByText('The image changed, so the earlier pins were cleared.')).toBeTruthy()

    await writePin(dialog, 2, 'placed on the fresh bytes')
    await act(async () => {
      fireEvent.click(await waitFor(() => sendButton(dialog)))
    })
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Send' }))
    })
    expect(submit).toHaveBeenCalledTimes(1)
    expect(submit.mock.calls[0][0]).toMatchObject({
      pins: [{ note: 'placed on the fresh bytes', number: 2 }],
      sourceSha256: await sha256Hex(new TextEncoder().encode(freshText).buffer),
      sourceUrl: FRESH
    })
  })

  it("never sends one owner's pins on a route re-resolved for another owner after a machine switch", async () => {
    let machine = 'box-a'
    // The route reaching the current machine succeeds; any other is refused as stale.
    const submit = vi.fn<ImagePinEditAdapter['submit']>(async batch =>
      batch.confirmed.route?.connectionId === machine
        ? { image: '/home/u/.hermes/cache/images/edited.png', ok: true }
        : { code: 'stale_target', error: 'machine changed', ok: false }
    )
    registerImagePinEditAdapter({
      capability: async () => ({
        kind: 'supported',
        model: 'edit-1',
        provider: 'PixelEdit',
        route: { connectionId: machine, profile: 'art' },
        sourcePath: SOURCE_PATH
      }),
      draftOwner: async source => ({ connectionId: machine, profile: 'art', sessionId: source.sessionId ?? '', sourcePath: SOURCE_PATH }),
      submit
    })
    const dialog = await openEditor()
    await writePin(dialog, 1, 'note for owner A')
    await act(async () => {
      fireEvent.click(await waitFor(() => (expect(sendButton(dialog)).toHaveProperty('disabled', false), sendButton(dialog))))
    })

    // The chat's owner moves to another machine before the confirm.
    machine = 'box-b'
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Send' }))
    })
    await waitFor(() => expect(within(dialog).queryByText('Checking image editing support…')).toBeNull())

    // Whatever is offered next, a second confirm must not carry owner A's note to box-b.
    if (!(sendButton(dialog) as HTMLButtonElement).disabled) {
      await act(async () => {
        fireEvent.click(sendButton(dialog))
      })
      await act(async () => {
        fireEvent.click(within(dialog).getByRole('button', { name: 'Send' }))
      })
    }

    expect(submit.mock.calls.filter(([batch]) => batch.confirmed.route?.connectionId === 'box-b')).toEqual([])
    const ownerA = imagePinDraftKey({ connectionId: 'box-a', profile: 'art', sessionId: 'stored-1', sourcePath: SOURCE_PATH })
    expect($imagePinDrafts.get()[ownerA]?.session.pins.map(pin => pin.note)).toEqual(['note for owner A'])
  })

  it('saves the owner re-read the lightbox shows, not the stale cached source', async () => {
    const FRESH = 'data:image/png;base64,ZnJlc2g='
    const saveImageFromUrl = vi.fn(async () => true)
    vi.stubGlobal('hermesDesktop', { saveImageFromUrl })
    await setRemoval({ shown: { sha256: 'fresh-digest', src: FRESH } })
    const dialog = await openEditor({ ready: false })
    expect(within(dialog).getByAltText(ALT).getAttribute('src')).toBe(FRESH)

    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Download image' }))
    })
    expect(saveImageFromUrl).toHaveBeenCalledWith(FRESH)
  })

  it('refuses to send or add pins while the owner re-read is pending, including after a remount', async () => {
    const submit = vi.fn<ImagePinEditAdapter['submit']>(async () => ({ image: '/home/u/.hermes/cache/images/edited.png', ok: true }))
    withOwnerAdapter({ capability: async () => ({ kind: 'supported', model: 'edit-1', provider: 'PixelEdit' }), submit })
    let dialog = await openEditor()
    await writePin(dialog, 1, 'stale note')
    await waitFor(() => expect(sendButton(dialog)).toHaveProperty('disabled', false))
    // The user reached the confirm step before the refusal landed.
    await act(async () => {
      fireEvent.click(sendButton(dialog))
    })

    await setRemoval({ refused: 'refused-digest' })
    expect(within(dialog).queryByRole('button', { name: 'Send' })).toBeNull()
    expect(sendButton(dialog)).toHaveProperty('disabled', true)
    expect(within(dialog).getByRole('button', { name: 'Add pin at center' })).toHaveProperty('disabled', true)

    // Closed and reopened while the refresh is still pending: the stored `ready` digest binds nothing.
    cleanup()
    resetTranscriptLightbox()
    dialog = await openEditor({ ready: false })
    await waitFor(() => expect(within(dialog).queryByText('Checking image editing support…')).toBeNull())
    await act(async () => {
      fireEvent.load(within(dialog).getByAltText(ALT))
    })
    expect(sendButton(dialog)).toHaveProperty('disabled', true)
    expect(within(dialog).getByRole('button', { name: 'Add pin at center' })).toHaveProperty('disabled', true)
    fireEvent.click(sendButton(dialog))
    expect(within(dialog).queryByRole('button', { name: 'Send' })).toBeNull()
    expect(submit).not.toHaveBeenCalled()
  })
})
