import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import {
  type ImagePinEditAdapter,
  type ImagePinEditCapability,
  type ImagePinRemovalBatch,
  registerImagePinEditAdapter
} from '@/lib/image-pins/adapter'
import { sha256Hex } from '@/lib/image-pins/source-hash'
import { displayToOriginal } from '@/lib/removal-mask/orientation'
import { decodeStoredPng } from '@/lib/removal-mask/png'
import { $imagePinDrafts, imagePinDraftKey, resetImagePinSessions } from '@/store/image-pins'
import { resetTranscriptLightbox } from '@/store/transcript-lightbox'

import { ZoomableImage } from './zoomable-image'

// The owner-pinned file read (`imagePinResultSrc` → `resolveMediaDisplaySrc`), stubbed at the media seam.
const ownerRead = vi.hoisted(() => ({ src: vi.fn<(path: string, owner?: unknown) => Promise<string>>() }))

vi.mock('@/lib/media', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  resolveMediaDisplaySrc: ownerRead.src
}))

const SRC = 'https://example.com/photo.jpg'
const ALT = 'rotated photo'
const SOURCE_PATH = '/home/u/.hermes/cache/images/photo.jpg'
const TARGET = { model: 'edit-1', provider: 'Mask fixture', provider_id: 'maskfixture' }
const OWNER = { connectionId: 'box-2', profile: 'art', sessionId: 'stored-1', sourcePath: SOURCE_PATH }

/** JPEG header carrying EXIF Orientation 6 (stored 40x24, shown 24 wide x 40 tall). */
function rotatedJpeg(): Uint8Array {
  const tiff = [0x49, 0x49, 0x2a, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0]
  const app1 = [0x45, 0x78, 0x69, 0x66, 0, 0, ...tiff]
  const len = app1.length + 2

  return Uint8Array.from([0xff, 0xd8, 0xff, 0xe1, len >> 8, len & 0xff, ...app1, 0xff, 0xda, 0, 2])
}

const BYTES = rotatedJpeg()

function supported(removalMask: { format: 'alpha-transparent'; maxPixels: null | number } | null) {
  return {
    kind: 'supported',
    model: TARGET.model,
    provider: TARGET.provider,
    removalMask,
    route: { connectionId: 'box-2', profile: 'art' },
    sourcePath: SOURCE_PATH,
    target: TARGET
  } satisfies ImagePinEditCapability
}

async function openLightbox(adapter: ImagePinEditAdapter) {
  registerImagePinEditAdapter({ draftOwner: async () => OWNER, ...adapter })
  await act(async () => {
    render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <ZoomableImage alt={ALT} pinSource={{ path: SOURCE_PATH, sessionId: 'stored-1' }} src={SRC} />
      </I18nProvider>
    )
  })
  await act(async () => {
    fireEvent.click(screen.getByAltText(ALT).closest('button')!)
  })
  const dialog = screen.getByRole('dialog')
  await act(async () => {
    fireEvent.click(within(dialog).getByRole('button', { name: 'Mark corrections' }))
  })

  return dialog
}

function paint(svg: Element, points: Array<[number, number]>) {
  const [first, ...rest] = points
  fireEvent.pointerDown(svg, { buttons: 1, clientX: first[0], clientY: first[1], pointerId: 1 })

  for (const [x, y] of rest) {
    fireEvent.pointerMove(svg, { buttons: 1, clientX: x, clientY: y, pointerId: 1 })
  }

  fireEvent.pointerUp(svg, { pointerId: 1 })
}

async function brushSurface(dialog: HTMLElement) {
  await act(async () => {
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove area' }))
  })
  const svg = await waitFor(() => within(dialog).getByTestId('removal-brush-surface'))
  // Shown at 2x: 48 x 80 client px for the 24 x 40 displayed photo.
  svg.getBoundingClientRect = () => ({
    bottom: 80,
    height: 80,
    left: 0,
    right: 48,
    top: 0,
    width: 48,
    x: 0,
    y: 0,
    toJSON: () => ({})
  })

  return svg
}

describe('lightbox removal brush', () => {
  beforeEach(() => {
    ownerRead.src.mockReset().mockImplementation(async path => path)
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(BYTES.slice()))
    )
    // The browser lays the EXIF-6 photo out rotated: natural box is the DISPLAY size.
    vi.spyOn(HTMLImageElement.prototype, 'naturalWidth', 'get').mockReturnValue(24)
    vi.spyOn(HTMLImageElement.prototype, 'naturalHeight', 'get').mockReturnValue(40)
  })

  afterEach(() => {
    cleanup()
    registerImagePinEditAdapter(null)
    resetImagePinSessions()
    resetTranscriptLightbox()
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('is not offered unless the backend declares removal_mask and the adapter can submit it', async () => {
    const submit = vi.fn()
    const dialog = await openLightbox({ capability: async () => supported(null), submit, submitRemoval: vi.fn() })
    await waitFor(() => expect(within(dialog).getByRole('button', { name: 'Add pin at center' })).toBeTruthy())
    expect(within(dialog).queryByRole('button', { name: 'Remove area' })).toBeNull()
  })

  it('is not offered by an adapter that cannot submit a mask, even when declared', async () => {
    const submit = vi.fn()
    const noSubmit = await openLightbox({
      capability: async () => supported({ format: 'alpha-transparent', maxPixels: null }),
      submit
    })
    await waitFor(() => expect(within(noSubmit).getByRole('button', { name: 'Add pin at center' })).toBeTruthy())
    expect(within(noSubmit).queryByRole('button', { name: 'Remove area' })).toBeNull()
  })

  it('paints a rotated photo, undoes/redoes, and submits one confirmed original-space mask bound to the bytes', async () => {
    let resolveRemoval: (value: { image: string; ok: true }) => void = () => {}
    const submitRemoval = vi.fn(
      (_batch: ImagePinRemovalBatch) => new Promise<{ image: string; ok: true }>(resolve => (resolveRemoval = resolve))
    )
    const submit = vi.fn()
    const dialog = await openLightbox({
      capability: async () => supported({ format: 'alpha-transparent', maxPixels: 16_000_000 }),
      submit,
      submitRemoval
    })
    const svg = await brushSurface(dialog)

    paint(svg, [
      [4, 4],
      [20, 4]
    ])
    paint(svg, [
      [4, 60],
      [20, 60]
    ])
    expect(svg.querySelectorAll('mask path')).toHaveLength(2)
    fireEvent.click(within(dialog).getByRole('button', { name: 'Undo' }))
    fireEvent.click(within(dialog).getByRole('button', { name: 'Redo' }))
    fireEvent.click(within(dialog).getByRole('button', { name: 'Undo' }))
    expect(svg.querySelectorAll('mask path')).toHaveLength(1)
    // A stroke never places a pin or closes the viewer.
    expect(dialog.querySelectorAll('[data-slot="image-pin-marker"]')).toHaveLength(0)
    expect(screen.getByRole('dialog')).toBeTruthy()

    // Remove only asks; nothing is sent until the confirm names the backend.
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
    expect(submitRemoval).not.toHaveBeenCalled()
    expect(within(dialog).getByText('Remove the painted area with Mask fixture (edit-1)?')).toBeTruthy()
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
    })
    expect(submitRemoval).toHaveBeenCalledTimes(1)
    expect(submit).not.toHaveBeenCalled()

    const batch = submitRemoval.mock.calls[0][0]
    expect(batch.sourceSha256).toBe(await sha256Hex(BYTES.slice().buffer))
    expect(batch.confirmed).toMatchObject({ removalMask: { format: 'alpha-transparent' }, target: TARGET })
    expect([batch.mask.width, batch.mask.height, batch.mask.space, batch.mask.format]).toEqual([
      40,
      24,
      'original',
      'alpha-transparent'
    ])
    const decoded = decodeStoredPng(batch.mask.png)
    expect([decoded.width, decoded.height, decoded.channels]).toEqual([40, 24, 4])
    const alpha = (p: { x: number; y: number }) => decoded.data[(Math.floor(p.y) * 40 + Math.floor(p.x)) * 4 + 3]
    // The kept stroke (display y≈2) is transparent in original space; the undone one (display y≈30) is not.
    expect(alpha(displayToOriginal({ x: 6, y: 2 }, { height: 24, width: 40 }, 6))).toBe(0)
    expect(alpha(displayToOriginal({ x: 6, y: 30 }, { height: 24, width: 40 }, 6))).toBe(255)

    await act(async () => resolveRemoval({ image: '/home/u/.hermes/cache/images/photo-removed.png', ok: true }))
    expect(within(dialog).getByText('Edit ready. Check the result.')).toBeTruthy()
    expect(dialog.querySelector('[data-image-pin-result]')?.getAttribute('data-image-pin-result')).toBe(
      '/home/u/.hermes/cache/images/photo-removed.png'
    )
    expect(svg.querySelectorAll('mask path')).toHaveLength(0)
  })

  it('keeps one pending removal across tool switches and close/reopen, and success keeps later strokes', async () => {
    let finish: (value: { image: string; ok: true }) => void = () => {}
    const submitRemoval = vi.fn(
      (_batch: ImagePinRemovalBatch) => new Promise<{ image: string; ok: true }>(resolve => (finish = resolve))
    )
    const adapter: ImagePinEditAdapter = {
      capability: async () => supported({ format: 'alpha-transparent', maxPixels: null }),
      draftOwner: async () => OWNER,
      submit: vi.fn(),
      submitRemoval
    }
    let dialog = await openLightbox(adapter)
    let svg = await brushSurface(dialog)

    paint(svg, [
      [4, 4],
      [20, 4]
    ])
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
    })
    expect(submitRemoval).toHaveBeenCalledTimes(1)

    // Pins → Remove area while the request is unresolved: still pending, no second send offered.
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Pins' }))
    })
    svg = await brushSurface(dialog)
    expect(within(dialog).getByRole('button', { name: 'Sending…' })).toHaveProperty('disabled', true)
    expect(within(dialog).queryByRole('button', { name: 'Remove' })).toBeNull()
    paint(svg, [
      [4, 60],
      [20, 60]
    ])
    expect(svg.querySelectorAll('mask path')).toHaveLength(2)

    // Close and reopen: the strokes and the pending send belong to the owner's draft, not the component.
    cleanup()
    resetTranscriptLightbox()
    dialog = await openLightbox(adapter)
    svg = await brushSurface(dialog)
    expect(svg.querySelectorAll('mask path')).toHaveLength(2)
    expect(within(dialog).getByRole('button', { name: 'Sending…' })).toHaveProperty('disabled', true)

    await act(async () => finish({ image: '/home/u/.hermes/cache/images/photo-removed.png', ok: true }))
    expect(within(dialog).getByText('Edit ready. Check the result.')).toBeTruthy()
    // Only the submitted stroke is settled; the one painted while pending stays.
    expect(svg.querySelectorAll('mask path')).toHaveLength(1)
    expect(submitRemoval).toHaveBeenCalledTimes(1)

    // The result survives another close/reopen.
    cleanup()
    resetTranscriptLightbox()
    dialog = await openLightbox(adapter)
    await brushSurface(dialog)
    expect(within(dialog).getByText('Edit ready. Check the result.')).toBeTruthy()
  })

  it('drops kept strokes when the file now holds different bytes of the same size', async () => {
    const adapter: ImagePinEditAdapter = {
      capability: async () => supported({ format: 'alpha-transparent', maxPixels: null }),
      draftOwner: async () => OWNER,
      submit: vi.fn(),
      submitRemoval: vi.fn()
    }
    let dialog = await openLightbox(adapter)
    paint(await brushSurface(dialog), [
      [4, 4],
      [20, 4]
    ])

    cleanup()
    resetTranscriptLightbox()
    // Same 24 x 40 photo, same EXIF orientation, different bytes (different SHA-256).
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response(Uint8Array.from([...BYTES, 0])))
    )
    dialog = await openLightbox(adapter)
    const svg = await brushSurface(dialog)
    expect(svg.querySelectorAll('mask path')).toHaveLength(0)
  })

  it('after source_changed lands on a reopened lightbox, shows the owner re-read and repaints only on its fresh bytes', async () => {
    // The transcript keeps serving the stale cached bytes; only the owner's file read is fresh.
    const FRESH = 'data:image/jpeg;base64,ZnJlc2g='
    const freshBytes = Uint8Array.from([...BYTES, 0])
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => new Response((url === FRESH ? freshBytes : BYTES).slice()))
    )
    ownerRead.src.mockResolvedValue(FRESH)
    const finishers: Array<(value: { code: string; error: string; ok: false } | { image: string; ok: true }) => void> = []
    const submitRemoval = vi.fn(
      (_batch: ImagePinRemovalBatch) => new Promise<{ image: string; ok: true }>(resolve => finishers.push(resolve as never))
    )
    const adapter: ImagePinEditAdapter = {
      capability: async () => supported({ format: 'alpha-transparent', maxPixels: null }),
      submit: vi.fn(),
      submitRemoval
    }
    const removeConfirmed = async (dialog: HTMLElement) => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
      await act(async () => {
        fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
      })
    }

    let dialog = await openLightbox(adapter)
    paint(await brushSurface(dialog), [
      [4, 4],
      [20, 4]
    ])
    await removeConfirmed(dialog)

    // Closed and reopened while pending; the refusal settles on the NEW lightbox.
    cleanup()
    resetTranscriptLightbox()
    dialog = await openLightbox(adapter)
    await brushSurface(dialog)
    await act(async () => finishers[0]({ code: 'source_changed', error: 'changed', ok: false }))

    await waitFor(() => expect(within(dialog).getByAltText(ALT).getAttribute('src')).toBe(FRESH))
    expect(ownerRead.src).toHaveBeenCalledWith(SOURCE_PATH, { connectionId: 'box-2', profile: 'art' })
    const svg = await brushSurface(dialog)
    expect(svg.querySelectorAll('mask path')).toHaveLength(0)
    paint(svg, [
      [4, 4],
      [20, 4]
    ])
    await removeConfirmed(dialog)

    expect(submitRemoval).toHaveBeenCalledTimes(2)
    const [stale, fresh] = submitRemoval.mock.calls.map(([batch]) => batch)
    expect(stale.sourceSha256).toBe(await sha256Hex(BYTES.slice().buffer))
    expect(fresh.sourceSha256).toBe(await sha256Hex(freshBytes.slice().buffer))
    expect([fresh.mask.width, fresh.mask.height]).toEqual([stale.mask.width, stale.mask.height])
  })

  it('offers no repaint when the owner file still reads as the refused bytes', async () => {
    ownerRead.src.mockResolvedValue('data:image/jpeg;base64,c3RhbGU=')
    let finish: (value: { code: string; error: string; ok: false }) => void = () => {}
    const submitRemoval = vi.fn(() => new Promise<never>(resolve => (finish = resolve as never)))
    const dialog = await openLightbox({
      capability: async () => supported({ format: 'alpha-transparent', maxPixels: null }),
      submit: vi.fn(),
      submitRemoval
    })
    paint(await brushSurface(dialog), [
      [4, 4],
      [20, 4]
    ])
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
    })
    await act(async () => finish({ code: 'source_changed', error: 'changed', ok: false }))

    await waitFor(() => expect(within(dialog).getByText(/Could not read this image/)).toBeTruthy())
    expect(within(dialog).queryByTestId('removal-brush-surface')).toBeNull()
    expect(within(dialog).getByAltText(ALT).getAttribute('src')).toBe(SRC)
  })

  it("never reads another owner's file into this draft after a machine switch", async () => {
    let machine = 'box-a'
    const ownerA = imagePinDraftKey({ ...OWNER, connectionId: 'box-a' })
    // Each owner's re-read is its own (different) file.
    ownerRead.src.mockImplementation(async (_path, owner) => `data:image/jpeg;base64,${btoa(String((owner as { connectionId?: string })?.connectionId))}`)
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: string) => new Response(url.startsWith('data:') ? Uint8Array.from([...BYTES, 1]) : BYTES.slice()))
    )
    // The current machine's owner says its file changed; any other route is refused as stale.
    const submitRemoval = vi.fn(async (batch: ImagePinRemovalBatch) =>
      batch.confirmed.route?.connectionId === machine
        ? { code: 'source_changed', error: 'changed', ok: false as const }
        : { code: 'stale_target', error: 'machine changed', ok: false as const }
    )
    const dialog = await openLightbox({
      capability: async () => ({ ...supported({ format: 'alpha-transparent', maxPixels: null }), route: { connectionId: machine, profile: 'art' } }),
      draftOwner: async () => ({ ...OWNER, connectionId: machine }),
      submit: vi.fn(),
      submitRemoval
    })
    const paintAndRemove = async () => {
      await waitFor(() => within(dialog).getByRole('button', { name: 'Remove area' }))
      paint(await brushSurface(dialog), [
        [4, 4],
        [20, 4]
      ])
      fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
      await act(async () => {
        fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
      })
    }

    // Painted for owner A; the chat's owner moves to box-b before the confirm.
    await waitFor(() => within(dialog).getByRole('button', { name: 'Remove area' }))
    paint(await brushSurface(dialog), [
      [4, 4],
      [20, 4]
    ])
    fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
    machine = 'box-b'
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Remove' }))
    })
    await waitFor(() => expect($imagePinDrafts.get()[ownerA]?.removal?.send).toMatchObject({ kind: 'failed' }))

    // Paint and remove again: box-b says its file changed, which re-reads box-b's file.
    await paintAndRemove()
    await waitFor(() => expect(ownerRead.src).toHaveBeenCalledWith(SOURCE_PATH, { connectionId: 'box-b', profile: 'art' }))
    await act(async () => {})

    // Owner A's draft never shows (or binds strokes to) owner B's file.
    expect($imagePinDrafts.get()[ownerA]?.removal?.shown ?? null).toBeNull()
    expect(submitRemoval.mock.calls.filter(([batch]) => batch.confirmed.route?.connectionId === 'box-a')).toEqual([])
  })

  it('initializes the brush once a delayed decode lands, instead of failing the read', async () => {
    let decoded = false
    vi.spyOn(HTMLImageElement.prototype, 'naturalWidth', 'get').mockImplementation(() => (decoded ? 24 : 0))
    vi.spyOn(HTMLImageElement.prototype, 'naturalHeight', 'get').mockImplementation(() => (decoded ? 40 : 0))
    const dialog = await openLightbox({
      capability: async () => supported({ format: 'alpha-transparent', maxPixels: null }),
      submit: vi.fn(),
      submitRemoval: vi.fn()
    })
    await waitFor(() => expect(within(dialog).getByRole('button', { name: 'Remove area' })).toBeTruthy())
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Remove area' }))
    })
    await act(async () => {})
    expect(within(dialog).queryByText(/Could not read this image/)).toBeNull()

    decoded = true
    await act(async () => {
      fireEvent.load(within(dialog).getByAltText(ALT))
    })
    await waitFor(() => expect(within(dialog).getByTestId('removal-brush-surface')).toBeTruthy())
  })

  it('refuses a photo over the declared max_pixels instead of offering a degraded edit', async () => {
    const dialog = await openLightbox({
      capability: async () => supported({ format: 'alpha-transparent', maxPixels: 900 }),
      submit: vi.fn(),
      submitRemoval: vi.fn()
    })
    await act(async () => {
      fireEvent.click(within(dialog).getByRole('button', { name: 'Remove area' }))
    })
    await waitFor(() => expect(within(dialog).getByText(/This image is too large for removal/)).toBeTruthy())
    expect(within(dialog).queryByTestId('removal-brush-surface')).toBeNull()
  })
})
