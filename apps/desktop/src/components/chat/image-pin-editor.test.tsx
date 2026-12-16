import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { type ImagePinEditAdapter, registerImagePinEditAdapter } from '@/lib/image-pins/adapter'
import { resetImagePinSessions } from '@/store/image-pins'
import { resetTranscriptLightbox } from '@/store/transcript-lightbox'

import { ZoomableImage } from './zoomable-image'

const SRC = 'https://example.com/generated.png'
const ALT = 'generated scene'
const SOURCE_PATH = '/home/u/.hermes/cache/images/generated.png'
let served = 'pixels-v1'

async function openEditor() {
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
  const toggle = within(dialog).getByRole('button', { name: 'Mark corrections' })
  expect(toggle.getAttribute('aria-pressed')).toBe('false')
  await act(async () => {
    fireEvent.click(toggle)
  })
  await waitFor(() => expect(within(dialog).getByRole('button', { name: 'Add pin at center' })).toHaveProperty('disabled', false))

  return dialog
}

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
      registerImagePinEditAdapter({
        capability: async () => ({ kind: 'unsupported', provider: 'TextOnly', reason: 'provider-cannot-edit' }),
        submit
      })
    })
    await waitFor(() => expect(within(dialog).getByText(/TextOnly cannot edit images/)).toBeTruthy())
    expect(within(dialog).getByRole('button', { name: /Send 1 correction/ })).toHaveProperty('disabled', true)

    await act(async () => {
      registerImagePinEditAdapter({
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
})
