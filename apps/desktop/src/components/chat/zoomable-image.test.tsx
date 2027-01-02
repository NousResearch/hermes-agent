import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { registerFloatingComposer } from '@/app/chat/composer/floating-target'
import { I18nProvider } from '@/i18n/context'
import { $activeSessionId } from '@/store/session'
import { resetTranscriptLightbox } from '@/store/transcript-lightbox'

import { TranscriptLightboxHost, ZoomableImage } from './zoomable-image'

const SRC = 'https://example.com/long-detail.png'
const ALT = 'long detail image'

async function renderImage() {
  let result!: ReturnType<typeof render>
  await act(async () => {
    result = render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <ZoomableImage alt={ALT} src={SRC} />
      </I18nProvider>
    )
  })

  return result
}

async function openLightbox() {
  const trigger = screen.getByAltText(ALT).closest('button')
  expect(trigger).toBeTruthy()
  await act(async () => {
    fireEvent.click(trigger!)
  })
}

function lightboxImg(): HTMLImageElement {
  const dialog = screen.getByRole('dialog')

  return within(dialog).getByRole('img') as HTMLImageElement
}

function scaleOf(img: HTMLElement): number {
  const match = img.style.transform.match(/scale\(([0-9.]+)\)/)

  return match ? parseFloat(match[1]) : 1
}

function translateX(img: HTMLElement): number {
  const match = img.style.transform.match(/translate\(([-0-9.]+)px/)

  return match ? parseFloat(match[1]) : 0
}

function translateY(img: HTMLElement): number {
  const match = img.style.transform.match(/translate\([-0-9.]+px,\s*([-0-9.]+)px/)

  return match ? parseFloat(match[1]) : 0
}

function percentageText(): string {
  const node = screen.getByText(/\d+%/)

  return node.textContent ?? ''
}

describe('ZoomableImage lightbox', () => {
  let unregisterComposer: (() => void) | undefined

  afterEach(() => {
    unregisterComposer?.()
    unregisterComposer = undefined
    cleanup()
    resetTranscriptLightbox()
  })

  it.each(['Escape', 'image click'] as const)(
    'returns focus to the transcript opener after closing via %s',
    async closeWith => {
      const { container } = await renderImage()
      container.dataset.chatSurface = ''
      container.dataset.composerSurfaceId = 'image-chat'
      const host = globalThis.document.createElement('div')
      host.dataset.composerOwner = 'image-chat'
      const editor = globalThis.document.createElement('div')
      editor.dataset.slot = 'composer-rich-input'
      editor.tabIndex = -1
      host.append(editor)
      container.append(host)
      unregisterComposer = registerFloatingComposer('image-chat', { groupId: 'image-zone', target: 'main' })

      const trigger = screen.getByRole('button', { name: /open image/i })
      fireEvent.keyDown(globalThis.document, { key: 'Tab' })
      trigger.focus()
      fireEvent.keyUp(trigger, { key: 'Tab' })
      fireEvent.keyDown(trigger, { key: 'Enter' })
      await openLightbox()

      await act(async () => {
        if (closeWith === 'Escape') {
          fireEvent.keyDown(globalThis.document, { key: 'Escape' })
        } else {
          fireEvent.click(lightboxImg())
        }
      })

      await waitFor(() => {
        expect(screen.queryByRole('dialog')).toBeNull()
        expect(globalThis.document.activeElement).toBe(trigger)
      })
    }
  )

  it('wheel zooms toward the cursor and prevents the page from scrolling', async () => {
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    const wheel = new WheelEvent('wheel', { bubbles: true, cancelable: true, clientX: 10, clientY: 10, deltaY: -100 })
    const preventDefault = vi.spyOn(wheel, 'preventDefault')

    await act(async () => {
      img.dispatchEvent(wheel)
    })

    expect(preventDefault).toHaveBeenCalled()
    expect(scaleOf(img)).toBeGreaterThan(1)
  })

  it('zoom buttons update the zoom percentage', async () => {
    await renderImage()
    await openLightbox()

    const zoomIn = screen.getByRole('button', { name: /zoom in/i })
    const reset = screen.getByRole('button', { name: /reset/i })
    const zoomOut = screen.getByRole('button', { name: /zoom out/i })

    await act(async () => {
      fireEvent.click(zoomIn)
    })
    expect(percentageText()).toBe('125%')

    await act(async () => {
      fireEvent.click(reset)
    })
    expect(percentageText()).toBe('100%')

    await act(async () => {
      fireEvent.click(zoomOut)
    })
    // 1 / 1.25 = 0.8 → 80%
    expect(percentageText()).toBe('80%')
  })

  it('pans after zoom but does not close the lightbox', async () => {
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /zoom in/i }))
    })
    expect(scaleOf(img)).toBeCloseTo(1.25, 5)

    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 10, clientY: 10, pointerId: 1 })
    })
    await act(async () => {
      fireEvent.pointerMove(img, { clientX: 60, clientY: 10, pointerId: 1 })
    })
    await act(async () => {
      fireEvent.pointerUp(img, { clientX: 60, clientY: 10, pointerId: 1 })
    })

    expect(translateX(img)).not.toBe(0)
    // A pan must NOT close the lightbox.
    expect(screen.getByRole('dialog')).toBeTruthy()
  })

  it('pinch zooms with two pointers', async () => {
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 1 })
    })
    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 200, clientY: 100, pointerId: 2 })
    })
    await act(async () => {
      fireEvent.pointerMove(img, { clientX: 50, clientY: 100, pointerId: 1 })
    })
    await act(async () => {
      fireEvent.pointerMove(img, { clientX: 250, clientY: 100, pointerId: 2 })
    })

    expect(scaleOf(img)).toBeGreaterThan(1)

    await act(async () => {
      fireEvent.pointerUp(img, { clientX: 50, clientY: 100, pointerId: 1 })
    })
    await act(async () => {
      fireEvent.pointerUp(img, { clientX: 250, clientY: 100, pointerId: 2 })
    })
  })

  it.each(['pointerUp', 'pointerCancel'] as const)(
    'survives a pinch move and the final %s in the same render batch',
    async endEvent => {
      await renderImage()
      await openLightbox()
      const img = lightboxImg()

      // One act = one React batch: the queued setTransform updater runs only
      // after the gesture already ended and `pinch.current` was nulled.
      await act(async () => {
        fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 1 })
        fireEvent.pointerDown(img, { clientX: 200, clientY: 100, pointerId: 2 })
        fireEvent.pointerMove(img, { clientX: 50, clientY: 100, pointerId: 1 })
        fireEvent.pointerMove(img, { clientX: 250, clientY: 100, pointerId: 2 })
        fireEvent.pointerUp(img, { clientX: 50, clientY: 100, pointerId: 1 })
        if (endEvent === 'pointerUp') {
          fireEvent.pointerUp(img, { clientX: 250, clientY: 100, pointerId: 2 })
        } else {
          fireEvent.pointerCancel(img, { clientX: 250, clientY: 100, pointerId: 2 })
        }
      })

      expect(scaleOf(img)).toBeCloseTo(2, 5)
      expect(img.style.transform).not.toContain('NaN')
      expect(screen.getByRole('dialog')).toBeTruthy()
    }
  )

  it('anchors the pinch focal point when already zoomed and panned', async () => {
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /zoom in/i }))
    })
    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 10, clientY: 10, pointerId: 9 })
      fireEvent.pointerMove(img, { clientX: 30, clientY: 20, pointerId: 9 })
      fireEvent.pointerUp(img, { clientX: 30, clientY: 20, pointerId: 9 })
    })
    const beforeScale = scaleOf(img)
    const beforeX = translateX(img)
    const beforeY = translateY(img)

    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 1 })
      fireEvent.pointerDown(img, { clientX: 200, clientY: 100, pointerId: 2 })
    })
    await act(async () => {
      fireEvent.pointerMove(img, { clientX: 120, clientY: 120, pointerId: 1 })
      fireEvent.pointerMove(img, { clientX: 260, clientY: 140, pointerId: 2 })
    })

    // The image point under the previous midpoint (150, 100) must land under
    // the new midpoint (190, 130), using the same mapping as zoomAt.
    const contentX = (150 - beforeX) / beforeScale
    const contentY = (100 - beforeY) / beforeScale
    expect(translateX(img) + scaleOf(img) * contentX).toBeCloseTo(190, 5)
    expect(translateY(img) + scaleOf(img) * contentY).toBeCloseTo(130, 5)
    expect(scaleOf(img)).toBeGreaterThan(beforeScale)

    await act(async () => {
      fireEvent.pointerUp(img, { clientX: 120, clientY: 120, pointerId: 1 })
      fireEvent.pointerUp(img, { clientX: 260, clientY: 140, pointerId: 2 })
    })
  })

  it('keeps a zero-distance pinch finite', async () => {
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 1 })
      fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 2 })
      fireEvent.pointerMove(img, { clientX: 150, clientY: 100, pointerId: 1 })
      fireEvent.pointerMove(img, { clientX: 150, clientY: 100, pointerId: 2 })
      fireEvent.pointerUp(img, { clientX: 150, clientY: 100, pointerId: 1 })
      fireEvent.pointerUp(img, { clientX: 150, clientY: 100, pointerId: 2 })
    })

    expect(img.style.transform).not.toContain('NaN')
    expect(scaleOf(img)).toBeCloseTo(1, 5)
    // The zero baseline keeps the scale at 1; the midpoint still follows.
    expect(translateX(img)).toBeCloseTo(50, 5)
    expect(translateY(img)).toBe(0)
  })

  it('treats pointer capture failures as non-fatal', async () => {
    const proto = HTMLElement.prototype
    const originalSet = Object.getOwnPropertyDescriptor(proto, 'setPointerCapture')
    const originalRelease = Object.getOwnPropertyDescriptor(proto, 'releasePointerCapture')
    Object.defineProperty(proto, 'setPointerCapture', {
      configurable: true,
      value: () => {
        throw new DOMException('no capture', 'NotFoundError')
      }
    })
    Object.defineProperty(proto, 'releasePointerCapture', {
      configurable: true,
      value: () => {
        throw new DOMException('no capture', 'NotFoundError')
      }
    })

    try {
      await renderImage()
      await openLightbox()
      const img = lightboxImg()

      await act(async () => {
        fireEvent.pointerDown(img, { clientX: 10, clientY: 10, pointerId: 1 })
        fireEvent.pointerMove(img, { clientX: 60, clientY: 10, pointerId: 1 })
        fireEvent.pointerUp(img, { clientX: 60, clientY: 10, pointerId: 1 })
      })

      expect(translateX(img)).toBeCloseTo(50, 5)
    } finally {
      if (originalSet) {
        Object.defineProperty(proto, 'setPointerCapture', originalSet)
      } else {
        delete (proto as { setPointerCapture?: unknown }).setPointerCapture
      }
      if (originalRelease) {
        Object.defineProperty(proto, 'releasePointerCapture', originalRelease)
      } else {
        delete (proto as { releasePointerCapture?: unknown }).releasePointerCapture
      }
    }
  })

  it('re-baselines the pinch when one of three fingers lifts', async () => {
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 1 })
      fireEvent.pointerDown(img, { clientX: 200, clientY: 100, pointerId: 2 })
      fireEvent.pointerDown(img, { clientX: 300, clientY: 100, pointerId: 3 })
      fireEvent.pointerUp(img, { clientX: 100, clientY: 100, pointerId: 1 })
      fireEvent.pointerMove(img, { clientX: 220, clientY: 100, pointerId: 2 })
      fireEvent.pointerMove(img, { clientX: 320, clientY: 100, pointerId: 3 })
    })

    // The remaining pair (200/300 -> 220/320) kept its 100px span and moved
    // 20px together, so the image pans 20px instead of jumping 120px.
    expect(scaleOf(img)).toBeCloseTo(1, 5)
    expect(translateX(img)).toBeCloseTo(20, 5)

    await act(async () => {
      fireEvent.pointerUp(img, { clientX: 220, clientY: 100, pointerId: 2 })
      fireEvent.pointerUp(img, { clientX: 320, clientY: 100, pointerId: 3 })
    })
  })

  it('drops an uncaptured pointer that leaves the surface so the next touch is a pan', async () => {
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /zoom in/i }))
    })
    expect(scaleOf(img)).toBeCloseTo(1.25, 5)

    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 1 })
      fireEvent.pointerLeave(img, { clientX: 100, clientY: 100, pointerId: 1 })
    })
    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 150, clientY: 100, pointerId: 2 })
      fireEvent.pointerMove(img, { clientX: 200, clientY: 100, pointerId: 2 })
      fireEvent.pointerUp(img, { clientX: 200, clientY: 100, pointerId: 2 })
    })

    expect(scaleOf(img)).toBeCloseTo(1.25, 5)
    expect(translateX(img)).toBeCloseTo(50, 5)
  })

  it('recovers from pointercancel and treats the next single-pointer gesture as a pan, not a pinch', async () => {
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    // Zoom in so panning engages (pan only applies above scale 1).
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: /zoom in/i }))
    })
    expect(scaleOf(img)).toBeCloseTo(1.25, 5)

    // Start a gesture with pointer 1, then the browser cancels it (e.g. it
    // steals the gesture for a scroll). Without cleanup the stale pointer
    // lingers and the next pointerdown is misread as a pinch.
    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 1 })
    })
    await act(async () => {
      fireEvent.pointerCancel(img, { clientX: 100, clientY: 100, pointerId: 1 })
    })

    // A fresh single pointer (id 2) should pan cleanly by 60px (100 → 160).
    await act(async () => {
      fireEvent.pointerDown(img, { clientX: 100, clientY: 100, pointerId: 2 })
    })
    await act(async () => {
      fireEvent.pointerMove(img, { clientX: 160, clientY: 100, pointerId: 2 })
    })
    await act(async () => {
      fireEvent.pointerUp(img, { clientX: 160, clientY: 100, pointerId: 2 })
    })

    // Scale is unchanged (no pinch zoom), and the image panned the expected 60px.
    expect(scaleOf(img)).toBeCloseTo(1.25, 5)
    expect(translateX(img)).toBeCloseTo(60, 5)
  })

  // The toolbar buttons zoom about the stage centre, and a click on the part of
  // the image box a zoomed-out image no longer covers closes the viewer.
  it('keeps the image centred across button zooms and closes on a click beside a zoomed-out image', async () => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(100, 100, 400, 300))
    await renderImage()
    await openLightbox()
    const img = lightboxImg()

    for (const name of [/zoom in/i, /zoom in/i, /zoom out/i, /zoom out/i, /zoom out/i]) {
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name }))
      })
    }

    expect(scaleOf(img)).toBeCloseTo(0.8, 5)
    expect(img.style.transform).toMatch(/^translate\(0px, 0px\)/)

    await act(async () => {
      fireEvent.click(img.parentElement!)
    })

    expect(screen.queryByRole('dialog')).toBeNull()
    vi.restoreAllMocks()
  })
})

describe('ZoomableImage gallery', () => {
  afterEach(() => {
    cleanup()
    resetTranscriptLightbox()
  })

  const shown = () => (within(screen.getByRole('dialog')).getByRole('img') as HTMLImageElement).src

  // The viewer owns the sideways arrows while open: a key it uses (or ignores
  // at the gallery's end, or with no gallery) never reaches the page or dialog
  // that rendered the thumbnails, where it would page the plugin catalog.
  it('keeps every sideways arrow inside the viewer', async () => {
    const outer = vi.fn()

    await renderWithI18n(
      <div onKeyDown={event => outer(event.key)}>
        <section data-lightbox-gallery="">
          <ZoomableImage alt="first" src="https://e.x/a.png" />
          <ZoomableImage alt="second" src="https://e.x/b.png" />
        </section>
        <ZoomableImage alt="alone" src="https://e.x/z.png" />
      </div>
    )

    await act(async () => {
      fireEvent.click(screen.getByAltText('first').closest('button')!)
    })

    for (const key of ['ArrowLeft', 'ArrowRight', 'ArrowRight']) {
      await act(async () => {
        fireEvent.keyDown(screen.getByRole('dialog'), { key })
      })
    }

    expect(shown()).toBe('https://e.x/b.png')
    await act(async () => {
      fireEvent.keyDown(globalThis.document, { key: 'Escape' })
    })
    await act(async () => {
      fireEvent.click(screen.getByAltText('alone').closest('button')!)
    })
    await act(async () => {
      fireEvent.keyDown(screen.getByRole('dialog'), { key: 'ArrowRight' })
    })
    expect(shown()).toBe('https://e.x/z.png')
    expect(outer).not.toHaveBeenCalledWith('ArrowLeft')
    expect(outer).not.toHaveBeenCalledWith('ArrowRight')
  })

  // Closing lands on the thumbnail of the image the user stepped to, not on
  // the page body (the first image's dialog, and the opener it captured, are gone).
  it.each(['Escape', 'image click'] as const)('returns focus to the stepped-to thumbnail after %s', async closeWith => {
    await renderWithI18n(
      <section data-lightbox-gallery="">
        <ZoomableImage alt="first" src="https://e.x/a.png" />
        <ZoomableImage alt="second" src="https://e.x/b.png" />
      </section>
    )

    const first = screen.getByAltText('first').closest('button')!
    first.focus()
    await act(async () => {
      fireEvent.click(first)
    })
    await act(async () => {
      fireEvent.keyDown(screen.getByRole('dialog'), { key: 'ArrowRight' })
    })
    expect(shown()).toBe('https://e.x/b.png')

    await act(async () => {
      if (closeWith === 'Escape') {
        fireEvent.keyDown(globalThis.document, { key: 'Escape' })
      } else {
        fireEvent.click(within(screen.getByRole('dialog')).getByRole('img'))
      }
    })

    await waitFor(() => {
      expect(screen.queryByRole('dialog')).toBeNull()
      expect(globalThis.document.activeElement).toBe(screen.getByAltText('second').closest('button'))
    })
  })

  // A plugin's screenshots: the open viewer steps to the neighbouring images
  // of its own gallery; an image outside any gallery gets no step arrows.
  it('steps through the images of its gallery with the arrows, keys and a sideways swipe', async () => {
    await renderWithI18n(
      <>
        <section data-lightbox-gallery="">
          <ZoomableImage alt="first" src="https://e.x/a.png" />
          <ZoomableImage alt="second" src="https://e.x/b.png" />
          <ZoomableImage alt="third" src="https://e.x/c.png" />
        </section>
        <ZoomableImage alt="alone" src="https://e.x/z.png" />
      </>
    )

    await act(async () => {
      fireEvent.click(screen.getByAltText('first').closest('button')!)
    })
    expect(shown()).toBe('https://e.x/a.png')
    expect((screen.getByRole('button', { name: 'Previous image' }) as HTMLButtonElement).disabled).toBe(true)

    await act(async () => {
      fireEvent.keyDown(screen.getByRole('dialog'), { key: 'ArrowRight' })
    })
    expect(shown()).toBe('https://e.x/b.png')

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Next image' }))
    })
    expect(shown()).toBe('https://e.x/c.png')
    expect((screen.getByRole('button', { name: 'Next image' }) as HTMLButtonElement).disabled).toBe(true)

    const swipeBack = async () => {
      await act(async () => {
        within(screen.getByRole('dialog'))
          .getByRole('img')
          .dispatchEvent(new WheelEvent('wheel', { bubbles: true, cancelable: true, deltaX: -120, deltaY: 4 }))
      })
    }

    // One swipe steps once, even while it keeps scrolling over the image it
    // landed on; the next step needs a pause between gestures.
    await swipeBack()
    expect(shown()).toBe('https://e.x/b.png')
    await swipeBack()
    expect(shown()).toBe('https://e.x/b.png')
    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 300))
    })
    await swipeBack()
    expect(shown()).toBe('https://e.x/a.png')

    await act(async () => {
      fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
    })
    await act(async () => {
      fireEvent.click(screen.getByAltText('alone').closest('button')!)
    })
    expect(shown()).toBe('https://e.x/z.png')
    expect(screen.queryByRole('button', { name: 'Next image' })).toBeNull()
  })
})

async function renderWithI18n(ui: ReactNode) {
  let result: ReturnType<typeof render>
  await act(async () => {
    result = render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        {ui}
      </I18nProvider>
    )
  })

  return result!
}

const THUMB = 'data:image/png;base64,dGh1bWJuYWls'
const FULL = 'data:image/png;base64,ZnVsbHJlc29sdXRpb24='

describe('ZoomableImage zoomSrc', () => {
  afterEach(() => {
    cleanup()
    resetTranscriptLightbox()
  })

  it('paints the bounded src inline but enlarges the full-resolution zoomSrc (#93204)', async () => {
    await renderWithI18n(<ZoomableImage alt="shot" src={THUMB} zoomSrc={FULL} />)

    // Inline stays the cheap thumbnail — no multi-MB paint.
    const inline = screen.getByAltText('shot') as HTMLImageElement
    expect(inline.getAttribute('src')).toBe(THUMB)

    // Click to zoom: the lightbox must show the original, not the thumbnail.
    fireEvent.click(inline)

    await waitFor(() => {
      const full = screen.getAllByAltText('shot').find(img => img.getAttribute('src') === FULL)
      expect(full).toBeDefined()
    })

    expect(screen.queryAllByAltText('shot').some(img => img.getAttribute('src') === THUMB)).toBe(true)
  })

  // #123018: transcript rows remount routinely while a turn streams (render-
  // budget slice recycling, markdown AST re-parse). The open flag lives in a
  // store keyed by source identity, so a remounted row re-presents its own
  // open lightbox instead of dropping it.
  it('re-presents an open lightbox after the row unmounts and remounts (#123018)', async () => {
    const { unmount } = await renderWithI18n(<ZoomableImage alt="shot" src={THUMB} zoomSrc={FULL} />)

    fireEvent.click(screen.getByAltText('shot'))

    await waitFor(() => {
      expect(screen.getAllByAltText('shot').some(img => img.getAttribute('src') === FULL)).toBe(true)
    })

    // The row recycles — component-local state dies with it.
    unmount()
    await renderWithI18n(<ZoomableImage alt="shot" src={THUMB} zoomSrc={FULL} />)

    await waitFor(() => {
      expect(screen.getAllByAltText('shot').some(img => img.getAttribute('src') === FULL)).toBe(true)
    })
  })

  // #175935: the open flag used to be keyed by source alone, so every copy of
  // the same picture drew its own dialog on top of the others.
  it('opens exactly one viewer when the same source is shown twice', async () => {
    await renderWithI18n(
      <>
        <ZoomableImage alt="first copy" src={SRC} />
        <ZoomableImage alt="second copy" src={SRC} />
      </>
    )

    fireEvent.click(screen.getByAltText('second copy').closest('button')!)

    await waitFor(() => {
      const dialogs = screen.getAllByRole('dialog', { hidden: true })
      expect(dialogs).toHaveLength(1)
      expect((within(dialogs[0]!).getByRole('img') as HTMLImageElement).getAttribute('src')).toBe(SRC)
    })
  })

  it('zooms and closes one viewer with no copy left behind', async () => {
    await renderWithI18n(
      <>
        <ZoomableImage alt="first copy" src={SRC} />
        <ZoomableImage alt="second copy" src={SRC} />
      </>
    )

    fireEvent.click(screen.getByAltText('second copy').closest('button')!)
    const dialog = await screen.findByRole('dialog')
    const img = within(dialog).getByRole('img') as HTMLImageElement

    fireEvent.click(within(dialog).getByRole('button', { name: /zoom out/i }))
    expect(scaleOf(img)).toBeLessThan(1)
    expect(screen.getAllByRole('dialog', { hidden: true })).toHaveLength(1)

    fireEvent.keyDown(globalThis.document, { key: 'Escape' })

    await waitFor(() => {
      expect(screen.queryAllByRole('dialog', { hidden: true })).toHaveLength(0)
    })
  })

  // #175935 with #123018's remount: two copies of one picture, but the viewer
  // stays with the copy that was clicked instead of every copy reopening.
  it('re-presents the clicked copy after a remount instead of every copy', async () => {
    const copies = () => (
      <div data-chat-surface="" data-composer-surface-id="pane">
        <ZoomableImage alt="earlier copy" src={THUMB} zoomSrc={FULL} />
        <ZoomableImage alt="clicked copy" src={THUMB} zoomSrc={FULL} />
      </div>
    )
    const { unmount } = await renderWithI18n(copies())

    fireEvent.click(screen.getByAltText('clicked copy').closest('button')!)

    const expectClickedViewer = () => {
      const dialogs = screen.getAllByRole('dialog', { hidden: true })
      expect(dialogs).toHaveLength(1)
      expect(within(dialogs[0]!).getByAltText('clicked copy')).toBeTruthy()
    }
    await waitFor(expectClickedViewer)

    // The row recycles while a turn streams: every instance is replaced.
    unmount()
    const { container } = await renderWithI18n(copies())

    await waitFor(expectClickedViewer)

    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })

    await waitFor(() => {
      expect(screen.queryAllByRole('dialog', { hidden: true })).toHaveLength(0)
      expect(globalThis.document.activeElement).toBe(within(container).getByAltText('clicked copy').closest('button'))
    })
  })

  it('keeps the clicked copy when another pane drops an earlier copy before remount', async () => {
    const view = (withOtherPane: boolean) => (
      <>
        {withOtherPane && (
          <div data-chat-surface="" data-composer-surface-id="other">
            <ZoomableImage alt="other pane copy" src={THUMB} zoomSrc={FULL} />
          </div>
        )}
        <div data-chat-surface="" data-composer-surface-id="pane">
          <ZoomableImage alt="clicked copy" src={THUMB} zoomSrc={FULL} />
        </div>
      </>
    )

    const { unmount } = await renderWithI18n(view(true))
    fireEvent.click(screen.getByAltText('clicked copy').closest('button')!)

    const expectClickedViewer = () => {
      const dialogs = screen.getAllByRole('dialog', { hidden: true })
      expect(dialogs).toHaveLength(1)
      expect(within(dialogs[0]!).getByAltText('clicked copy')).toBeTruthy()
    }
    await waitFor(expectClickedViewer)

    // The other pane's copy is trimmed while the owner's row recycles. A
    // document-wide copy count would have shifted the owner's position.
    unmount()
    await renderWithI18n(view(false))

    await waitFor(expectClickedViewer)
  })

  it('keeps the second message owning the viewer when two messages share one image', async () => {
    const view = () => (
      <div data-chat-surface="" data-composer-surface-id="pane">
        <div data-message-id="first-message">
          <ZoomableImage alt="first message copy" src={THUMB} zoomSrc={FULL} />
        </div>
        <div data-message-id="second-message">
          <ZoomableImage alt="second message copy" src={THUMB} zoomSrc={FULL} />
        </div>
      </div>
    )

    const { unmount } = await renderWithI18n(view())
    fireEvent.click(screen.getByAltText('second message copy').closest('button')!)

    const expectSecondViewer = () => {
      const dialogs = screen.getAllByRole('dialog', { hidden: true })
      expect(dialogs).toHaveLength(1)
      expect(within(dialogs[0]!).getByAltText('second message copy')).toBeTruthy()
    }
    await waitFor(expectSecondViewer)

    // Both messages start their own copy count at 0; only the message id keeps
    // the second one's ownership intact across a streaming remount.
    unmount()
    const { container } = await renderWithI18n(view())

    await waitFor(expectSecondViewer)

    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })

    await waitFor(() => {
      expect(screen.queryAllByRole('dialog', { hidden: true })).toHaveLength(0)
      expect(globalThis.document.activeElement).toBe(
        within(container).getByAltText('second message copy').closest('button')
      )
    })
  })

  it('keeps only one preview open at a time and only the owning row can close it', async () => {
    await renderWithI18n(
      <>
        <ZoomableImage alt="one" src={THUMB} zoomSrc={FULL} />
        <ZoomableImage alt="two" src={THUMB} zoomSrc={THUMB} />
      </>
    )

    fireEvent.click(screen.getAllByAltText('one')[0]!)

    await waitFor(() => {
      expect(screen.getAllByAltText('one').some(img => img.getAttribute('src') === FULL)).toBe(true)
    })

    // Opening the second preview replaces the first — same one-at-a-time UX
    // as the component-local flag.
    fireEvent.click(screen.getAllByAltText('two')[0]!)

    await waitFor(() => {
      expect(screen.getAllByAltText('two').some(img => img.getAttribute('src') === THUMB)).toBe(true)
      expect(screen.queryAllByAltText('one').every(img => img.getAttribute('src') !== FULL)).toBe(true)
    })
  })

  it('renders zoom controls in normal flow below the image rather than fixed over it (HADESK-482)', async () => {
    await renderWithI18n(<ZoomableImage alt="tiny" src={THUMB} />)
    fireEvent.click(screen.getByAltText('tiny'))

    const toolbar = await screen.findByLabelText('Reset zoom')
    const bar = toolbar.closest('[data-slot="media-lightbox-toolbar"]')

    expect(bar).toBeTruthy()
    expect(bar?.className).not.toContain('fixed')
  })
})

describe('ZoomableImage inside a chat', () => {
  afterEach(() => {
    cleanup()
    resetTranscriptLightbox()
  })

  const chat = (rowKey: string, sessionId = 'one') => (
    <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
      <div data-slot="thread">
        <TranscriptLightboxHost sessionId={sessionId}>
          <ZoomableImage alt={ALT} key={rowKey} src={SRC} />
        </TranscriptLightboxHost>
      </div>
    </I18nProvider>
  )

  it('keeps the same viewer across a row remount and returns focus to the new thumbnail', async () => {
    const { container, rerender } = render(chat('before'))
    await openLightbox()
    const dialog = screen.getByRole('dialog')

    rerender(chat('after'))
    expect(screen.getByRole('dialog')).toBe(dialog)

    fireEvent.keyDown(dialog, { key: 'Escape' })
    await waitFor(() => {
      expect(screen.queryByRole('dialog')).toBeNull()
      expect(globalThis.document.activeElement).toBe(within(container).getByAltText(ALT).closest('button'))
    })
  })

  it('opens one viewer for two copies of one picture in a chat, and focus returns to the clicked one', async () => {
    const { container } = render(
      <I18nProvider configClient={{ getConfig: async () => ({}), saveConfig: async () => ({ ok: true }) }}>
        <div data-slot="thread">
          <TranscriptLightboxHost sessionId="one">
            <ZoomableImage alt={ALT} src={SRC} />
            <ZoomableImage alt={ALT} src={SRC} />
          </TranscriptLightboxHost>
        </div>
      </I18nProvider>
    )

    const second = within(container).getAllByAltText(ALT)[1].closest('button')!
    fireEvent.click(second)
    expect(await screen.findAllByRole('dialog')).toHaveLength(1)

    fireEvent.keyDown(screen.getByRole('dialog'), { key: 'Escape' })
    await waitFor(() => {
      expect(screen.queryByRole('dialog')).toBeNull()
      expect(globalThis.document.activeElement).toBe(second)
    })
  })

  it('stays open when the chat reconnects under a new runtime', async () => {
    $activeSessionId.set('runtime-1')
    render(chat('row'))
    await openLightbox()

    // What resumeSession does when the old runtime is gone: cleared first, then the new one.
    act(() => $activeSessionId.set(null))
    act(() => $activeSessionId.set('runtime-2'))
    expect(screen.queryByRole('dialog')).not.toBeNull()
  })

  it('closes the viewer when its chat switches session', async () => {
    const { rerender } = render(chat('row'))
    await openLightbox()

    rerender(chat('row', 'two'))
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  })
})
